//! Real upstream `rav1d` (Rust port of `dav1d`) AV1 video & AVIF still/tiled/alpha/transform decoder.

use core::ffi::{c_int, c_void};
use core::mem::MaybeUninit;
use core::ptr::{self, NonNull};
use media_ring::{
    ChromaLayout, ColorMatrix, ColorRange, MAX_VIDEO_HEIGHT, MAX_VIDEO_WIDTH, yuv_to_bgra8888,
};
use rav1d::include::dav1d::data::Dav1dData;
use rav1d::include::dav1d::dav1d::{Dav1dContext, Dav1dSettings};
use rav1d::include::dav1d::headers::{
    DAV1D_MC_BT470BG, DAV1D_MC_BT601, DAV1D_MC_BT709, DAV1D_MC_BT2020_CL, DAV1D_MC_BT2020_NCL,
    DAV1D_MC_SMPTE240, DAV1D_PIXEL_LAYOUT_I400, DAV1D_PIXEL_LAYOUT_I420, DAV1D_PIXEL_LAYOUT_I422,
    DAV1D_PIXEL_LAYOUT_I444,
};
use rav1d::include::dav1d::picture::Dav1dPicture;
use rav1d::src::lib::{
    dav1d_close, dav1d_data_create, dav1d_data_unref, dav1d_default_settings, dav1d_flush,
    dav1d_get_picture, dav1d_open, dav1d_picture_unref, dav1d_send_data,
};
use std::collections::BTreeMap;

/// One decoded 8-bit normalized planar YUV frame from `rav1d`
/// (supports 8/10/12-bit input, I400/I420/I422/I444, full colorimetry, and B-frame PTS).
#[derive(Clone, Debug)]
pub struct Av1Frame {
    pub width: u32,
    pub height: u32,
    pub layout: ChromaLayout,
    pub matrix: ColorMatrix,
    pub range: ColorRange,
    pub pts_us: Option<u64>,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub y_stride: usize,
    pub uv_stride: usize,
}

/// Decoded AVIF still image (BGRA8888, with alpha, grid tiling, and `clap`/`irot`/`imir` applied).
#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
}

/// Owned multi-threaded, SIMD-accelerated `rav1d` AV1 decoder.
pub struct Av1Decoder {
    ctx: Option<Dav1dContext>,
}

// SAFETY: `Dav1dContext` is exclusively owned by `Av1Decoder` (`&mut self`).
unsafe impl Send for Av1Decoder {}

impl Av1Decoder {
    pub fn new(max_width: u32, max_height: u32) -> Result<Self, i32> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4) as c_int)
            .unwrap_or(2);
        Self::with_threads(max_width, max_height, threads, threads)
    }

    pub fn new_still(max_width: u32, max_height: u32) -> Result<Self, i32> {
        Self::with_threads(max_width, max_height, 1, 1)
    }

    fn with_threads(
        max_width: u32,
        max_height: u32,
        n_threads: c_int,
        max_frame_delay: c_int,
    ) -> Result<Self, i32> {
        let mut settings = MaybeUninit::<Dav1dSettings>::uninit();
        unsafe {
            dav1d_default_settings(NonNull::new_unchecked(settings.as_mut_ptr()));
        }
        let mut settings = unsafe { settings.assume_init() };
        settings.n_threads = n_threads.clamp(1, 8);
        settings.max_frame_delay = max_frame_delay.clamp(1, 8);
        settings.frame_size_limit = max_width
            .min(MAX_VIDEO_WIDTH)
            .saturating_mul(max_height.min(MAX_VIDEO_HEIGHT));

        let mut ctx: Option<Dav1dContext> = None;
        let rc = unsafe { dav1d_open(NonNull::new(&mut ctx), NonNull::new(&mut settings)) };
        if rc.0 < 0 || ctx.is_none() {
            return Err(rc.0);
        }
        Ok(Self { ctx })
    }

    pub fn flush(&mut self) {
        if let Some(ctx) = self.ctx.clone() {
            unsafe { dav1d_flush(ctx) };
        }
    }

    /// Feed one AV1 OBU temporal unit with codec-propagated `pts_us` and drain ready pictures.
    pub fn decode_with_pts(
        &mut self,
        packet: &[u8],
        pts_us: u64,
        max_width: u32,
        max_height: u32,
    ) -> Result<Vec<Av1Frame>, i32> {
        let Some(ctx) = self.ctx.clone() else {
            return Err(-1);
        };
        if packet.is_empty() {
            return Ok(Vec::new());
        }
        let mut data = Dav1dData::default();
        let buf = unsafe { dav1d_data_create(NonNull::new(&mut data), packet.len()) };
        if buf.is_null() {
            return Err(-12);
        }
        unsafe {
            ptr::copy_nonoverlapping(packet.as_ptr(), buf, packet.len());
        }
        data.m.timestamp = pts_us as i64;

        let mut frames = Vec::new();
        loop {
            let send_rc = unsafe { dav1d_send_data(Some(ctx.clone()), NonNull::new(&mut data)) };
            if send_rc.0 < 0 && send_rc.0 != -(libc::EAGAIN as c_int) {
                unsafe { dav1d_data_unref(NonNull::new(&mut data)) };
                return Err(send_rc.0);
            }
            self.drain_pictures(&ctx, max_width, max_height, &mut frames)?;
            if send_rc.0 == 0 || data.sz == 0 {
                break;
            }
        }
        if data.sz > 0 {
            unsafe { dav1d_data_unref(NonNull::new(&mut data)) };
        }
        Ok(frames)
    }

    /// Backwards-compatible decode without explicit PTS.
    pub fn decode(
        &mut self,
        packet: &[u8],
        max_width: u32,
        max_height: u32,
    ) -> Result<Vec<Av1Frame>, i32> {
        self.decode_with_pts(packet, 0, max_width, max_height)
    }

    /// Drain all remaining buffered pictures at end-of-stream.
    pub fn drain(&mut self, max_width: u32, max_height: u32) -> Result<Vec<Av1Frame>, i32> {
        let Some(ctx) = self.ctx.clone() else {
            return Ok(Vec::new());
        };
        let mut frames = Vec::new();
        self.drain_pictures(&ctx, max_width, max_height, &mut frames)?;
        Ok(frames)
    }

    fn drain_pictures(
        &self,
        ctx: &Dav1dContext,
        max_width: u32,
        max_height: u32,
        out: &mut Vec<Av1Frame>,
    ) -> Result<(), i32> {
        loop {
            let mut pic = Dav1dPicture::default();
            let rc = unsafe { dav1d_get_picture(Some(ctx.clone()), NonNull::new(&mut pic)) };
            if rc.0 == -(libc::EAGAIN as c_int) {
                break;
            }
            if rc.0 < 0 {
                return Err(rc.0);
            }
            let extracted = extract_picture(&pic, max_width, max_height);
            unsafe { dav1d_picture_unref(NonNull::new(&mut pic)) };
            if let Some(frame) = extracted? {
                out.push(frame);
            }
        }
        Ok(())
    }
}

impl Drop for Av1Decoder {
    fn drop(&mut self) {
        if self.ctx.is_some() {
            unsafe {
                dav1d_close(NonNull::new(&mut self.ctx));
            }
        }
    }
}

fn extract_picture(
    pic: &Dav1dPicture,
    max_width: u32,
    max_height: u32,
) -> Result<Option<Av1Frame>, i32> {
    let w = u32::try_from(pic.p.w).map_err(|_| -22)?;
    let h = u32::try_from(pic.p.h).map_err(|_| -22)?;
    if w == 0 || h == 0 || w > max_width || h > max_height {
        return Err(-22);
    }
    let layout = match pic.p.layout {
        DAV1D_PIXEL_LAYOUT_I400 => ChromaLayout::I400,
        DAV1D_PIXEL_LAYOUT_I420 => ChromaLayout::I420,
        DAV1D_PIXEL_LAYOUT_I422 => ChromaLayout::I422,
        DAV1D_PIXEL_LAYOUT_I444 => ChromaLayout::I444,
        _ => return Ok(None),
    };
    let (matrix, range) = if let Some(seq_ptr) = pic.seq_hdr {
        let seq = unsafe { seq_ptr.as_ref() };
        let m = match seq.mtrx {
            DAV1D_MC_BT601 | DAV1D_MC_BT470BG | DAV1D_MC_SMPTE240 => ColorMatrix::Bt601,
            DAV1D_MC_BT2020_NCL | DAV1D_MC_BT2020_CL => ColorMatrix::Bt2020,
            DAV1D_MC_BT709 => ColorMatrix::Bt709,
            _ => {
                if w >= 1280 || h >= 720 {
                    ColorMatrix::Bt709
                } else {
                    ColorMatrix::Bt601
                }
            }
        };
        let r = if seq.color_range != 0 {
            ColorRange::Full
        } else {
            ColorRange::Limited
        };
        (m, r)
    } else {
        (
            if w >= 1280 || h >= 720 {
                ColorMatrix::Bt709
            } else {
                ColorMatrix::Bt601
            },
            ColorRange::Limited,
        )
    };
    let pts_us = if pic.m.timestamp >= 0 {
        Some(pic.m.timestamp as u64)
    } else {
        None
    };

    let bpc = pic.p.bpc;
    let y_ptr = pic.data[0].map(|p| p.as_ptr() as *const u8).ok_or(-22)?;
    let y_stride = usize::try_from(pic.stride[0]).map_err(|_| -22)?;
    let (uv_w, uv_h) = match layout {
        ChromaLayout::I400 => (0usize, 0usize),
        ChromaLayout::I420 => ((w as usize).div_ceil(2), (h as usize).div_ceil(2)),
        ChromaLayout::I422 => ((w as usize).div_ceil(2), h as usize),
        ChromaLayout::I444 => (w as usize, h as usize),
    };

    let mut y = vec![0u8; w as usize * h as usize];
    let mut u = vec![128u8; uv_w * uv_h];
    let mut v = vec![128u8; uv_w * uv_h];

    if bpc == 8 {
        for row in 0..h as usize {
            let src = unsafe { core::slice::from_raw_parts(y_ptr.add(row * y_stride), w as usize) };
            y[row * w as usize..(row + 1) * w as usize].copy_from_slice(src);
        }
        if layout != ChromaLayout::I400 {
            let u_ptr = pic.data[1].map(|p| p.as_ptr() as *const u8).ok_or(-22)?;
            let v_ptr = pic.data[2].map(|p| p.as_ptr() as *const u8).ok_or(-22)?;
            let uv_stride = usize::try_from(pic.stride[1]).map_err(|_| -22)?;
            for row in 0..uv_h {
                let us = unsafe { core::slice::from_raw_parts(u_ptr.add(row * uv_stride), uv_w) };
                let vs = unsafe { core::slice::from_raw_parts(v_ptr.add(row * uv_stride), uv_w) };
                u[row * uv_w..(row + 1) * uv_w].copy_from_slice(us);
                v[row * uv_w..(row + 1) * uv_w].copy_from_slice(vs);
            }
        }
    } else if bpc == 10 || bpc == 12 {
        let shift = (bpc - 8) as u32;
        let round = 1u16 << (shift - 1);
        for row in 0..h as usize {
            let src = unsafe {
                core::slice::from_raw_parts(y_ptr.add(row * y_stride) as *const u16, w as usize)
            };
            let dst = &mut y[row * w as usize..(row + 1) * w as usize];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = (s.saturating_add(round) >> shift).min(255) as u8;
            }
        }
        if layout != ChromaLayout::I400 {
            let u_ptr = pic.data[1].map(|p| p.as_ptr() as *const u8).ok_or(-22)?;
            let v_ptr = pic.data[2].map(|p| p.as_ptr() as *const u8).ok_or(-22)?;
            let uv_stride = usize::try_from(pic.stride[1]).map_err(|_| -22)?;
            for row in 0..uv_h {
                let us = unsafe {
                    core::slice::from_raw_parts(u_ptr.add(row * uv_stride) as *const u16, uv_w)
                };
                let vs = unsafe {
                    core::slice::from_raw_parts(v_ptr.add(row * uv_stride) as *const u16, uv_w)
                };
                for col in 0..uv_w {
                    u[row * uv_w + col] = (us[col].saturating_add(round) >> shift).min(255) as u8;
                    v[row * uv_w + col] = (vs[col].saturating_add(round) >> shift).min(255) as u8;
                }
            }
        }
    } else {
        return Ok(None);
    }

    let _ = ptr::null::<c_void>();
    Ok(Some(Av1Frame {
        width: w,
        height: h,
        layout,
        matrix,
        range,
        pts_us,
        y,
        u,
        v,
        y_stride: w as usize,
        uv_stride: uv_w,
    }))
}

// ---------------------------------------------------------------------------
// Full AVIF Decoder (Single-Item, Tiled Grid, Alpha Auxiliary, clap/irot/imir, avis detection)
// ---------------------------------------------------------------------------

/// Return `true` if `file` is an animated AVIF (`avis` brand AND contains a `moov` track box).
pub fn is_animated_avif(file: &[u8]) -> bool {
    if file.len() < 16 || &file[4..8] != b"ftyp" {
        return false;
    }
    let mut pos = 0usize;
    let mut has_avis = false;
    let mut has_moov = false;
    while pos + 8 <= file.len() {
        let Ok((box_len, hdr_len, btype)) = read_box_header(file, pos) else {
            break;
        };
        let payload = &file[pos + hdr_len..pos + box_len];
        match &btype {
            b"ftyp" if payload.len() >= 4 => {
                if &payload[0..4] == b"avis" {
                    has_avis = true;
                }
                let mut off = 8;
                while off + 4 <= payload.len() {
                    if &payload[off..off + 4] == b"avis" {
                        has_avis = true;
                    }
                    off += 4;
                }
            }
            b"moov" => has_moov = true,
            _ => {}
        }
        pos += box_len;
    }
    has_avis && has_moov
}

#[derive(Clone, Debug, Default)]
struct ItemTransforms {
    irot_ccw_quarters: u8,              // 0, 1 (90 CCW), 2 (180), 3 (270 CCW)
    imir_axis: Option<u8>, // 0 = vertical flip (top-bottom), 1 = horizontal flip (left-right)
    clap: Option<(u32, u32, i32, i32)>, // (crop_w, crop_h, horiz_off, vert_off)
}

#[derive(Clone, Debug)]
enum ItemProp {
    Irot(u8),
    Imir(u8),
    Clap(u32, u32, i32, i32),
    AuxAlpha,
    Other,
}

#[derive(Default)]
struct MetaIndex {
    primary_id: Option<u32>,
    item_types: BTreeMap<u32, [u8; 4]>,
    item_extents: BTreeMap<u32, Vec<(usize, usize)>>,
    idat: Option<Vec<u8>>,
    /// `dimg` refs: grid_item_id -> ordered tile item_ids.
    dimg_refs: BTreeMap<u32, Vec<u32>>,
    /// `auxl` refs: target_item_id -> aux item_ids.
    auxl_refs: BTreeMap<u32, Vec<u32>>,
    props: Vec<ItemProp>,
    item_props: BTreeMap<u32, Vec<usize>>,
}

impl MetaIndex {
    fn item_bytes(&self, item_id: u32, file: &[u8]) -> Option<Vec<u8>> {
        let exts = self.item_extents.get(&item_id)?;
        let mut total = 0usize;
        for &(_, len) in exts {
            total = total.checked_add(len)?;
            if total > 32 * 1024 * 1024 {
                return None;
            }
        }
        if total == 0 {
            return None;
        }
        let mut out = Vec::with_capacity(total);
        for &(off, len) in exts {
            let end = off.checked_add(len)?;
            if end > file.len() {
                return None;
            }
            out.extend_from_slice(&file[off..end]);
        }
        Some(out)
    }

    fn transforms_for(&self, item_id: u32) -> ItemTransforms {
        let mut t = ItemTransforms::default();
        if let Some(indices) = self.item_props.get(&item_id) {
            for &idx in indices {
                if let Some(p) = self.props.get(idx) {
                    match *p {
                        ItemProp::Irot(a) => t.irot_ccw_quarters = a & 3,
                        ItemProp::Imir(a) => t.imir_axis = Some(a & 1),
                        ItemProp::Clap(w, h, ho, vo) => t.clap = Some((w, h, ho, vo)),
                        ItemProp::AuxAlpha | ItemProp::Other => {}
                    }
                }
            }
        }
        t
    }

    fn is_alpha_item(&self, item_id: u32) -> bool {
        self.item_props.get(&item_id).is_some_and(|indices| {
            indices
                .iter()
                .any(|&idx| matches!(self.props.get(idx), Some(ItemProp::AuxAlpha)))
        })
    }
}

/// Decode an AVIF still image (single-item, tiled `grid`, optional `auxl` alpha plane,
/// and `clap`/`irot`/`imir` transforms) into `BGRA8888`.
pub fn decode_avif(bytes: &[u8]) -> Result<DecodedImage, &'static str> {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return Err("not an ISOBMFF/AVIF file");
    }

    let mut pos = 0usize;
    let mut is_avif = false;
    let mut meta_slice: Option<&[u8]> = None;
    let mut mdat_payload: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let (box_len, hdr_len, btype) = read_box_header(bytes, pos)?;
        let payload = &bytes[pos + hdr_len..pos + box_len];
        match &btype {
            b"ftyp" if payload.len() >= 4 => {
                let major = &payload[0..4];
                if major == b"avif" || major == b"avis" || major == b"mif1" {
                    is_avif = true;
                }
                let mut off = 8;
                while off + 4 <= payload.len() {
                    if &payload[off..off + 4] == b"avif" || &payload[off..off + 4] == b"avis" {
                        is_avif = true;
                    }
                    off += 4;
                }
            }
            b"meta" if payload.len() >= 4 => {
                meta_slice = Some(&payload[4..]);
            }
            b"mdat" => {
                mdat_payload = Some(payload);
            }
            _ => {}
        }
        pos += box_len;
    }

    if !is_avif {
        return Err("missing avif brand");
    }

    let mut img = if let Some(meta) = meta_slice {
        let idx = parse_meta_index(meta, bytes.len());
        let primary_id = idx
            .primary_id
            .or_else(|| idx.item_extents.keys().next().copied());
        if let Some(pid) = primary_id {
            let mut decoded = decode_avif_item(&idx, pid, bytes)?;
            // Apply optional auxiliary alpha plane (`auxl` + `auxC` alpha URN).
            if let Some(aux_ids) = idx.auxl_refs.get(&pid) {
                for &aid in aux_ids {
                    if idx.is_alpha_item(aid) {
                        if let Ok(alpha_img) =
                            decode_avif_alpha_plane(&idx, aid, bytes, decoded.width, decoded.height)
                        {
                            for i in 0..(decoded.width as usize * decoded.height as usize) {
                                decoded.bgra[i * 4 + 3] = alpha_img[i];
                            }
                        }
                        break;
                    }
                }
            }
            // Apply MIAF / HEIF transforms in standard order: clap -> irot -> imir.
            let xform = idx.transforms_for(pid);
            apply_transforms(decoded, &xform)
        } else if let Some(mdat) = mdat_payload.filter(|m| !m.is_empty()) {
            decode_single_av1_bgra(mdat)?
        } else {
            return Err("no primary item in AVIF");
        }
    } else if let Some(mdat) = mdat_payload.filter(|m| !m.is_empty()) {
        decode_single_av1_bgra(mdat)?
    } else {
        return Err("no primary item payload in AVIF");
    };

    if img.width == 0
        || img.height == 0
        || img.width > MAX_VIDEO_WIDTH
        || img.height > MAX_VIDEO_HEIGHT
    {
        return Err("AVIF dimensions exceed bounds");
    }
    let expected = (img.width as usize)
        .saturating_mul(img.height as usize)
        .saturating_mul(4);
    if img.bgra.len() != expected {
        img.bgra.resize(expected, 255);
    }
    Ok(img)
}

fn decode_single_av1_frame(obu: &[u8]) -> Result<Av1Frame, &'static str> {
    let mut dec =
        Av1Decoder::new_still(MAX_VIDEO_WIDTH, MAX_VIDEO_HEIGHT).map_err(|_| "av1 init failed")?;
    let mut frames = dec
        .decode(obu, MAX_VIDEO_WIDTH, MAX_VIDEO_HEIGHT)
        .map_err(|_| "av1 decode failed")?;
    if frames.is_empty() {
        frames = dec
            .drain(MAX_VIDEO_WIDTH, MAX_VIDEO_HEIGHT)
            .map_err(|_| "av1 drain failed")?;
    }
    frames.into_iter().next().ok_or("no AV1 frame in AVIF")
}

fn frame_to_bgra(frame: &Av1Frame) -> DecodedImage {
    let mut bgra = Vec::new();
    yuv_to_bgra8888(
        &frame.y,
        frame.y_stride,
        &frame.u,
        frame.uv_stride,
        &frame.v,
        frame.uv_stride,
        frame.width as usize,
        frame.height as usize,
        frame.layout,
        frame.matrix,
        frame.range,
        &mut bgra,
    );
    DecodedImage {
        width: frame.width,
        height: frame.height,
        bgra,
    }
}

fn decode_single_av1_bgra(obu: &[u8]) -> Result<DecodedImage, &'static str> {
    let frame = decode_single_av1_frame(obu)?;
    Ok(frame_to_bgra(&frame))
}

fn decode_avif_item(
    idx: &MetaIndex,
    item_id: u32,
    file: &[u8],
) -> Result<DecodedImage, &'static str> {
    if idx.item_types.get(&item_id) == Some(b"grid") {
        // HEIF ImageGrid box (`version(1) flags(1) rows_minus_one(1) cols_minus_one(1) out_w(2|4) out_h(2|4)`).
        let grid_data = idx
            .item_bytes(item_id, file)
            .or_else(|| idx.idat.clone())
            .ok_or("missing grid item payload")?;
        if grid_data.len() < 8 {
            return Err("truncated grid payload");
        }
        let flags = grid_data[1];
        let rows = usize::from(grid_data[2]) + 1;
        let cols = usize::from(grid_data[3]) + 1;
        let (out_w, out_h) = if flags & 1 != 0 {
            if grid_data.len() < 12 {
                return Err("truncated 32-bit grid payload");
            }
            (
                u32::from_be_bytes(grid_data[4..8].try_into().unwrap()),
                u32::from_be_bytes(grid_data[8..12].try_into().unwrap()),
            )
        } else {
            (
                u32::from(u16::from_be_bytes([grid_data[4], grid_data[5]])),
                u32::from(u16::from_be_bytes([grid_data[6], grid_data[7]])),
            )
        };
        if out_w == 0 || out_h == 0 || out_w > MAX_VIDEO_WIDTH || out_h > MAX_VIDEO_HEIGHT {
            return Err("grid dimensions exceed bounds");
        }
        let tiles = idx
            .dimg_refs
            .get(&item_id)
            .ok_or("grid missing dimg tile refs")?;
        if tiles.len() < rows.saturating_mul(cols) || tiles.len() > 256 {
            return Err("invalid grid tile count");
        }
        let mut canvas = vec![0u8; out_w as usize * out_h as usize * 4];
        let mut tile_w = 0usize;
        let mut tile_h = 0usize;
        for r in 0..rows {
            for c in 0..cols {
                let tid = tiles[r * cols + c];
                let tile_obu = idx
                    .item_bytes(tid, file)
                    .ok_or("missing grid tile payload")?;
                let tile = decode_single_av1_bgra(&tile_obu)?;
                if tile_w == 0 {
                    tile_w = tile.width as usize;
                    tile_h = tile.height as usize;
                }
                let x0 = c * tile_w;
                let y0 = r * tile_h;
                let copy_w = (tile.width as usize).min((out_w as usize).saturating_sub(x0));
                let copy_h = (tile.height as usize).min((out_h as usize).saturating_sub(y0));
                for ty in 0..copy_h {
                    let src_off = ty * tile.width as usize * 4;
                    let dst_off = ((y0 + ty) * out_w as usize + x0) * 4;
                    canvas[dst_off..dst_off + copy_w * 4]
                        .copy_from_slice(&tile.bgra[src_off..src_off + copy_w * 4]);
                }
            }
        }
        return Ok(DecodedImage {
            width: out_w,
            height: out_h,
            bgra: canvas,
        });
    }

    let obu = idx
        .item_bytes(item_id, file)
        .ok_or("missing primary item payload")?;
    decode_single_av1_bgra(&obu)
}

fn decode_avif_alpha_plane(
    idx: &MetaIndex,
    alpha_id: u32,
    file: &[u8],
    target_w: u32,
    target_h: u32,
) -> Result<Vec<u8>, &'static str> {
    if idx.item_types.get(&alpha_id) == Some(b"grid") {
        let img = decode_avif_item(idx, alpha_id, file)?;
        if img.width != target_w || img.height != target_h {
            return Err("alpha grid size mismatch");
        }
        // Monochrome decoded into BGRA has Y in R/G/B channels.
        return Ok((0..(target_w as usize * target_h as usize))
            .map(|i| img.bgra[i * 4])
            .collect());
    }
    let obu = idx
        .item_bytes(alpha_id, file)
        .ok_or("missing alpha payload")?;
    let frame = decode_single_av1_frame(&obu)?;
    if frame.width != target_w || frame.height != target_h {
        return Err("alpha plane size mismatch");
    }
    // Full-range alpha uses Y directly; limited-range rescales 16..235 -> 0..255.
    if frame.range == ColorRange::Full {
        Ok(frame.y)
    } else {
        Ok(frame
            .y
            .iter()
            .map(|&v| ((((i32::from(v) - 16).max(0)) * 298 + 128) >> 8).clamp(0, 255) as u8)
            .collect())
    }
}

fn apply_transforms(mut img: DecodedImage, xform: &ItemTransforms) -> DecodedImage {
    // 1. Clean aperture crop (`clap`).
    if let Some((cw, ch, ho, vo)) = xform.clap {
        if cw > 0 && ch > 0 && cw <= img.width && ch <= img.height {
            let x0 = ((img.width as i64 - cw as i64) / 2 + i64::from(ho))
                .clamp(0, (img.width - cw) as i64) as usize;
            let y0 = ((img.height as i64 - ch as i64) / 2 + i64::from(vo))
                .clamp(0, (img.height - ch) as i64) as usize;
            let mut cropped = vec![0u8; cw as usize * ch as usize * 4];
            for row in 0..ch as usize {
                let src = ((y0 + row) * img.width as usize + x0) * 4;
                let dst = row * cw as usize * 4;
                cropped[dst..dst + cw as usize * 4]
                    .copy_from_slice(&img.bgra[src..src + cw as usize * 4]);
            }
            img = DecodedImage {
                width: cw,
                height: ch,
                bgra: cropped,
            };
        }
    }

    // 2. Rotation (`irot`: angle * 90 deg counter-clockwise).
    let w = img.width as usize;
    let h = img.height as usize;
    img = match xform.irot_ccw_quarters & 3 {
        1 => {
            // 90 deg CCW: (x, y) -> (y, w - 1 - x), new dims (h, w)
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let nx = y;
                    let ny = w - 1 - x;
                    let s = (y * w + x) * 4;
                    let d = (ny * h + nx) * 4;
                    out[d..d + 4].copy_from_slice(&img.bgra[s..s + 4]);
                }
            }
            DecodedImage {
                width: img.height,
                height: img.width,
                bgra: out,
            }
        }
        2 => {
            // 180 deg
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + x) * 4;
                    let d = ((h - 1 - y) * w + (w - 1 - x)) * 4;
                    out[d..d + 4].copy_from_slice(&img.bgra[s..s + 4]);
                }
            }
            DecodedImage {
                width: img.width,
                height: img.height,
                bgra: out,
            }
        }
        3 => {
            // 270 deg CCW (90 deg CW): (x, y) -> (h - 1 - y, x), new dims (h, w)
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let nx = h - 1 - y;
                    let ny = x;
                    let s = (y * w + x) * 4;
                    let d = (ny * h + nx) * 4;
                    out[d..d + 4].copy_from_slice(&img.bgra[s..s + 4]);
                }
            }
            DecodedImage {
                width: img.height,
                height: img.width,
                bgra: out,
            }
        }
        _ => img,
    };

    // 3. Mirror (`imir`: 0 = vertical flip top<->bottom, 1 = horizontal flip left<->right).
    if let Some(axis) = xform.imir_axis {
        let w = img.width as usize;
        let h = img.height as usize;
        let mut out = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let (nx, ny) = if axis == 0 {
                    (x, h - 1 - y)
                } else {
                    (w - 1 - x, y)
                };
                let s = (y * w + x) * 4;
                let d = (ny * w + nx) * 4;
                out[d..d + 4].copy_from_slice(&img.bgra[s..s + 4]);
            }
        }
        img.bgra = out;
    }

    img
}

fn read_box_header(buf: &[u8], pos: usize) -> Result<(usize, usize, [u8; 4]), &'static str> {
    if pos + 8 > buf.len() {
        return Err("truncated box header");
    }
    let size32 = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
    let btype = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
    let (box_len, hdr_len) = if size32 == 0 {
        (buf.len() - pos, 8)
    } else if size32 == 1 {
        if pos + 16 > buf.len() {
            return Err("truncated 64-bit box header");
        }
        let s64 = u64::from_be_bytes(buf[pos + 8..pos + 16].try_into().unwrap());
        let len = usize::try_from(s64).map_err(|_| "box size overflow")?;
        (len, 16)
    } else {
        (size32, 8)
    };
    if box_len < hdr_len || pos.checked_add(box_len).is_none_or(|e| e > buf.len()) {
        return Err("invalid box bounds");
    }
    Ok((box_len, hdr_len, btype))
}

fn read_be_n(buf: &[u8], off: &mut usize, n: usize) -> Option<usize> {
    if n == 0 {
        return Some(0);
    }
    if *off + n > buf.len() || n > 8 {
        return None;
    }
    let mut val = 0u64;
    for &b in &buf[*off..*off + n] {
        val = (val << 8) | u64::from(b);
    }
    *off += n;
    usize::try_from(val).ok()
}

fn parse_meta_index(meta: &[u8], file_len: usize) -> MetaIndex {
    let mut idx = MetaIndex::default();
    let mut pos = 0usize;
    let mut idat_file_offset: Option<usize> = None;

    while pos + 8 <= meta.len() {
        let Ok((box_len, hdr_len, btype)) = read_box_header(meta, pos) else {
            break;
        };
        let payload = &meta[pos + hdr_len..pos + box_len];
        match &btype {
            b"pitm" if payload.len() >= 6 => {
                let ver = payload[0];
                if ver == 0 && payload.len() >= 6 {
                    idx.primary_id = Some(u32::from(u16::from_be_bytes([payload[4], payload[5]])));
                } else if ver >= 1 && payload.len() >= 8 {
                    idx.primary_id = Some(u32::from_be_bytes([
                        payload[4], payload[5], payload[6], payload[7],
                    ]));
                }
            }
            b"iinf" if payload.len() >= 6 => {
                parse_iinf(payload, &mut idx);
            }
            b"iref" if payload.len() >= 4 => {
                parse_iref(payload, &mut idx);
            }
            b"iprp" => {
                parse_iprp(payload, &mut idx);
            }
            b"idat" => {
                if payload.len() <= 1024 * 1024 {
                    idx.idat = Some(payload.to_vec());
                    idat_file_offset = Some(pos + hdr_len);
                }
            }
            b"iloc" => {
                parse_iloc(payload, file_len, idat_file_offset, &mut idx);
            }
            _ => {}
        }
        pos += box_len;
    }
    idx
}

fn parse_iinf(payload: &[u8], idx: &mut MetaIndex) {
    let ver = payload[0];
    let mut off = 4usize;
    let count = if ver == 0 {
        read_be_n(payload, &mut off, 2).unwrap_or(0)
    } else {
        read_be_n(payload, &mut off, 4).unwrap_or(0)
    };
    for _ in 0..count.min(256) {
        let Ok((blen, hlen, btype)) = read_box_header(payload, off) else {
            break;
        };
        let p = &payload[off + hlen..off + blen];
        if &btype == b"infe" && p.len() >= 12 {
            let iver = p[0];
            if iver == 2 && p.len() >= 12 {
                let id = u32::from(u16::from_be_bytes([p[4], p[5]]));
                let ity = [p[8], p[9], p[10], p[11]];
                idx.item_types.insert(id, ity);
            } else if iver >= 3 && p.len() >= 14 {
                let id = u32::from_be_bytes([p[4], p[5], p[6], p[7]]);
                let ity = [p[10], p[11], p[12], p[13]];
                idx.item_types.insert(id, ity);
            }
        }
        off += blen;
    }
}

fn parse_iref(payload: &[u8], idx: &mut MetaIndex) {
    let ver = payload[0];
    let id_sz = if ver == 0 { 2usize } else { 4usize };
    let mut off = 4usize;
    while off + 8 <= payload.len() {
        let Ok((blen, hlen, btype)) = read_box_header(payload, off) else {
            break;
        };
        let p = &payload[off + hlen..off + blen];
        let mut p_off = 0usize;
        if let Some(from_id) = read_be_n(p, &mut p_off, id_sz)
            && let Some(ref_cnt) = read_be_n(p, &mut p_off, 2)
        {
            for _ in 0..ref_cnt.min(256) {
                let Some(to_id) = read_be_n(p, &mut p_off, id_sz) else {
                    break;
                };
                if &btype == b"dimg" {
                    idx.dimg_refs
                        .entry(from_id as u32)
                        .or_default()
                        .push(to_id as u32);
                } else if &btype == b"auxl" {
                    // `auxl` reference points FROM the auxiliary item TO the primary item.
                    idx.auxl_refs
                        .entry(to_id as u32)
                        .or_default()
                        .push(from_id as u32);
                }
            }
        }
        off += blen;
    }
}

fn parse_iprp(payload: &[u8], idx: &mut MetaIndex) {
    let mut off = 0usize;
    while off + 8 <= payload.len() {
        let Ok((blen, hlen, btype)) = read_box_header(payload, off) else {
            break;
        };
        let p = &payload[off + hlen..off + blen];
        match &btype {
            b"ipco" => {
                let mut coff = 0usize;
                while coff + 8 <= p.len() && idx.props.len() < 256 {
                    let Ok((pblen, phlen, pbtype)) = read_box_header(p, coff) else {
                        break;
                    };
                    let pp = &p[coff + phlen..coff + pblen];
                    let prop = match &pbtype {
                        b"irot" if !pp.is_empty() => ItemProp::Irot(pp[0] & 3),
                        b"imir" if !pp.is_empty() => ItemProp::Imir(pp[0] & 1),
                        b"clap" if pp.len() >= 32 => {
                            let wn = u32::from_be_bytes(pp[0..4].try_into().unwrap());
                            let wd = u32::from_be_bytes(pp[4..8].try_into().unwrap()).max(1);
                            let hn = u32::from_be_bytes(pp[8..12].try_into().unwrap());
                            let hd = u32::from_be_bytes(pp[12..16].try_into().unwrap()).max(1);
                            let hon = i32::from_be_bytes(pp[16..20].try_into().unwrap());
                            let hod = i32::from_be_bytes(pp[20..24].try_into().unwrap()).max(1);
                            let von = i32::from_be_bytes(pp[24..28].try_into().unwrap());
                            let vod = i32::from_be_bytes(pp[28..32].try_into().unwrap()).max(1);
                            ItemProp::Clap(wn / wd, hn / hd, hon / hod, von / vod)
                        }
                        b"auxC" if pp.len() > 4 => {
                            let urn = &pp[4..];
                            if urn.starts_with(b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha") {
                                ItemProp::AuxAlpha
                            } else {
                                ItemProp::Other
                            }
                        }
                        _ => ItemProp::Other,
                    };
                    idx.props.push(prop);
                    coff += pblen;
                }
            }
            b"ipma" if p.len() >= 8 => {
                let ver = p[0];
                let flags = u32::from_be_bytes([0, p[1], p[2], p[3]]);
                let mut moff = 4usize;
                let entry_cnt = read_be_n(p, &mut moff, 4).unwrap_or(0);
                for _ in 0..entry_cnt.min(256) {
                    let Some(item_id) = read_be_n(p, &mut moff, if ver < 1 { 2 } else { 4 }) else {
                        break;
                    };
                    let Some(assoc_cnt) = read_be_n(p, &mut moff, 1) else {
                        break;
                    };
                    for _ in 0..assoc_cnt.min(64) {
                        let prop_idx = if flags & 1 != 0 {
                            let Some(v) = read_be_n(p, &mut moff, 2) else {
                                break;
                            };
                            v & 0x7FFF
                        } else {
                            let Some(v) = read_be_n(p, &mut moff, 1) else {
                                break;
                            };
                            v & 0x7F
                        };
                        if prop_idx > 0 {
                            idx.item_props
                                .entry(item_id as u32)
                                .or_default()
                                .push(prop_idx - 1);
                        }
                    }
                }
            }
            _ => {}
        }
        off += blen;
    }
}

fn parse_iloc(iloc: &[u8], file_len: usize, _idat_off: Option<usize>, idx: &mut MetaIndex) {
    if iloc.len() < 8 {
        return;
    }
    let version = iloc[0];
    let offset_size = (iloc[4] >> 4) as usize;
    let length_size = (iloc[4] & 0xF) as usize;
    let base_offset_size = (iloc[5] >> 4) as usize;
    let index_size = if version == 1 || version == 2 {
        (iloc[5] & 0xF) as usize
    } else {
        0
    };
    let mut off = 6usize;
    let Some(item_count) = read_be_n(iloc, &mut off, if version < 2 { 2 } else { 4 }) else {
        return;
    };
    for _ in 0..item_count.min(256) {
        let Some(item_id) = read_be_n(iloc, &mut off, if version < 2 { 2 } else { 4 }) else {
            break;
        };
        let construction_method = if version == 1 || version == 2 {
            let Some(cm) = read_be_n(iloc, &mut off, 2) else {
                break;
            };
            cm & 0xF
        } else {
            0
        };
        let Some(_) = read_be_n(iloc, &mut off, 2) else {
            break;
        };
        let Some(base_offset) = read_be_n(iloc, &mut off, base_offset_size) else {
            break;
        };
        let Some(extent_count) = read_be_n(iloc, &mut off, 2) else {
            break;
        };
        let mut extents = Vec::new();
        for _ in 0..extent_count.min(64) {
            let Some(_) = read_be_n(iloc, &mut off, index_size) else {
                break;
            };
            let Some(ext_off) = read_be_n(iloc, &mut off, offset_size) else {
                break;
            };
            let Some(ext_len) = read_be_n(iloc, &mut off, length_size) else {
                break;
            };
            if construction_method == 0 && ext_len > 0 {
                if let Some(total_off) = base_offset.checked_add(ext_off)
                    && total_off
                        .checked_add(ext_len)
                        .is_some_and(|end| end <= file_len)
                {
                    extents.push((total_off, ext_len));
                }
            }
        }
        if !extents.is_empty() {
            idx.item_extents.insert(item_id as u32, extents);
        }
    }
}
