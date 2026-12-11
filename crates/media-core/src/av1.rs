//! Real upstream `rav1d` (Rust port of `dav1d`) AV1 video & AVIF still-image decoder.

use core::ffi::{c_int, c_void};
use core::mem::MaybeUninit;
use core::ptr::{self, NonNull};
use media_ring::{MAX_VIDEO_HEIGHT, MAX_VIDEO_WIDTH, yuv420p8_to_bgra8888};
use rav1d::include::dav1d::data::Dav1dData;
use rav1d::include::dav1d::dav1d::{Dav1dContext, Dav1dSettings};
use rav1d::include::dav1d::headers::DAV1D_PIXEL_LAYOUT_I420;
use rav1d::include::dav1d::picture::Dav1dPicture;
use rav1d::src::lib::{
    dav1d_close, dav1d_data_create, dav1d_data_unref, dav1d_default_settings, dav1d_flush,
    dav1d_get_picture, dav1d_open, dav1d_picture_unref, dav1d_send_data,
};

/// One decoded 8-bit planar YUV420 frame from `rav1d`.
#[derive(Clone, Debug)]
pub struct Av1Frame {
    pub width: u32,
    pub height: u32,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub y_stride: usize,
    pub uv_stride: usize,
}

/// Decoded AVIF still image (BGRA8888).
#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
}

/// Owned `rav1d` AV1 decoder.
pub struct Av1Decoder {
    ctx: Option<Dav1dContext>,
}

// SAFETY: `Dav1dContext` is exclusively owned by `Av1Decoder` (`&mut self`).
unsafe impl Send for Av1Decoder {}

impl Av1Decoder {
    pub fn new(max_width: u32, max_height: u32) -> Result<Self, i32> {
        let mut settings = MaybeUninit::<Dav1dSettings>::uninit();
        unsafe {
            dav1d_default_settings(NonNull::new_unchecked(settings.as_mut_ptr()));
        }
        let mut settings = unsafe { settings.assume_init() };
        settings.n_threads = 1;
        settings.max_frame_delay = 1;
        settings.frame_size_limit = max_width
            .min(MAX_VIDEO_WIDTH)
            .saturating_mul(max_height.min(MAX_VIDEO_HEIGHT));

        let mut ctx: Option<Dav1dContext> = None;
        let rc = unsafe {
            dav1d_open(
                NonNull::new(&mut ctx),
                NonNull::new(&mut settings),
            )
        };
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

    /// Feed one AV1 OBU temporal unit and drain all ready pictures.
    pub fn decode(&mut self, packet: &[u8], max_width: u32, max_height: u32) -> Result<Vec<Av1Frame>, i32> {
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

    /// Drain any remaining buffered pictures at end-of-stream.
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

fn extract_picture(pic: &Dav1dPicture, max_width: u32, max_height: u32) -> Result<Option<Av1Frame>, i32> {
    let w = u32::try_from(pic.p.w).map_err(|_| -22)?;
    let h = u32::try_from(pic.p.h).map_err(|_| -22)?;
    if w == 0 || h == 0 || w > max_width || h > max_height {
        return Err(-22);
    }
    let layout = pic.p.layout;
    let bpc = pic.p.bpc;
    let y_ptr = pic.data[0].map(|p| p.as_ptr() as *const u8).ok_or(-22)?;
    let y_stride = usize::try_from(pic.stride[0]).map_err(|_| -22)?;
    let uv_w = (w as usize).div_ceil(2);
    let uv_h = (h as usize).div_ceil(2);

    let mut y = vec![0u8; w as usize * h as usize];
    let mut u = vec![128u8; uv_w * uv_h];
    let mut v = vec![128u8; uv_w * uv_h];

    if bpc == 8 {
        for row in 0..h as usize {
            let src = unsafe { core::slice::from_raw_parts(y_ptr.add(row * y_stride), w as usize) };
            y[row * w as usize..(row + 1) * w as usize].copy_from_slice(src);
        }
        if layout == DAV1D_PIXEL_LAYOUT_I420 {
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
        for row in 0..h as usize {
            let src = unsafe { core::slice::from_raw_parts(y_ptr.add(row * y_stride) as *const u16, w as usize) };
            let dst = &mut y[row * w as usize..(row + 1) * w as usize];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = (s >> shift).min(255) as u8;
            }
        }
        if layout == DAV1D_PIXEL_LAYOUT_I420 {
            let u_ptr = pic.data[1].map(|p| p.as_ptr() as *const u8).ok_or(-22)?;
            let v_ptr = pic.data[2].map(|p| p.as_ptr() as *const u8).ok_or(-22)?;
            let uv_stride = usize::try_from(pic.stride[1]).map_err(|_| -22)?;
            for row in 0..uv_h {
                let us = unsafe { core::slice::from_raw_parts(u_ptr.add(row * uv_stride) as *const u16, uv_w) };
                let vs = unsafe { core::slice::from_raw_parts(v_ptr.add(row * uv_stride) as *const u16, uv_w) };
                for col in 0..uv_w {
                    u[row * uv_w + col] = (us[col] >> shift).min(255) as u8;
                    v[row * uv_w + col] = (vs[col] >> shift).min(255) as u8;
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
        y,
        u,
        v,
        y_stride: w as usize,
        uv_stride: uv_w,
    }))
}

/// Decode an AVIF still image (ISOBMFF container holding an AV1 primary item) into `BGRA8888`.
pub fn decode_avif(bytes: &[u8]) -> Result<DecodedImage, &'static str> {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return Err("not an ISOBMFF/AVIF file");
    }
    let obu = extract_avif_primary_obu(bytes)?;
    let mut dec = Av1Decoder::new(MAX_VIDEO_WIDTH, MAX_VIDEO_HEIGHT).map_err(|_| "av1 init failed")?;
    let mut frames = dec.decode(obu, MAX_VIDEO_WIDTH, MAX_VIDEO_HEIGHT).map_err(|_| "av1 decode failed")?;
    if frames.is_empty() {
        frames = dec.drain(MAX_VIDEO_WIDTH, MAX_VIDEO_HEIGHT).map_err(|_| "av1 drain failed")?;
    }
    let frame = frames.into_iter().next().ok_or("no AV1 frame in AVIF")?;
    let mut bgra = Vec::new();
    yuv420p8_to_bgra8888(
        &frame.y,
        frame.y_stride,
        &frame.u,
        frame.uv_stride,
        &frame.v,
        frame.uv_stride,
        frame.width as usize,
        frame.height as usize,
        &mut bgra,
    );
    Ok(DecodedImage {
        width: frame.width,
        height: frame.height,
        bgra,
    })
}

/// Minimal, strictly bounded ISOBMFF box walker to locate the AV1 primary item payload (`pitm` + `iloc` + `mdat`).
fn extract_avif_primary_obu(file: &[u8]) -> Result<&[u8], &'static str> {
    let mut pos = 0usize;
    let mut is_avif = false;
    let mut meta_slice: Option<&[u8]> = None;
    let mut mdat_payload: Option<&[u8]> = None;

    while pos + 8 <= file.len() {
        let (box_len, hdr_len, btype) = read_box_header(file, pos)?;
        let payload = &file[pos + hdr_len..pos + box_len];
        match &btype {
            b"ftyp" => {
                if payload.len() >= 4 {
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
            }
            b"meta" if payload.len() >= 4 => {
                meta_slice = Some(&payload[4..]); // FullBox: 4-byte version+flags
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
    if let Some(meta) = meta_slice {
        if let Some((offset, length)) = parse_meta_primary_iloc(meta, file.len()) {
            let end = offset.checked_add(length).ok_or("iloc overflow")?;
            if end <= file.len() && length > 0 {
                return Ok(&file[offset..end]);
            }
        }
    }
    mdat_payload.filter(|m| !m.is_empty()).ok_or("no primary item payload in AVIF")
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

fn parse_meta_primary_iloc(meta: &[u8], file_len: usize) -> Option<(usize, usize)> {
    let mut pos = 0usize;
    let mut primary_id: Option<u32> = None;
    let mut iloc_box: Option<&[u8]> = None;

    while pos + 8 <= meta.len() {
        let Ok((box_len, hdr_len, btype)) = read_box_header(meta, pos) else { break };
        let payload = &meta[pos + hdr_len..pos + box_len];
        match &btype {
            b"pitm" if payload.len() >= 6 => {
                let ver = payload[0];
                if ver == 0 && payload.len() >= 6 {
                    primary_id = Some(u32::from(u16::from_be_bytes([payload[4], payload[5]])));
                } else if ver >= 1 && payload.len() >= 8 {
                    primary_id = Some(u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]));
                }
            }
            b"iloc" => {
                iloc_box = Some(payload);
            }
            _ => {}
        }
        pos += box_len;
    }

    let iloc = iloc_box?;
    if iloc.len() < 8 {
        return None;
    }
    let version = iloc[0];
    let offset_size = (iloc[4] >> 4) as usize;
    let length_size = (iloc[4] & 0xF) as usize;
    let base_offset_size = (iloc[5] >> 4) as usize;
    let index_size = if version == 1 || version == 2 { (iloc[5] & 0xF) as usize } else { 0 };
    let mut off = 6usize;
    let item_count = if version < 2 {
        read_be_n(iloc, &mut off, 2)?
    } else {
        read_be_n(iloc, &mut off, 4)?
    };
    let mut first_valid: Option<(usize, usize)> = None;
    for _ in 0..item_count.min(256) {
        let item_id = if version < 2 {
            read_be_n(iloc, &mut off, 2)? as u32
        } else {
            read_be_n(iloc, &mut off, 4)? as u32
        };
        let construction_method = if version == 1 || version == 2 {
            let cm = read_be_n(iloc, &mut off, 2)? & 0xF;
            cm
        } else {
            0
        };
        let _data_ref_idx = read_be_n(iloc, &mut off, 2)?;
        let base_offset = read_be_n(iloc, &mut off, base_offset_size)?;
        let extent_count = read_be_n(iloc, &mut off, 2)?;
        for e in 0..extent_count.min(64) {
            let _ext_idx = read_be_n(iloc, &mut off, index_size)?;
            let ext_off = read_be_n(iloc, &mut off, offset_size)?;
            let ext_len = read_be_n(iloc, &mut off, length_size)?;
            if e == 0 && construction_method == 0 {
                let total_off = base_offset.checked_add(ext_off)?;
                if total_off.checked_add(ext_len).is_some_and(|end| end <= file_len) && ext_len > 0 {
                    if primary_id == Some(item_id) {
                        return Some((total_off, ext_len));
                    }
                    if first_valid.is_none() {
                        first_valid = Some((total_off, ext_len));
                    }
                }
            }
        }
    }
    first_valid
}
