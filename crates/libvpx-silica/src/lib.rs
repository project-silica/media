//! Safe Rust wrapper around real upstream Google `libvpx` (`v1.15.2`) for
//! multi-threaded, SIMD-accelerated VP8 & VP9 decoding (8/10/12-bit, I420/I422/I444,
//! full colorimetry, PTS propagation, EOS drain, seek reset) and real-time VP8/VP9 encoding.

use core::ffi::{c_char, c_int, c_uint, c_void};
use core::ptr;
use std::collections::BTreeMap;

/// ABI versions for `libvpx` v1.15.2:
/// `VPX_IMAGE_ABI_VERSION` = 5, `VPX_CODEC_ABI_VERSION` = 9,
/// `VPX_TPL_ABI_VERSION` = 4, `VPX_EXT_RATECTRL_ABI_VERSION` = 10.
const VPX_DECODER_ABI_VERSION: c_int = 12; // 3 + 9
const VPX_ENCODER_ABI_VERSION: c_int = 37; // 18 + 9 + 10

const VPX_IMG_FMT_PLANAR: u32 = 0x100;
const VPX_IMG_FMT_UV_FLIP: u32 = 0x200;
const VPX_IMG_FMT_HIGHBITDEPTH: u32 = 0x800;

const VPX_IMG_FMT_YV12: u32 = VPX_IMG_FMT_PLANAR | VPX_IMG_FMT_UV_FLIP | 1; // 0x301
const VPX_IMG_FMT_I420: u32 = VPX_IMG_FMT_PLANAR | 2; // 0x102
const VPX_IMG_FMT_I422: u32 = VPX_IMG_FMT_PLANAR | 5; // 0x105
const VPX_IMG_FMT_I444: u32 = VPX_IMG_FMT_PLANAR | 6; // 0x106
const VPX_IMG_FMT_I42016: u32 = VPX_IMG_FMT_I420 | VPX_IMG_FMT_HIGHBITDEPTH;
const VPX_IMG_FMT_I42216: u32 = VPX_IMG_FMT_I422 | VPX_IMG_FMT_HIGHBITDEPTH;
const VPX_IMG_FMT_I44416: u32 = VPX_IMG_FMT_I444 | VPX_IMG_FMT_HIGHBITDEPTH;

// vpx_color_space_t
const VPX_CS_BT_601: u32 = 1;
const VPX_CS_BT_709: u32 = 2;
const VPX_CS_SMPTE_170: u32 = 3;
const VPX_CS_SMPTE_240: u32 = 4;
const VPX_CS_BT_2020: u32 = 5;

// vpx_color_range_t
const VPX_CR_FULL_RANGE: u32 = 1;

// Encoder packet kinds & flags
const VPX_CODEC_CX_FRAME_PKT: c_int = 0;
const VPX_EFLAG_FORCE_KF: CLongAbi = 1 << 0;
const VPX_DL_REALTIME: CLongAbi = 1;
const VPX_FRAME_IS_KEY: u32 = 0x1;

type CLongAbi = isize;
type VpxCodecPts = i64;

#[repr(C)]
struct vpx_codec_iface_t {
    _private: [u8; 0],
}

#[repr(C)]
struct vpx_codec_priv_t {
    _private: [u8; 0],
}

#[repr(C)]
struct vpx_codec_ctx_t {
    name: *const c_char,
    iface: *mut vpx_codec_iface_t,
    err: c_int,
    err_detail: *const c_char,
    init_flags: CLongAbi,
    config: *const c_void,
    priv_: *mut vpx_codec_priv_t,
}

#[repr(C)]
struct vpx_codec_stream_info_t {
    sz: c_uint,
    w: c_uint,
    h: c_uint,
    is_kf: c_uint,
}

#[repr(C)]
struct vpx_codec_dec_cfg_t {
    threads: c_uint,
    w: c_uint,
    h: c_uint,
}

#[repr(C)]
struct vpx_rational_t {
    num: c_int,
    den: c_int,
}

#[repr(C)]
struct vpx_fixed_buf_t {
    buf: *mut c_void,
    sz: usize,
}

/// Exact `vpx_codec_enc_cfg_t` layout from `vpx/vpx_encoder.h` (libvpx v1.15.2).
#[repr(C)]
struct vpx_codec_enc_cfg_t {
    g_usage: c_uint,
    g_threads: c_uint,
    g_profile: c_uint,
    g_w: c_uint,
    g_h: c_uint,
    g_bit_depth: c_int,
    g_input_bit_depth: c_uint,
    g_timebase: vpx_rational_t,
    g_error_resilient: u32,
    g_pass: c_int,
    g_lag_in_frames: c_uint,
    rc_dropframe_thresh: c_uint,
    rc_resize_allowed: c_uint,
    rc_scaled_width: c_uint,
    rc_scaled_height: c_uint,
    rc_resize_up_thresh: c_uint,
    rc_resize_down_thresh: c_uint,
    rc_end_usage: c_int,
    rc_twopass_stats_in: vpx_fixed_buf_t,
    rc_firstpass_mb_stats_in: vpx_fixed_buf_t,
    rc_target_bitrate: c_uint,
    rc_min_quantizer: c_uint,
    rc_max_quantizer: c_uint,
    rc_undershoot_pct: c_uint,
    rc_overshoot_pct: c_uint,
    rc_buf_sz: c_uint,
    rc_buf_initial_sz: c_uint,
    rc_buf_optimal_sz: c_uint,
    rc_2pass_vbr_bias_pct: c_uint,
    rc_2pass_vbr_minsection_pct: c_uint,
    rc_2pass_vbr_maxsection_pct: c_uint,
    rc_2pass_vbr_corpus_complexity: c_uint,
    kf_mode: c_int,
    kf_min_dist: c_uint,
    kf_max_dist: c_uint,
    ss_number_layers: c_uint,
    ss_enable_auto_alt_ref: [c_int; 5],
    ss_target_bitrate: [c_uint; 5],
    ts_number_layers: c_uint,
    ts_target_bitrate: [c_uint; 5],
    ts_rate_decimator: [c_uint; 5],
    ts_periodicity: c_uint,
    ts_layer_id: [c_uint; 16],
    layer_target_bitrate: [c_uint; 12],
    temporal_layering_mode: c_int,
    use_vizier_rc_params: c_int,
    active_wq_factor: vpx_rational_t,
    err_per_mb_factor: vpx_rational_t,
    sr_default_decay_limit: vpx_rational_t,
    sr_diff_factor: vpx_rational_t,
    kf_err_per_mb_factor: vpx_rational_t,
    kf_frame_min_boost_factor: vpx_rational_t,
    kf_frame_max_boost_first_factor: vpx_rational_t,
    kf_frame_max_boost_subs_factor: vpx_rational_t,
    kf_max_total_boost_factor: vpx_rational_t,
    gf_max_total_boost_factor: vpx_rational_t,
    gf_frame_max_boost_factor: vpx_rational_t,
    zm_factor: vpx_rational_t,
    rd_mult_inter_qp_fac: vpx_rational_t,
    rd_mult_arf_qp_fac: vpx_rational_t,
    rd_mult_key_qp_fac: vpx_rational_t,
}

#[repr(C)]
struct vpx_image_t {
    fmt: u32,
    cs: u32,
    range: u32,
    w: c_uint,
    h: c_uint,
    bit_depth: c_uint,
    d_w: c_uint,
    d_h: c_uint,
    r_w: c_uint,
    r_h: c_uint,
    x_chroma_shift: c_uint,
    y_chroma_shift: c_uint,
    planes: [*mut u8; 4],
    stride: [c_int; 4],
    bps: c_int,
    user_priv: *mut c_void,
    img_data: *mut u8,
    img_data_owner: c_int,
    self_allocd: c_int,
    fb_priv: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vpx_cx_frame_pkt_t {
    buf: *mut c_void,
    sz: usize,
    pts: VpxCodecPts,
    duration: CLongAbi,
    flags: u32,
    partition_id: c_int,
    width: [c_uint; 5],
    height: [c_uint; 5],
    spatial_layer_encoded: [u8; 5],
}

#[repr(C)]
union vpx_codec_cx_pkt_data_t {
    frame: vpx_cx_frame_pkt_t,
    raw: [u8; 128],
}

#[repr(C)]
struct vpx_codec_cx_pkt_t {
    kind: c_int,
    data: vpx_codec_cx_pkt_data_t,
}

unsafe extern "C" {
    fn vpx_codec_vp8_dx() -> *mut vpx_codec_iface_t;
    fn vpx_codec_vp9_dx() -> *mut vpx_codec_iface_t;
    fn vpx_codec_vp8_cx() -> *mut vpx_codec_iface_t;
    fn vpx_codec_vp9_cx() -> *mut vpx_codec_iface_t;
    fn vpx_codec_dec_init_ver(
        ctx: *mut vpx_codec_ctx_t,
        iface: *mut vpx_codec_iface_t,
        cfg: *const vpx_codec_dec_cfg_t,
        flags: CLongAbi,
        ver: c_int,
    ) -> c_int;
    fn vpx_codec_enc_config_default(
        iface: *mut vpx_codec_iface_t,
        cfg: *mut vpx_codec_enc_cfg_t,
        usage: c_uint,
    ) -> c_int;
    fn vpx_codec_enc_init_ver(
        ctx: *mut vpx_codec_ctx_t,
        iface: *mut vpx_codec_iface_t,
        cfg: *const vpx_codec_enc_cfg_t,
        flags: CLongAbi,
        ver: c_int,
    ) -> c_int;
    fn vpx_codec_destroy(ctx: *mut vpx_codec_ctx_t) -> c_int;
    fn vpx_codec_peek_stream_info(
        iface: *mut vpx_codec_iface_t,
        data: *const u8,
        data_sz: c_uint,
        si: *mut vpx_codec_stream_info_t,
    ) -> c_int;
    fn vpx_codec_decode(
        ctx: *mut vpx_codec_ctx_t,
        data: *const u8,
        data_sz: c_uint,
        user_priv: *mut c_void,
        deadline: CLongAbi,
    ) -> c_int;
    fn vpx_codec_get_frame(ctx: *mut vpx_codec_ctx_t, iter: *mut *const c_void)
    -> *mut vpx_image_t;
    fn vpx_codec_encode(
        ctx: *mut vpx_codec_ctx_t,
        img: *const vpx_image_t,
        pts: VpxCodecPts,
        duration: CLongAbi,
        flags: CLongAbi,
        deadline: CLongAbi,
    ) -> c_int;
    fn vpx_codec_get_cx_data(
        ctx: *mut vpx_codec_ctx_t,
        iter: *mut *const c_void,
    ) -> *const vpx_codec_cx_pkt_t;
    fn vpx_img_alloc(
        img: *mut vpx_image_t,
        fmt: u32,
        d_w: c_uint,
        d_h: c_uint,
        align: c_uint,
    ) -> *mut vpx_image_t;
    fn vpx_img_free(img: *mut vpx_image_t);
}

/// VPx video codec variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VpxCodec {
    Vp8,
    Vp9,
}

/// Chroma subsampling layout of a decoded VPx frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VpxChroma {
    I420,
    I422,
    I444,
}

/// Color matrix reported by the VPx bitstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VpxColorMatrix {
    Bt601,
    Bt709,
    Bt2020,
}

/// One decoded 8-bit normalized planar YUV frame copied out of `libvpx`
/// (supports 8/10/12-bit input and I420/I422/I444 layouts).
#[derive(Clone, Debug)]
pub struct VpxFrame {
    pub width: u32,
    pub height: u32,
    pub chroma: VpxChroma,
    pub matrix: VpxColorMatrix,
    pub full_range: bool,
    pub pts_us: Option<u64>,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub y_stride: usize,
    pub uv_stride: usize,
}

/// Safe owned multi-threaded `libvpx` VP8/VP9 decoder instance.
pub struct VpxDecoder {
    codec: VpxCodec,
    ctx: Box<vpx_codec_ctx_t>,
    pts_map: BTreeMap<usize, u64>,
    next_token: usize,
}

// SAFETY: `vpx_codec_ctx_t` is exclusively owned by `VpxDecoder` (`&mut self` for decode/drop).
unsafe impl Send for VpxDecoder {}

impl VpxDecoder {
    fn init_ctx(codec: VpxCodec) -> Result<Box<vpx_codec_ctx_t>, i32> {
        let iface = unsafe {
            match codec {
                VpxCodec::Vp8 => vpx_codec_vp8_dx(),
                VpxCodec::Vp9 => vpx_codec_vp9_dx(),
            }
        };
        let mut ctx = Box::new(vpx_codec_ctx_t {
            name: ptr::null(),
            iface: ptr::null_mut(),
            err: 0,
            err_detail: ptr::null(),
            init_flags: 0,
            config: ptr::null(),
            priv_: ptr::null_mut(),
        });
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4) as c_uint)
            .unwrap_or(2);
        let cfg = vpx_codec_dec_cfg_t {
            threads,
            w: 0,
            h: 0,
        };
        let rc =
            unsafe { vpx_codec_dec_init_ver(&mut *ctx, iface, &cfg, 0, VPX_DECODER_ABI_VERSION) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(ctx)
    }

    pub fn new(codec: VpxCodec) -> Result<Self, i32> {
        let ctx = Self::init_ctx(codec)?;
        Ok(Self {
            codec,
            ctx,
            pts_map: BTreeMap::new(),
            next_token: 1,
        })
    }

    /// The size of the picture in `packet` if it is a key frame.
    fn key_frame_size(&self, packet: &[u8]) -> Option<(u32, u32)> {
        let mut info = vpx_codec_stream_info_t {
            sz: core::mem::size_of::<vpx_codec_stream_info_t>() as c_uint,
            w: 0,
            h: 0,
            is_kf: 0,
        };
        let rc = unsafe {
            let iface = match self.codec {
                VpxCodec::Vp8 => vpx_codec_vp8_dx(),
                VpxCodec::Vp9 => vpx_codec_vp9_dx(),
            };
            vpx_codec_peek_stream_info(iface, packet.as_ptr(), packet.len() as c_uint, &mut info)
        };
        (rc == 0 && info.is_kf != 0).then_some((info.w, info.h))
    }

    /// Flush all buffered reference frames on seek by cleanly reinitializing the codec context.
    pub fn reset(&mut self) -> Result<(), i32> {
        let fresh = Self::init_ctx(self.codec)?;
        let mut old = core::mem::replace(&mut self.ctx, fresh);
        unsafe {
            let _ = vpx_codec_destroy(&mut *old);
        }
        self.pts_map.clear();
        Ok(())
    }

    /// Decode one compressed VP8/VP9 packet with codec-propagated `pts_us`.
    pub fn decode_with_pts(
        &mut self,
        packet: &[u8],
        pts_us: u64,
        max_width: u32,
        max_height: u32,
    ) -> Result<Vec<VpxFrame>, i32> {
        if packet.is_empty() || packet.len() > u32::MAX as usize {
            return Err(-1);
        }
        // VP8 makes room for what a key frame says it needs before it looks at
        // more. VP9 is built with a limit.
        if let Some((width, height)) = self.key_frame_size(packet)
            && (width > max_width || height > max_height)
        {
            return Err(-1);
        }
        let token = self.next_token;
        self.next_token = self.next_token.wrapping_add(1).max(1);
        if self.pts_map.len() > 256 {
            self.pts_map.pop_first();
        }
        self.pts_map.insert(token, pts_us);

        let rc = unsafe {
            vpx_codec_decode(
                &mut *self.ctx,
                packet.as_ptr(),
                packet.len() as c_uint,
                token as *mut c_void,
                0,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        self.collect_frames(max_width, max_height)
    }

    /// Backwards-compatible decode without explicit PTS.
    pub fn decode(
        &mut self,
        packet: &[u8],
        max_width: u32,
        max_height: u32,
    ) -> Result<Vec<VpxFrame>, i32> {
        self.decode_with_pts(packet, 0, max_width, max_height)
    }

    /// Drain any buffered tail frames at end-of-stream.
    pub fn drain(&mut self, max_width: u32, max_height: u32) -> Result<Vec<VpxFrame>, i32> {
        let _ = unsafe { vpx_codec_decode(&mut *self.ctx, ptr::null(), 0, ptr::null_mut(), 0) };
        self.collect_frames(max_width, max_height)
    }

    fn collect_frames(&mut self, max_width: u32, max_height: u32) -> Result<Vec<VpxFrame>, i32> {
        let mut frames = Vec::new();
        let mut iter: *const c_void = ptr::null();
        loop {
            let img = unsafe { vpx_codec_get_frame(&mut *self.ctx, &mut iter) };
            if img.is_null() {
                break;
            }
            let img = unsafe { &*img };
            let w = img.d_w;
            let h = img.d_h;
            if w == 0 || h == 0 || w > max_width || h > max_height {
                return Err(-2);
            }
            let (chroma, high_bd, uv_flip) = match img.fmt {
                VPX_IMG_FMT_I420 => (VpxChroma::I420, false, false),
                VPX_IMG_FMT_YV12 => (VpxChroma::I420, false, true),
                VPX_IMG_FMT_I422 => (VpxChroma::I422, false, false),
                VPX_IMG_FMT_I444 => (VpxChroma::I444, false, false),
                VPX_IMG_FMT_I42016 => (VpxChroma::I420, true, false),
                VPX_IMG_FMT_I42216 => (VpxChroma::I422, true, false),
                VPX_IMG_FMT_I44416 => (VpxChroma::I444, true, false),
                _ => continue,
            };
            let matrix = match img.cs {
                VPX_CS_BT_601 | VPX_CS_SMPTE_170 | VPX_CS_SMPTE_240 => VpxColorMatrix::Bt601,
                VPX_CS_BT_2020 => VpxColorMatrix::Bt2020,
                VPX_CS_BT_709 => VpxColorMatrix::Bt709,
                _ => {
                    if w >= 1280 || h >= 720 {
                        VpxColorMatrix::Bt709
                    } else {
                        VpxColorMatrix::Bt601
                    }
                }
            };
            let full_range = img.range == VPX_CR_FULL_RANGE;
            let token = img.user_priv as usize;
            let pts_us = if token != 0 {
                self.pts_map.remove(&token)
            } else {
                None
            };

            let (u_idx, v_idx) = if uv_flip { (2, 1) } else { (1, 2) };
            let y_stride = img.stride[0] as usize;
            let u_stride = img.stride[u_idx] as usize;
            let v_stride = img.stride[v_idx] as usize;
            let (uv_w, uv_h) = match chroma {
                VpxChroma::I420 => ((w as usize).div_ceil(2), (h as usize).div_ceil(2)),
                VpxChroma::I422 => ((w as usize).div_ceil(2), h as usize),
                VpxChroma::I444 => (w as usize, h as usize),
            };

            let mut y = vec![0u8; w as usize * h as usize];
            let mut u = vec![0u8; uv_w * uv_h];
            let mut v = vec![0u8; uv_w * uv_h];

            if !high_bd {
                for row in 0..h as usize {
                    let src = unsafe {
                        core::slice::from_raw_parts(img.planes[0].add(row * y_stride), w as usize)
                    };
                    y[row * w as usize..(row + 1) * w as usize].copy_from_slice(src);
                }
                for row in 0..uv_h {
                    let us = unsafe {
                        core::slice::from_raw_parts(img.planes[u_idx].add(row * u_stride), uv_w)
                    };
                    let vs = unsafe {
                        core::slice::from_raw_parts(img.planes[v_idx].add(row * v_stride), uv_w)
                    };
                    u[row * uv_w..(row + 1) * uv_w].copy_from_slice(us);
                    v[row * uv_w..(row + 1) * uv_w].copy_from_slice(vs);
                }
            } else {
                let shift = img.bit_depth.saturating_sub(8).clamp(2, 4);
                let round = 1u16 << (shift - 1);
                for row in 0..h as usize {
                    let src = unsafe {
                        core::slice::from_raw_parts(
                            img.planes[0].add(row * y_stride) as *const u16,
                            w as usize,
                        )
                    };
                    let dst = &mut y[row * w as usize..(row + 1) * w as usize];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = (s.saturating_add(round) >> shift).min(255) as u8;
                    }
                }
                for row in 0..uv_h {
                    let us = unsafe {
                        core::slice::from_raw_parts(
                            img.planes[u_idx].add(row * u_stride) as *const u16,
                            uv_w,
                        )
                    };
                    let vs = unsafe {
                        core::slice::from_raw_parts(
                            img.planes[v_idx].add(row * v_stride) as *const u16,
                            uv_w,
                        )
                    };
                    for col in 0..uv_w {
                        u[row * uv_w + col] =
                            (us[col].saturating_add(round) >> shift).min(255) as u8;
                        v[row * uv_w + col] =
                            (vs[col].saturating_add(round) >> shift).min(255) as u8;
                    }
                }
            }

            frames.push(VpxFrame {
                width: w,
                height: h,
                chroma,
                matrix,
                full_range,
                pts_us,
                y,
                u,
                v,
                y_stride: w as usize,
                uv_stride: uv_w,
            });
        }
        Ok(frames)
    }
}

impl Drop for VpxDecoder {
    fn drop(&mut self) {
        unsafe {
            let _ = vpx_codec_destroy(&mut *self.ctx);
        }
    }
}

/// One compressed VP8/VP9 frame produced by [`VpxEncoder`].
#[derive(Clone, Debug)]
pub struct VpxEncodedPacket {
    pub data: Vec<u8>,
    pub pts: i64,
    pub keyframe: bool,
}

/// Safe real-time `libvpx` VP8/VP9 encoder for WebRTC camera & screen-share transmit.
pub struct VpxEncoder {
    ctx: Box<vpx_codec_ctx_t>,
    img: Box<vpx_image_t>,
    width: u32,
    height: u32,
}

unsafe impl Send for VpxEncoder {}

impl VpxEncoder {
    pub fn new(
        codec: VpxCodec,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_kbps: u32,
    ) -> Result<Self, i32> {
        if width < 16 || height < 16 || width > 3840 || height > 2160 || fps == 0 {
            return Err(-2);
        }
        let iface = unsafe {
            match codec {
                VpxCodec::Vp8 => vpx_codec_vp8_cx(),
                VpxCodec::Vp9 => vpx_codec_vp9_cx(),
            }
        };
        let mut cfg = core::mem::MaybeUninit::<vpx_codec_enc_cfg_t>::zeroed();
        let rc = unsafe { vpx_codec_enc_config_default(iface, cfg.as_mut_ptr(), 0) };
        if rc != 0 {
            return Err(rc);
        }
        let mut cfg = unsafe { cfg.assume_init() };
        cfg.g_w = width;
        cfg.g_h = height;
        cfg.g_timebase = vpx_rational_t {
            num: 1,
            den: fps.min(240) as c_int,
        };
        cfg.g_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4) as c_uint)
            .unwrap_or(2);
        cfg.g_lag_in_frames = 0; // Real-time zero-lag WebRTC transmit.
        cfg.rc_target_bitrate = bitrate_kbps.clamp(64, 50_000);
        cfg.kf_max_dist = (fps * 2).max(30);

        let mut ctx = Box::new(vpx_codec_ctx_t {
            name: ptr::null(),
            iface: ptr::null_mut(),
            err: 0,
            err_detail: ptr::null(),
            init_flags: 0,
            config: ptr::null(),
            priv_: ptr::null_mut(),
        });
        let rc =
            unsafe { vpx_codec_enc_init_ver(&mut *ctx, iface, &cfg, 0, VPX_ENCODER_ABI_VERSION) };
        if rc != 0 {
            return Err(rc);
        }

        let mut img = Box::new(unsafe { core::mem::zeroed::<vpx_image_t>() });
        let ok = unsafe { vpx_img_alloc(&mut *img, VPX_IMG_FMT_I420, width, height, 16) };
        if ok.is_null() {
            unsafe {
                let _ = vpx_codec_destroy(&mut *ctx);
            }
            return Err(-12);
        }
        Ok(Self {
            ctx,
            img,
            width,
            height,
        })
    }

    /// Encode one 8-bit planar I420 frame into VP8/VP9 compressed packet(s).
    pub fn encode_i420(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts: i64,
        force_keyframe: bool,
    ) -> Result<Vec<VpxEncodedPacket>, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let uv_w = w.div_ceil(2);
        let uv_h = h.div_ceil(2);
        if y.len() < w * h || u.len() < uv_w * uv_h || v.len() < uv_w * uv_h {
            return Err(-2);
        }
        let ys = self.img.stride[0] as usize;
        let us = self.img.stride[1] as usize;
        let vs = self.img.stride[2] as usize;
        for row in 0..h {
            unsafe {
                ptr::copy_nonoverlapping(
                    y.as_ptr().add(row * w),
                    self.img.planes[0].add(row * ys),
                    w,
                );
            }
        }
        for row in 0..uv_h {
            unsafe {
                ptr::copy_nonoverlapping(
                    u.as_ptr().add(row * uv_w),
                    self.img.planes[1].add(row * us),
                    uv_w,
                );
                ptr::copy_nonoverlapping(
                    v.as_ptr().add(row * uv_w),
                    self.img.planes[2].add(row * vs),
                    uv_w,
                );
            }
        }
        let flags = if force_keyframe {
            VPX_EFLAG_FORCE_KF
        } else {
            0
        };
        let rc =
            unsafe { vpx_codec_encode(&mut *self.ctx, &*self.img, pts, 1, flags, VPX_DL_REALTIME) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(self.collect_packets())
    }

    /// Flush any pending encoded packets.
    pub fn flush(&mut self) -> Result<Vec<VpxEncodedPacket>, i32> {
        let rc =
            unsafe { vpx_codec_encode(&mut *self.ctx, ptr::null(), -1, 0, 0, VPX_DL_REALTIME) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(self.collect_packets())
    }

    fn collect_packets(&mut self) -> Vec<VpxEncodedPacket> {
        let mut out = Vec::new();
        let mut iter: *const c_void = ptr::null();
        loop {
            let pkt = unsafe { vpx_codec_get_cx_data(&mut *self.ctx, &mut iter) };
            if pkt.is_null() {
                break;
            }
            let pkt = unsafe { &*pkt };
            if pkt.kind == VPX_CODEC_CX_FRAME_PKT {
                let frame = unsafe { pkt.data.frame };
                if !frame.buf.is_null() && frame.sz > 0 {
                    let bytes =
                        unsafe { core::slice::from_raw_parts(frame.buf as *const u8, frame.sz) };
                    out.push(VpxEncodedPacket {
                        data: bytes.to_vec(),
                        pts: frame.pts,
                        keyframe: (frame.flags & VPX_FRAME_IS_KEY) != 0,
                    });
                }
            }
        }
        out
    }
}

impl Drop for VpxEncoder {
    fn drop(&mut self) {
        unsafe {
            vpx_img_free(&mut *self.img);
            let _ = vpx_codec_destroy(&mut *self.ctx);
        }
    }
}
