//! Safe Rust wrapper around real upstream Google `libvpx` (`v1.15.2`) for VP8 & VP9 decoding.

use core::ffi::{c_char, c_int, c_uint, c_void};
use core::ptr;

/// ABI version for `libvpx` v1.15.x (`VPX_DECODER_ABI_VERSION` = 3 + 9 = 12).
/// Verified against `vpx/vpx_decoder.h` (`VPX_CODEC_ABI_VERSION` = 9, `VPX_DECODER_ABI_VERSION` = 12).
const VPX_DECODER_ABI_VERSION: c_int = 12;

const VPX_IMG_FMT_I420: u32 = 0x102;
const VPX_IMG_FMT_YV12: u32 = 0x301;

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

type CLongAbi = isize;

#[repr(C)]
struct vpx_codec_dec_cfg_t {
    threads: c_uint,
    w: c_uint,
    h: c_uint,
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

unsafe extern "C" {
    fn vpx_codec_vp8_dx() -> *mut vpx_codec_iface_t;
    fn vpx_codec_vp9_dx() -> *mut vpx_codec_iface_t;
    fn vpx_codec_dec_init_ver(
        ctx: *mut vpx_codec_ctx_t,
        iface: *mut vpx_codec_iface_t,
        cfg: *const vpx_codec_dec_cfg_t,
        flags: CLongAbi,
        ver: c_int,
    ) -> c_int;
    fn vpx_codec_destroy(ctx: *mut vpx_codec_ctx_t) -> c_int;
    fn vpx_codec_decode(
        ctx: *mut vpx_codec_ctx_t,
        data: *const u8,
        data_sz: c_uint,
        user_priv: *mut c_void,
        deadline: CLongAbi,
    ) -> c_int;
    fn vpx_codec_get_frame(ctx: *mut vpx_codec_ctx_t, iter: *mut *const c_void) -> *mut vpx_image_t;
}

/// VPx video codec variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VpxCodec {
    Vp8,
    Vp9,
}

/// One decoded 8-bit YUV420 frame copied out of `libvpx`.
#[derive(Clone, Debug)]
pub struct VpxFrame {
    pub width: u32,
    pub height: u32,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub y_stride: usize,
    pub uv_stride: usize,
}

/// Safe owned `libvpx` VP8/VP9 decoder instance.
pub struct VpxDecoder {
    ctx: Box<vpx_codec_ctx_t>,
}

// SAFETY: `vpx_codec_ctx_t` is exclusively owned by `VpxDecoder` (`&mut self` for decode/drop).
unsafe impl Send for VpxDecoder {}

impl VpxDecoder {
    pub fn new(codec: VpxCodec) -> Result<Self, i32> {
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
        let cfg = vpx_codec_dec_cfg_t { threads: 1, w: 0, h: 0 };
        let rc = unsafe { vpx_codec_dec_init_ver(&mut *ctx, iface, &cfg, 0, VPX_DECODER_ABI_VERSION) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(Self { ctx })
    }

    /// Decode one compressed VP8/VP9 packet and return any resulting YUV420 frames.
    pub fn decode(&mut self, packet: &[u8], max_width: u32, max_height: u32) -> Result<Vec<VpxFrame>, i32> {
        if packet.is_empty() || packet.len() > u32::MAX as usize {
            return Err(-1);
        }
        let rc = unsafe {
            vpx_codec_decode(
                &mut *self.ctx,
                packet.as_ptr(),
                packet.len() as c_uint,
                ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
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
            if img.fmt != VPX_IMG_FMT_I420 && img.fmt != VPX_IMG_FMT_YV12 {
                continue;
            }
            let y_stride = img.stride[0] as usize;
            let (u_idx, v_idx) = if img.fmt == VPX_IMG_FMT_YV12 { (2, 1) } else { (1, 2) };
            let u_stride = img.stride[u_idx] as usize;
            let v_stride = img.stride[v_idx] as usize;
            let uv_w = (w as usize).div_ceil(2);
            let uv_h = (h as usize).div_ceil(2);

            let mut y = vec![0u8; w as usize * h as usize];
            for row in 0..h as usize {
                let src = unsafe { core::slice::from_raw_parts(img.planes[0].add(row * y_stride), w as usize) };
                y[row * w as usize..(row + 1) * w as usize].copy_from_slice(src);
            }
            let mut u = vec![0u8; uv_w * uv_h];
            let mut v = vec![0u8; uv_w * uv_h];
            for row in 0..uv_h {
                let us = unsafe { core::slice::from_raw_parts(img.planes[u_idx].add(row * u_stride), uv_w) };
                let vs = unsafe { core::slice::from_raw_parts(img.planes[v_idx].add(row * v_stride), uv_w) };
                u[row * uv_w..(row + 1) * uv_w].copy_from_slice(us);
                v[row * uv_w..(row + 1) * uv_w].copy_from_slice(vs);
            }
            frames.push(VpxFrame {
                width: w,
                height: h,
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
