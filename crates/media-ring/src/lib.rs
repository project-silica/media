//! Shared-memory ring buffers, triple-buffered video frame pool, YUV420 -> BGRA8888/NV12
//! color conversion, and 48 kHz stereo S16LE audio resampling for `silica.media.Session`.
//!
//! All shared-memory layouts use fixed 64-byte cache-line headers and validate every
//! header/offset against the mapped region's byte length before touching payload bytes,
//! so a misbehaving peer can never cause out-of-bounds reads or writes.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Hard maximum video width enforced across the media pipeline (4K UHD).
pub const MAX_VIDEO_WIDTH: u32 = 3840;
/// Hard maximum video height enforced across the media pipeline (4K UHD).
pub const MAX_VIDEO_HEIGHT: u32 = 2160;
/// Canonical output audio sample rate (matches `audiod`).
pub const OUTPUT_SAMPLE_RATE_HZ: u32 = 48_000;
/// Canonical output audio channels (stereo interleaved S16LE).
pub const OUTPUT_CHANNELS: u32 = 2;
/// Minimum required size for `bitstream_ring` and `audio_ring` (64 KiB).
pub const MIN_RING_BYTES: usize = 64 * 1024;
/// Number of triple-buffered video frame slots in `video_pool`.
pub const VIDEO_POOL_SLOTS: usize = 3;

const BITSTREAM_MAGIC: u32 = u32::from_le_bytes(*b"SMBS");
const VIDEO_POOL_MAGIC: u32 = u32::from_le_bytes(*b"SMVP");
const AUDIO_RING_MAGIC: u32 = u32::from_le_bytes(*b"SMAR");
const RING_VERSION: u32 = 1;

/// Pixel format discriminant stored in `VideoPoolHeader` / `VideoSlotHeader`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFmt {
    Bgra8888 = 1,
    Nv12 = 2,
}

impl PixelFmt {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Bgra8888),
            2 => Some(Self::Nv12),
            _ => None,
        }
    }

    /// Bytes needed for one frame of `(width, height)`.
    pub fn frame_bytes(self, width: u32, height: u32) -> Option<usize> {
        if width == 0 || height == 0 || width > MAX_VIDEO_WIDTH || height > MAX_VIDEO_HEIGHT {
            return None;
        }
        let w = width as usize;
        let h = height as usize;
        match self {
            Self::Bgra8888 => w.checked_mul(4)?.checked_mul(h),
            Self::Nv12 => {
                let y = w.checked_mul(h)?;
                let uv_h = h.div_ceil(2);
                let uv_w = w.next_multiple_of(2);
                y.checked_add(uv_w.checked_mul(uv_h)?)
            }
        }
    }
}

/// 64-byte shared header at offset 0 of `bitstream_ring`.
#[repr(C, align(64))]
pub struct BitstreamHeader {
    pub magic: AtomicU32,
    pub version: AtomicU32,
    pub capacity: AtomicU32,
    pub eos: AtomicU32,
    pub write_pos: AtomicU64,
    pub read_pos: AtomicU64,
    pub generation: AtomicU64,
    pub _reserved: [u64; 3],
}

const _: () = assert!(core::mem::size_of::<BitstreamHeader>() == 64);

/// SPSC shared-memory bitstream ring (caller writes compressed bytes, decoder reads).
pub struct BitstreamRing {
    base: *mut u8,
    total_len: usize,
    capacity: usize,
}

// SAFETY: accessed via atomic header cursors and bounded volatile byte copies.
unsafe impl Send for BitstreamRing {}
unsafe impl Sync for BitstreamRing {}

impl BitstreamRing {
    /// Initialize a fresh `BitstreamRing` in caller-owned memory (`len >= MIN_RING_BYTES`).
    ///
    /// # Safety
    /// `base` must point to a valid, 64-byte-aligned readable/writable mapping of `len` bytes
    /// that outlives the returned `BitstreamRing`.
    pub unsafe fn init(base: *mut u8, len: usize) -> Option<Self> {
        if base.is_null() || len < MIN_RING_BYTES || !(base as usize).is_multiple_of(64) {
            return None;
        }
        let capacity = (len - 64).min(u32::MAX as usize);
        let hdr = unsafe { &*(base as *const BitstreamHeader) };
        hdr.magic.store(BITSTREAM_MAGIC, Ordering::Relaxed);
        hdr.version.store(RING_VERSION, Ordering::Relaxed);
        hdr.capacity.store(capacity as u32, Ordering::Relaxed);
        hdr.eos.store(0, Ordering::Relaxed);
        hdr.write_pos.store(0, Ordering::Relaxed);
        hdr.read_pos.store(0, Ordering::Relaxed);
        hdr.generation.store(1, Ordering::Release);
        Some(Self { base, total_len: len, capacity })
    }

    /// Attach to an existing `BitstreamRing` mapped from a peer.
    ///
    /// # Safety
    /// `base` must point to a valid, 64-byte-aligned mapping of `len` bytes outliving `self`.
    pub unsafe fn attach(base: *mut u8, len: usize) -> Option<Self> {
        if base.is_null() || len < MIN_RING_BYTES || !(base as usize).is_multiple_of(64) {
            return None;
        }
        let hdr = unsafe { &*(base as *const BitstreamHeader) };
        if hdr.magic.load(Ordering::Acquire) != BITSTREAM_MAGIC || hdr.version.load(Ordering::Acquire) != RING_VERSION {
            return None;
        }
        let cap = hdr.capacity.load(Ordering::Acquire) as usize;
        if cap == 0 || cap > len - 64 {
            return None;
        }
        Some(Self { base, total_len: len, capacity: cap })
    }

    fn header(&self) -> &BitstreamHeader {
        unsafe { &*(self.base as *const BitstreamHeader) }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn total_len(&self) -> usize {
        self.total_len
    }

    /// Unread bytes currently buffered in the ring.
    pub fn readable(&self) -> usize {
        let hdr = self.header();
        let w = hdr.write_pos.load(Ordering::Acquire);
        let r = hdr.read_pos.load(Ordering::Acquire);
        w.saturating_sub(r).min(self.capacity as u64) as usize
    }

    /// Free bytes available for writing.
    pub fn writable(&self) -> usize {
        self.capacity.saturating_sub(self.readable())
    }

    /// Producer: write as many bytes of `src` as fit, returning bytes written.
    pub fn write(&self, src: &[u8]) -> usize {
        let hdr = self.header();
        let w = hdr.write_pos.load(Ordering::Relaxed);
        let r = hdr.read_pos.load(Ordering::Acquire);
        let used = w.saturating_sub(r).min(self.capacity as u64) as usize;
        let free = self.capacity.saturating_sub(used);
        let n = src.len().min(free);
        if n == 0 {
            return 0;
        }
        let off = (w as usize) % self.capacity;
        let first = n.min(self.capacity - off);
        unsafe {
            volatile_copy_to(self.base.add(64 + off), &src[..first]);
            if n > first {
                volatile_copy_to(self.base.add(64), &src[first..n]);
            }
        }
        hdr.write_pos.store(w.wrapping_add(n as u64), Ordering::Release);
        n
    }

    /// Producer: mark end-of-stream.
    pub fn set_eos(&self, eos: bool) {
        self.header().eos.store(u32::from(eos), Ordering::Release);
    }

    pub fn is_eos(&self) -> bool {
        self.header().eos.load(Ordering::Acquire) != 0
    }

    /// Consumer: read up to `dst.len()` bytes from the ring.
    pub fn read(&self, dst: &mut [u8]) -> usize {
        let hdr = self.header();
        let w = hdr.write_pos.load(Ordering::Acquire);
        let r = hdr.read_pos.load(Ordering::Relaxed);
        let avail = w.saturating_sub(r).min(self.capacity as u64) as usize;
        let n = dst.len().min(avail);
        if n == 0 {
            return 0;
        }
        let off = (r as usize) % self.capacity;
        let first = n.min(self.capacity - off);
        unsafe {
            volatile_copy_from(&mut dst[..first], self.base.add(64 + off));
            if n > first {
                volatile_copy_from(&mut dst[first..n], self.base.add(64));
            }
        }
        hdr.read_pos.store(r.wrapping_add(n as u64), Ordering::Release);
        n
    }

    /// Reset cursors on seek/flush.
    pub fn reset(&self) {
        let hdr = self.header();
        let w = hdr.write_pos.load(Ordering::Acquire);
        hdr.read_pos.store(w, Ordering::Release);
        hdr.eos.store(0, Ordering::Release);
        hdr.generation.fetch_add(1, Ordering::AcqRel);
    }
}

/// 64-byte header at offset 0 of `video_pool`.
#[repr(C, align(64))]
pub struct VideoPoolHeader {
    pub magic: AtomicU32,
    pub version: AtomicU32,
    pub slot_count: AtomicU32,
    pub slot_bytes: AtomicU32,
    pub pixel_format: AtomicU32,
    pub latest_slot: AtomicU32,
    pub published_seq: AtomicU64,
    pub consumed_seq: AtomicU64,
    pub _reserved: [u64; 3],
}

/// 64-byte header at the start of each triple-buffered video slot.
#[repr(C, align(64))]
pub struct VideoSlotHeader {
    pub seq: AtomicU64,
    pub pts_us: AtomicU64,
    pub width: AtomicU32,
    pub height: AtomicU32,
    pub stride: AtomicU32,
    pub pixel_format: AtomicU32,
    pub data_len: AtomicU32,
    pub _pad: u32,
    pub _reserved: [u64; 3],
}

const _: () = assert!(core::mem::size_of::<VideoPoolHeader>() == 64);
const _: () = assert!(core::mem::size_of::<VideoSlotHeader>() == 64);

/// Metadata for one decoded video frame read from a `VideoPool` slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoFrameMeta {
    pub seq: u64,
    pub pts_us: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub pixel_format: PixelFmt,
    pub data_len: usize,
}

/// Triple-buffered shared-memory video frame pool (decoder writes, caller reads latest).
pub struct VideoPool {
    base: *mut u8,
    total_len: usize,
    slot_bytes: usize,
    pixel_format: PixelFmt,
}

unsafe impl Send for VideoPool {}
unsafe impl Sync for VideoPool {}

impl VideoPool {
    /// Minimum byte size (before rounding up to a power-of-two `Frame`) for a 3-slot pool.
    pub fn required_bytes(pixel_format: PixelFmt, max_width: u32, max_height: u32) -> Option<usize> {
        let payload = pixel_format.frame_bytes(max_width, max_height)?;
        let slot = (64usize.checked_add(payload)?).next_multiple_of(64);
        64usize.checked_add(slot.checked_mul(VIDEO_POOL_SLOTS)?)
    }

    /// Initialize a fresh triple-buffered `VideoPool` in caller-owned memory.
    ///
    /// # Safety
    /// `base` must point to a valid, 64-byte-aligned readable/writable mapping of `len` bytes.
    pub unsafe fn init(base: *mut u8, len: usize, pixel_format: PixelFmt) -> Option<Self> {
        if base.is_null() || len < 4096 || !(base as usize).is_multiple_of(64) {
            return None;
        }
        let slot_bytes = ((len - 64) / VIDEO_POOL_SLOTS) & !63;
        if slot_bytes <= 64 {
            return None;
        }
        let hdr = unsafe { &*(base as *const VideoPoolHeader) };
        hdr.magic.store(VIDEO_POOL_MAGIC, Ordering::Relaxed);
        hdr.version.store(RING_VERSION, Ordering::Relaxed);
        hdr.slot_count.store(VIDEO_POOL_SLOTS as u32, Ordering::Relaxed);
        hdr.slot_bytes.store(slot_bytes as u32, Ordering::Relaxed);
        hdr.pixel_format.store(pixel_format as u32, Ordering::Relaxed);
        hdr.latest_slot.store(0, Ordering::Relaxed);
        hdr.published_seq.store(0, Ordering::Relaxed);
        hdr.consumed_seq.store(0, Ordering::Release);
        for s in 0..VIDEO_POOL_SLOTS {
            let sh = unsafe { &*(base.add(64 + s * slot_bytes) as *const VideoSlotHeader) };
            sh.seq.store(0, Ordering::Relaxed);
            sh.pts_us.store(0, Ordering::Relaxed);
            sh.width.store(0, Ordering::Relaxed);
            sh.height.store(0, Ordering::Relaxed);
            sh.stride.store(0, Ordering::Relaxed);
            sh.pixel_format.store(pixel_format as u32, Ordering::Relaxed);
            sh.data_len.store(0, Ordering::Release);
        }
        Some(Self { base, total_len: len, slot_bytes, pixel_format })
    }

    /// Attach to an existing caller-lent `VideoPool`.
    ///
    /// # Safety
    /// `base` must point to a valid, 64-byte-aligned mapping of `len` bytes.
    pub unsafe fn attach(base: *mut u8, len: usize) -> Option<Self> {
        if base.is_null() || len < 4096 || !(base as usize).is_multiple_of(64) {
            return None;
        }
        let hdr = unsafe { &*(base as *const VideoPoolHeader) };
        if hdr.magic.load(Ordering::Acquire) != VIDEO_POOL_MAGIC || hdr.version.load(Ordering::Acquire) != RING_VERSION {
            return None;
        }
        let slots = hdr.slot_count.load(Ordering::Acquire) as usize;
        let slot_bytes = hdr.slot_bytes.load(Ordering::Acquire) as usize;
        let pixel_format = PixelFmt::from_u32(hdr.pixel_format.load(Ordering::Acquire))?;
        if slots != VIDEO_POOL_SLOTS || slot_bytes <= 64 || !slot_bytes.is_multiple_of(64) {
            return None;
        }
        if 64usize.checked_add(slot_bytes.checked_mul(slots)?)? > len {
            return None;
        }
        Some(Self { base, total_len: len, slot_bytes, pixel_format })
    }

    fn header(&self) -> &VideoPoolHeader {
        unsafe { &*(self.base as *const VideoPoolHeader) }
    }

    fn slot_header(&self, idx: usize) -> &VideoSlotHeader {
        unsafe { &*(self.base.add(64 + idx * self.slot_bytes) as *const VideoSlotHeader) }
    }

    fn slot_payload_ptr(&self, idx: usize) -> *mut u8 {
        unsafe { self.base.add(64 + idx * self.slot_bytes + 64) }
    }

    pub fn max_payload_bytes(&self) -> usize {
        self.slot_bytes - 64
    }

    pub fn pixel_format(&self) -> PixelFmt {
        self.pixel_format
    }

    pub fn total_len(&self) -> usize {
        self.total_len
    }

    /// Producer (decoder): publish one decoded frame into the next triple-buffer slot.
    pub fn publish_frame(
        &self,
        pts_us: u64,
        width: u32,
        height: u32,
        stride: u32,
        pixel_format: PixelFmt,
        pixels: &[u8],
    ) -> Option<u64> {
        if pixels.len() > self.max_payload_bytes() {
            return None;
        }
        let hdr = self.header();
        let next_seq = hdr.published_seq.load(Ordering::Relaxed).wrapping_add(1);
        let slot_idx = ((next_seq - 1) as usize) % VIDEO_POOL_SLOTS;
        unsafe {
            volatile_copy_to(self.slot_payload_ptr(slot_idx), pixels);
        }
        let sh = self.slot_header(slot_idx);
        sh.pts_us.store(pts_us, Ordering::Relaxed);
        sh.width.store(width, Ordering::Relaxed);
        sh.height.store(height, Ordering::Relaxed);
        sh.stride.store(stride, Ordering::Relaxed);
        sh.pixel_format.store(pixel_format as u32, Ordering::Relaxed);
        sh.data_len.store(pixels.len() as u32, Ordering::Relaxed);
        sh.seq.store(next_seq, Ordering::Release);
        hdr.latest_slot.store(slot_idx as u32, Ordering::Relaxed);
        hdr.published_seq.store(next_seq, Ordering::Release);
        Some(next_seq)
    }

    /// Consumer (browser/player): read the latest published frame if its sequence > `last_seq`.
    pub fn read_latest(&self, last_seq: u64, dst: &mut Vec<u8>) -> Option<VideoFrameMeta> {
        let hdr = self.header();
        let pub_seq = hdr.published_seq.load(Ordering::Acquire);
        if pub_seq == 0 || pub_seq <= last_seq {
            return None;
        }
        let slot_idx = (hdr.latest_slot.load(Ordering::Acquire) as usize) % VIDEO_POOL_SLOTS;
        let sh = self.slot_header(slot_idx);
        let seq = sh.seq.load(Ordering::Acquire);
        if seq <= last_seq {
            return None;
        }
        let data_len = (sh.data_len.load(Ordering::Acquire) as usize).min(self.max_payload_bytes());
        let pixel_format = PixelFmt::from_u32(sh.pixel_format.load(Ordering::Acquire))?;
        let meta = VideoFrameMeta {
            seq,
            pts_us: sh.pts_us.load(Ordering::Acquire),
            width: sh.width.load(Ordering::Acquire),
            height: sh.height.load(Ordering::Acquire),
            stride: sh.stride.load(Ordering::Acquire),
            pixel_format,
            data_len,
        };
        dst.resize(data_len, 0);
        unsafe {
            volatile_copy_from(dst, self.slot_payload_ptr(slot_idx));
        }
        hdr.consumed_seq.store(seq, Ordering::Release);
        Some(meta)
    }
}

/// 64-byte shared header at offset 0 of `audio_ring`.
#[repr(C, align(64))]
pub struct AudioRingHeader {
    pub magic: AtomicU32,
    pub version: AtomicU32,
    pub sample_rate_hz: AtomicU32,
    pub channels: AtomicU32,
    pub capacity_frames: AtomicU32,
    pub _pad: u32,
    pub write_frame: AtomicU64,
    pub read_frame: AtomicU64,
    pub pts_us: AtomicU64,
    pub _reserved: [u64; 2],
}

const _: () = assert!(core::mem::size_of::<AudioRingHeader>() == 64);

/// SPSC shared-memory audio PCM ring (`48_000 Hz`, stereo interleaved `i16`, 4 bytes/frame).
pub struct AudioRing {
    base: *mut u8,
    capacity_frames: usize,
}

unsafe impl Send for AudioRing {}
unsafe impl Sync for AudioRing {}

impl AudioRing {
    const FRAME_BYTES: usize = 4; // 2 channels * sizeof(i16)

    /// Initialize a fresh `AudioRing` in caller-owned memory (`len >= MIN_RING_BYTES`).
    ///
    /// # Safety
    /// `base` must point to a valid, 64-byte-aligned mapping of `len` bytes.
    pub unsafe fn init(base: *mut u8, len: usize) -> Option<Self> {
        if base.is_null() || len < MIN_RING_BYTES || !(base as usize).is_multiple_of(64) {
            return None;
        }
        let capacity_frames = ((len - 64) / Self::FRAME_BYTES).min(u32::MAX as usize);
        let hdr = unsafe { &*(base as *const AudioRingHeader) };
        hdr.magic.store(AUDIO_RING_MAGIC, Ordering::Relaxed);
        hdr.version.store(RING_VERSION, Ordering::Relaxed);
        hdr.sample_rate_hz.store(OUTPUT_SAMPLE_RATE_HZ, Ordering::Relaxed);
        hdr.channels.store(OUTPUT_CHANNELS, Ordering::Relaxed);
        hdr.capacity_frames.store(capacity_frames as u32, Ordering::Relaxed);
        hdr.write_frame.store(0, Ordering::Relaxed);
        hdr.read_frame.store(0, Ordering::Relaxed);
        hdr.pts_us.store(0, Ordering::Release);
        Some(Self { base, capacity_frames })
    }

    /// Attach to an existing caller-lent `AudioRing`.
    ///
    /// # Safety
    /// `base` must point to a valid, 64-byte-aligned mapping of `len` bytes.
    pub unsafe fn attach(base: *mut u8, len: usize) -> Option<Self> {
        if base.is_null() || len < MIN_RING_BYTES || !(base as usize).is_multiple_of(64) {
            return None;
        }
        let hdr = unsafe { &*(base as *const AudioRingHeader) };
        if hdr.magic.load(Ordering::Acquire) != AUDIO_RING_MAGIC || hdr.version.load(Ordering::Acquire) != RING_VERSION {
            return None;
        }
        let cap = hdr.capacity_frames.load(Ordering::Acquire) as usize;
        if cap == 0 || cap.checked_mul(Self::FRAME_BYTES)? > len - 64 {
            return None;
        }
        Some(Self { base, capacity_frames: cap })
    }

    fn header(&self) -> &AudioRingHeader {
        unsafe { &*(self.base as *const AudioRingHeader) }
    }

    pub fn readable_frames(&self) -> usize {
        let hdr = self.header();
        let w = hdr.write_frame.load(Ordering::Acquire);
        let r = hdr.read_frame.load(Ordering::Acquire);
        w.saturating_sub(r).min(self.capacity_frames as u64) as usize
    }

    /// Producer (decoder): write stereo interleaved `i16` samples (`src.len()` must be even).
    /// Returns stereo frames written.
    pub fn write_stereo_i16(&self, src: &[i16], pts_us: u64) -> usize {
        let want_frames = src.len() / 2;
        if want_frames == 0 {
            return 0;
        }
        let hdr = self.header();
        let w = hdr.write_frame.load(Ordering::Relaxed);
        let r = hdr.read_frame.load(Ordering::Acquire);
        let used = w.saturating_sub(r).min(self.capacity_frames as u64) as usize;
        let free = self.capacity_frames.saturating_sub(used);
        let n = want_frames.min(free);
        if n == 0 {
            return 0;
        }
        let bytes = unsafe { core::slice::from_raw_parts(src.as_ptr() as *const u8, n * Self::FRAME_BYTES) };
        let off = ((w as usize) % self.capacity_frames) * Self::FRAME_BYTES;
        let cap_bytes = self.capacity_frames * Self::FRAME_BYTES;
        let first = bytes.len().min(cap_bytes - off);
        unsafe {
            volatile_copy_to(self.base.add(64 + off), &bytes[..first]);
            if bytes.len() > first {
                volatile_copy_to(self.base.add(64), &bytes[first..]);
            }
        }
        hdr.pts_us.store(pts_us, Ordering::Relaxed);
        hdr.write_frame.store(w.wrapping_add(n as u64), Ordering::Release);
        n
    }

    /// Consumer (browser/player): read stereo interleaved `i16` samples into `dst`.
    /// Returns stereo frames read.
    pub fn read_stereo_i16(&self, dst: &mut [i16]) -> usize {
        let want_frames = dst.len() / 2;
        if want_frames == 0 {
            return 0;
        }
        let hdr = self.header();
        let w = hdr.write_frame.load(Ordering::Acquire);
        let r = hdr.read_frame.load(Ordering::Relaxed);
        let avail = w.saturating_sub(r).min(self.capacity_frames as u64) as usize;
        let n = want_frames.min(avail);
        if n == 0 {
            return 0;
        }
        let bytes = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * Self::FRAME_BYTES) };
        let off = ((r as usize) % self.capacity_frames) * Self::FRAME_BYTES;
        let cap_bytes = self.capacity_frames * Self::FRAME_BYTES;
        let first = bytes.len().min(cap_bytes - off);
        unsafe {
            volatile_copy_from(&mut bytes[..first], self.base.add(64 + off));
            if bytes.len() > first {
                volatile_copy_from(&mut bytes[first..], self.base.add(64));
            }
        }
        hdr.read_frame.store(r.wrapping_add(n as u64), Ordering::Release);
        n
    }

    pub fn reset(&self) {
        let hdr = self.header();
        let w = hdr.write_frame.load(Ordering::Acquire);
        hdr.read_frame.store(w, Ordering::Release);
    }
}

unsafe fn volatile_copy_to(dst: *mut u8, src: &[u8]) {
    let mut i = 0;
    while i + 8 <= src.len() {
        let word = u64::from_ne_bytes(src[i..i + 8].try_into().unwrap());
        unsafe { (dst.add(i) as *mut u64).write_unaligned(word) };
        i += 8;
    }
    while i < src.len() {
        unsafe { dst.add(i).write_volatile(src[i]) };
        i += 1;
    }
}

unsafe fn volatile_copy_from(dst: &mut [u8], src: *const u8) {
    let mut i = 0;
    while i + 8 <= dst.len() {
        let word = unsafe { (src.add(i) as *const u64).read_unaligned() };
        dst[i..i + 8].copy_from_slice(&word.to_ne_bytes());
        i += 8;
    }
    while i < dst.len() {
        dst[i] = unsafe { src.add(i).read_volatile() };
        i += 1;
    }
}

/// Convert 8-bit planar YUV420 (`y`, `u`, `v`) to packed `BGRA8888` (BT.709 limited-range).
pub fn yuv420p8_to_bgra8888(
    y: &[u8],
    y_stride: usize,
    u: &[u8],
    u_stride: usize,
    v: &[u8],
    v_stride: usize,
    width: usize,
    height: usize,
    out: &mut Vec<u8>,
) {
    out.resize(width * height * 4, 0);
    for row in 0..height {
        let y_row = &y[row * y_stride..row * y_stride + width];
        let uv_row = row / 2;
        let u_line = &u[uv_row * u_stride..];
        let v_line = &v[uv_row * v_stride..];
        let dst_row = &mut out[row * width * 4..(row + 1) * width * 4];
        for col in 0..width {
            let yv = (i32::from(y_row[col]) - 16).max(0);
            let uv = i32::from(u_line[col / 2]) - 128;
            let vv = i32::from(v_line[col / 2]) - 128;
            // BT.709 fixed-point (scaled by 256):
            // R = 1.164*(Y-16) + 1.793*(V-128)
            // G = 1.164*(Y-16) - 0.213*(U-128) - 0.533*(V-128)
            // B = 1.164*(Y-16) + 2.112*(U-128)
            let c = 298 * yv;
            let r = ((c + 459 * vv + 128) >> 8).clamp(0, 255) as u8;
            let g = ((c - 55 * uv - 136 * vv + 128) >> 8).clamp(0, 255) as u8;
            let b = ((c + 541 * uv + 128) >> 8).clamp(0, 255) as u8;
            let o = col * 4;
            dst_row[o] = b;
            dst_row[o + 1] = g;
            dst_row[o + 2] = r;
            dst_row[o + 3] = 255;
        }
    }
}

/// Convert 8-bit planar YUV420 (`y`, `u`, `v`) to packed `NV12` (Y plane + interleaved UV).
pub fn yuv420p8_to_nv12(
    y: &[u8],
    y_stride: usize,
    u: &[u8],
    u_stride: usize,
    v: &[u8],
    v_stride: usize,
    width: usize,
    height: usize,
    out: &mut Vec<u8>,
) {
    let uv_h = height.div_ceil(2);
    let uv_w = width.next_multiple_of(2);
    out.resize(width * height + uv_w * uv_h, 0);
    for row in 0..height {
        out[row * width..(row + 1) * width].copy_from_slice(&y[row * y_stride..row * y_stride + width]);
    }
    let uv_base = width * height;
    for row in 0..uv_h {
        let u_line = &u[row * u_stride..];
        let v_line = &v[row * v_stride..];
        let dst = &mut out[uv_base + row * uv_w..uv_base + (row + 1) * uv_w];
        for col in 0..(uv_w / 2) {
            let c = col.min(u_line.len().saturating_sub(1)).min(v_line.len().saturating_sub(1));
            dst[col * 2] = u_line[c];
            dst[col * 2 + 1] = v_line[c];
        }
    }
}

/// Downmix/upmix arbitrary channel count and linearly resample interleaved `f32` PCM to
/// `48_000 Hz` stereo interleaved `i16`.
pub fn resample_to_48k_stereo_i16(
    interleaved_f32: &[f32],
    src_rate_hz: u32,
    src_channels: usize,
    out: &mut Vec<i16>,
) {
    out.clear();
    if src_rate_hz == 0 || src_channels == 0 || interleaved_f32.len() < src_channels {
        return;
    }
    let src_frames = interleaved_f32.len() / src_channels;
    let sample_lr = |frame: usize| -> (f32, f32) {
        let base = frame * src_channels;
        match src_channels {
            1 => {
                let s = interleaved_f32[base];
                (s, s)
            }
            2 => (interleaved_f32[base], interleaved_f32[base + 1]),
            _ => {
                // ITU-R downmix: L = FL + 0.707*C + 0.707*BL, R = FR + 0.707*C + 0.707*BR
                let fl = interleaved_f32[base];
                let fr = interleaved_f32[base + 1];
                let c = interleaved_f32.get(base + 2).copied().unwrap_or(0.0) * 0.7071;
                (fl + c, fr + c)
            }
        }
    };
    let to_i16 = |s: f32| -> i16 { (s.clamp(-1.0, 1.0) * 32767.0) as i16 };

    if src_rate_hz == OUTPUT_SAMPLE_RATE_HZ {
        out.reserve(src_frames * 2);
        for f in 0..src_frames {
            let (l, r) = sample_lr(f);
            out.push(to_i16(l));
            out.push(to_i16(r));
        }
        return;
    }

    let dst_frames = ((src_frames as u64 * OUTPUT_SAMPLE_RATE_HZ as u64) / src_rate_hz as u64).max(1) as usize;
    out.reserve(dst_frames * 2);
    let step = src_rate_hz as f64 / OUTPUT_SAMPLE_RATE_HZ as f64;
    for i in 0..dst_frames {
        let pos = i as f64 * step;
        let idx0 = (pos as usize).min(src_frames - 1);
        let idx1 = (idx0 + 1).min(src_frames - 1);
        let frac = (pos - idx0 as f64) as f32;
        let (l0, r0) = sample_lr(idx0);
        let (l1, r1) = sample_lr(idx1);
        out.push(to_i16(l0 + (l1 - l0) * frac));
        out.push(to_i16(r0 + (r1 - r0) * frac));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C, align(64))]
    struct AlignedBuf<const N: usize>([u8; N]);

    #[test]
    fn bitstream_ring_wraparound_and_eos() {
        let mut backing = Box::new(AlignedBuf([0u8; 65536]));
        let ring = unsafe { BitstreamRing::init(backing.0.as_mut_ptr(), 65536).unwrap() };
        let cap = ring.capacity();
        assert_eq!(cap, 65536 - 64);

        let chunk = vec![0xABu8; 40000];
        assert_eq!(ring.write(&chunk), 40000);
        let mut out = vec![0u8; 30000];
        assert_eq!(ring.read(&mut out), 30000);
        assert!(out.iter().all(|&b| b == 0xAB));

        // Wrap around the ring end.
        let chunk2: Vec<u8> = (0..50000u32).map(|i| (i & 0xFF) as u8).collect();
        assert_eq!(ring.write(&chunk2), 50000);
        ring.set_eos(true);
        assert!(ring.is_eos());

        let mut rest = vec![0u8; 60000];
        assert_eq!(ring.read(&mut rest), 60000);
        assert!(rest[..10000].iter().all(|&b| b == 0xAB));
        assert_eq!(&rest[10000..], &chunk2[..]);
    }

    #[test]
    fn video_pool_triple_buffer_and_yuv_conversion() {
        let mut backing = Box::new(AlignedBuf([0u8; 65536]));
        let pool = unsafe { VideoPool::init(backing.0.as_mut_ptr(), 65536, PixelFmt::Bgra8888).unwrap() };

        // Pure green-ish YUV420 4x4 -> BGRA8888 & NV12
        let y = [149u8; 16];
        let u = [43u8; 4];
        let v = [21u8; 4];
        let mut bgra = Vec::new();
        yuv420p8_to_bgra8888(&y, 4, &u, 2, &v, 2, 4, 4, &mut bgra);
        assert_eq!(bgra.len(), 64);
        assert!(bgra[1] > 200 && bgra[0] < 30 && bgra[2] < 30 && bgra[3] == 255);

        let seq = pool.publish_frame(12345, 4, 4, 16, PixelFmt::Bgra8888, &bgra).unwrap();
        assert_eq!(seq, 1);
        let mut read_back = Vec::new();
        let meta = pool.read_latest(0, &mut read_back).unwrap();
        assert_eq!(meta.seq, 1);
        assert_eq!(meta.pts_us, 12345);
        assert_eq!(read_back, bgra);
        assert!(pool.read_latest(1, &mut read_back).is_none());

        let mut nv12 = Vec::new();
        yuv420p8_to_nv12(&y, 4, &u, 2, &v, 2, 4, 4, &mut nv12);
        assert_eq!(nv12.len(), 24);
        assert_eq!(&nv12[..16], &y);
        assert_eq!(&nv12[16..], &[43, 21, 43, 21, 43, 21, 43, 21]);
    }

    #[test]
    fn audio_ring_and_resample() {
        let mut backing = Box::new(AlignedBuf([0u8; 65536]));
        let ring = unsafe { AudioRing::init(backing.0.as_mut_ptr(), 65536).unwrap() };
        let src: Vec<f32> = (0..441).map(|i| (i as f32 / 441.0).sin() * 0.5).collect();
        let mut pcm = Vec::new();
        resample_to_48k_stereo_i16(&src, 44_100, 1, &mut pcm);
        assert_eq!(pcm.len(), 480 * 2);
        assert_eq!(ring.write_stereo_i16(&pcm, 10_000), 480);
        let mut got = vec![0i16; 480 * 2];
        assert_eq!(ring.read_stereo_i16(&mut got), 480);
        assert_eq!(got, pcm);
    }
}
