//! Shared-memory ring buffers, a tear-free queue of video frames,
//! full colorimetry YUV (I400/I420/I422/I444, BT.601/709/2020, limited/full) <->
//! BGRA8888/NV12/I420 conversion, and phase-continuous filtered 48 kHz stereo S16LE
//! audio resampling with normalized 5.1/7.1 downmix for `silica.media.Session`.
//!
//! All shared-memory layouts use fixed 64-byte cache-line headers and validate every
//! header/offset against the mapped region's byte length before touching payload bytes,
//! so a misbehaving peer can never cause out-of-bounds reads or writes.

mod stretch;
pub use stretch::TimeStretch;

use core::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering, fence};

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
/// Default number of frames queued in `video_pool`.
pub const VIDEO_POOL_SLOTS: usize = 3;
/// Minimum slots accepted in a dynamically sized `VideoPool`.
pub const MIN_VIDEO_POOL_SLOTS: usize = 2;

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

/// YUV chroma subsampling layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromaLayout {
    /// Monochrome (Y plane only, U/V assumed neutral 128).
    I400,
    /// 4:2:0 (half width, half height chroma).
    I420,
    /// 4:2:2 (half width, full height chroma).
    I422,
    /// 4:4:4 (full width, full height chroma).
    I444,
}

/// YUV -> RGB color matrix standard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMatrix {
    Bt601,
    Bt709,
    Bt2020,
}

/// Sample luma/chroma quantization range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorRange {
    /// Video/TV/studio swing (`Y in 16..=235`, `UV in 16..=240`).
    Limited,
    /// Full/PC/JPEG swing (`Y, UV in 0..=255`).
    Full,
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
    /// Which of the reader's requests (`asked`) the bytes in the ring answer.
    pub generation: AtomicU64,
    /// Where in the input the reader wants the bytes to go on.
    pub want_offset: AtomicU64,
    /// Counts the reader's requests.
    pub asked: AtomicU64,
    /// Length of the whole input, [`UNKNOWN_LENGTH`] if the writer has none.
    pub input_len: AtomicU64,
}

const _: () = assert!(core::mem::size_of::<BitstreamHeader>() == 64);

/// [`BitstreamHeader::input_len`] of an input whose length is not known.
pub const UNKNOWN_LENGTH: u64 = u64::MAX;

/// SPSC shared-memory bitstream ring (caller writes compressed bytes, decoder reads).
///
/// The reader may ask for the input from another offset ([`Self::ask`]). What
/// is in the ring is then of no use to it, and it reads nothing until the
/// writer answers ([`Self::restart`]), which alone moves both cursors.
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
        hdr.want_offset.store(0, Ordering::Relaxed);
        hdr.asked.store(0, Ordering::Relaxed);
        hdr.input_len.store(UNKNOWN_LENGTH, Ordering::Relaxed);
        hdr.generation.store(0, Ordering::Release);
        Some(Self {
            base,
            total_len: len,
            capacity,
        })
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
        if hdr.magic.load(Ordering::Acquire) != BITSTREAM_MAGIC
            || hdr.version.load(Ordering::Acquire) != RING_VERSION
        {
            return None;
        }
        let cap = hdr.capacity.load(Ordering::Acquire) as usize;
        if cap == 0 || cap > len - 64 {
            return None;
        }
        Some(Self {
            base,
            total_len: len,
            capacity: cap,
        })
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
        hdr.write_pos
            .store(w.wrapping_add(n as u64), Ordering::Release);
        n
    }

    /// Producer: mark end-of-stream.
    pub fn set_eos(&self, eos: bool) {
        self.header().eos.store(u32::from(eos), Ordering::Release);
    }

    /// Consumer: the producer has written the input to its end.
    pub fn is_eos(&self) -> bool {
        self.answered() && self.header().eos.load(Ordering::Acquire) != 0
    }

    /// Consumer: read up to `dst.len()` bytes from the ring.
    pub fn read(&self, dst: &mut [u8]) -> usize {
        if !self.answered() {
            return 0;
        }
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
        hdr.read_pos
            .store(r.wrapping_add(n as u64), Ordering::Release);
        n
    }

    /// Consumer: ask for the input from `offset` on. Nothing is read until
    /// the producer has restarted there.
    pub fn ask(&self, offset: u64) {
        let hdr = self.header();
        hdr.want_offset.store(offset, Ordering::Relaxed);
        hdr.asked.fetch_add(1, Ordering::Release);
    }

    /// Producer: the request not answered yet, as what to give
    /// [`Self::restart`] and the offset wanted.
    pub fn asked(&self) -> Option<(u64, u64)> {
        let hdr = self.header();
        let asked = hdr.asked.load(Ordering::Acquire);
        (asked != hdr.generation.load(Ordering::Relaxed))
            .then(|| (asked, hdr.want_offset.load(Ordering::Relaxed)))
    }

    /// Producer: empty the ring. What is written from now on answers `asked`.
    pub fn restart(&self, asked: u64) {
        let hdr = self.header();
        hdr.write_pos.store(0, Ordering::Relaxed);
        hdr.read_pos.store(0, Ordering::Relaxed);
        hdr.eos.store(0, Ordering::Relaxed);
        hdr.generation.store(asked, Ordering::Release);
    }

    /// Consumer: what is in the ring is what it asked for.
    pub fn answered(&self) -> bool {
        let hdr = self.header();
        hdr.generation.load(Ordering::Acquire) == hdr.asked.load(Ordering::Relaxed)
    }

    /// Producer: the length of the whole input, if it is known.
    pub fn set_input_len(&self, len: Option<u64>) {
        self.header()
            .input_len
            .store(len.unwrap_or(UNKNOWN_LENGTH), Ordering::Release);
    }

    /// Consumer: the length of the whole input, if it is known.
    pub fn input_len(&self) -> Option<u64> {
        let len = self.header().input_len.load(Ordering::Acquire);
        (len != UNKNOWN_LENGTH).then_some(len)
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
    pub _pad: u32,
    pub published_seq: AtomicU64,
    pub consumed_seq: AtomicU64,
    pub _reserved: [u64; 3],
}

/// 64-byte seqlock header at the start of each video pool slot.
///
/// `seqlock` is odd while the producer is mutating slot metadata/pixels and even
/// once a consistent frame is published; readers verify `seqlock_before == seqlock_after`
/// (and even) so partial/torn frames are never observed.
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
    pub seqlock: AtomicU64,
    pub _reserved: [u64; 2],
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

/// Dynamically sized, tear-free seqlock shared-memory video frame pool (720p / 1080p / 4K).
pub struct VideoPool {
    base: *mut u8,
    total_len: usize,
    slot_count: usize,
    slot_bytes: usize,
    pixel_format: PixelFmt,
}

unsafe impl Send for VideoPool {}
unsafe impl Sync for VideoPool {}

impl VideoPool {
    /// Minimum byte size (before rounding up to a power-of-two `Frame`) for a 3-slot pool
    /// sized to `(max_width, max_height)` (720p, 1080p, or 4K UHD).
    pub fn required_bytes(
        pixel_format: PixelFmt,
        max_width: u32,
        max_height: u32,
    ) -> Option<usize> {
        Self::required_bytes_for_slots(pixel_format, max_width, max_height, VIDEO_POOL_SLOTS)
    }

    /// Minimum byte size for `slots` (`>= 2`) slots of `(max_width, max_height)`.
    pub fn required_bytes_for_slots(
        pixel_format: PixelFmt,
        max_width: u32,
        max_height: u32,
        slots: usize,
    ) -> Option<usize> {
        if !(MIN_VIDEO_POOL_SLOTS..=8).contains(&slots) {
            return None;
        }
        let payload = pixel_format.frame_bytes(max_width, max_height)?;
        let slot = (64usize.checked_add(payload)?).next_multiple_of(64);
        64usize.checked_add(slot.checked_mul(slots)?)
    }

    /// Minimum power-of-two `Frame` exponent (`bits`) holding a 3-slot pool for `(max_width, max_height)`.
    pub fn required_frame_bits(
        pixel_format: PixelFmt,
        max_width: u32,
        max_height: u32,
    ) -> Option<u8> {
        let bytes = Self::required_bytes(pixel_format, max_width, max_height)?;
        let pow2 = bytes.checked_next_power_of_two()?;
        let bits = pow2.trailing_zeros() as u8;
        Some(bits.max(12))
    }

    /// Initialize an empty `VideoPool` in caller-owned memory.
    ///
    /// # Safety
    /// `base` must point to a valid, 64-byte-aligned readable/writable mapping of `len` bytes.
    pub unsafe fn init(base: *mut u8, len: usize, pixel_format: PixelFmt) -> Option<Self> {
        unsafe { Self::init_with_slots(base, len, pixel_format, VIDEO_POOL_SLOTS) }
    }

    /// Initialize a `VideoPool` with explicit `slot_count` (`2..=8`) sized cleanly to `len`.
    ///
    /// # Safety
    /// `base` must point to a valid, 64-byte-aligned readable/writable mapping of `len` bytes.
    pub unsafe fn init_with_slots(
        base: *mut u8,
        len: usize,
        pixel_format: PixelFmt,
        slot_count: usize,
    ) -> Option<Self> {
        if base.is_null()
            || len < 4096
            || !(base as usize).is_multiple_of(64)
            || !(MIN_VIDEO_POOL_SLOTS..=8).contains(&slot_count)
        {
            return None;
        }
        let slot_bytes = ((len - 64) / slot_count) & !63;
        if slot_bytes <= 64 {
            return None;
        }
        let hdr = unsafe { &*(base as *const VideoPoolHeader) };
        hdr.magic.store(VIDEO_POOL_MAGIC, Ordering::Relaxed);
        hdr.version.store(RING_VERSION, Ordering::Relaxed);
        hdr.slot_count.store(slot_count as u32, Ordering::Relaxed);
        hdr.slot_bytes.store(slot_bytes as u32, Ordering::Relaxed);
        hdr.pixel_format
            .store(pixel_format as u32, Ordering::Relaxed);
        hdr.published_seq.store(0, Ordering::Relaxed);
        hdr.consumed_seq.store(0, Ordering::Release);
        for s in 0..slot_count {
            let sh = unsafe { &*(base.add(64 + s * slot_bytes) as *const VideoSlotHeader) };
            sh.seq.store(0, Ordering::Relaxed);
            sh.pts_us.store(0, Ordering::Relaxed);
            sh.width.store(0, Ordering::Relaxed);
            sh.height.store(0, Ordering::Relaxed);
            sh.stride.store(0, Ordering::Relaxed);
            sh.pixel_format
                .store(pixel_format as u32, Ordering::Relaxed);
            sh.data_len.store(0, Ordering::Relaxed);
            sh.seqlock.store(0, Ordering::Release);
        }
        Some(Self {
            base,
            total_len: len,
            slot_count,
            slot_bytes,
            pixel_format,
        })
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
        if hdr.magic.load(Ordering::Acquire) != VIDEO_POOL_MAGIC
            || hdr.version.load(Ordering::Acquire) != RING_VERSION
        {
            return None;
        }
        let slots = hdr.slot_count.load(Ordering::Acquire) as usize;
        let slot_bytes = hdr.slot_bytes.load(Ordering::Acquire) as usize;
        let pixel_format = PixelFmt::from_u32(hdr.pixel_format.load(Ordering::Acquire))?;
        if !(MIN_VIDEO_POOL_SLOTS..=8).contains(&slots)
            || slot_bytes <= 64
            || !slot_bytes.is_multiple_of(64)
        {
            return None;
        }
        if 64usize.checked_add(slot_bytes.checked_mul(slots)?)? > len {
            return None;
        }
        Some(Self {
            base,
            total_len: len,
            slot_count: slots,
            slot_bytes,
            pixel_format,
        })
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

    pub fn slot_count(&self) -> usize {
        self.slot_count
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

    /// Producer (decoder): publish one decoded frame into the next slot with odd/even
    /// seqlock fencing so concurrent readers never observe a torn frame.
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
        let slot_idx = ((next_seq - 1) as usize) % self.slot_count;
        let sh = self.slot_header(slot_idx);

        // Begin seqlock write section (odd).
        let cur_sl = sh.seqlock.load(Ordering::Relaxed);
        let odd = (cur_sl | 1).wrapping_add(if cur_sl & 1 == 1 { 2 } else { 0 });
        sh.seqlock.store(odd, Ordering::Release);
        fence(Ordering::Release);

        unsafe {
            volatile_copy_to(self.slot_payload_ptr(slot_idx), pixels);
        }
        sh.pts_us.store(pts_us, Ordering::Relaxed);
        sh.width.store(width, Ordering::Relaxed);
        sh.height.store(height, Ordering::Relaxed);
        sh.stride.store(stride, Ordering::Relaxed);
        sh.pixel_format
            .store(pixel_format as u32, Ordering::Relaxed);
        sh.data_len.store(pixels.len() as u32, Ordering::Relaxed);
        sh.seq.store(next_seq, Ordering::Relaxed);

        // End seqlock write section (even).
        sh.seqlock.store(odd.wrapping_add(1), Ordering::Release);
        hdr.published_seq.store(next_seq, Ordering::Release);
        Some(next_seq)
    }

    /// Producer: whether a slot is free, so that publishing replaces no frame
    /// the consumer has not read.
    pub fn has_room(&self) -> bool {
        let hdr = self.header();
        let published = hdr.published_seq.load(Ordering::Relaxed);
        let consumed = hdr.consumed_seq.load(Ordering::Acquire);
        published.saturating_sub(consumed) < self.slot_count as u64
    }

    /// Producer, while the consumer does not read: forget what it has not read.
    pub fn discard_unread(&self) {
        let hdr = self.header();
        hdr.consumed_seq
            .store(hdr.published_seq.load(Ordering::Relaxed), Ordering::Release);
    }

    /// Consumer: presentation time of the next frame, without taking it.
    pub fn next_pts_us(&self) -> Option<u64> {
        let seq = self.next_seq()?;
        Some(
            self.slot_header(self.slot_of(seq))
                .pts_us
                .load(Ordering::Acquire),
        )
    }

    fn next_seq(&self) -> Option<u64> {
        let hdr = self.header();
        let consumed = hdr.consumed_seq.load(Ordering::Relaxed);
        (hdr.published_seq.load(Ordering::Acquire) > consumed).then(|| consumed.wrapping_add(1))
    }

    fn slot_of(&self, seq: u64) -> usize {
        (seq.wrapping_sub(1) % self.slot_count as u64) as usize
    }

    /// Consumer: take the next frame, its pixels into `dst`, and free its slot.
    /// `None` if there is none, or if the producer did not keep to the pool's
    /// rules and the frame cannot be read; its slot is free then as well.
    pub fn take_next(&self, dst: &mut Vec<u8>) -> Option<VideoFrameMeta> {
        let seq = self.next_seq()?;
        let slot_idx = self.slot_of(seq);
        let sh = self.slot_header(slot_idx);
        let before = sh.seqlock.load(Ordering::Acquire);
        let data_len = (sh.data_len.load(Ordering::Acquire) as usize).min(self.max_payload_bytes());
        let pixel_format = PixelFmt::from_u32(sh.pixel_format.load(Ordering::Acquire));
        let (width, height) = (
            sh.width.load(Ordering::Acquire),
            sh.height.load(Ordering::Acquire),
        );
        let (pts_us, stride) = (
            sh.pts_us.load(Ordering::Acquire),
            sh.stride.load(Ordering::Acquire),
        );
        dst.resize(data_len, 0);
        unsafe {
            volatile_copy_from(dst, self.slot_payload_ptr(slot_idx));
        }
        fence(Ordering::Acquire);
        let whole = before & 1 == 0 && sh.seqlock.load(Ordering::Acquire) == before;
        self.header().consumed_seq.store(seq, Ordering::Release);
        let pixel_format = pixel_format?;
        // What the sizes say has to be there.
        let fits = pixel_format.frame_bytes(width, height) == Some(data_len);
        (whole && fits).then_some(VideoFrameMeta {
            seq,
            pts_us,
            width,
            height,
            stride,
            pixel_format,
            data_len,
        })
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
    /// The presentation time frame 0 of the ring would have had, in
    /// microseconds and possibly before 0: one number, so that the time of
    /// any frame follows from its place.
    pub origin_us: AtomicI64,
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
        hdr.sample_rate_hz
            .store(OUTPUT_SAMPLE_RATE_HZ, Ordering::Relaxed);
        hdr.channels.store(OUTPUT_CHANNELS, Ordering::Relaxed);
        hdr.capacity_frames
            .store(capacity_frames as u32, Ordering::Relaxed);
        hdr.write_frame.store(0, Ordering::Relaxed);
        hdr.read_frame.store(0, Ordering::Relaxed);
        hdr.origin_us.store(0, Ordering::Release);
        Some(Self {
            base,
            capacity_frames,
        })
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
        if hdr.magic.load(Ordering::Acquire) != AUDIO_RING_MAGIC
            || hdr.version.load(Ordering::Acquire) != RING_VERSION
        {
            return None;
        }
        let cap = hdr.capacity_frames.load(Ordering::Acquire) as usize;
        if cap == 0 || cap.checked_mul(Self::FRAME_BYTES)? > len - 64 {
            return None;
        }
        Some(Self {
            base,
            capacity_frames: cap,
        })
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

    pub fn writable_frames(&self) -> usize {
        self.capacity_frames.saturating_sub(self.readable_frames())
    }

    fn frames_to_us(frames: u64) -> i64 {
        (u128::from(frames) * 1_000_000 / u128::from(OUTPUT_SAMPLE_RATE_HZ)) as i64
    }

    /// Consumer: presentation time of the next frame it reads.
    pub fn next_pts_us(&self) -> i64 {
        let hdr = self.header();
        let read = hdr.read_frame.load(Ordering::Relaxed);
        hdr.origin_us
            .load(Ordering::Acquire)
            .saturating_add(Self::frames_to_us(read))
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
        let bytes = unsafe {
            core::slice::from_raw_parts(src.as_ptr() as *const u8, n * Self::FRAME_BYTES)
        };
        let off = ((w as usize) % self.capacity_frames) * Self::FRAME_BYTES;
        let cap_bytes = self.capacity_frames * Self::FRAME_BYTES;
        let first = bytes.len().min(cap_bytes - off);
        unsafe {
            volatile_copy_to(self.base.add(64 + off), &bytes[..first]);
            if bytes.len() > first {
                volatile_copy_to(self.base.add(64), &bytes[first..]);
            }
        }
        hdr.origin_us.store(
            (pts_us as i64).saturating_sub(Self::frames_to_us(w)),
            Ordering::Relaxed,
        );
        hdr.write_frame
            .store(w.wrapping_add(n as u64), Ordering::Release);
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
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * Self::FRAME_BYTES)
        };
        let off = ((r as usize) % self.capacity_frames) * Self::FRAME_BYTES;
        let cap_bytes = self.capacity_frames * Self::FRAME_BYTES;
        let first = bytes.len().min(cap_bytes - off);
        unsafe {
            volatile_copy_from(&mut bytes[..first], self.base.add(64 + off));
            if bytes.len() > first {
                volatile_copy_from(&mut bytes[first..], self.base.add(64));
            }
        }
        hdr.read_frame
            .store(r.wrapping_add(n as u64), Ordering::Release);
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

/// Convert 8-bit planar YUV (`I400`/`I420`/`I422`/`I444`) with exact
/// `ColorMatrix` (`BT.601`/`BT.709`/`BT.2020`) and `ColorRange` (`Limited`/`Full`)
/// to packed `BGRA8888`.
#[allow(clippy::too_many_arguments)]
pub fn yuv_to_bgra8888(
    y: &[u8],
    y_stride: usize,
    u: &[u8],
    u_stride: usize,
    v: &[u8],
    v_stride: usize,
    width: usize,
    height: usize,
    layout: ChromaLayout,
    matrix: ColorMatrix,
    range: ColorRange,
    out: &mut Vec<u8>,
) {
    out.resize(width * height * 4, 0);
    // Fixed-point Q8 coefficients (scaled by 256):
    // R = (cy*Y' + crv*V' + 128) >> 8
    // G = (cy*Y' - cgu*U' - cgv*V' + 128) >> 8
    // B = (cy*Y' + cbu*U' + 128) >> 8
    let (y_off, cy, crv, cgu, cgv, cbu): (i32, i32, i32, i32, i32, i32) = match (matrix, range) {
        // BT.601 limited: Y' = Y-16, Kr=0.299, Kb=0.114
        (ColorMatrix::Bt601, ColorRange::Limited) => (16, 298, 409, 100, 208, 516),
        // BT.601 full: Y' = Y
        (ColorMatrix::Bt601, ColorRange::Full) => (0, 256, 359, 88, 183, 454),
        // BT.709 limited: Kr=0.2126, Kb=0.0722
        (ColorMatrix::Bt709, ColorRange::Limited) => (16, 298, 459, 55, 136, 541),
        // BT.709 full
        (ColorMatrix::Bt709, ColorRange::Full) => (0, 256, 403, 48, 120, 475),
        // BT.2020 limited: Kr=0.2627, Kb=0.0593
        (ColorMatrix::Bt2020, ColorRange::Limited) => (16, 298, 430, 48, 167, 548),
        // BT.2020 full
        (ColorMatrix::Bt2020, ColorRange::Full) => (0, 256, 377, 42, 146, 481),
    };

    for row in 0..height {
        let y_row = &y[row * y_stride..row * y_stride + width];
        let dst_row = &mut out[row * width * 4..(row + 1) * width * 4];
        match layout {
            ChromaLayout::I400 => {
                for (luma, pixel) in y_row.iter().zip(dst_row.as_chunks_mut().0) {
                    let yv = (i32::from(*luma) - y_off).max(0);
                    let gray = ((cy * yv + 128) >> 8).clamp(0, 255) as u8;
                    *pixel = [gray, gray, gray, 255];
                }
            }
            ChromaLayout::I420 | ChromaLayout::I422 | ChromaLayout::I444 => {
                let uv_row = match layout {
                    ChromaLayout::I420 => row / 2,
                    ChromaLayout::I422 | ChromaLayout::I444 => row,
                    ChromaLayout::I400 => 0,
                };
                let x_shift = match layout {
                    ChromaLayout::I420 | ChromaLayout::I422 => 1usize,
                    ChromaLayout::I444 | ChromaLayout::I400 => 0usize,
                };
                let u_line = &u[uv_row * u_stride..];
                let v_line = &v[uv_row * v_stride..];
                for (col, (luma, pixel)) in y_row.iter().zip(dst_row.as_chunks_mut().0).enumerate()
                {
                    let yv = (i32::from(*luma) - y_off).max(0);
                    let cidx = col >> x_shift;
                    let uv = i32::from(u_line[cidx]) - 128;
                    let vv = i32::from(v_line[cidx]) - 128;
                    let c = cy * yv;
                    let r = ((c + crv * vv + 128) >> 8).clamp(0, 255) as u8;
                    let g = ((c - cgu * uv - cgv * vv + 128) >> 8).clamp(0, 255) as u8;
                    let b = ((c + cbu * uv + 128) >> 8).clamp(0, 255) as u8;
                    *pixel = [b, g, r, 255];
                }
            }
        }
    }
}

/// Convert 8-bit planar YUV (`I400`/`I420`/`I422`/`I444`) to packed `NV12`
/// (Y plane + 4:2:0 interleaved UV plane).
#[allow(clippy::too_many_arguments)]
pub fn yuv_to_nv12(
    y: &[u8],
    y_stride: usize,
    u: &[u8],
    u_stride: usize,
    v: &[u8],
    v_stride: usize,
    width: usize,
    height: usize,
    layout: ChromaLayout,
    out: &mut Vec<u8>,
) {
    let uv_h = height.div_ceil(2);
    let uv_w = width.next_multiple_of(2);
    out.resize(width * height + uv_w * uv_h, 0);
    for row in 0..height {
        out[row * width..(row + 1) * width]
            .copy_from_slice(&y[row * y_stride..row * y_stride + width]);
    }
    let uv_base = width * height;
    match layout {
        ChromaLayout::I400 => {
            out[uv_base..].fill(128);
        }
        ChromaLayout::I420 => {
            for row in 0..uv_h {
                let u_line = &u[row * u_stride..];
                let v_line = &v[row * v_stride..];
                let dst = &mut out[uv_base + row * uv_w..uv_base + (row + 1) * uv_w];
                for col in 0..(uv_w / 2) {
                    let c = col
                        .min(u_line.len().saturating_sub(1))
                        .min(v_line.len().saturating_sub(1));
                    dst[col * 2] = u_line[c];
                    dst[col * 2 + 1] = v_line[c];
                }
            }
        }
        ChromaLayout::I422 => {
            for row in 0..uv_h {
                let r0 = (row * 2).min(height.saturating_sub(1));
                let r1 = (row * 2 + 1).min(height.saturating_sub(1));
                let u0 = &u[r0 * u_stride..];
                let u1 = &u[r1 * u_stride..];
                let v0 = &v[r0 * v_stride..];
                let v1 = &v[r1 * v_stride..];
                let dst = &mut out[uv_base + row * uv_w..uv_base + (row + 1) * uv_w];
                for col in 0..(uv_w / 2) {
                    let c = col.min(u0.len().saturating_sub(1));
                    dst[col * 2] = ((u16::from(u0[c]) + u16::from(u1[c])) / 2) as u8;
                    dst[col * 2 + 1] = ((u16::from(v0[c]) + u16::from(v1[c])) / 2) as u8;
                }
            }
        }
        ChromaLayout::I444 => {
            for row in 0..uv_h {
                let r0 = (row * 2).min(height.saturating_sub(1));
                let r1 = (row * 2 + 1).min(height.saturating_sub(1));
                let u0 = &u[r0 * u_stride..];
                let u1 = &u[r1 * u_stride..];
                let v0 = &v[r0 * v_stride..];
                let v1 = &v[r1 * v_stride..];
                let dst = &mut out[uv_base + row * uv_w..uv_base + (row + 1) * uv_w];
                for col in 0..(uv_w / 2) {
                    let c0 = (col * 2).min(width.saturating_sub(1));
                    let c1 = (col * 2 + 1).min(width.saturating_sub(1));
                    dst[col * 2] = ((u16::from(u0[c0])
                        + u16::from(u0[c1])
                        + u16::from(u1[c0])
                        + u16::from(u1[c1]))
                        / 4) as u8;
                    dst[col * 2 + 1] = ((u16::from(v0[c0])
                        + u16::from(v0[c1])
                        + u16::from(v1[c0])
                        + u16::from(v1[c1]))
                        / 4) as u8;
                }
            }
        }
    }
}

/// Convert 8-bit planar YUV420 (`y`, `u`, `v`) to packed `BGRA8888` (BT.709 limited-range).
#[allow(clippy::too_many_arguments)]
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
    yuv_to_bgra8888(
        y,
        y_stride,
        u,
        u_stride,
        v,
        v_stride,
        width,
        height,
        ChromaLayout::I420,
        ColorMatrix::Bt709,
        ColorRange::Limited,
        out,
    );
}

/// Convert 8-bit planar YUV420 (`y`, `u`, `v`) to packed `NV12` (Y plane + interleaved UV).
#[allow(clippy::too_many_arguments)]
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
    yuv_to_nv12(
        y,
        y_stride,
        u,
        u_stride,
        v,
        v_stride,
        width,
        height,
        ChromaLayout::I420,
        out,
    );
}

/// Convert packed `BGRA8888` frame (e.g. from `Screencast` or `Camera`) into 8-bit
/// planar I420 (BT.709 limited-range) suitable for VP8/VP9/H.264 WebRTC encoders.
pub fn bgra8888_to_i420(bgra: &[u8], width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![0u8; width * height];
    let uv_w = width.div_ceil(2);
    let uv_h = height.div_ceil(2);
    let mut u = vec![128u8; uv_w * uv_h];
    let mut v = vec![128u8; uv_w * uv_h];

    for row in 0..height {
        for col in 0..width {
            let o = (row * width + col) * 4;
            let b = i32::from(bgra[o]);
            let g = i32::from(bgra[o + 1]);
            let r = i32::from(bgra[o + 2]);
            // BT.709 limited-range Y = 16 + (47*R + 157*G + 16*B) >> 8
            y[row * width + col] =
                (16 + ((47 * r + 157 * g + 16 * b + 128) >> 8)).clamp(16, 235) as u8;
        }
    }
    for ur in 0..uv_h {
        let r0 = (ur * 2).min(height.saturating_sub(1));
        let r1 = (ur * 2 + 1).min(height.saturating_sub(1));
        for uc in 0..uv_w {
            let c0 = (uc * 2).min(width.saturating_sub(1));
            let c1 = (uc * 2 + 1).min(width.saturating_sub(1));
            let mut rs = 0i32;
            let mut gs = 0i32;
            let mut bs = 0i32;
            for (r, c) in [(r0, c0), (r0, c1), (r1, c0), (r1, c1)] {
                let o = (r * width + c) * 4;
                bs += i32::from(bgra[o]);
                gs += i32::from(bgra[o + 1]);
                rs += i32::from(bgra[o + 2]);
            }
            let r = rs / 4;
            let g = gs / 4;
            let b = bs / 4;
            // BT.709 limited-range U/V
            u[ur * uv_w + uc] =
                (128 + ((-26 * r - 87 * g + 112 * b + 128) >> 8)).clamp(16, 240) as u8;
            v[ur * uv_w + uc] =
                (128 + ((112 * r - 102 * g - 10 * b + 128) >> 8)).clamp(16, 240) as u8;
        }
    }
    (y, u, v)
}

/// Normalize arbitrary multi-channel `f32` frame (`1..=8` channels) to stereo `(L, R)`
/// with guaranteed unity-sum ITU-R BS.775 downmix weights (zero clipping on 5.1/7.1).
#[inline]
pub fn downmix_frame_to_stereo(frame: &[f32]) -> (f32, f32) {
    match frame.len() {
        0 => (0.0, 0.0),
        1 => (frame[0], frame[0]),
        2 => (frame[0], frame[1]),
        3 => {
            // L, R, C: 1 + 0.7071 = 1.7071 -> norm: 0.5858, 0.4142
            let c = frame[2] * 0.4142;
            (frame[0] * 0.5858 + c, frame[1] * 0.5858 + c)
        }
        4 => {
            // Quad: L, R, Ls, Rs -> norm: 0.5858, 0.4142
            (
                frame[0] * 0.5858 + frame[2] * 0.4142,
                frame[1] * 0.5858 + frame[3] * 0.4142,
            )
        }
        6 => {
            // 5.1: L, R, C, LFE, Ls, Rs -> weights (1.0, 0.7071, 0.7071) / 2.4142 = (0.4142, 0.2929, 0.2929)
            let c = frame[2] * 0.2929;
            (
                frame[0] * 0.4142 + c + frame[4] * 0.2929,
                frame[1] * 0.4142 + c + frame[5] * 0.2929,
            )
        }
        8 => {
            // 7.1: L, R, C, LFE, BL, BR, SL, SR -> (1.0, 0.7071, 0.7071, 0.7071) / 3.1213 = (0.3204, 0.2265, 0.2265, 0.2265)
            let c = frame[2] * 0.2265;
            (
                frame[0] * 0.3204 + c + frame[4] * 0.2265 + frame[6] * 0.2265,
                frame[1] * 0.3204 + c + frame[5] * 0.2265 + frame[7] * 0.2265,
            )
        }
        n => {
            let mut l = 0.0f32;
            let mut r = 0.0f32;
            let mut lc = 0usize;
            let mut rc = 0usize;
            for (i, &s) in frame.iter().enumerate().take(n) {
                if i % 2 == 0 {
                    l += s;
                    lc += 1;
                } else {
                    r += s;
                    rc += 1;
                }
            }
            (
                if lc > 0 { l / lc as f32 } else { 0.0 },
                if rc > 0 { r / rc as f32 } else { 0.0 },
            )
        }
    }
}

/// Phase-continuous 4-tap Catmull-Rom + anti-alias low-pass audio resampler converting
/// arbitrary channel/rate interleaved `f32` PCM streams into `48_000 Hz` stereo `i16`.
#[derive(Clone, Debug)]
pub struct AudioResampler {
    src_rate_hz: u32,
    dst_rate_hz: u32,
    phase: f64,
    hist: [(f32, f32); 4],
    lp: (f32, f32),
    seeded: bool,
}

impl Default for AudioResampler {
    fn default() -> Self {
        Self::new(OUTPUT_SAMPLE_RATE_HZ)
    }
}

impl AudioResampler {
    pub fn new(src_rate_hz: u32) -> Self {
        Self::to_rate(src_rate_hz, OUTPUT_SAMPLE_RATE_HZ)
    }

    /// One whose output has another rate than `48_000 Hz`.
    pub fn to_rate(src_rate_hz: u32, dst_rate_hz: u32) -> Self {
        Self {
            src_rate_hz: src_rate_hz.max(1),
            dst_rate_hz: dst_rate_hz.max(1),
            phase: 0.0,
            hist: [(0.0, 0.0); 4],
            lp: (0.0, 0.0),
            seeded: false,
        }
    }

    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.hist = [(0.0, 0.0); 4];
        self.lp = (0.0, 0.0);
        self.seeded = false;
    }

    #[inline]
    fn to_i16(s: f32) -> i16 {
        let clamped = if s.is_nan() { 0.0 } else { s.clamp(-1.0, 1.0) };
        (clamped * 32767.0) as i16
    }

    fn push_stereo(&mut self, lr: (f32, f32), alpha: f32) {
        if !self.seeded {
            self.hist = [lr; 4];
            self.lp = lr;
            self.seeded = true;
            return;
        }
        self.hist[0] = self.hist[1];
        self.hist[1] = self.hist[2];
        self.hist[2] = self.hist[3];
        if alpha >= 1.0 {
            self.hist[3] = lr;
        } else {
            self.lp.0 += (lr.0 - self.lp.0) * alpha;
            self.lp.1 += (lr.1 - self.lp.1) * alpha;
            self.hist[3] = self.lp;
        }
    }

    /// Resample one packet of `interleaved_f32` (`src_rate_hz`, `src_channels`) into
    /// the output's rate as stereo interleaved `i16` while maintaining continuous phase across packets.
    pub fn process(
        &mut self,
        interleaved_f32: &[f32],
        src_rate_hz: u32,
        src_channels: usize,
        out: &mut Vec<i16>,
    ) {
        out.clear();
        if src_rate_hz == 0 || src_channels == 0 || interleaved_f32.len() < src_channels {
            return;
        }
        if self.src_rate_hz != src_rate_hz {
            self.src_rate_hz = src_rate_hz;
            self.reset();
        }
        let src_frames = interleaved_f32.len() / src_channels;

        if src_rate_hz == self.dst_rate_hz {
            out.reserve(src_frames * 2);
            for f in 0..src_frames {
                let (l, r) = downmix_frame_to_stereo(
                    &interleaved_f32[f * src_channels..(f + 1) * src_channels],
                );
                out.push(Self::to_i16(l));
                out.push(Self::to_i16(r));
            }
            return;
        }

        let step = src_rate_hz as f64 / self.dst_rate_hz as f64;
        let alpha = if src_rate_hz > self.dst_rate_hz {
            (self.dst_rate_hz as f32 / src_rate_hz as f32 * 0.85).clamp(0.05, 0.95)
        } else {
            1.0
        };
        let est_out = ((src_frames as f64 / step) as usize).saturating_add(4);
        out.reserve(est_out * 2);

        let mut idx = 0usize;
        if !self.seeded {
            let first = downmix_frame_to_stereo(&interleaved_f32[0..src_channels]);
            self.push_stereo(first, alpha);
            idx = 1;
            if idx < src_frames {
                let second = downmix_frame_to_stereo(
                    &interleaved_f32[idx * src_channels..(idx + 1) * src_channels],
                );
                self.push_stereo(second, alpha);
                idx += 1;
            }
        }

        loop {
            while self.phase >= 1.0 {
                if idx >= src_frames {
                    return;
                }
                let lr = downmix_frame_to_stereo(
                    &interleaved_f32[idx * src_channels..(idx + 1) * src_channels],
                );
                self.push_stereo(lr, alpha);
                idx += 1;
                self.phase -= 1.0;
            }
            let t = self.phase as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let eval = |y0: f32, y1: f32, y2: f32, y3: f32| -> f32 {
                0.5 * ((2.0 * y1)
                    + (-y0 + y2) * t
                    + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
                    + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3)
            };
            let l = eval(
                self.hist[0].0,
                self.hist[1].0,
                self.hist[2].0,
                self.hist[3].0,
            );
            let r = eval(
                self.hist[0].1,
                self.hist[1].1,
                self.hist[2].1,
                self.hist[3].1,
            );
            out.push(Self::to_i16(l));
            out.push(Self::to_i16(r));
            self.phase += step;
        }
    }
}

/// Stateless one-shot helper for single-buffer resampling + normalized downmix to 48 kHz stereo `i16`.
pub fn resample_to_48k_stereo_i16(
    interleaved_f32: &[f32],
    src_rate_hz: u32,
    src_channels: usize,
    out: &mut Vec<i16>,
) {
    let mut r = AudioResampler::new(src_rate_hz);
    r.process(interleaved_f32, src_rate_hz, src_channels, out);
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
    fn video_pool_seqlock_dynamic_sizing_and_color_matrices() {
        // Dynamic sizing helpers cover 720p, 1080p, and 4K UHD.
        assert!(VideoPool::required_frame_bits(PixelFmt::Bgra8888, 1280, 720).unwrap() >= 24);
        assert!(VideoPool::required_frame_bits(PixelFmt::Bgra8888, 1920, 1080).unwrap() >= 25);
        assert!(VideoPool::required_frame_bits(PixelFmt::Bgra8888, 3840, 2160).unwrap() >= 27);

        let mut backing = Box::new(AlignedBuf([0u8; 65536]));
        let pool =
            unsafe { VideoPool::init(backing.0.as_mut_ptr(), 65536, PixelFmt::Bgra8888).unwrap() };

        let y = [149u8; 16];
        let u = [43u8; 4];
        let v = [21u8; 4];
        let mut bgra709 = Vec::new();
        yuv_to_bgra8888(
            &y,
            4,
            &u,
            2,
            &v,
            2,
            4,
            4,
            ChromaLayout::I420,
            ColorMatrix::Bt709,
            ColorRange::Limited,
            &mut bgra709,
        );
        assert_eq!(bgra709.len(), 64);
        assert!(bgra709[1] > 200 && bgra709[0] < 30 && bgra709[2] < 30 && bgra709[3] == 255);

        // Full-range Y=255 -> pure white (255,255,255,255).
        let mut white = Vec::new();
        yuv_to_bgra8888(
            &[255u8; 4],
            2,
            &[128u8; 4],
            2,
            &[128u8; 4],
            2,
            2,
            2,
            ChromaLayout::I444,
            ColorMatrix::Bt2020,
            ColorRange::Full,
            &mut white,
        );
        assert_eq!(&white[0..4], &[255, 255, 255, 255]);

        let seq = pool
            .publish_frame(12345, 4, 4, 16, PixelFmt::Bgra8888, &bgra709)
            .unwrap();
        assert_eq!(seq, 1);
        let mut read_back = Vec::new();
        assert_eq!(pool.next_pts_us(), Some(12345));
        let meta = pool.take_next(&mut read_back).unwrap();
        assert_eq!((meta.seq, meta.pts_us), (1, 12345));
        assert_eq!(read_back, bgra709);
        assert!(pool.take_next(&mut read_back).is_none());

        // Frames are a queue: each is read once, in order, and none replaced
        // while there is no room.
        for pts in 0..pool.slot_count() as u64 {
            assert!(pool.has_room());
            pool.publish_frame(pts, 4, 4, 16, PixelFmt::Bgra8888, &bgra709);
        }
        assert!(!pool.has_room());
        assert_eq!(pool.take_next(&mut read_back).unwrap().pts_us, 0);
        assert!(pool.has_room());
        pool.discard_unread();
        assert_eq!(pool.next_pts_us(), None);
        // A frame that says it is larger than what it brings is not given out.
        pool.publish_frame(9, 400, 400, 1600, PixelFmt::Bgra8888, &bgra709);
        assert!(pool.take_next(&mut read_back).is_none());
        assert!(pool.has_room() && pool.next_pts_us().is_none());

        let mut nv12 = Vec::new();
        yuv420p8_to_nv12(&y, 4, &u, 2, &v, 2, 4, 4, &mut nv12);
        assert_eq!(nv12.len(), 24);
        assert_eq!(&nv12[..16], &y);
        assert_eq!(&nv12[16..], &[43, 21, 43, 21, 43, 21, 43, 21]);
    }

    #[test]
    fn audio_resampler_phase_continuity_and_normalized_surround_downmix() {
        // 5.1 & 7.1 full-scale input must stay within [-1.0, 1.0] (unity normalized).
        let (l51, r51) = downmix_frame_to_stereo(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert!((l51 - 1.0).abs() < 0.01 && (r51 - 1.0).abs() < 0.01);
        let (l71, r71) = downmix_frame_to_stereo(&[1.0; 8]);
        assert!((l71 - 1.0).abs() < 0.01 && (r71 - 1.0).abs() < 0.01);

        // Stateful phase-continuous resampling across chunk boundaries preserves DC smoothly.
        let mut r = AudioResampler::new(44_100);
        let dc = vec![0.5f32; 441];
        let mut out1 = Vec::new();
        let mut out2 = Vec::new();
        r.process(&dc, 44_100, 1, &mut out1);
        r.process(&dc, 44_100, 1, &mut out2);
        assert!(out1.len() >= 940 && out2.len() >= 940);
        assert!(out1.iter().all(|&s| (s - 16_383).abs() <= 2));
        assert!(out2.iter().all(|&s| (s - 16_383).abs() <= 2));
    }
}
