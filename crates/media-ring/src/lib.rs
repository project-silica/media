mod stretch;
pub use stretch::TimeStretch;

use core::sync::atomic::{Ordering, fence};
pub use silica_native::Mmio;

pub const MAX_VIDEO_WIDTH: u32 = 3840;
pub const MAX_VIDEO_HEIGHT: u32 = 2160;
pub const OUTPUT_SAMPLE_RATE_HZ: u32 = 48_000;
pub const OUTPUT_CHANNELS: u32 = 2;
pub const MIN_RING_BYTES: usize = 64 * 1024;
pub const VIDEO_POOL_SLOTS: usize = 3;
pub const MIN_VIDEO_POOL_SLOTS: usize = 2;
pub const MAX_VIDEO_POOL_SLOTS: usize = 8;
const MIN_VIDEO_POOL_BYTES: usize = 4096;

const BITSTREAM_MAGIC: u32 = u32::from_le_bytes(*b"SMBS");
const VIDEO_POOL_MAGIC: u32 = u32::from_le_bytes(*b"SMVP");
const AUDIO_RING_MAGIC: u32 = u32::from_le_bytes(*b"SMAR");
const RING_VERSION: u32 = 1;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromaLayout {
    I400,
    I420,
    I422,
    I444,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMatrix {
    Bt601,
    Bt709,
    Bt2020,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorRange {
    Limited,
    Full,
}

const HEADER_BYTES: usize = 64;
const ALIGN: usize = 64;

pub const UNKNOWN_LENGTH: u64 = u64::MAX;

mod bitstream {
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 4;
    pub const CAPACITY: usize = 8;
    pub const EOS: usize = 12;
    pub const WRITE_POS: usize = 16;
    pub const READ_POS: usize = 24;
    pub const GENERATION: usize = 32;
    pub const WANT_OFFSET: usize = 40;
    pub const ASKED: usize = 48;
    pub const INPUT_LEN: usize = 56;
}

fn holds(region: &Mmio, least: usize) -> bool {
    region.len() >= least && region.addr() != 0 && region.addr().is_multiple_of(ALIGN)
}

fn split(at: u64, capacity: usize, n: usize) -> (usize, usize) {
    let start = (at % capacity as u64) as usize;
    (start, n.min(capacity - start))
}

#[cfg(not(target_os = "silica"))]
#[doc(hidden)]
pub fn test_region(len: usize) -> Mmio {
    let all = Mmio::test_region(len + ALIGN);
    let start = all.addr().wrapping_neg() % ALIGN;
    all.part(start, len).unwrap_or(all)
}

pub struct BitstreamRing {
    region: Mmio,
    capacity: usize,
}

impl BitstreamRing {
    pub fn init(region: Mmio) -> Option<Self> {
        use bitstream::*;
        if !holds(&region, MIN_RING_BYTES) {
            return None;
        }
        let capacity = (region.len() - HEADER_BYTES).min(u32::MAX as usize);
        region.write32(MAGIC, BITSTREAM_MAGIC);
        region.write32(VERSION, RING_VERSION);
        region.write32(CAPACITY, capacity as u32);
        region.write32(EOS, 0);
        for word in [WRITE_POS, READ_POS, WANT_OFFSET, ASKED] {
            region.write64(word, 0);
        }
        region.write64(INPUT_LEN, UNKNOWN_LENGTH);
        region.store_release64(GENERATION, 0);
        Some(Self { region, capacity })
    }

    pub fn attach(region: Mmio) -> Option<Self> {
        use bitstream::*;
        if !holds(&region, MIN_RING_BYTES)
            || region.load_acquire32(MAGIC) != BITSTREAM_MAGIC
            || region.load_acquire32(VERSION) != RING_VERSION
        {
            return None;
        }
        let capacity = region.load_acquire32(CAPACITY) as usize;
        let fits = capacity != 0 && capacity <= region.len() - HEADER_BYTES;
        fits.then_some(Self { region, capacity })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn total_len(&self) -> usize {
        self.region.len()
    }

    fn between(&self, written: u64, read: u64) -> usize {
        written.saturating_sub(read).min(self.capacity as u64) as usize
    }

    pub fn readable(&self) -> usize {
        let written = self.region.load_acquire64(bitstream::WRITE_POS);
        let read = self.region.load_acquire64(bitstream::READ_POS);
        self.between(written, read)
    }

    pub fn writable(&self) -> usize {
        self.capacity.saturating_sub(self.readable())
    }

    pub fn write(&self, src: &[u8]) -> usize {
        let written = self.region.read64(bitstream::WRITE_POS);
        let read = self.region.load_acquire64(bitstream::READ_POS);
        let n = src.len().min(self.capacity - self.between(written, read));
        if n == 0 {
            return 0;
        }
        let (start, first) = split(written, self.capacity, n);
        self.region.write_bytes(HEADER_BYTES + start, &src[..first]);
        self.region.write_bytes(HEADER_BYTES, &src[first..n]);
        self.region
            .store_release64(bitstream::WRITE_POS, written.wrapping_add(n as u64));
        n
    }

    pub fn set_eos(&self, eos: bool) {
        self.region.store_release32(bitstream::EOS, u32::from(eos));
    }

    pub fn is_eos(&self) -> bool {
        self.answered() && self.region.load_acquire32(bitstream::EOS) != 0
    }

    pub fn read(&self, dst: &mut [u8]) -> usize {
        if !self.answered() {
            return 0;
        }
        let written = self.region.load_acquire64(bitstream::WRITE_POS);
        let read = self.region.read64(bitstream::READ_POS);
        let n = dst.len().min(self.between(written, read));
        if n == 0 {
            return 0;
        }
        let (start, first) = split(read, self.capacity, n);
        self.region
            .read_bytes(HEADER_BYTES + start, &mut dst[..first]);
        self.region.read_bytes(HEADER_BYTES, &mut dst[first..n]);
        self.region
            .store_release64(bitstream::READ_POS, read.wrapping_add(n as u64));
        n
    }

    pub fn ask(&self, offset: u64) {
        self.region.store_release64(bitstream::WANT_OFFSET, offset);
        let asked = self.region.read64(bitstream::ASKED);
        self.region
            .store_release64(bitstream::ASKED, asked.wrapping_add(1));
    }

    pub fn asked(&self) -> Option<(u64, u64)> {
        let asked = self.region.load_acquire64(bitstream::ASKED);
        (asked != self.region.read64(bitstream::GENERATION))
            .then(|| (asked, self.region.load_acquire64(bitstream::WANT_OFFSET)))
    }

    pub fn restart(&self, asked: u64) {
        self.region.store_release64(bitstream::WRITE_POS, 0);
        self.region.store_release64(bitstream::READ_POS, 0);
        self.region.store_release32(bitstream::EOS, 0);
        self.region.store_release64(bitstream::GENERATION, asked);
    }

    pub fn answered(&self) -> bool {
        self.region.load_acquire64(bitstream::GENERATION) == self.region.read64(bitstream::ASKED)
    }

    pub fn set_input_len(&self, len: Option<u64>) {
        self.region
            .store_release64(bitstream::INPUT_LEN, len.unwrap_or(UNKNOWN_LENGTH));
    }

    pub fn input_len(&self) -> Option<u64> {
        let len = self.region.load_acquire64(bitstream::INPUT_LEN);
        (len != UNKNOWN_LENGTH).then_some(len)
    }
}

mod pool {
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 4;
    pub const SLOT_COUNT: usize = 8;
    pub const SLOT_BYTES: usize = 12;
    pub const PIXEL_FORMAT: usize = 16;
    pub const PUBLISHED_SEQ: usize = 24;
    pub const CONSUMED_SEQ: usize = 32;
}

mod slot {
    pub const SEQ: usize = 0;
    pub const PTS_US: usize = 8;
    pub const WIDTH: usize = 16;
    pub const HEIGHT: usize = 20;
    pub const STRIDE: usize = 24;
    pub const PIXEL_FORMAT: usize = 28;
    pub const DATA_LEN: usize = 32;
    pub const SEQLOCK: usize = 40;
}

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

pub struct VideoPool {
    region: Mmio,
    slot_count: usize,
    slot_bytes: usize,
    pixel_format: PixelFmt,
}

impl VideoPool {
    pub fn required_bytes(
        pixel_format: PixelFmt,
        max_width: u32,
        max_height: u32,
    ) -> Option<usize> {
        Self::required_bytes_for_slots(pixel_format, max_width, max_height, VIDEO_POOL_SLOTS)
    }

    pub fn required_bytes_for_slots(
        pixel_format: PixelFmt,
        max_width: u32,
        max_height: u32,
        slots: usize,
    ) -> Option<usize> {
        if !(MIN_VIDEO_POOL_SLOTS..=MAX_VIDEO_POOL_SLOTS).contains(&slots) {
            return None;
        }
        let payload = pixel_format.frame_bytes(max_width, max_height)?;
        let slot = HEADER_BYTES.checked_add(payload)?.next_multiple_of(ALIGN);
        HEADER_BYTES.checked_add(slot.checked_mul(slots)?)
    }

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

    pub fn init(region: Mmio, pixel_format: PixelFmt) -> Option<Self> {
        Self::init_with_slots(region, pixel_format, VIDEO_POOL_SLOTS)
    }

    pub fn init_with_slots(
        region: Mmio,
        pixel_format: PixelFmt,
        slot_count: usize,
    ) -> Option<Self> {
        if !holds(&region, MIN_VIDEO_POOL_BYTES)
            || !(MIN_VIDEO_POOL_SLOTS..=MAX_VIDEO_POOL_SLOTS).contains(&slot_count)
        {
            return None;
        }
        let slot_bytes = ((region.len() - HEADER_BYTES) / slot_count).min(u32::MAX as usize);
        let slot_bytes = slot_bytes & !(ALIGN - 1);
        if slot_bytes <= HEADER_BYTES {
            return None;
        }
        let pool = Self {
            region,
            slot_count,
            slot_bytes,
            pixel_format,
        };
        for index in 0..slot_count {
            let at = pool.slot(index);
            region.write64(at + slot::SEQ, 0);
            region.write64(at + slot::PTS_US, 0);
            for word in [slot::WIDTH, slot::HEIGHT, slot::STRIDE, slot::DATA_LEN] {
                region.write32(at + word, 0);
            }
            region.write32(at + slot::PIXEL_FORMAT, pixel_format as u32);
            region.write64(at + slot::SEQLOCK, 0);
        }
        region.write32(pool::MAGIC, VIDEO_POOL_MAGIC);
        region.write32(pool::VERSION, RING_VERSION);
        region.write32(pool::SLOT_COUNT, slot_count as u32);
        region.write32(pool::SLOT_BYTES, slot_bytes as u32);
        region.write32(pool::PIXEL_FORMAT, pixel_format as u32);
        region.write64(pool::PUBLISHED_SEQ, 0);
        region.store_release64(pool::CONSUMED_SEQ, 0);
        Some(pool)
    }

    pub fn attach(region: Mmio) -> Option<Self> {
        if !holds(&region, MIN_VIDEO_POOL_BYTES)
            || region.load_acquire32(pool::MAGIC) != VIDEO_POOL_MAGIC
            || region.load_acquire32(pool::VERSION) != RING_VERSION
        {
            return None;
        }
        let slot_count = region.load_acquire32(pool::SLOT_COUNT) as usize;
        let slot_bytes = region.load_acquire32(pool::SLOT_BYTES) as usize;
        let pixel_format = PixelFmt::from_u32(region.load_acquire32(pool::PIXEL_FORMAT))?;
        if !(MIN_VIDEO_POOL_SLOTS..=MAX_VIDEO_POOL_SLOTS).contains(&slot_count)
            || slot_bytes <= HEADER_BYTES
            || !slot_bytes.is_multiple_of(ALIGN)
            || HEADER_BYTES.checked_add(slot_bytes.checked_mul(slot_count)?)? > region.len()
        {
            return None;
        }
        Some(Self {
            region,
            slot_count,
            slot_bytes,
            pixel_format,
        })
    }

    fn slot(&self, index: usize) -> usize {
        HEADER_BYTES + index * self.slot_bytes
    }

    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    pub fn max_payload_bytes(&self) -> usize {
        self.slot_bytes - HEADER_BYTES
    }

    pub fn pixel_format(&self) -> PixelFmt {
        self.pixel_format
    }

    pub fn total_len(&self) -> usize {
        self.region.len()
    }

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
        let region = &self.region;
        let next_seq = region.read64(pool::PUBLISHED_SEQ).wrapping_add(1);
        let at = self.slot(self.slot_of(next_seq));

        let before = region.read64(at + slot::SEQLOCK);
        let odd = (before | 1).wrapping_add(if before & 1 == 1 { 2 } else { 0 });
        region.store_release64(at + slot::SEQLOCK, odd);
        fence(Ordering::Release);

        region.write_bytes(at + HEADER_BYTES, pixels);
        region.write64(at + slot::PTS_US, pts_us);
        region.write32(at + slot::WIDTH, width);
        region.write32(at + slot::HEIGHT, height);
        region.write32(at + slot::STRIDE, stride);
        region.write32(at + slot::PIXEL_FORMAT, pixel_format as u32);
        region.write32(at + slot::DATA_LEN, pixels.len() as u32);
        region.write64(at + slot::SEQ, next_seq);

        region.store_release64(at + slot::SEQLOCK, odd.wrapping_add(1));
        region.store_release64(pool::PUBLISHED_SEQ, next_seq);
        Some(next_seq)
    }

    pub fn has_room(&self) -> bool {
        let published = self.region.read64(pool::PUBLISHED_SEQ);
        let consumed = self.region.load_acquire64(pool::CONSUMED_SEQ);
        published.saturating_sub(consumed) < self.slot_count as u64
    }

    pub fn discard_unread(&self) {
        let published = self.region.read64(pool::PUBLISHED_SEQ);
        self.region.store_release64(pool::CONSUMED_SEQ, published);
    }

    pub fn next_pts_us(&self) -> Option<u64> {
        let at = self.slot(self.slot_of(self.next_seq()?));
        Some(self.region.load_acquire64(at + slot::PTS_US))
    }

    fn next_seq(&self) -> Option<u64> {
        let consumed = self.region.read64(pool::CONSUMED_SEQ);
        (self.region.load_acquire64(pool::PUBLISHED_SEQ) > consumed)
            .then(|| consumed.wrapping_add(1))
    }

    fn slot_of(&self, seq: u64) -> usize {
        (seq.wrapping_sub(1) % self.slot_count as u64) as usize
    }

    pub fn take_next(&self, dst: &mut Vec<u8>) -> Option<VideoFrameMeta> {
        let region = &self.region;
        let seq = self.next_seq()?;
        let at = self.slot(self.slot_of(seq));
        let before = region.load_acquire64(at + slot::SEQLOCK);
        let data_len = region.read32(at + slot::DATA_LEN) as usize;
        let data_len = data_len.min(self.max_payload_bytes());
        let pixel_format = PixelFmt::from_u32(region.read32(at + slot::PIXEL_FORMAT));
        let (width, height) = (
            region.read32(at + slot::WIDTH),
            region.read32(at + slot::HEIGHT),
        );
        let (pts_us, stride) = (
            region.read64(at + slot::PTS_US),
            region.read32(at + slot::STRIDE),
        );
        dst.resize(data_len, 0);
        region.read_bytes(at + HEADER_BYTES, dst);
        fence(Ordering::Acquire);
        let whole = before & 1 == 0 && region.load_acquire64(at + slot::SEQLOCK) == before;
        region.store_release64(pool::CONSUMED_SEQ, seq);
        let pixel_format = pixel_format?;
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

mod audio {
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 4;
    pub const SAMPLE_RATE_HZ: usize = 8;
    pub const CHANNELS: usize = 12;
    pub const CAPACITY_FRAMES: usize = 16;
    pub const WRITE_FRAME: usize = 24;
    pub const READ_FRAME: usize = 32;
    pub const ORIGIN_US: usize = 40;
}

pub struct AudioRing {
    region: Mmio,
    capacity_frames: usize,
}

impl AudioRing {
    const FRAME_BYTES: usize = 4;

    pub fn init(region: Mmio) -> Option<Self> {
        use audio::*;
        if !holds(&region, MIN_RING_BYTES) {
            return None;
        }
        let capacity_frames = (region.len() - HEADER_BYTES) / Self::FRAME_BYTES;
        let capacity_frames = capacity_frames.min(u32::MAX as usize);
        region.write32(MAGIC, AUDIO_RING_MAGIC);
        region.write32(VERSION, RING_VERSION);
        region.write32(SAMPLE_RATE_HZ, OUTPUT_SAMPLE_RATE_HZ);
        region.write32(CHANNELS, OUTPUT_CHANNELS);
        region.write32(CAPACITY_FRAMES, capacity_frames as u32);
        region.write64(WRITE_FRAME, 0);
        region.write64(READ_FRAME, 0);
        region.store_release64(ORIGIN_US, 0);
        Some(Self {
            region,
            capacity_frames,
        })
    }

    pub fn attach(region: Mmio) -> Option<Self> {
        use audio::*;
        if !holds(&region, MIN_RING_BYTES)
            || region.load_acquire32(MAGIC) != AUDIO_RING_MAGIC
            || region.load_acquire32(VERSION) != RING_VERSION
        {
            return None;
        }
        let capacity_frames = region.load_acquire32(CAPACITY_FRAMES) as usize;
        let bytes = capacity_frames.checked_mul(Self::FRAME_BYTES)?;
        let fits = capacity_frames != 0 && bytes <= region.len() - HEADER_BYTES;
        fits.then_some(Self {
            region,
            capacity_frames,
        })
    }

    fn between(&self, written: u64, read: u64) -> usize {
        written
            .saturating_sub(read)
            .min(self.capacity_frames as u64) as usize
    }

    pub fn readable_frames(&self) -> usize {
        let written = self.region.load_acquire64(audio::WRITE_FRAME);
        let read = self.region.load_acquire64(audio::READ_FRAME);
        self.between(written, read)
    }

    pub fn writable_frames(&self) -> usize {
        self.capacity_frames.saturating_sub(self.readable_frames())
    }

    fn frames_to_us(frames: u64) -> i64 {
        (u128::from(frames) * 1_000_000 / u128::from(OUTPUT_SAMPLE_RATE_HZ)) as i64
    }

    pub fn next_pts_us(&self) -> i64 {
        let read = self.region.read64(audio::READ_FRAME);
        let origin = self.region.load_acquire64(audio::ORIGIN_US) as i64;
        origin.saturating_add(Self::frames_to_us(read))
    }

    fn places(&self, from: u64, n: usize) -> impl Iterator<Item = usize> {
        let (start, first) = split(from, self.capacity_frames, n);
        let frames = (start..start + first).chain(0..n - first);
        frames.map(|frame| HEADER_BYTES + frame * Self::FRAME_BYTES)
    }

    pub fn write_stereo_i16(&self, src: &[i16], pts_us: u64) -> usize {
        let (frames, _) = src.as_chunks::<2>();
        let written = self.region.read64(audio::WRITE_FRAME);
        let read = self.region.load_acquire64(audio::READ_FRAME);
        let free = self.capacity_frames - self.between(written, read);
        let n = frames.len().min(free);
        if n == 0 {
            return 0;
        }
        for (at, [left, right]) in self.places(written, n).zip(frames) {
            let frame = u32::from(*left as u16) | u32::from(*right as u16) << 16;
            self.region.write32(at, frame.to_le());
        }
        let origin = (pts_us as i64).saturating_sub(Self::frames_to_us(written));
        self.region.store_release64(audio::ORIGIN_US, origin as u64);
        self.region
            .store_release64(audio::WRITE_FRAME, written.wrapping_add(n as u64));
        n
    }

    pub fn read_stereo_i16(&self, dst: &mut [i16]) -> usize {
        let (frames, _) = dst.as_chunks_mut::<2>();
        let written = self.region.load_acquire64(audio::WRITE_FRAME);
        let read = self.region.read64(audio::READ_FRAME);
        let n = frames.len().min(self.between(written, read));
        if n == 0 {
            return 0;
        }
        for (at, frame) in self.places(read, n).zip(frames) {
            let both = u32::from_le(self.region.read32(at));
            *frame = [both as i16, (both >> 16) as i16];
        }
        self.region
            .store_release64(audio::READ_FRAME, read.wrapping_add(n as u64));
        n
    }

    pub fn reset(&self) {
        let written = self.region.load_acquire64(audio::WRITE_FRAME);
        self.region.store_release64(audio::READ_FRAME, written);
    }
}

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
    let (y_off, cy, crv, cgu, cgv, cbu): (i32, i32, i32, i32, i32, i32) = match (matrix, range) {
        (ColorMatrix::Bt601, ColorRange::Limited) => (16, 298, 409, 100, 208, 516),
        (ColorMatrix::Bt601, ColorRange::Full) => (0, 256, 359, 88, 183, 454),
        (ColorMatrix::Bt709, ColorRange::Limited) => (16, 298, 459, 55, 136, 541),
        (ColorMatrix::Bt709, ColorRange::Full) => (0, 256, 403, 48, 120, 475),
        (ColorMatrix::Bt2020, ColorRange::Limited) => (16, 298, 430, 48, 167, 548),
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
            u[ur * uv_w + uc] =
                (128 + ((-26 * r - 87 * g + 112 * b + 128) >> 8)).clamp(16, 240) as u8;
            v[ur * uv_w + uc] =
                (128 + ((112 * r - 102 * g - 10 * b + 128) >> 8)).clamp(16, 240) as u8;
        }
    }
    (y, u, v)
}

#[inline]
pub fn downmix_frame_to_stereo(frame: &[f32]) -> (f32, f32) {
    match frame.len() {
        0 => (0.0, 0.0),
        1 => (frame[0], frame[0]),
        2 => (frame[0], frame[1]),
        3 => {
            let c = frame[2] * 0.4142;
            (frame[0] * 0.5858 + c, frame[1] * 0.5858 + c)
        }
        4 => (
            frame[0] * 0.5858 + frame[2] * 0.4142,
            frame[1] * 0.5858 + frame[3] * 0.4142,
        ),
        6 => {
            let c = frame[2] * 0.2929;
            (
                frame[0] * 0.4142 + c + frame[4] * 0.2929,
                frame[1] * 0.4142 + c + frame[5] * 0.2929,
            )
        }
        8 => {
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

    fn until(done: impl Fn() -> bool) {
        while !done() {
            std::thread::yield_now();
        }
    }

    #[test]
    fn bitstream_ring_wraparound_and_eos() {
        let ring = BitstreamRing::init(test_region(65536)).unwrap();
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
        assert!(VideoPool::required_frame_bits(PixelFmt::Bgra8888, 1280, 720).unwrap() >= 24);
        assert!(VideoPool::required_frame_bits(PixelFmt::Bgra8888, 1920, 1080).unwrap() >= 25);
        assert!(VideoPool::required_frame_bits(PixelFmt::Bgra8888, 3840, 2160).unwrap() >= 27);

        let pool = VideoPool::init(test_region(65536), PixelFmt::Bgra8888).unwrap();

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

        for pts in 0..pool.slot_count() as u64 {
            assert!(pool.has_room());
            pool.publish_frame(pts, 4, 4, 16, PixelFmt::Bgra8888, &bgra709);
        }
        assert!(!pool.has_room());
        assert_eq!(pool.take_next(&mut read_back).unwrap().pts_us, 0);
        assert!(pool.has_room());
        pool.discard_unread();
        assert_eq!(pool.next_pts_us(), None);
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
    fn bytes_reach_the_other_side_in_order_and_a_seek_drops_the_old_ones() {
        const LEN: u64 = 150_000;
        let shared = test_region(MIN_RING_BYTES);
        let (ring, theirs) = (
            BitstreamRing::init(shared).unwrap(),
            BitstreamRing::attach(shared).unwrap(),
        );
        let byte_at = |at: u64| (at % 251) as u8;
        let writer = std::thread::spawn(move || {
            let (mut at, mut restarts) = (0, 0);
            while at < LEN || restarts == 0 {
                if let Some((asked, offset)) = ring.asked() {
                    ring.restart(asked);
                    (at, restarts) = (offset, restarts + 1);
                }
                let chunk: Vec<u8> = (at..LEN.min(at + 9_001)).map(byte_at).collect();
                at += ring.write(&chunk) as u64;
                std::thread::yield_now();
            }
            ring.set_eos(true);
        });
        let take = |from: u64, to: u64| {
            let (mut at, mut chunk) = (from, vec![0; 7_001]);
            while at < to {
                let want = chunk.len().min((to - at) as usize);
                let n = theirs.read(&mut chunk[..want]);
                assert!((at..).zip(&chunk[..n]).all(|(at, b)| *b == byte_at(at)));
                at += n as u64;
                std::thread::yield_now();
            }
        };
        take(0, 100_000);
        theirs.ask(60_000);
        assert_eq!(theirs.read(&mut [0; 8]), 0, "nothing of before the seek");
        until(|| theirs.answered());
        take(60_000, LEN);
        writer.join().unwrap();
        assert!(theirs.is_eos() && theirs.readable() == 0);
    }

    #[test]
    fn frames_and_sound_reach_the_other_side_whole() {
        const FRAMES: u64 = 40;
        let (video, sound) = (test_region(65536), test_region(MIN_RING_BYTES));
        let pool = VideoPool::init(video, PixelFmt::Nv12).unwrap();
        let ring = AudioRing::init(sound).unwrap();
        let writer = std::thread::spawn(move || {
            for frame in 1..=FRAMES {
                until(|| pool.has_room());
                let pixels = vec![frame as u8; 96];
                pool.publish_frame(frame * 40_000, 8, 8, 8, PixelFmt::Nv12, &pixels);
                let samples = vec![frame as i16 - 20; 1_920 * 2];
                until(|| ring.writable_frames() >= 1_920);
                let written = ring.write_stereo_i16(&samples, frame * 40_000);
                assert_eq!(written, 1_920);
            }
        });
        let pool = VideoPool::attach(video).unwrap();
        let ring = AudioRing::attach(sound).unwrap();
        let (mut pixels, mut samples) = (Vec::new(), vec![0; 1_920 * 2]);
        for frame in 1..=FRAMES {
            until(|| pool.next_pts_us().is_some());
            let meta = pool.take_next(&mut pixels).unwrap();
            assert_eq!((meta.seq, meta.pts_us), (frame, frame * 40_000));
            assert_eq!(pixels, vec![frame as u8; 96]);
            until(|| ring.readable_frames() >= 1_920);
            assert_eq!(ring.next_pts_us(), frame as i64 * 40_000);
            assert_eq!(ring.read_stereo_i16(&mut samples), 1_920);
            assert!(samples.iter().all(|s| *s == frame as i16 - 20));
        }
        writer.join().unwrap();
    }

    #[test]
    fn a_ring_that_does_not_fit_its_memory_is_refused() {
        assert!(BitstreamRing::init(test_region(MIN_RING_BYTES - 64)).is_none());
        assert!(AudioRing::init(test_region(MIN_RING_BYTES - 64)).is_none());
        assert!(VideoPool::init(test_region(4032), PixelFmt::Nv12).is_none());
        let crooked = test_region(1 << 17).part(32, 1 << 16).unwrap();
        assert!(BitstreamRing::init(crooked).is_none());
        let shared = test_region(MIN_RING_BYTES);
        assert!(BitstreamRing::attach(shared).is_none(), "nobody made one");
        BitstreamRing::init(shared).unwrap();
        for capacity in [0, MIN_RING_BYTES as u32 - 63, u32::MAX] {
            shared.write32(bitstream::CAPACITY, capacity);
            assert!(BitstreamRing::attach(shared).is_none(), "{capacity} bytes");
        }
        AudioRing::init(shared).unwrap();
        assert!(BitstreamRing::attach(shared).is_none(), "another ring");
        for frames in [0, (MIN_RING_BYTES as u32 - 64) / 4 + 1, u32::MAX] {
            shared.write32(audio::CAPACITY_FRAMES, frames);
            assert!(AudioRing::attach(shared).is_none(), "{frames} frames");
        }
        VideoPool::init(shared, PixelFmt::Nv12).unwrap();
        for (word, lie) in [
            (pool::SLOT_COUNT, 1),
            (pool::SLOT_COUNT, 9),
            (pool::SLOT_BYTES, 64),
            (pool::SLOT_BYTES, 129),
            (pool::SLOT_BYTES, u32::MAX - 63),
            (pool::PIXEL_FORMAT, 3),
        ] {
            let was = shared.read32(word);
            shared.write32(word, lie);
            assert!(VideoPool::attach(shared).is_none(), "{word}: {lie}");
            shared.write32(word, was);
        }
        assert!(VideoPool::attach(shared).is_some());
    }

    #[test]
    fn a_peer_that_lies_in_every_word_gets_nowhere() {
        let mut x = 7u64;
        let mut lie = || {
            x = x.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(11);
            match x >> 61 {
                0 => 0,
                1 => u64::MAX,
                2 => 1 << 63,
                3 => x >> 40,
                _ => x.rotate_left(23),
            }
        };
        let shared = test_region(1 << 16);
        let mut bytes = vec![0; 70_000];
        let mut samples = vec![0; 40_000];
        for _ in 0..4_000 {
            let ring = BitstreamRing::init(shared).unwrap();
            (0..8).for_each(|word| shared.write64(word * 8, lie()));
            assert!(ring.readable() <= ring.capacity() && ring.writable() <= ring.capacity());
            assert!(ring.write(&bytes) <= ring.capacity());
            (0..8).for_each(|word| shared.write64(word * 8, lie()));
            assert!(ring.read(&mut bytes) <= ring.capacity());
            ring.ask(lie());
            let _ = (ring.asked(), ring.is_eos(), ring.input_len());

            let audio = AudioRing::init(shared).unwrap();
            (0..8).for_each(|word| shared.write64(word * 8, lie()));
            assert!(audio.write_stereo_i16(&samples, lie()) <= samples.len() / 2);
            assert!(audio.read_stereo_i16(&mut samples) <= samples.len() / 2);
            let _ = (audio.next_pts_us(), audio.writable_frames());

            let pool = VideoPool::init(shared, PixelFmt::Nv12).unwrap();
            (0..8).for_each(|word| shared.write64(word * 8, lie()));
            for index in 0..pool.slot_count() {
                let at = pool.slot(index);
                (0..8).for_each(|word| shared.write64(at + word * 8, lie()));
            }
            let _ = (pool.has_room(), pool.next_pts_us());
            pool.publish_frame(lie(), 8, 8, 8, PixelFmt::Nv12, &[1; 96]);
            if let Some(meta) = pool.take_next(&mut bytes) {
                assert!(meta.data_len <= pool.max_payload_bytes());
            }
            bytes.resize(70_000, 0);
        }
    }

    #[test]
    fn audio_resampler_phase_continuity_and_normalized_surround_downmix() {
        let (l51, r51) = downmix_frame_to_stereo(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert!((l51 - 1.0).abs() < 0.01 && (r51 - 1.0).abs() < 0.01);
        let (l71, r71) = downmix_frame_to_stereo(&[1.0; 8]);
        assert!((l71 - 1.0).abs() < 0.01 && (r71 - 1.0).abs() < 0.01);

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
