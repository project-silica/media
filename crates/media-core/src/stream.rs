//! The compressed input as the demuxers read it: a window of bounded size that
//! slides over it, fed by the client, and moved elsewhere when a demuxer seeks
//! further than the window reaches.

use media_ring::BitstreamRing;
use std::collections::VecDeque;
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::{Arc, Condvar, Mutex};
use symphonia::core::io::MediaSource;

/// What the window holds at most, read and unread (4 MiB).
pub const STREAM_WINDOW_BYTES: usize = 4 * 1024 * 1024;
/// What it holds unread at most: the client waits with more (2 MiB).
pub const STREAM_HIGH_WATER_BYTES: usize = 2 * 1024 * 1024;
/// A seek this little ahead of what has arrived waits for it.
const READ_THROUGH_BYTES: u64 = 256 * 1024;

/// Told that there is room again, or the offset the input has to go on from.
type OnSpace = Box<dyn Fn() + Send + Sync>;
type OnSeek = Box<dyn Fn(u64) + Send + Sync>;

#[derive(Default)]
struct PipeInner {
    /// The bytes `[window_start .. window_start + buf.len()]` of the input.
    buf: VecDeque<u8>,
    window_start: u64,
    /// Where the demuxer reads next.
    read_pos: u64,
    /// Where the bytes end that have arrived.
    total_written: u64,
    /// The length of the input, once known.
    len: Option<u64>,
    /// All of the input up to its end has arrived.
    eos: bool,
    /// The session is over.
    closed: bool,
    /// A seek waits for what is not far ahead: there is room for that as well.
    reading_through: bool,
    /// Reading is to stop until [`StreamPipe::resume`].
    interrupted: bool,
    on_space: Option<OnSpace>,
    on_seek: Option<OnSeek>,
}

impl PipeInner {
    fn unread(&self) -> usize {
        self.total_written.saturating_sub(self.read_pos) as usize
    }

    fn room(&self) -> usize {
        if self.closed {
            return 0;
        }
        let ahead = if self.reading_through {
            READ_THROUGH_BYTES as usize
        } else {
            0
        };
        (STREAM_HIGH_WATER_BYTES + ahead).saturating_sub(self.unread())
    }

    fn append(&mut self, data: &[u8]) {
        self.buf.extend(data);
        self.total_written += data.len() as u64;
        self.trim();
    }

    /// Drop what was read longest ago until half a window of it is left.
    fn trim(&mut self) {
        let keep_from = self
            .read_pos
            .saturating_sub((STREAM_WINDOW_BYTES / 2) as u64);
        let drop = (keep_from.saturating_sub(self.window_start) as usize).min(self.buf.len());
        self.buf.drain(..drop);
        self.window_start += drop as u64;
    }

    fn stopped(&self) -> Option<io::Error> {
        (self.closed || self.interrupted).then(|| io::Error::other("input stopped"))
    }
}

/// The window, shared by who feeds it and who reads it.
pub struct StreamPipe {
    inner: Mutex<PipeInner>,
    cvar: Condvar,
}

impl StreamPipe {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::default(),
            cvar: Condvar::new(),
        })
    }

    /// Have `cb` called when half of the unread part is free again.
    pub fn set_space_callback(&self, cb: impl Fn() + Send + Sync + 'static) {
        self.inner.lock().unwrap().on_space = Some(Box::new(cb));
    }

    /// Have `cb` called with the offset the input has to go on from when a
    /// demuxer reads elsewhere. The window is empty then. Without it, a
    /// demuxer reaches only what the window holds.
    pub fn set_seek_callback(&self, cb: impl Fn(u64) + Send + Sync + 'static) {
        self.inner.lock().unwrap().on_seek = Some(Box::new(cb));
    }

    /// Take as much of `data` as there is room for; with `eos`, the input ends
    /// with it, if all of it was taken.
    pub fn push(&self, data: &[u8], eos: bool) -> usize {
        let mut g = self.inner.lock().unwrap();
        let take = data.len().min(g.room());
        g.append(&data[..take]);
        if eos && take == data.len() {
            g.eos = true;
            g.len = Some(g.total_written);
        }
        self.cvar.notify_all();
        take
    }

    /// Move what there is room for out of the client's ring. Nothing that
    /// answers an earlier seek can end up here: a seek asks the ring for its
    /// new offset under the same lock. With `eos`, the input ends with what the
    /// ring holds even if the ring does not say so. Whether the ring has room it had not.
    pub fn fill(&self, ring: &BitstreamRing, eos: bool) -> bool {
        let mut g = self.inner.lock().unwrap();
        if let Some(len) = ring.input_len() {
            g.len = Some(len);
        }
        // After a seek to the end, what the ring still holds is from before it.
        if g.eos {
            return false;
        }
        let mut moved = false;
        let mut chunk = [0u8; 16 * 1024];
        loop {
            let want = g.room().min(chunk.len());
            let n = ring.read(&mut chunk[..want]);
            if n == 0 {
                break;
            }
            g.append(&chunk[..n]);
            moved = true;
        }
        if (ring.is_eos() || eos && ring.answered()) && ring.readable() == 0 {
            g.eos = true;
            g.len = Some(g.total_written);
        }
        self.cvar.notify_all();
        moved && !g.eos
    }

    /// The session is over: whoever reads is told at once.
    pub fn close(&self) {
        self.inner.lock().unwrap().closed = true;
        self.cvar.notify_all();
    }

    /// Have whoever reads stop, now and until [`Self::resume`].
    pub fn interrupt(&self) {
        self.inner.lock().unwrap().interrupted = true;
        self.cvar.notify_all();
    }

    pub fn resume(&self) {
        self.inner.lock().unwrap().interrupted = false;
    }

    /// Whether a read that failed did so because it was told to stop.
    pub fn is_stopped(&self) -> bool {
        self.inner.lock().unwrap().stopped().is_some()
    }

    /// Bytes that have arrived and were not read.
    pub fn unread_bytes(&self) -> usize {
        self.inner.lock().unwrap().unread()
    }

    /// The first bytes of the input, up to `max_len` of them, without reading
    /// them; waits for `min_bytes`, or the end.
    pub fn peek_prefix(&self, min_bytes: usize, max_len: usize) -> Vec<u8> {
        let mut g = self.inner.lock().unwrap();
        while g.stopped().is_none() && !g.eos && g.buf.len() < min_bytes {
            g = self.cvar.wait(g).unwrap();
        }
        g.buf.iter().take(max_len).copied().collect()
    }
}

/// `symphonia::core::io::MediaSource` over a [`StreamPipe`].
pub struct RingMediaSource {
    pipe: Arc<StreamPipe>,
}

impl RingMediaSource {
    pub fn new(pipe: Arc<StreamPipe>) -> Self {
        Self { pipe }
    }
}

impl Read for RingMediaSource {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        let mut g = self.pipe.inner.lock().unwrap();
        loop {
            if let Some(stopped) = g.stopped() {
                return Err(stopped);
            }
            if g.unread() > 0 {
                let offset = (g.read_pos - g.window_start) as usize;
                let n = dst.len().min(g.buf.len() - offset);
                let (first, second) = g.buf.as_slices();
                let head = first.get(offset..).unwrap_or(&[]);
                let from_head = head.len().min(n);
                dst[..from_head].copy_from_slice(&head[..from_head]);
                if n > from_head {
                    let at = offset + from_head - first.len();
                    dst[from_head..n].copy_from_slice(&second[at..][..n - from_head]);
                }
                let before = g.unread();
                g.read_pos += n as u64;
                g.trim();
                let half = STREAM_HIGH_WATER_BYTES / 2;
                if before >= half
                    && g.unread() < half
                    && let Some(cb) = g.on_space.as_ref()
                {
                    cb();
                }
                return Ok(n);
            }
            if g.eos || g.len.is_some_and(|len| g.read_pos >= len) {
                return Ok(0);
            }
            g = self.pipe.cvar.wait(g).unwrap();
        }
    }
}

impl Seek for RingMediaSource {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let mut g = self.pipe.inner.lock().unwrap();
        let target = match pos {
            SeekFrom::Start(p) => Some(p),
            SeekFrom::Current(d) => g.read_pos.checked_add_signed(d),
            SeekFrom::End(d) => g
                .len
                .ok_or(io::ErrorKind::Unsupported)?
                .checked_add_signed(d),
        }
        .ok_or(io::ErrorKind::InvalidInput)?;
        let far = target > g.total_written + READ_THROUGH_BYTES && !g.eos;
        let elsewhere = target < g.window_start || far;
        if elsewhere && g.len.is_some() && g.on_seek.is_some() {
            g.buf.clear();
            (g.window_start, g.read_pos, g.total_written) = (target, target, target);
            g.eos = g.len.is_some_and(|len| target >= len);
            if !g.eos
                && let Some(cb) = g.on_seek.as_ref()
            {
                cb(target);
            }
            return Ok(target);
        }
        if elsewhere {
            return Err(io::ErrorKind::Unsupported.into());
        }
        // Until it has arrived the position stays: a seek that fails moved
        // nothing.
        while target > g.total_written && !g.eos {
            if let Some(stopped) = g.stopped() {
                g.reading_through = false;
                return Err(stopped);
            }
            if !g.reading_through {
                g.reading_through = true;
                if let Some(cb) = g.on_space.as_ref() {
                    cb();
                }
            }
            g = self.pipe.cvar.wait(g).unwrap();
        }
        g.reading_through = false;
        g.read_pos = target.min(g.total_written);
        Ok(g.read_pos)
    }
}

impl MediaSource for RingMediaSource {
    fn is_seekable(&self) -> bool {
        let g = self.pipe.inner.lock().unwrap();
        g.len.is_some() && (g.on_seek.is_some() || g.window_start == 0)
    }

    fn byte_len(&self) -> Option<u64> {
        self.pipe.inner.lock().unwrap().len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn streaming_pipe_handles_over_32mib_with_bounded_window() {
        let pipe = StreamPipe::new();
        let prod = Arc::clone(&pipe);
        // Stream 40 MiB (> old 32 MiB ceiling!) in 64 KiB chunks concurrently.
        let total = 40 * 1024 * 1024usize;
        let writer = thread::spawn(move || {
            let chunk = vec![0x5Au8; 64 * 1024];
            let mut sent = 0usize;
            while sent < total {
                let want = (total - sent).min(chunk.len());
                let is_last = sent + want == total;
                let wrote = prod.push(&chunk[..want], is_last);
                if wrote == 0 {
                    thread::yield_now();
                } else {
                    sent += wrote;
                }
            }
        });

        let mut src = RingMediaSource::new(Arc::clone(&pipe));
        let mut buf = vec![0u8; 64 * 1024];
        let mut read_total = 0usize;
        loop {
            let n = src.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            assert!(buf[..n].iter().all(|&b| b == 0x5A));
            read_total += n;
            assert!(pipe.unread_bytes() <= STREAM_HIGH_WATER_BYTES);
        }
        writer.join().unwrap();
        assert_eq!(read_total, total);
    }

    /// The input at every offset is its own number, so that a byte from the
    /// wrong place shows.
    fn byte_at(at: u64) -> u8 {
        (at % 251) as u8
    }

    #[test]
    fn a_demuxer_seeks_anywhere_in_an_input_larger_than_the_window() {
        const LEN: u64 = 20 * 1024 * 1024;
        let mut memory = vec![0u64; 16 * 1024];
        let (base, size) = (memory.as_mut_ptr().cast::<u8>() as usize, memory.len() * 8);
        // 64-byte aligned within the allocation.
        let (base, size) = (base.next_multiple_of(64), size - 64);
        let writes = unsafe { BitstreamRing::init(base as *mut u8, size) }.unwrap();
        let reads = Arc::new(unsafe { BitstreamRing::attach(base as *mut u8, size) }.unwrap());
        writes.set_input_len(Some(LEN));
        let pipe = StreamPipe::new();
        let asks = Arc::clone(&reads);
        pipe.set_seek_callback(move |offset| asks.ask(offset));
        pipe.fill(&reads, false);

        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let feeder = {
            let (pipe, done) = (Arc::clone(&pipe), Arc::clone(&done));
            thread::spawn(move || {
                let mut at = 0;
                while !done.load(std::sync::atomic::Ordering::Relaxed) {
                    if let Some((asked, offset)) = writes.asked() {
                        writes.restart(asked);
                        at = offset;
                    }
                    let n = (LEN - at).min(7001);
                    let chunk: Vec<u8> = (at..at + n).map(byte_at).collect();
                    at += writes.write(&chunk) as u64;
                    writes.set_eos(at == LEN && writes.asked().is_none());
                    pipe.fill(&reads, false);
                }
                drop(memory);
            })
        };

        let mut src = RingMediaSource::new(pipe);
        assert!(src.is_seekable());
        assert_eq!(src.byte_len(), Some(LEN));
        let mut x = 1u64;
        let mut buf = vec![0u8; 100_000];
        for _ in 0..200 {
            x = x.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(11);
            let at = (x >> 20) % LEN;
            assert_eq!(src.seek(SeekFrom::Start(at)).unwrap(), at);
            let want = buf.len().min((LEN - at) as usize);
            src.read_exact(&mut buf[..want]).unwrap();
            assert!(
                buf[..want]
                    .iter()
                    .zip(at..)
                    .all(|(&b, at)| b == byte_at(at)),
                "from {at}"
            );
        }
        assert_eq!(src.seek(SeekFrom::End(-3)).unwrap(), LEN - 3);
        assert_eq!(src.read(&mut buf).unwrap(), 3);
        assert_eq!(src.read(&mut buf).unwrap(), 0);
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        feeder.join().unwrap();
    }

    #[test]
    fn a_reader_without_input_is_stopped() {
        let pipe = StreamPipe::new();
        let stops = Arc::clone(&pipe);
        let stopper = thread::spawn(move || stops.interrupt());
        let mut src = RingMediaSource::new(Arc::clone(&pipe));
        assert!(src.read(&mut [0; 4]).is_err());
        assert!(pipe.is_stopped());
        stopper.join().unwrap();
        pipe.resume();
        pipe.push(b"more", true);
        assert_eq!(src.read(&mut [0; 4]).unwrap(), 4);
    }
}
