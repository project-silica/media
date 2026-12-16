//! Streaming, bounded-memory `Read + Seek` (`symphonia::core::io::MediaSource`)
//! backed by a producer-fed ring/sliding-window pipe with flow-control backpressure.
//!
//! Eliminates whole-file buffering (32 MiB ceiling) and 256 KiB startup truncation:
//! containers open as soon as header bytes arrive and stream arbitrarily large
//! media (> 32 MiB, > 1 GiB) while keeping resident memory strictly bounded.

use std::collections::VecDeque;
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::{Arc, Condvar, Mutex};
use symphonia::core::io::MediaSource;

/// Maximum resident sliding window retained for backward seeks / container probes (4 MiB).
pub const STREAM_WINDOW_BYTES: usize = 4 * 1024 * 1024;
/// Unread backlog high-water mark before signalling backpressure to producer (2 MiB).
pub const STREAM_HIGH_WATER_BYTES: usize = 2 * 1024 * 1024;

struct PipeInner {
    /// Sliding window storing bytes `[window_start .. window_start + buf.len()]`.
    buf: VecDeque<u8>,
    window_start: u64,
    /// Current reader byte position in the logical stream.
    read_pos: u64,
    /// Total bytes written by producer so far.
    total_written: u64,
    /// Producer signalled end-of-stream.
    eos: bool,
    /// Session cancelled/closed (unblocks waiting readers immediately).
    closed: bool,
    /// Optional callback invoked whenever the reader drains space below high-water.
    on_space: Option<Box<dyn Fn() + Send + Sync>>,
}

/// Thread-safe streaming byte pipe bridging `BitstreamRing` -> `RingMediaSource`.
pub struct StreamPipe {
    inner: Mutex<PipeInner>,
    cvar: Condvar,
}

impl StreamPipe {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(PipeInner {
                buf: VecDeque::with_capacity(64 * 1024),
                window_start: 0,
                read_pos: 0,
                total_written: 0,
                eos: false,
                closed: false,
                on_space: None,
            }),
            cvar: Condvar::new(),
        })
    }

    /// Install a wakeup callback fired when the reader frees backlog space (flow control).
    pub fn set_space_callback(&self, cb: impl Fn() + Send + Sync + 'static) {
        let mut g = self.inner.lock().unwrap();
        g.on_space = Some(Box::new(cb));
    }

    /// Push compressed container bytes from the producer ring.
    /// Returns how many bytes were accepted (`< data.len()` if backpressure high-water reached).
    pub fn push(&self, data: &[u8], eos: bool) -> usize {
        let mut g = self.inner.lock().unwrap();
        if g.closed {
            return 0;
        }
        let unread = g.total_written.saturating_sub(g.read_pos) as usize;
        let room = STREAM_HIGH_WATER_BYTES.saturating_sub(unread);
        let take = data.len().min(room);
        if take > 0 {
            g.buf.extend(&data[..take]);
            g.total_written = g.total_written.saturating_add(take as u64);
            Self::trim_window(&mut g);
        }
        if eos && take == data.len() {
            g.eos = true;
        }
        self.cvar.notify_all();
        take
    }

    /// Mark end-of-stream without pushing additional bytes.
    pub fn set_eos(&self) {
        let mut g = self.inner.lock().unwrap();
        g.eos = true;
        self.cvar.notify_all();
    }

    /// Close/cancel the pipe so any blocked `Read` returns EOF/Interrupted immediately.
    pub fn close(&self) {
        let mut g = self.inner.lock().unwrap();
        g.closed = true;
        self.cvar.notify_all();
    }

    /// Unread bytes currently buffered ahead of the demuxer's read cursor.
    pub fn unread_bytes(&self) -> usize {
        let g = self.inner.lock().unwrap();
        g.total_written.saturating_sub(g.read_pos) as usize
    }

    /// Total bytes pushed since open (including bytes already consumed & slid past).
    pub fn total_written(&self) -> u64 {
        self.inner.lock().unwrap().total_written
    }

    /// True if producer reached EOS.
    pub fn is_eos(&self) -> bool {
        self.inner.lock().unwrap().eos
    }

    /// Peek up to `max_len` bytes from the start of the window without advancing `read_pos`
    /// (blocks only until at least `min_bytes` or EOS/close arrive).
    pub fn peek_prefix(&self, min_bytes: usize, max_len: usize) -> Vec<u8> {
        let mut g = self.inner.lock().unwrap();
        while !g.closed && !g.eos && g.buf.len() < min_bytes {
            g = self.cvar.wait(g).unwrap();
        }
        let take = g.buf.len().min(max_len);
        g.buf.iter().take(take).copied().collect()
    }

    /// Trim consumed bytes older than `STREAM_WINDOW_BYTES` behind `read_pos`, keeping
    /// memory strictly bounded even for multi-gigabyte streams.
    fn trim_window(g: &mut PipeInner) {
        let keep_floor = g.read_pos.saturating_sub((STREAM_WINDOW_BYTES / 2) as u64);
        if keep_floor > g.window_start {
            let drop_n = (keep_floor - g.window_start) as usize;
            let drop_n = drop_n.min(g.buf.len());
            if drop_n > 0 {
                g.buf.drain(..drop_n);
                g.window_start += drop_n as u64;
            }
        }
        // Hard ceiling on total retained window size.
        while g.buf.len() > STREAM_WINDOW_BYTES && g.window_start < g.read_pos {
            let drop_n =
                (g.buf.len() - STREAM_WINDOW_BYTES).min((g.read_pos - g.window_start) as usize);
            if drop_n == 0 {
                break;
            }
            g.buf.drain(..drop_n);
            g.window_start += drop_n as u64;
        }
    }
}

/// `symphonia::core::io::MediaSource` reading from a live [`StreamPipe`].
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
            if g.closed {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "stream closed"));
            }
            if g.read_pos < g.total_written {
                if g.read_pos < g.window_start {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "position evicted from window",
                    ));
                }
                let offset = (g.read_pos - g.window_start) as usize;
                let avail = g.buf.len().saturating_sub(offset);
                let n = dst.len().min(avail);
                if n > 0 {
                    let (s1, s2) = g.buf.as_slices();
                    if offset < s1.len() {
                        let first = n.min(s1.len() - offset);
                        dst[..first].copy_from_slice(&s1[offset..offset + first]);
                        if n > first {
                            dst[first..n].copy_from_slice(&s2[..n - first]);
                        }
                    } else {
                        let off2 = offset - s1.len();
                        dst[..n].copy_from_slice(&s2[off2..off2 + n]);
                    }
                    g.read_pos += n as u64;
                    StreamPipe::trim_window(&mut g);
                    let should_wake = g.total_written.saturating_sub(g.read_pos)
                        < (STREAM_HIGH_WATER_BYTES / 2) as u64;
                    if should_wake && let Some(cb) = g.on_space.as_ref() {
                        cb();
                    }
                    return Ok(n);
                }
            }
            if g.eos {
                return Ok(0);
            }
            g = self.pipe.cvar.wait(g).unwrap();
        }
    }
}

impl Seek for RingMediaSource {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let mut g = self.pipe.inner.lock().unwrap();
        let target: i128 = match pos {
            SeekFrom::Start(p) => i128::from(p),
            SeekFrom::Current(d) => i128::from(g.read_pos) + i128::from(d),
            SeekFrom::End(d) => {
                if !g.eos {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "cannot seek from end before EOS",
                    ));
                }
                i128::from(g.total_written) + i128::from(d)
            }
        };
        if target < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "negative seek"));
        }
        let target = target as u64;
        if target < g.window_start {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "seek before sliding window",
            ));
        }
        // Forward seek waits if target is beyond bytes pushed so far and not EOS.
        while target > g.total_written && !g.eos && !g.closed {
            g = self.pipe.cvar.wait(g).unwrap();
        }
        if g.closed {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "stream closed"));
        }
        g.read_pos = target.min(g.total_written);
        Ok(g.read_pos)
    }
}

impl MediaSource for RingMediaSource {
    fn is_seekable(&self) -> bool {
        let g = self.pipe.inner.lock().unwrap();
        // Seekable while the full stream so far fits inside the sliding window.
        g.window_start == 0
    }

    fn byte_len(&self) -> Option<u64> {
        let g = self.pipe.inner.lock().unwrap();
        if g.eos { Some(g.total_written) } else { None }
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
}
