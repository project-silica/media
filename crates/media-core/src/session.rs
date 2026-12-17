//! A decoding session: the input is read, and audio and video decoded, ahead
//! of what the client takes. Output waits for room and is never dropped, and
//! neither track waits for the other: one thread reads the input and decodes
//! audio, the other decodes video.

use crate::stream::StreamPipe;
use crate::{DiscoveredStream, Frame, MediaPipeline, Read, VideoKind, VideoTrack};
use media_ring::{AudioRing, BitstreamRing, OUTPUT_SAMPLE_RATE_HZ, PixelFmt, VideoPool};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

/// Read on while a track has less than this ahead...
const VIDEO_PACKETS_AHEAD: usize = 12;
const AUDIO_FRAMES_AHEAD: usize = OUTPUT_SAMPLE_RATE_HZ as usize / 2;
/// ...unless the other has this much, which a file that keeps its tracks far
/// apart could need.
const PACKET_BYTES_MAX: usize = 16 * 1024 * 1024;
const AUDIO_FRAMES_MAX: usize = OUTPUT_SAMPLE_RATE_HZ as usize * 20;

/// Decoded samples on their way to the ring.
struct Samples {
    pts_us: u64,
    /// Stereo, interleaved.
    pcm: Vec<i16>,
    /// Frames of it already written.
    written: usize,
}

struct State {
    closed: bool,
    playing: bool,
    /// The container was recognised, and its first packets can be read.
    opened: bool,
    /// Nothing more comes of this input, because of what is in it.
    failed: bool,
    info: DiscoveredStream,

    /// Where the reading thread is to go on.
    seek: Option<u64>,
    /// What lies before this is decoded but not given out.
    from_us: u64,
    /// The video thread is to forget what it has.
    flush: bool,

    packets: VecDeque<(u64, Box<[u8]>)>,
    /// The memory they take.
    packet_bytes: usize,
    /// The video thread gave the track up.
    without_video: bool,
    samples: VecDeque<Samples>,
    sample_frames: usize,
    /// The input was read to its end.
    read_all: bool,
    /// The last video frame was given out.
    video_ended: bool,

    /// From the reading thread to the video thread, once.
    track: Option<VideoTrack>,
    reconfigure: Option<(PixelFmt, u32, u32)>,
    pool: VideoPool,
    audio: AudioRing,

    video_frames: u64,
    audio_frames: u64,
    video_pts_us: u64,
    audio_pts_us: u64,
    read_errors: u32,
    video_errors: u32,
}

impl State {
    fn has_video(&self) -> bool {
        self.info.video_codec != VideoKind::None
    }

    fn has_audio(&self) -> bool {
        self.info.audio_codec != crate::AudioKind::None
    }

    fn reads_on(&self) -> bool {
        let video = self.has_video() && self.packets.len() < VIDEO_PACKETS_AHEAD;
        let audio = self.has_audio() && self.sample_frames < AUDIO_FRAMES_AHEAD;
        self.opened
            && !self.failed
            && self.playing
            && !self.read_all
            && (video || audio)
            && self.packet_bytes < PACKET_BYTES_MAX
            && self.sample_frames < AUDIO_FRAMES_MAX
    }

    fn ended(&self) -> bool {
        self.failed
            || self.read_all && self.samples.is_empty() && (self.video_ended || !self.has_video())
    }

    /// Move samples into the ring while it has room. Whether any went.
    fn write_audio(&mut self) -> bool {
        let mut any = false;
        while let Some(next) = self.samples.front_mut() {
            let at = next.pts_us + frames_to_us(next.written);
            let n = self
                .audio
                .write_stereo_i16(&next.pcm[next.written * 2..], at);
            if n == 0 {
                break;
            }
            any = true;
            next.written += n;
            self.sample_frames -= n;
            self.audio_frames += n as u64;
            self.audio_pts_us = at;
            if next.written * 2 >= next.pcm.len() {
                self.samples.pop_front();
            }
        }
        any
    }
}

fn packet_cost(data: &[u8]) -> usize {
    data.len() + 64
}

fn frames_to_us(frames: usize) -> u64 {
    frames as u64 * 1_000_000 / u64::from(OUTPUT_SAMPLE_RATE_HZ)
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    pipe: Arc<StreamPipe>,
    ring: Arc<BitstreamRing>,
    /// Tells the client that something changed that it may wait for.
    wake: Box<dyn Fn() + Send + Sync>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }
}

/// What a session is doing, for its client.
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub playing: bool,
    /// Everything there is was given out.
    pub ended: bool,
    pub info: DiscoveredStream,
    pub video_frames: u64,
    pub audio_frames: u64,
    pub video_pts_us: u64,
    pub audio_pts_us: u64,
    pub buffered_bytes: usize,
    pub errors: u32,
}

/// A session; dropping it ends its threads.
pub struct Session {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Session {
    /// Decode what arrives in `ring` into `pool` and `audio`. `wake` is called
    /// from several threads, also while the session is locked.
    pub fn new(
        ring: BitstreamRing,
        pool: VideoPool,
        audio: AudioRing,
        pixel_format: PixelFmt,
        max_size: (u32, u32),
        wake: impl Fn() + Send + Sync + Clone + 'static,
    ) -> std::io::Result<Self> {
        let ring = Arc::new(ring);
        let pipe = StreamPipe::new();
        pipe.set_space_callback(wake.clone());
        let (asks, told) = (Arc::clone(&ring), wake.clone());
        pipe.set_seek_callback(move |offset| {
            asks.ask(offset);
            told();
        });
        let pipeline = MediaPipeline::new(pixel_format, max_size.0, max_size.1);
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                closed: false,
                playing: false,
                opened: false,
                failed: false,
                info: DiscoveredStream::default(),
                seek: None,
                from_us: 0,
                flush: false,
                packets: VecDeque::new(),
                packet_bytes: 0,
                without_video: false,
                samples: VecDeque::new(),
                sample_frames: 0,
                read_all: false,
                video_ended: false,
                track: None,
                reconfigure: None,
                pool,
                audio,
                video_frames: 0,
                audio_frames: 0,
                video_pts_us: 0,
                audio_pts_us: 0,
                read_errors: 0,
                video_errors: 0,
            }),
            changed: Condvar::new(),
            pipe,
            ring,
            wake: Box::new(wake),
        });
        let mut session = Self {
            shared,
            threads: Vec::new(),
        };
        let spawn = |name: &str, run: Box<dyn FnOnce() + Send>| {
            thread::Builder::new()
                .name(name.into())
                .stack_size(2 * 1024 * 1024)
                .spawn(run)
        };
        let shared = Arc::clone(&session.shared);
        session
            .threads
            .push(spawn("media-read", Box::new(|| read(shared, pipeline)))?);
        let shared = Arc::clone(&session.shared);
        session
            .threads
            .push(spawn("media-video", Box::new(|| decode_video(shared)))?);
        Ok(session)
    }

    /// The client wrote input or took output. With `eos`, what is in the ring
    /// is the last of the input, as if the ring said so. Returns the bytes not
    /// read yet.
    pub fn client_moved(&self, eos: bool) -> usize {
        let room = self.shared.pipe.fill(&self.shared.ring, eos);
        if self.shared.lock().write_audio() || room {
            (self.shared.wake)();
        }
        self.shared.changed.notify_all();
        self.buffered_bytes()
    }

    fn buffered_bytes(&self) -> usize {
        self.shared.pipe.unread_bytes() + self.shared.ring.readable()
    }

    /// Decode ahead, or stop after what is being decoded.
    pub fn set_playing(&self, playing: bool) {
        self.shared.lock().playing = playing;
        self.shared.changed.notify_all();
    }

    /// Go on from `target_us`. Output from before the call is gone when it
    /// returns; the next is the frame shown at `target_us` and the audio from
    /// there on. The client must not read output meanwhile.
    pub fn seek(&self, target_us: u64) {
        let mut state = self.shared.lock();
        state.seek = Some(target_us);
        state.from_us = target_us;
        state.flush = true;
        state.failed &= !state.opened;
        state.packets.clear();
        state.packet_bytes = 0;
        state.without_video = false;
        state.samples.clear();
        state.sample_frames = 0;
        (state.read_all, state.video_ended) = (false, false);
        state.audio.reset();
        state.pool.discard_unread();
        // Until the container is recognised there is nothing to seek in, and
        // recognising it is not to be disturbed.
        if state.opened {
            self.shared.pipe.interrupt();
        }
        drop(state);
        self.shared.changed.notify_all();
    }

    /// Give frames out in `pool` from now on. The frame that waits for room
    /// waits for room there.
    pub fn reconfigure(&self, pool: VideoPool, pixel_format: PixelFmt, max_size: (u32, u32)) {
        let mut state = self.shared.lock();
        state.pool = pool;
        state.reconfigure = Some((pixel_format, max_size.0, max_size.1));
        drop(state);
        self.shared.changed.notify_all();
    }

    pub fn progress(&self) -> Progress {
        let state = self.shared.lock();
        Progress {
            playing: state.playing,
            ended: state.ended(),
            info: state.info,
            video_frames: state.video_frames,
            audio_frames: state.audio_frames,
            video_pts_us: state.video_pts_us,
            audio_pts_us: state.audio_pts_us,
            buffered_bytes: self.buffered_bytes(),
            errors: state.read_errors.saturating_add(state.video_errors),
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.pipe.close();
        self.shared.changed.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

enum Job {
    Open,
    Seek(u64),
    Read,
}

fn read(shared: Arc<Shared>, mut pipeline: MediaPipeline) {
    let mut state = shared.lock();
    loop {
        let job = loop {
            if state.closed {
                return;
            }
            if state.opened
                && let Some(target) = state.seek.take()
            {
                shared.pipe.resume();
                break Job::Seek(target);
            }
            if !state.opened && !state.failed && state.playing {
                break Job::Open;
            }
            if state.reads_on() {
                break Job::Read;
            }
            state = shared.changed.wait(state).unwrap();
        };
        if state.without_video {
            pipeline.give_up_video();
        }
        drop(state);
        match job {
            Job::Open => {
                let opened = pipeline.open_streaming(Arc::clone(&shared.pipe));
                state = shared.lock();
                match opened {
                    Ok(info) => {
                        state.info = info;
                        state.track = pipeline.take_video();
                        state.opened = true;
                    }
                    Err(_) => {
                        state.failed = true;
                        state.read_errors = state.read_errors.saturating_add(1);
                    }
                }
            }
            Job::Seek(target) => {
                // An input that cannot be entered in the middle is read from
                // its start.
                let mut sought = pipeline.seek(target).is_ok();
                if !sought && !shared.pipe.is_stopped() {
                    sought = pipeline.seek(0).is_ok();
                }
                state = shared.lock();
                if !sought && state.seek.is_none() && !state.closed {
                    state.failed = true;
                    state.read_errors = state.read_errors.saturating_add(1);
                }
            }
            Job::Read => {
                let read = pipeline.read();
                state = shared.lock();
                state.read_errors = state.read_errors.max(pipeline.decode_errors());
                // What was read before a seek is of no use after it.
                if state.seek.is_some() {
                    continue;
                }
                match read {
                    Read::Video { .. } if state.without_video => continue,
                    Read::Video { pts_us, data } => {
                        state.packet_bytes += packet_cost(&data);
                        state.packets.push_back((pts_us, data));
                        shared.changed.notify_all();
                        continue;
                    }
                    Read::Audio {
                        pts_us,
                        pcm_stereo_i16: pcm,
                    } => {
                        let before = state.from_us.saturating_sub(pts_us);
                        let skip = (before * u64::from(OUTPUT_SAMPLE_RATE_HZ) / 1_000_000) as usize;
                        let frames = pcm.len() / 2;
                        if skip < frames {
                            state.sample_frames += frames - skip;
                            state.samples.push_back(Samples {
                                pts_us,
                                pcm,
                                written: skip,
                            });
                        }
                        if !state.write_audio() {
                            continue;
                        }
                    }
                    Read::Stopped => {}
                    Read::End => state.read_all = true,
                }
            }
        }
        shared.changed.notify_all();
        (shared.wake)();
    }
}

fn decode_video(shared: Arc<Shared>) {
    let mut state = shared.lock();
    let mut track = loop {
        if state.closed {
            return;
        }
        if let Some(track) = state.track.take() {
            break track;
        }
        state = shared.changed.wait(state).unwrap();
    };
    // The next frame to give out, and the last from before a seek's target:
    // the one to show there if the next begins after it.
    let mut next: Option<Frame> = None;
    let mut before: Option<Frame> = None;
    let mut drained = false;
    loop {
        if state.closed {
            return;
        }
        if state.flush {
            state.flush = false;
            track.flush();
            (next, before, drained) = (None, None, false);
        }
        if let Some((pixel_format, width, height)) = state.reconfigure.take() {
            track.reconfigure(pixel_format, width, height);
        }
        if next.is_none() {
            next = track.take();
            if let Some(frame) = next.take_if(|f| f.pts_us <= state.from_us) {
                before = Some(frame);
                continue;
            }
        }
        if next.is_some() || drained && before.is_some() {
            let frame = before.as_ref().or(next.as_ref()).unwrap();
            (state.info.width, state.info.height) = (frame.width, frame.height);
            let fits = frame.pixels.len() <= state.pool.max_payload_bytes();
            if !fits || !state.pool.has_room() {
                if !fits {
                    // The client sees the size, and gives a pool it fits in.
                    (shared.wake)();
                }
                state = shared.changed.wait(state).unwrap();
                continue;
            }
            state.pool.publish_frame(
                frame.pts_us,
                frame.width,
                frame.height,
                frame.stride,
                frame.pixel_format,
                &frame.pixels,
            );
            state.video_frames += 1;
            state.video_pts_us = frame.pts_us;
            if before.take().is_none() {
                next = None;
            }
            (shared.wake)();
            continue;
        }
        if let Some((pts_us, data)) = state.packets.pop_front() {
            state.packet_bytes -= packet_cost(&data);
            drop(state);
            shared.changed.notify_all();
            track.decode(&data, pts_us);
            state = shared.lock();
            state.video_errors = track.errors();
            if track.is_hopeless() && !state.flush {
                state.without_video = true;
                state.packets.clear();
                state.packet_bytes = 0;
                shared.changed.notify_all();
            }
            continue;
        }
        if state.read_all && !drained {
            drop(state);
            track.drain();
            drained = true;
            state = shared.lock();
            continue;
        }
        if drained && !state.video_ended {
            state.video_ended = true;
            (shared.wake)();
        }
        state = shared.changed.wait(state).unwrap();
    }
}
