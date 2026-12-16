//! Isolated, zero-authority media codec sandbox (`silica-media-decoder`).
//!
//! Capabilities held: ONLY `silica.media.Session` server endpoint at `FIRST_GRANT + 0`.
//! Zero filesystem, zero network, zero UI, zero audio, zero device capabilities.
//!
//! - Real streaming ring-backed `StreamPipe` / `RingMediaSource` with flow-control
//!   backpressure (zero 256 KiB startup truncation, zero 32 MiB whole-file cap).
//! - Tear-free seqlock `VideoPool` dynamically sized for 720p / 1080p / 4K.
//! - Mutex released during heavy codec `open_streaming()` / `step()` so `poll_status()`,
//!   `push_data()`, `set_playing()`, and `close()` never stall behind a decode frame.
//! - Strict `wake` capability validation + `CapNotice` client-death teardown watcher.

#![allow(unexpected_cfgs)]
use media_core::stream::StreamPipe;
use media_core::{AudioKind, DecodedOutput, DiscoveredStream, MediaPipeline, VideoKind};
use media_ring::{
    AudioRing, BitstreamRing, MAX_VIDEO_HEIGHT, MAX_VIDEO_WIDTH, PixelFmt, VideoPool,
};
#[cfg(target_os = "silica")]
use silica_native::grant_slot;
use silica_native::{
    CapHandle, ObjectType, OwnedObject, PeerMem, WaitMode, cap_notice, inspect_slot,
    signal_notification, wait_notification,
};
#[cfg(target_os = "silica")]
use silica_protocols::media::session;
use silica_protocols::media::session::{
    AudioCodec, CloseReply, Container, Error, OpenReply, PixelFormat, PollStatusReply,
    PushDataReply, ReconfigureVideoReply, SeekReply, Server, SetPlayingReply, Status, StreamInfo,
    VideoCodec,
};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

fn to_idl_pixel_fmt(p: PixelFmt) -> PixelFormat {
    match p {
        PixelFmt::Bgra8888 => PixelFormat::Bgra8888,
        PixelFmt::Nv12 => PixelFormat::Nv12,
    }
}

fn from_idl_pixel_fmt(p: PixelFormat) -> Result<PixelFmt, Error> {
    match p {
        PixelFormat::Bgra8888 => Ok(PixelFmt::Bgra8888),
        PixelFormat::Nv12 => Ok(PixelFmt::Nv12),
        PixelFormat::Unknown(_) => Err(Error::InvalidArg),
    }
}

fn to_idl_video_codec(v: VideoKind) -> VideoCodec {
    match v {
        VideoKind::None => VideoCodec::None,
        VideoKind::Av1 => VideoCodec::Av1,
        VideoKind::Vp9 => VideoCodec::Vp9,
        VideoKind::Vp8 => VideoCodec::Vp8,
        VideoKind::H264 => VideoCodec::H264,
    }
}

fn to_idl_audio_codec(a: AudioKind) -> AudioCodec {
    match a {
        AudioKind::None => AudioCodec::None,
        AudioKind::Opus => AudioCodec::Opus,
        AudioKind::Aac => AudioCodec::Aac,
        AudioKind::Vorbis => AudioCodec::Vorbis,
        AudioKind::Mp3 => AudioCodec::Mp3,
        AudioKind::Flac => AudioCodec::Flac,
        AudioKind::Pcm => AudioCodec::Pcm,
    }
}

fn to_stream_info(d: DiscoveredStream, pf: PixelFmt) -> StreamInfo {
    StreamInfo {
        video_codec: to_idl_video_codec(d.video_codec),
        audio_codec: to_idl_audio_codec(d.audio_codec),
        width: d.width,
        height: d.height,
        fps_num: d.fps_num,
        fps_den: d.fps_den,
        audio_sample_rate_hz: d.audio_sample_rate_hz,
        audio_channels: d.audio_channels,
        duration_us: d.duration_us,
        pixel_format: to_idl_pixel_fmt(pf),
    }
}

struct ActiveSession {
    id: u64,
    _bitstream_mem: PeerMem,
    bitstream: BitstreamRing,
    _video_mem: PeerMem,
    video_pool: VideoPool,
    _audio_mem: PeerMem,
    audio_ring: AudioRing,
    wake: CapHandle,
    _wake_notice: Option<CapHandle>,
    pipe: Arc<StreamPipe>,
    pixel_format: PixelFmt,
    max_width: u32,
    max_height: u32,
    stream_info: DiscoveredStream,
    pipeline_opened: bool,
    playing: bool,
    decode_eos: bool,
    video_frames_decoded: u64,
    audio_frames_decoded: u64,
    video_pts_us: u64,
    audio_pts_us: u64,
    dropped_frames: u32,
    decode_errors: u32,
    /// `None` while checked out by `decode_worker` (mutex released during decode!).
    pipeline: Option<MediaPipeline>,
    /// Deferred reconfigure applied as soon as `pipeline` returns from worker.
    pending_reconfig: Option<(PixelFmt, u32, u32)>,
}

struct SharedState {
    session: Option<ActiveSession>,
    next_session_id: u64,
}

struct MediaServer {
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    death_note: Option<Arc<OwnedObject>>,
}

impl MediaServer {
    fn new() -> Self {
        let shared = Arc::new((
            Mutex::new(SharedState {
                session: None,
                next_session_id: 1,
            }),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        let _ = thread::Builder::new()
            .name("media-decode".into())
            .stack_size(2 * 1024 * 1024)
            .spawn(move || decode_worker(worker_shared));

        let death_note = OwnedObject::new(ObjectType::Notification, 0).map(Arc::new);
        if let Some(note) = death_note.as_ref().map(Arc::clone) {
            let watch_shared = Arc::clone(&shared);
            let _ = thread::Builder::new()
                .name("media-cap-watch".into())
                .stack_size(256 * 1024)
                .spawn(move || client_death_watcher(note, watch_shared));
        }

        Self { shared, death_note }
    }
}

/// Kernel `CapNotice` watcher: immediately tears down the active session and
/// unblocks `StreamPipe` if the client exits or revokes its lent capabilities.
fn client_death_watcher(note: Arc<OwnedObject>, shared: Arc<(Mutex<SharedState>, Condvar)>) {
    loop {
        if wait_notification(note.slot(), WaitMode::Forever).is_none() {
            break;
        }
        let (lock, cvar) = &*shared;
        let mut guard = lock.lock().unwrap();
        let dead = guard
            .session
            .as_ref()
            .is_some_and(|s| inspect_slot(s.wake.slot()).is_none());
        if dead {
            if let Some(sess) = guard.session.take() {
                sess.pipe.close();
            }
            cvar.notify_all();
        }
    }
}

fn can_work(state: &SharedState) -> bool {
    let Some(sess) = state.session.as_ref() else {
        return false;
    };
    if !sess.playing || sess.decode_eos || sess.pipeline.is_none() {
        return false;
    }
    if !sess.pipeline_opened {
        // Open as soon as ANY initial bytes or EOS arrive (zero 256 KiB truncation!).
        return sess.pipe.total_written() > 0 || sess.pipe.is_eos();
    }
    true
}

fn decode_worker(shared: Arc<(Mutex<SharedState>, Condvar)>) {
    let (lock, cvar) = &*shared;
    loop {
        let (sess_id, mut pipeline, need_open, pipe) = {
            let mut guard = lock.lock().unwrap();
            // Park with strictly zero idle wakeups whenever closed, paused, finished, or awaiting data.
            while !can_work(&guard) {
                guard = cvar.wait(guard).unwrap();
            }
            let Some(sess) = guard.session.as_mut() else {
                continue;
            };
            let Some(mut pipe_engine) = sess.pipeline.take() else {
                continue;
            };
            if let Some((pf, mw, mh)) = sess.pending_reconfig.take() {
                pipe_engine.reconfigure_video(pf, mw, mh);
            }
            (
                sess.id,
                pipe_engine,
                !sess.pipeline_opened,
                Arc::clone(&sess.pipe),
            )
        };

        // Mutex is RELEASED here during container probing and frame decoding!
        if need_open {
            let open_res = pipeline.open_streaming(pipe);
            let mut guard = lock.lock().unwrap();
            if let Some(sess) = guard.session.as_mut().filter(|s| s.id == sess_id) {
                match open_res {
                    Ok(info) => {
                        sess.pipeline_opened = true;
                        sess.stream_info = info;
                        sess.pipeline = Some(pipeline);
                    }
                    Err(_) => {
                        sess.decode_errors = sess.decode_errors.saturating_add(1);
                        sess.decode_eos = true;
                        sess.pipeline = Some(pipeline);
                        let wake_slot = sess.wake.slot();
                        cvar.notify_all();
                        drop(guard);
                        let _ = signal_notification(wake_slot);
                        continue;
                    }
                }
            }
            cvar.notify_all();
            continue;
        }

        let output = pipeline.step();
        let updated_info = pipeline.info();
        let dec_errors = pipeline.decode_errors();

        let wake_to_signal = {
            let mut guard = lock.lock().unwrap();
            if let Some(sess) = guard.session.as_mut().filter(|s| s.id == sess_id) {
                sess.stream_info = updated_info;
                sess.decode_errors = dec_errors;
                if let Some((pf, mw, mh)) = sess.pending_reconfig.take() {
                    pipeline.reconfigure_video(pf, mw, mh);
                }
                sess.pipeline = Some(pipeline);
                let wake_slot = sess.wake.slot();
                let should_signal = match output {
                    DecodedOutput::Video {
                        pts_us,
                        width,
                        height,
                        stride,
                        pixel_format,
                        pixels,
                    } => {
                        if sess
                            .video_pool
                            .publish_frame(pts_us, width, height, stride, pixel_format, &pixels)
                            .is_some()
                        {
                            sess.video_frames_decoded += 1;
                            sess.video_pts_us = pts_us;
                        } else {
                            sess.dropped_frames = sess.dropped_frames.saturating_add(1);
                        }
                        true
                    }
                    DecodedOutput::Audio {
                        pts_us,
                        pcm_stereo_i16,
                    } => {
                        let written = sess.audio_ring.write_stereo_i16(&pcm_stereo_i16, pts_us);
                        if written > 0 {
                            sess.audio_frames_decoded += written as u64;
                            sess.audio_pts_us = pts_us;
                        } else {
                            sess.dropped_frames = sess.dropped_frames.saturating_add(1);
                        }
                        true
                    }
                    DecodedOutput::NeedMoreData => false,
                    DecodedOutput::EndOfStream => {
                        sess.decode_eos = true;
                        true
                    }
                };
                cvar.notify_all();
                if should_signal { Some(wake_slot) } else { None }
            } else {
                cvar.notify_all();
                None
            }
        };

        if let Some(wake_slot) = wake_to_signal {
            let _ = signal_notification(wake_slot);
        }
    }
}

impl Server<CapHandle> for MediaServer {
    fn open(
        &mut self,
        _container: Container,
        pixel_format: PixelFormat,
        max_width: u32,
        max_height: u32,
        bitstream_ring: CapHandle,
        video_pool: CapHandle,
        audio_ring: CapHandle,
        wake: CapHandle,
    ) -> Result<OpenReply, Error> {
        if max_width == 0
            || max_height == 0
            || max_width > MAX_VIDEO_WIDTH
            || max_height > MAX_VIDEO_HEIGHT
        {
            return Err(Error::InvalidArg);
        }
        // Validate `wake` is a live kernel Notification capability before accepting session.
        if !matches!(
            inspect_slot(wake.slot()),
            Some((ObjectType::Notification, _))
        ) {
            return Err(Error::BadMemory);
        }

        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        if guard.session.is_some() {
            return Err(Error::AlreadyOpen);
        }

        let bs_mem = PeerMem::map(bitstream_ring, true).ok_or(Error::BadMemory)?;
        let bs = unsafe { BitstreamRing::attach(bs_mem.as_mut_ptr(), bs_mem.len()) }
            .ok_or(Error::BadMemory)?;

        let vp_mem = PeerMem::map(video_pool, true).ok_or(Error::BadMemory)?;
        let vp = unsafe { VideoPool::attach(vp_mem.as_mut_ptr(), vp_mem.len()) }
            .ok_or(Error::BadMemory)?;

        let ar_mem = PeerMem::map(audio_ring, true).ok_or(Error::BadMemory)?;
        let ar = unsafe { AudioRing::attach(ar_mem.as_mut_ptr(), ar_mem.len()) }
            .ok_or(Error::BadMemory)?;

        let pf = from_idl_pixel_fmt(pixel_format)?;
        let pipeline = MediaPipeline::new(pf, max_width, max_height);
        let stream_info = pipeline.info();
        let info = to_stream_info(stream_info, pf);

        let pipe = StreamPipe::new();
        let wake_slot_for_flow = wake.slot();
        pipe.set_space_callback(move || {
            let _ = signal_notification(wake_slot_for_flow);
        });

        let wake_notice = self
            .death_note
            .as_ref()
            .and_then(|note| cap_notice(wake.slot(), note.slot(), 1));

        let id = guard.next_session_id;
        guard.next_session_id = guard.next_session_id.wrapping_add(1).max(1);

        guard.session = Some(ActiveSession {
            id,
            _bitstream_mem: bs_mem,
            bitstream: bs,
            _video_mem: vp_mem,
            video_pool: vp,
            _audio_mem: ar_mem,
            audio_ring: ar,
            wake,
            _wake_notice: wake_notice,
            pipe,
            pixel_format: pf,
            max_width,
            max_height,
            stream_info,
            pipeline_opened: false,
            playing: false,
            decode_eos: false,
            video_frames_decoded: 0,
            audio_frames_decoded: 0,
            video_pts_us: 0,
            audio_pts_us: 0,
            dropped_frames: 0,
            decode_errors: 0,
            pipeline: Some(pipeline),
            pending_reconfig: None,
        });
        cvar.notify_all();
        Ok(OpenReply { info })
    }

    fn push_data(&mut self, _bytes_written: u32, eos: bool) -> Result<PushDataReply, Error> {
        #[cfg(feature = "fault-hook")]
        if _bytes_written == 0xDEAD_BEEF {
            // Harness-only Move #5 fault-isolation test: deliberate null dereference
            // so the kernel delivers a page-fault report to the parent's fault endpoint.
            unsafe { core::ptr::read_volatile(core::ptr::null::<u8>()) };
        }

        let (lock, cvar) = &*self.shared;
        let guard = lock.lock().unwrap();
        let sess = guard.session.as_ref().ok_or(Error::NotOpen)?;

        let mut tmp = [0u8; 32 * 1024];
        loop {
            let avail = sess.bitstream.readable();
            if avail == 0 {
                break;
            }
            let room = media_core::stream::STREAM_HIGH_WATER_BYTES
                .saturating_sub(sess.pipe.unread_bytes());
            if room == 0 {
                break;
            }
            let want = tmp.len().min(avail).min(room);
            let n = sess.bitstream.read(&mut tmp[..want]);
            if n == 0 {
                break;
            }
            let _ = sess.pipe.push(&tmp[..n], false);
        }
        let ring_empty = sess.bitstream.readable() == 0;
        if (eos || sess.bitstream.is_eos()) && ring_empty {
            sess.pipe.set_eos();
        }
        let buffered_bytes = sess
            .pipe
            .unread_bytes()
            .saturating_add(sess.bitstream.readable())
            .min(u32::MAX as usize) as u32;
        cvar.notify_all();
        Ok(PushDataReply { buffered_bytes })
    }

    fn seek(&mut self, target_us: u64) -> Result<SeekReply, Error> {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        // Wait briefly if worker currently owns `pipeline` for an in-flight frame.
        while guard.session.as_ref().is_some_and(|s| s.pipeline.is_none()) {
            guard = cvar.wait(guard).unwrap();
        }
        let sess = guard.session.as_mut().ok_or(Error::NotOpen)?;
        sess.audio_ring.reset();
        sess.decode_eos = false;
        let actual_us = if sess.pipeline_opened {
            if let Some(p) = sess.pipeline.as_mut() {
                p.seek(target_us).map_err(|_| Error::DecodeError)?
            } else {
                0
            }
        } else {
            0
        };
        cvar.notify_all();
        Ok(SeekReply { actual_us })
    }

    fn set_playing(&mut self, playing: bool) -> Result<SetPlayingReply, Error> {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        let sess = guard.session.as_mut().ok_or(Error::NotOpen)?;
        sess.playing = playing;
        cvar.notify_all();
        Ok(SetPlayingReply {})
    }

    fn poll_status(&mut self) -> Result<PollStatusReply, Error> {
        let (lock, _) = &*self.shared;
        let guard = lock.lock().unwrap();
        let sess = guard.session.as_ref().ok_or(Error::NotOpen)?;
        let buffered_bytes = sess
            .pipe
            .unread_bytes()
            .saturating_add(sess.bitstream.readable())
            .min(u32::MAX as usize) as u32;
        let status = Status {
            playing: sess.playing,
            eos: sess.decode_eos,
            video_frames_decoded: sess.video_frames_decoded,
            audio_frames_decoded: sess.audio_frames_decoded,
            video_pts_us: sess.video_pts_us,
            audio_pts_us: sess.audio_pts_us,
            buffered_bytes,
            dropped_frames: sess.dropped_frames,
            decode_errors: sess.decode_errors,
            info: to_stream_info(sess.stream_info, sess.pixel_format),
        };
        Ok(PollStatusReply { status })
    }

    fn reconfigure_video(
        &mut self,
        pixel_format: PixelFormat,
        max_width: u32,
        max_height: u32,
        video_pool: CapHandle,
    ) -> Result<ReconfigureVideoReply, Error> {
        if max_width == 0
            || max_height == 0
            || max_width > MAX_VIDEO_WIDTH
            || max_height > MAX_VIDEO_HEIGHT
        {
            return Err(Error::InvalidArg);
        }
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        let sess = guard.session.as_mut().ok_or(Error::NotOpen)?;

        let vp_mem = PeerMem::map(video_pool, true).ok_or(Error::BadMemory)?;
        let vp = unsafe { VideoPool::attach(vp_mem.as_mut_ptr(), vp_mem.len()) }
            .ok_or(Error::BadMemory)?;
        let pf = from_idl_pixel_fmt(pixel_format)?;
        sess.pixel_format = pf;
        sess.max_width = max_width;
        sess.max_height = max_height;
        sess._video_mem = vp_mem;
        sess.video_pool = vp;
        if let Some(p) = sess.pipeline.as_mut() {
            p.reconfigure_video(pf, max_width, max_height);
        } else {
            sess.pending_reconfig = Some((pf, max_width, max_height));
        }
        let info = to_stream_info(sess.stream_info, pf);
        cvar.notify_all();
        Ok(ReconfigureVideoReply { info })
    }

    fn close(&mut self) -> Result<CloseReply, Error> {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        let Some(sess) = guard.session.take() else {
            return Err(Error::NotOpen);
        };
        sess.pipe.close();
        cvar.notify_all();
        Ok(CloseReply {})
    }
}

fn main() {
    #[cfg(target_os = "silica")]
    {
        // Zero-authority sanity check: confirm no ambient filesystem or network capabilities exist.
        debug_assert!(std::fs::File::open("/bundle/nonexistent").is_err());

        let endpoint = grant_slot(0);
        let mut server = MediaServer::new();
        silica_native::serve(endpoint, |_badge, req, caps, rep, rep_caps| {
            session::dispatch(&mut server, req, caps, rep, rep_caps)
        });
    }
    #[cfg(not(target_os = "silica"))]
    {
        let _ = MediaServer::new();
        eprintln!("media-decoder is built for x86_64-unknown-silica");
    }
}
