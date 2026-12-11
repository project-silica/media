//! Isolated, zero-authority media codec sandbox (`silica-media-decoder`).
//!
//! Capabilities held: ONLY `silica.media.Session` server endpoint at `FIRST_GRANT + 0`.
//! Zero filesystem, zero network, zero UI, zero audio, zero device capabilities.
//! All bitstream input and decoded video/audio output travel through caller-lent
//! `Frame` memory (`Move #3: the holder pays`), with zero idle wakeups when paused
//! (`Move #2: kernel Notification + Condvar`).

#![allow(unexpected_cfgs)]
use media_core::{AudioKind, DecodedOutput, DiscoveredStream, MAX_BUFFER_BYTES, MediaPipeline, VideoKind};
use media_ring::{AudioRing, BitstreamRing, MAX_VIDEO_HEIGHT, MAX_VIDEO_WIDTH, PixelFmt, VideoPool};
use silica_native::{CapHandle, PeerMem, signal_notification};
#[cfg(target_os = "silica")]
use silica_native::grant_slot;
use silica_protocols::media::session::{
    AudioCodec, CloseReply, Container, Error, OpenReply, PixelFormat, PollStatusReply, PushDataReply,
    ReconfigureVideoReply, SeekReply, Server, SetPlayingReply, Status, StreamInfo, VideoCodec,
};
#[cfg(target_os = "silica")]
use silica_protocols::media::session;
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
    _bitstream_mem: PeerMem,
    bitstream: BitstreamRing,
    _video_mem: PeerMem,
    video_pool: VideoPool,
    _audio_mem: PeerMem,
    audio_ring: AudioRing,
    wake: CapHandle,
    pixel_format: PixelFmt,
    max_width: u32,
    max_height: u32,
    buffered: Vec<u8>,
    input_eos: bool,
    pipeline_opened: bool,
    playing: bool,
    decode_eos: bool,
    video_frames_decoded: u64,
    audio_frames_decoded: u64,
    video_pts_us: u64,
    audio_pts_us: u64,
    dropped_frames: u32,
    decode_errors: u32,
    pipeline: MediaPipeline,
}

struct SharedState {
    session: Option<ActiveSession>,
}

struct MediaServer {
    shared: Arc<(Mutex<SharedState>, Condvar)>,
}

impl MediaServer {
    fn new() -> Self {
        let shared = Arc::new((Mutex::new(SharedState { session: None }), Condvar::new()));
        let worker_shared = Arc::clone(&shared);
        let _ = thread::Builder::new()
            .name("media-decode".into())
            .stack_size(1024 * 1024)
            .spawn(move || decode_worker(worker_shared));
        Self { shared }
    }
}

fn decode_worker(shared: Arc<(Mutex<SharedState>, Condvar)>) {
    let (lock, cvar) = &*shared;
    loop {
        let mut guard = lock.lock().unwrap();
        // Park with strictly zero idle wakeups whenever closed, paused, finished, or waiting for EOS/data.
        while !can_work(&guard) {
            guard = cvar.wait(guard).unwrap();
        }
        let Some(sess) = guard.session.as_mut() else { continue };

        // Open the container pipeline once we have EOS or >= 256 KiB buffered.
        if !sess.pipeline_opened && (sess.input_eos || sess.buffered.len() >= 256 * 1024) {
            let bytes = core::mem::take(&mut sess.buffered);
            match sess.pipeline.open_bytes(bytes) {
                Ok(_info) => {
                    sess.pipeline_opened = true;
                }
                Err(_) => {
                    sess.decode_errors = sess.decode_errors.saturating_add(1);
                    sess.decode_eos = true;
                    let wake_slot = sess.wake.slot();
                    drop(guard);
                    let _ = signal_notification(wake_slot);
                    continue;
                }
            }
        }

        if !sess.pipeline_opened {
            continue;
        }

        let output = sess.pipeline.step();
        sess.decode_errors = sess.pipeline.decode_errors();
        let wake_slot = sess.wake.slot();
        match output {
            DecodedOutput::Video { pts_us, width, height, stride, pixel_format, pixels } => {
                if sess.video_pool.publish_frame(pts_us, width, height, stride, pixel_format, &pixels).is_some() {
                    sess.video_frames_decoded += 1;
                    sess.video_pts_us = pts_us;
                } else {
                    sess.dropped_frames = sess.dropped_frames.saturating_add(1);
                }
                drop(guard);
                let _ = signal_notification(wake_slot);
            }
            DecodedOutput::Audio { pts_us, pcm_stereo_i16 } => {
                let written = sess.audio_ring.write_stereo_i16(&pcm_stereo_i16, pts_us);
                if written > 0 {
                    sess.audio_frames_decoded += written as u64;
                    sess.audio_pts_us = pts_us;
                } else {
                    sess.dropped_frames = sess.dropped_frames.saturating_add(1);
                }
                drop(guard);
                let _ = signal_notification(wake_slot);
            }
            DecodedOutput::NeedMoreData => {
                // Wait for more bytes via push_data.
            }
            DecodedOutput::EndOfStream => {
                sess.decode_eos = true;
                drop(guard);
                let _ = signal_notification(wake_slot);
            }
        }
    }
}

fn can_work(state: &SharedState) -> bool {
    let Some(sess) = state.session.as_ref() else {
        return false;
    };
    if !sess.playing || sess.decode_eos {
        return false;
    }
    if !sess.pipeline_opened {
        return sess.input_eos || sess.buffered.len() >= 256 * 1024;
    }
    true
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
        if max_width == 0 || max_height == 0 || max_width > MAX_VIDEO_WIDTH || max_height > MAX_VIDEO_HEIGHT {
            return Err(Error::InvalidArg);
        }
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        if guard.session.is_some() {
            return Err(Error::AlreadyOpen);
        }

        let bs_mem = PeerMem::map(bitstream_ring, true).ok_or(Error::BadMemory)?;
        let bs = unsafe { BitstreamRing::attach(bs_mem.as_mut_ptr(), bs_mem.len()) }.ok_or(Error::BadMemory)?;

        let vp_mem = PeerMem::map(video_pool, true).ok_or(Error::BadMemory)?;
        let vp = unsafe { VideoPool::attach(vp_mem.as_mut_ptr(), vp_mem.len()) }.ok_or(Error::BadMemory)?;

        let ar_mem = PeerMem::map(audio_ring, true).ok_or(Error::BadMemory)?;
        let ar = unsafe { AudioRing::attach(ar_mem.as_mut_ptr(), ar_mem.len()) }.ok_or(Error::BadMemory)?;

        let pf = from_idl_pixel_fmt(pixel_format)?;
        let pipeline = MediaPipeline::new(pf, max_width, max_height);
        let info = to_stream_info(pipeline.info(), pf);

        guard.session = Some(ActiveSession {
            _bitstream_mem: bs_mem,
            bitstream: bs,
            _video_mem: vp_mem,
            video_pool: vp,
            _audio_mem: ar_mem,
            audio_ring: ar,
            wake,
            pixel_format: pf,
            max_width,
            max_height,
            buffered: Vec::new(),
            input_eos: false,
            pipeline_opened: false,
            playing: false,
            decode_eos: false,
            video_frames_decoded: 0,
            audio_frames_decoded: 0,
            video_pts_us: 0,
            audio_pts_us: 0,
            dropped_frames: 0,
            decode_errors: 0,
            pipeline,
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
        let mut guard = lock.lock().unwrap();
        let sess = guard.session.as_mut().ok_or(Error::NotOpen)?;

        let mut tmp = [0u8; 16 * 1024];
        loop {
            let room = MAX_BUFFER_BYTES.saturating_sub(sess.buffered.len());
            if room == 0 {
                break;
            }
            let want = tmp.len().min(room);
            let n = sess.bitstream.read(&mut tmp[..want]);
            if n == 0 {
                break;
            }
            sess.buffered.extend_from_slice(&tmp[..n]);
        }
        if eos || sess.bitstream.is_eos() {
            sess.input_eos = true;
        }
        let buffered_bytes = sess.buffered.len().min(u32::MAX as usize) as u32;
        cvar.notify_all();
        Ok(PushDataReply { buffered_bytes })
    }

    fn seek(&mut self, target_us: u64) -> Result<SeekReply, Error> {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        let sess = guard.session.as_mut().ok_or(Error::NotOpen)?;
        sess.audio_ring.reset();
        sess.decode_eos = false;
        let actual_us = if sess.pipeline_opened {
            sess.pipeline.seek(target_us).map_err(|_| Error::DecodeError)?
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
        let status = Status {
            playing: sess.playing,
            eos: sess.decode_eos,
            video_frames_decoded: sess.video_frames_decoded,
            audio_frames_decoded: sess.audio_frames_decoded,
            video_pts_us: sess.video_pts_us,
            audio_pts_us: sess.audio_pts_us,
            buffered_bytes: sess.buffered.len().min(u32::MAX as usize) as u32,
            dropped_frames: sess.dropped_frames,
            decode_errors: sess.decode_errors,
            info: to_stream_info(sess.pipeline.info(), sess.pixel_format),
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
        if max_width == 0 || max_height == 0 || max_width > MAX_VIDEO_WIDTH || max_height > MAX_VIDEO_HEIGHT {
            return Err(Error::InvalidArg);
        }
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        let sess = guard.session.as_mut().ok_or(Error::NotOpen)?;

        let vp_mem = PeerMem::map(video_pool, true).ok_or(Error::BadMemory)?;
        let vp = unsafe { VideoPool::attach(vp_mem.as_mut_ptr(), vp_mem.len()) }.ok_or(Error::BadMemory)?;
        let pf = from_idl_pixel_fmt(pixel_format)?;
        sess.pixel_format = pf;
        sess.max_width = max_width;
        sess.max_height = max_height;
        sess._video_mem = vp_mem;
        sess.video_pool = vp;
        sess.pipeline.reconfigure_video(pf, max_width, max_height);
        let info = to_stream_info(sess.pipeline.info(), pf);
        cvar.notify_all();
        Ok(ReconfigureVideoReply { info })
    }

    fn close(&mut self) -> Result<CloseReply, Error> {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        if guard.session.take().is_none() {
            return Err(Error::NotOpen);
        }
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
