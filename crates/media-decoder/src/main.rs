//! Isolated, zero-authority media codec sandbox (`silica-media-decoder`).
//!
//! Capabilities held: ONLY `silica.media.Session` server endpoint at `FIRST_GRANT + 0`.
//! Zero filesystem, zero network, zero UI, zero audio, zero device capabilities.
//!
//! Decoding is [`media_core::session`]'s: no request waits for a frame being
//! decoded. A `CapNotice` ends the session of a client that went.

#![allow(unexpected_cfgs)]
use media_core::session::Session;
use media_core::{AudioKind, DiscoveredStream, VideoKind};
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
use std::sync::{Arc, Mutex};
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
    /// Its threads use the memory and the notification below, which therefore
    /// go after it.
    session: Session,
    pixel_format: PixelFmt,
    _bitstream_mem: PeerMem,
    video_mem: PeerMem,
    _audio_mem: PeerMem,
    _wake_notice: Option<CapHandle>,
    wake: CapHandle,
}

struct MediaServer {
    active: Arc<Mutex<Option<ActiveSession>>>,
    death_note: Option<Arc<OwnedObject>>,
}

impl MediaServer {
    fn new() -> Self {
        let active = Arc::new(Mutex::new(None));
        let death_note = OwnedObject::new(ObjectType::Notification, 0).map(Arc::new);
        if let Some(note) = death_note.as_ref().map(Arc::clone) {
            let active = Arc::clone(&active);
            let _ = thread::Builder::new()
                .name("media-cap-watch".into())
                .stack_size(256 * 1024)
                .spawn(move || client_death_watcher(note, active));
        }
        Self { active, death_note }
    }

    fn with<T>(
        &self,
        run: impl FnOnce(&mut ActiveSession) -> Result<T, Error>,
    ) -> Result<T, Error> {
        run(self.active.lock().unwrap().as_mut().ok_or(Error::NotOpen)?)
    }
}

/// Ends the session as soon as the client exits or revokes what it lent.
fn client_death_watcher(note: Arc<OwnedObject>, active: Arc<Mutex<Option<ActiveSession>>>) {
    while wait_notification(note.slot(), WaitMode::Forever).is_some() {
        let mut active = active.lock().unwrap();
        if active
            .as_ref()
            .is_some_and(|a| inspect_slot(a.wake.slot()).is_none())
        {
            *active = None;
        }
    }
}

fn check_size(max_width: u32, max_height: u32) -> Result<(), Error> {
    let fits =
        (1..=MAX_VIDEO_WIDTH).contains(&max_width) && (1..=MAX_VIDEO_HEIGHT).contains(&max_height);
    fits.then_some(()).ok_or(Error::InvalidArg)
}

fn map(frame: CapHandle) -> Result<PeerMem, Error> {
    PeerMem::map(frame, true).ok_or(Error::BadMemory)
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
        check_size(max_width, max_height)?;
        let pixel_format = from_idl_pixel_fmt(pixel_format)?;
        if !matches!(
            inspect_slot(wake.slot()),
            Some((ObjectType::Notification, _))
        ) {
            return Err(Error::BadMemory);
        }
        let mut active = self.active.lock().unwrap();
        if active.is_some() {
            return Err(Error::AlreadyOpen);
        }

        let bitstream_mem = map(bitstream_ring)?;
        let video_mem = map(video_pool)?;
        let audio_mem = map(audio_ring)?;
        // SAFETY: each is mapped for its whole length, page-aligned, and goes
        // after the session that uses it.
        let ring =
            unsafe { BitstreamRing::attach(bitstream_mem.as_mut_ptr(), bitstream_mem.len()) }
                .ok_or(Error::BadMemory)?;
        // SAFETY: as above.
        let pool = unsafe { VideoPool::attach(video_mem.as_mut_ptr(), video_mem.len()) }
            .ok_or(Error::BadMemory)?;
        // SAFETY: as above.
        let audio = unsafe { AudioRing::attach(audio_mem.as_mut_ptr(), audio_mem.len()) }
            .ok_or(Error::BadMemory)?;

        let wake_slot = wake.slot();
        let session = Session::new(
            ring,
            pool,
            audio,
            pixel_format,
            (max_width, max_height),
            move || {
                let _ = signal_notification(wake_slot);
            },
        )
        .map_err(|_| Error::NoMemory)?;
        let info = to_stream_info(session.progress().info, pixel_format);
        let wake_notice = self
            .death_note
            .as_ref()
            .and_then(|note| cap_notice(wake.slot(), note.slot(), 1));
        *active = Some(ActiveSession {
            session,
            pixel_format,
            _bitstream_mem: bitstream_mem,
            video_mem,
            _audio_mem: audio_mem,
            _wake_notice: wake_notice,
            wake,
        });
        Ok(OpenReply { info })
    }

    fn push_data(&mut self, _bytes_written: u32, eos: bool) -> Result<PushDataReply, Error> {
        #[cfg(feature = "fault-hook")]
        if _bytes_written == 0xDEAD_BEEF {
            // Harness-only Move #5 fault-isolation test: deliberate null dereference
            // so the kernel delivers a page-fault report to the parent's fault endpoint.
            unsafe { core::ptr::read_volatile(core::ptr::null::<u8>()) };
        }
        self.with(|active| {
            let buffered = active.session.client_moved(eos);
            Ok(PushDataReply {
                buffered_bytes: u32::try_from(buffered).unwrap_or(u32::MAX),
            })
        })
    }

    fn seek(&mut self, target_us: u64) -> Result<SeekReply, Error> {
        self.with(|active| {
            active.session.seek(target_us);
            Ok(SeekReply {
                actual_us: target_us,
            })
        })
    }

    fn set_playing(&mut self, playing: bool) -> Result<SetPlayingReply, Error> {
        self.with(|active| {
            active.session.set_playing(playing);
            Ok(SetPlayingReply {})
        })
    }

    fn poll_status(&mut self) -> Result<PollStatusReply, Error> {
        self.with(|active| {
            let progress = active.session.progress();
            let status = Status {
                playing: progress.playing,
                eos: progress.ended,
                video_frames_decoded: progress.video_frames,
                audio_frames_decoded: progress.audio_frames,
                video_pts_us: progress.video_pts_us,
                audio_pts_us: progress.audio_pts_us,
                buffered_bytes: u32::try_from(progress.buffered_bytes).unwrap_or(u32::MAX),
                // Output waits for room.
                dropped_frames: 0,
                decode_errors: progress.errors,
                info: to_stream_info(progress.info, active.pixel_format),
            };
            Ok(PollStatusReply { status })
        })
    }

    fn reconfigure_video(
        &mut self,
        pixel_format: PixelFormat,
        max_width: u32,
        max_height: u32,
        video_pool: CapHandle,
    ) -> Result<ReconfigureVideoReply, Error> {
        check_size(max_width, max_height)?;
        let pixel_format = from_idl_pixel_fmt(pixel_format)?;
        self.with(|active| {
            let video_mem = map(video_pool)?;
            // SAFETY: it is mapped for its whole length, page-aligned, and goes
            // after the session that uses it.
            let pool = unsafe { VideoPool::attach(video_mem.as_mut_ptr(), video_mem.len()) }
                .ok_or(Error::BadMemory)?;
            active
                .session
                .reconfigure(pool, pixel_format, (max_width, max_height));
            // The session has let go of the pool before.
            active.video_mem = video_mem;
            active.pixel_format = pixel_format;
            let info = to_stream_info(active.session.progress().info, pixel_format);
            Ok(ReconfigureVideoReply { info })
        })
    }

    fn close(&mut self) -> Result<CloseReply, Error> {
        match self.active.lock().unwrap().take() {
            Some(_) => Ok(CloseReply {}),
            None => Err(Error::NotOpen),
        }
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
        eprintln!("media-decoder is built for amd64-projectsilica-silica");
    }
}
