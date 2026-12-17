//! Multi-container streaming demuxer + unified AV1/VP8/VP9/H.264 + Opus/AAC/Vorbis/MP3/FLAC/PCM
//! decoder & real-time WebRTC encoder pipeline.
//!
//! Strictly bounded against hostile inputs:
//! - Hard resolution ceiling: `3840x2160` (`MAX_VIDEO_WIDTH` x `MAX_VIDEO_HEIGHT`).
//! - Hard packet ceiling: `8 MiB` (`MAX_PACKET_BYTES`).
//! - Bounded streaming sliding window (`STREAM_WINDOW_BYTES = 4 MiB`) supporting
//!   arbitrarily large streams (> 32 MiB, > 1 GiB) with zero whole-file truncation.

pub mod av1;
pub mod h264;
pub mod session;
pub mod stream;

pub use libopus_silica::{OpusApplication, OpusEncoder, OpusRawDecoder};
pub use libvpx_silica::{VpxCodec, VpxEncodedPacket, VpxEncoder};

use crate::av1::{Av1Decoder, is_animated_avif};
use crate::h264::H264Decoder;
use crate::stream::{RingMediaSource, StreamPipe};
use libvpx_silica::{VpxChroma, VpxColorMatrix, VpxDecoder};
use media_ring::{
    AudioResampler, ChromaLayout, ColorMatrix, ColorRange, MAX_VIDEO_HEIGHT, MAX_VIDEO_WIDTH,
    OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ, PixelFmt, yuv_to_bgra8888, yuv_to_nv12,
};
use std::collections::VecDeque;
use std::io::Cursor;
use std::sync::Arc;
use symphonia::core::audio::sample::Sample;
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::codecs::video::well_known::{
    CODEC_ID_AV1, CODEC_ID_H264, CODEC_ID_VP8, CODEC_ID_VP9,
};
use symphonia::core::common::Tier;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, SeekMode, SeekTo};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::units::{Duration, Time, TimeBase};
use symphonia_opus::OpusDecoder;

/// Maximum compressed packet size accepted by the pipeline (8 MiB).
pub const MAX_PACKET_BYTES: usize = 8 * 1024 * 1024;
/// How far the time of an audio packet may be from the end of the one before
/// without there being a gap.
const AUDIO_JITTER_US: u64 = 40_000;
/// Damaged packets an input may have before it is given up.
const MAX_ERRORS: u32 = 10_000;
/// Packets in a row from which no sound and no packet for the video decoder
/// came, after which no more are read. A file of a few kilobytes can claim
/// billions of them.
const MAX_IDLE_PACKETS: u32 = 100_000;
/// Packets in a row without a picture after which a video track is given up.
/// Codecs hold back a few dozen at most.
const MAX_BLIND_PACKETS: u32 = 2_000;
/// Maximum single in-memory `open_bytes` input size (32 MiB; streaming via `open_streaming` is unbounded).
pub const MAX_BUFFER_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoKind {
    None,
    Av1,
    Vp9,
    Vp8,
    H264,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioKind {
    None,
    Opus,
    Aac,
    Vorbis,
    Mp3,
    Flac,
    Pcm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscoveredStream {
    pub video_codec: VideoKind,
    pub audio_codec: AudioKind,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub audio_sample_rate_hz: u32,
    pub audio_channels: u32,
    pub duration_us: u64,
}

impl Default for DiscoveredStream {
    fn default() -> Self {
        Self {
            video_codec: VideoKind::None,
            audio_codec: AudioKind::None,
            width: 0,
            height: 0,
            fps_num: 30,
            fps_den: 1,
            audio_sample_rate_hz: OUTPUT_SAMPLE_RATE_HZ,
            audio_channels: OUTPUT_CHANNELS,
            duration_us: 0,
        }
    }
}

/// One decoded output item yielded by [`MediaPipeline::step`].
#[derive(Clone, Debug)]
pub enum DecodedOutput {
    Video {
        pts_us: u64,
        width: u32,
        height: u32,
        stride: u32,
        pixel_format: PixelFmt,
        pixels: Vec<u8>,
    },
    Audio {
        pts_us: u64,
        /// Interleaved 48 kHz stereo S16LE samples.
        pcm_stereo_i16: Vec<i16>,
    },
    NeedMoreData,
    EndOfStream,
}

/// What [`MediaPipeline::read`] found next in the input.
pub enum Read {
    /// A packet of the video track.
    Video {
        pts_us: u64,
        data: Box<[u8]>,
    },
    /// Interleaved 48 kHz stereo S16LE samples.
    Audio {
        pts_us: u64,
        pcm_stereo_i16: Vec<i16>,
    },
    /// Reading was told to stop ([`StreamPipe::interrupt`]).
    Stopped,
    End,
}

enum VideoEngine {
    Av1(Av1Decoder),
    Vpx(VpxDecoder),
    H264(H264Decoder),
}

/// One decoded picture.
#[derive(Clone, Debug)]
pub struct Frame {
    pub pts_us: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub pixel_format: PixelFmt,
    pub pixels: Vec<u8>,
}

/// The decoder of a stream's video track: packets in, frames out in the order
/// they are shown. It may be taken out of its [`MediaPipeline`] and run on a
/// thread of its own.
pub struct VideoTrack {
    /// None for a still picture, which is decoded already.
    engine: Option<VideoEngine>,
    pixel_format: PixelFmt,
    max_width: u32,
    max_height: u32,
    /// Width and height of the frame decoded last.
    size: (u32, u32),
    last_pts_us: u64,
    errors: u32,
    /// Packets in a row that gave no picture.
    blind: u32,
    frames: VecDeque<Frame>,
}

impl VideoTrack {
    fn new(engine: Option<VideoEngine>, pipeline: &MediaPipeline) -> Self {
        Self {
            engine,
            pixel_format: pipeline.pixel_format,
            max_width: pipeline.max_width,
            max_height: pipeline.max_height,
            size: (0, 0),
            last_pts_us: 0,
            errors: 0,
            blind: 0,
            frames: VecDeque::new(),
        }
    }

    /// The next decoded frame.
    pub fn take(&mut self) -> Option<Frame> {
        self.frames.pop_front()
    }

    pub fn errors(&self) -> u32 {
        self.errors
    }

    /// No picture comes of this track.
    pub fn is_hopeless(&self) -> bool {
        self.blind > MAX_BLIND_PACKETS
    }

    /// Change what later frames are decoded to.
    pub fn reconfigure(&mut self, pixel_format: PixelFmt, max_width: u32, max_height: u32) {
        self.pixel_format = pixel_format;
        self.max_width = max_width.clamp(16, MAX_VIDEO_WIDTH);
        self.max_height = max_height.clamp(16, MAX_VIDEO_HEIGHT);
    }

    /// Forget what was decoded so far: the next packet is a key frame's.
    pub fn flush(&mut self) {
        self.frames.clear();
        self.blind = 0;
        match self.engine.as_mut() {
            Some(VideoEngine::Av1(d)) => d.flush(),
            Some(VideoEngine::H264(d)) => d.reset(),
            Some(VideoEngine::Vpx(d)) => {
                let _ = d.reset();
            }
            None => {}
        }
    }

    /// Decode one packet of the track into [`Self::take`]'s queue.
    pub fn decode(&mut self, pkt: &[u8], pts_us: u64) {
        let Some(mut engine) = self.engine.take() else {
            return;
        };
        self.blind += 1;
        match &mut engine {
            VideoEngine::Av1(dec) => {
                match dec.decode_with_pts(pkt, pts_us, self.max_width, self.max_height) {
                    Ok(frames) => {
                        for f in frames {
                            let out_pts = f.pts_us.unwrap_or(pts_us);
                            self.push_yuv_frame(
                                out_pts,
                                f.width,
                                f.height,
                                &f.y,
                                f.y_stride,
                                &f.u,
                                &f.v,
                                f.uv_stride,
                                f.layout,
                                f.matrix,
                                f.range,
                            );
                        }
                    }
                    Err(_) => self.errors = self.errors.saturating_add(1),
                }
            }
            VideoEngine::Vpx(dec) => {
                match dec.decode_with_pts(pkt, pts_us, self.max_width, self.max_height) {
                    Ok(frames) => {
                        for f in frames {
                            let out_pts = f.pts_us.unwrap_or(pts_us);
                            let layout = vpx_chroma_to_ring(f.chroma);
                            let matrix = vpx_matrix_to_ring(f.matrix);
                            let range = if f.full_range {
                                ColorRange::Full
                            } else {
                                ColorRange::Limited
                            };
                            self.push_yuv_frame(
                                out_pts,
                                f.width,
                                f.height,
                                &f.y,
                                f.y_stride,
                                &f.u,
                                &f.v,
                                f.uv_stride,
                                layout,
                                matrix,
                                range,
                            );
                        }
                    }
                    Err(_) => self.errors = self.errors.saturating_add(1),
                }
            }
            VideoEngine::H264(dec) => {
                match dec.decode_with_pts(pkt, pts_us, self.max_width, self.max_height) {
                    Ok(Some(f)) => {
                        let out_pts = f.pts_us.unwrap_or(pts_us);
                        let matrix = if f.width >= 1280 || f.height >= 720 {
                            ColorMatrix::Bt709
                        } else {
                            ColorMatrix::Bt601
                        };
                        self.push_yuv_frame(
                            out_pts,
                            f.width,
                            f.height,
                            &f.y,
                            f.y_stride,
                            &f.u,
                            &f.v,
                            f.uv_stride,
                            ChromaLayout::I420,
                            matrix,
                            ColorRange::Limited,
                        );
                    }
                    Ok(None) => {}
                    Err(_) => self.errors = self.errors.saturating_add(1),
                }
            }
        }
        self.engine = Some(engine);
    }

    /// After the last packet: the frames the codec still holds.
    pub fn drain(&mut self) {
        let Some(mut engine) = self.engine.take() else {
            return;
        };
        let fallback_pts = self.last_pts_us;
        match &mut engine {
            VideoEngine::Av1(dec) => {
                if let Ok(frames) = dec.drain(self.max_width, self.max_height) {
                    for f in frames {
                        let out_pts = f.pts_us.unwrap_or(fallback_pts);
                        self.push_yuv_frame(
                            out_pts,
                            f.width,
                            f.height,
                            &f.y,
                            f.y_stride,
                            &f.u,
                            &f.v,
                            f.uv_stride,
                            f.layout,
                            f.matrix,
                            f.range,
                        );
                    }
                }
            }
            VideoEngine::Vpx(dec) => {
                if let Ok(frames) = dec.drain(self.max_width, self.max_height) {
                    for f in frames {
                        let out_pts = f.pts_us.unwrap_or(fallback_pts);
                        let layout = vpx_chroma_to_ring(f.chroma);
                        let matrix = vpx_matrix_to_ring(f.matrix);
                        let range = if f.full_range {
                            ColorRange::Full
                        } else {
                            ColorRange::Limited
                        };
                        self.push_yuv_frame(
                            out_pts,
                            f.width,
                            f.height,
                            &f.y,
                            f.y_stride,
                            &f.u,
                            &f.v,
                            f.uv_stride,
                            layout,
                            matrix,
                            range,
                        );
                    }
                }
            }
            VideoEngine::H264(dec) => {
                if let Ok(frames) = dec.drain(self.max_width, self.max_height) {
                    for f in frames {
                        let out_pts = f.pts_us.unwrap_or(fallback_pts);
                        let matrix = if f.width >= 1280 || f.height >= 720 {
                            ColorMatrix::Bt709
                        } else {
                            ColorMatrix::Bt601
                        };
                        self.push_yuv_frame(
                            out_pts,
                            f.width,
                            f.height,
                            &f.y,
                            f.y_stride,
                            &f.u,
                            &f.v,
                            f.uv_stride,
                            ChromaLayout::I420,
                            matrix,
                            ColorRange::Limited,
                        );
                    }
                }
            }
        }
        self.engine = Some(engine);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_yuv_frame(
        &mut self,
        pts_us: u64,
        width: u32,
        height: u32,
        y: &[u8],
        y_stride: usize,
        u: &[u8],
        v: &[u8],
        uv_stride: usize,
        layout: ChromaLayout,
        matrix: ColorMatrix,
        range: ColorRange,
    ) {
        self.size = (width, height);
        self.last_pts_us = pts_us;
        self.blind = 0;
        let mut pixels = Vec::new();
        let stride = match self.pixel_format {
            PixelFmt::Bgra8888 => {
                yuv_to_bgra8888(
                    y,
                    y_stride,
                    u,
                    uv_stride,
                    v,
                    uv_stride,
                    width as usize,
                    height as usize,
                    layout,
                    matrix,
                    range,
                    &mut pixels,
                );
                width * 4
            }
            PixelFmt::Nv12 => {
                yuv_to_nv12(
                    y,
                    y_stride,
                    u,
                    uv_stride,
                    v,
                    uv_stride,
                    width as usize,
                    height as usize,
                    layout,
                    &mut pixels,
                );
                width
            }
        };
        self.frames.push_back(Frame {
            pts_us,
            width,
            height,
            stride,
            pixel_format: self.pixel_format,
            pixels,
        });
    }
}

enum DemuxerState {
    Symphonia {
        format: Box<dyn FormatReader>,
        video_track_id: Option<u32>,
        video_tb: (u32, u32),
        audio_track_id: Option<u32>,
        audio_tb: (u32, u32),
        audio_dec: Option<Box<dyn AudioDecoder>>,
        audio_resampler: AudioResampler,
        audio_rate: u32,
        audio_channels: usize,
        next_audio_pts_us: Option<u64>,
    },
    Ivf {
        data: Vec<u8>,
        pos: usize,
        fps_num: u32,
        fps_den: u32,
    },
    AnnexB {
        units: Vec<Vec<u8>>,
        idx: usize,
    },
    /// Nothing is left to read: the track has its one frame.
    Still,
}

/// Complete bounded media demuxer & multi-codec decoder pipeline.
pub struct MediaPipeline {
    pixel_format: PixelFmt,
    max_width: u32,
    max_height: u32,
    info: DiscoveredStream,
    video: Option<VideoTrack>,
    demux: Option<DemuxerState>,
    /// Where the input comes from, if it can be told to stop.
    pipe: Option<Arc<StreamPipe>>,
    /// The video track was drained after its last packet.
    drained: bool,
    /// Packets in a row that were of no use.
    idle: u32,
    without_video: bool,
    errors: u32,
}

impl MediaPipeline {
    pub fn new(pixel_format: PixelFmt, max_width: u32, max_height: u32) -> Self {
        Self {
            pixel_format,
            max_width: max_width.clamp(16, MAX_VIDEO_WIDTH),
            max_height: max_height.clamp(16, MAX_VIDEO_HEIGHT),
            info: DiscoveredStream::default(),
            video: None,
            demux: None,
            pipe: None,
            drained: false,
            idle: 0,
            without_video: false,
            errors: 0,
        }
    }

    pub fn reconfigure_video(&mut self, pixel_format: PixelFmt, max_width: u32, max_height: u32) {
        self.pixel_format = pixel_format;
        self.max_width = max_width.clamp(16, MAX_VIDEO_WIDTH);
        self.max_height = max_height.clamp(16, MAX_VIDEO_HEIGHT);
        if let Some(video) = self.video.as_mut() {
            video.reconfigure(pixel_format, max_width, max_height);
        }
    }

    pub fn info(&self) -> DiscoveredStream {
        let mut info = self.info;
        if let Some(VideoTrack { size: (w, h), .. }) = self.video
            && w != 0
        {
            (info.width, info.height) = (w, h);
        }
        info
    }

    pub fn decode_errors(&self) -> u32 {
        self.errors + self.video.as_ref().map_or(0, VideoTrack::errors)
    }

    /// Take the video track's decoder out, to be given the packets
    /// [`Self::read`] yields.
    pub fn take_video(&mut self) -> Option<VideoTrack> {
        self.video.take()
    }

    /// Yield no more packets of the video track until the next seek.
    pub fn give_up_video(&mut self) {
        self.without_video = true;
    }

    /// Open a live streaming `StreamPipe` with zero whole-file size cap and zero
    /// 256 KiB truncation: sniffs the initial header prefix and streams MP4/WebM/MKV/Ogg/FLAC/MP3
    /// directly through Symphonia's `MediaSource` (or decodes small still/IVF/Annex-B streams).
    pub fn open_streaming(
        &mut self,
        pipe: Arc<StreamPipe>,
    ) -> Result<DiscoveredStream, &'static str> {
        self.pipe = Some(Arc::clone(&pipe));
        let prefix = pipe.peek_prefix(64, 4096);
        if prefix.is_empty() {
            return Err("empty stream");
        }
        // Still AVIF, IVF, and raw Annex-B are read cleanly when small/EOS; animated AVIF (`avis`)
        // and all standard containers stream directly via `RingMediaSource`!
        let is_still_avif = looks_like_avif(&prefix) && !is_animated_avif(&prefix);
        if is_still_avif
            || (prefix.len() >= 32 && &prefix[0..4] == b"DKIF")
            || looks_like_raw_annexb(&prefix)
        {
            let mut full = Vec::new();
            let mut src = RingMediaSource::new(Arc::clone(&pipe));
            let mut tmp = [0u8; 32 * 1024];
            while full.len() < MAX_BUFFER_BYTES {
                let want = tmp.len().min(MAX_BUFFER_BYTES - full.len());
                match std::io::Read::read(&mut src, &mut tmp[..want]) {
                    Ok(0) => break,
                    Ok(n) => full.extend_from_slice(&tmp[..n]),
                    Err(_) => break,
                }
            }
            return self.open_bytes(full);
        }

        self.video = None;
        self.demux = None;
        (self.drained, self.idle, self.without_video) = (false, 0, false);
        self.info = DiscoveredStream::default();

        self.open_symphonia_source(Box::new(RingMediaSource::new(pipe)))
    }

    /// Initialize demuxers and codecs from in-memory container bytes (`<= MAX_BUFFER_BYTES`).
    pub fn open_bytes(&mut self, data: Vec<u8>) -> Result<DiscoveredStream, &'static str> {
        if data.is_empty() || data.len() > MAX_BUFFER_BYTES {
            return Err("invalid input size");
        }
        self.video = None;
        self.demux = None;
        (self.drained, self.idle, self.without_video) = (false, 0, false);
        self.info = DiscoveredStream::default();

        // 1. Check for still AVIF image (`avif`/`mif1`, NOT animated `avis` with `moov` track).
        if looks_like_avif(&data) && !is_animated_avif(&data) {
            let img = crate::av1::decode_avif(&data)?;
            if img.width > self.max_width || img.height > self.max_height {
                return Err("AVIF dimensions exceed bounds");
            }
            self.info = DiscoveredStream {
                video_codec: VideoKind::Av1,
                audio_codec: AudioKind::None,
                width: img.width,
                height: img.height,
                fps_num: 1,
                fps_den: 1,
                audio_sample_rate_hz: 0,
                audio_channels: 0,
                duration_us: 0,
            };
            let mut track = VideoTrack::new(None, self);
            track.frames.push_back(Frame {
                pts_us: 0,
                width: img.width,
                height: img.height,
                stride: img.width * 4,
                pixel_format: PixelFmt::Bgra8888,
                pixels: img.bgra,
            });
            self.video = Some(track);
            self.demux = Some(DemuxerState::Still);
            return Ok(self.info);
        }

        // 2. Check for standard IVF container (`DKIF`).
        if data.len() >= 32 && &data[0..4] == b"DKIF" {
            return self.open_ivf(data);
        }

        // 3. Check for raw Annex-B H.264 stream (`00 00 00 01` or `00 00 01`).
        if looks_like_raw_annexb(&data) {
            return self.open_annexb(&data);
        }

        // 4. Probe MP4/ISOBMFF/animated-AVIF, WebM/MKV, Ogg, MP3, FLAC, WAV via Symphonia 0.6.1 + Opus.
        self.open_symphonia_source(Box::new(Cursor::new(data)))
    }

    fn open_ivf(&mut self, data: Vec<u8>) -> Result<DiscoveredStream, &'static str> {
        let fourcc = &data[8..12];
        let width = u32::from(u16::from_le_bytes([data[12], data[13]]));
        let height = u32::from(u16::from_le_bytes([data[14], data[15]]));
        if width == 0 || height == 0 || width > self.max_width || height > self.max_height {
            return Err("IVF dimensions exceed bounds");
        }
        let fps_num = u32::from_le_bytes([data[16], data[17], data[18], data[19]]).max(1);
        let fps_den = u32::from_le_bytes([data[20], data[21], data[22], data[23]]).max(1);

        let (vkind, engine) = match fourcc {
            b"AV01" => (
                VideoKind::Av1,
                VideoEngine::Av1(
                    Av1Decoder::new(self.max_width, self.max_height)
                        .map_err(|_| "av1 init failed")?,
                ),
            ),
            b"VP90" => (
                VideoKind::Vp9,
                VideoEngine::Vpx(VpxDecoder::new(VpxCodec::Vp9).map_err(|_| "vp9 init failed")?),
            ),
            b"VP80" => (
                VideoKind::Vp8,
                VideoEngine::Vpx(VpxDecoder::new(VpxCodec::Vp8).map_err(|_| "vp8 init failed")?),
            ),
            _ => return Err("unsupported IVF FourCC"),
        };

        self.info = DiscoveredStream {
            video_codec: vkind,
            audio_codec: AudioKind::None,
            width,
            height,
            fps_num,
            fps_den,
            audio_sample_rate_hz: 0,
            audio_channels: 0,
            duration_us: 0,
        };
        self.video = Some(VideoTrack::new(Some(engine), self));
        self.demux = Some(DemuxerState::Ivf {
            data,
            pos: 32,
            fps_num,
            fps_den,
        });
        Ok(self.info)
    }

    fn open_annexb(&mut self, data: &[u8]) -> Result<DiscoveredStream, &'static str> {
        let units = split_annexb_access_units(data);
        if units.is_empty() {
            return Err("empty Annex-B stream");
        }
        let dec = H264Decoder::new(None)?;
        self.info = DiscoveredStream {
            video_codec: VideoKind::H264,
            audio_codec: AudioKind::None,
            width: 0,
            height: 0,
            fps_num: 30,
            fps_den: 1,
            audio_sample_rate_hz: 0,
            audio_channels: 0,
            duration_us: 0,
        };
        self.video = Some(VideoTrack::new(Some(VideoEngine::H264(dec)), self));
        self.demux = Some(DemuxerState::AnnexB { units, idx: 0 });
        Ok(self.info)
    }

    fn open_symphonia_source(
        &mut self,
        source: Box<dyn MediaSource>,
    ) -> Result<DiscoveredStream, &'static str> {
        let mss = MediaSourceStream::new(source, Default::default());
        let probe = symphonia::default::get_probe();
        let format = probe
            .probe(
                &Hint::new(),
                mss,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .map_err(|_| "unsupported or malformed container")?;

        let mut registry = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut registry);
        registry.register_audio_decoder_at_tier::<OpusDecoder>(Tier::Fallback);

        let mut video_track_id = None;
        let mut video_tb = (1u32, 1000u32);
        let mut audio_track_id = None;
        let mut audio_tb = (1u32, 48000u32);
        let mut audio_dec = None;
        let mut audio_rate = OUTPUT_SAMPLE_RATE_HZ;
        let mut audio_channels = OUTPUT_CHANNELS as usize;

        for track in format.tracks() {
            let Some(params) = track.codec_params.as_ref() else {
                continue;
            };
            match params {
                symphonia::core::codecs::CodecParameters::Video(vp) if video_track_id.is_none() => {
                    let (vkind, engine) = match vp.codec {
                        CODEC_ID_AV1 => (
                            VideoKind::Av1,
                            VideoEngine::Av1(
                                Av1Decoder::new(self.max_width, self.max_height)
                                    .map_err(|_| "av1 init failed")?,
                            ),
                        ),
                        CODEC_ID_VP9 => (
                            VideoKind::Vp9,
                            VideoEngine::Vpx(
                                VpxDecoder::new(VpxCodec::Vp9).map_err(|_| "vp9 init failed")?,
                            ),
                        ),
                        CODEC_ID_VP8 => (
                            VideoKind::Vp8,
                            VideoEngine::Vpx(
                                VpxDecoder::new(VpxCodec::Vp8).map_err(|_| "vp8 init failed")?,
                            ),
                        ),
                        CODEC_ID_H264 => {
                            let extra = vp.extra_data.first().map(|e| e.data.as_ref());
                            (VideoKind::H264, VideoEngine::H264(H264Decoder::new(extra)?))
                        }
                        _ => continue,
                    };
                    let (w, h) = (vp.width.unwrap_or(0) as u32, vp.height.unwrap_or(0) as u32);
                    if w > self.max_width || h > self.max_height {
                        return Err("video dimensions exceed bounds");
                    }
                    self.info.video_codec = vkind;
                    self.info.width = w;
                    self.info.height = h;
                    if let Some(tb) = track.time_base {
                        video_tb = (tb.numer.get(), tb.denom.get());
                    }
                    self.video = Some(VideoTrack::new(Some(engine), self));
                    video_track_id = Some(track.id);
                }
                symphonia::core::codecs::CodecParameters::Audio(ap) if audio_track_id.is_none() => {
                    if let Ok(dec) =
                        registry.make_audio_decoder(ap, &AudioDecoderOptions::default())
                    {
                        let akind = classify_audio_codec(ap.codec);
                        audio_rate = ap.sample_rate.unwrap_or(OUTPUT_SAMPLE_RATE_HZ);
                        audio_channels =
                            ap.channels.as_ref().map(|c| c.count()).unwrap_or(2).max(1);
                        self.info.audio_codec = akind;
                        self.info.audio_sample_rate_hz = OUTPUT_SAMPLE_RATE_HZ;
                        self.info.audio_channels = audio_channels as u32;
                        if let Some(tb) = track.time_base {
                            audio_tb = (tb.numer.get(), tb.denom.get());
                        }
                        audio_dec = Some(dec);
                        audio_track_id = Some(track.id);
                    }
                }
                _ => {}
            }
        }

        // The longest track that is played, or what the container says of itself.
        let length_us = |duration: Option<Duration>, tb: Option<TimeBase>| {
            let (duration, tb) = (duration?, tb?);
            Some(ts_to_us(duration.get(), (tb.numer.get(), tb.denom.get())))
        };
        let media = format.media_info();
        self.info.duration_us = format
            .tracks()
            .iter()
            .filter(|t| Some(t.id) == video_track_id || Some(t.id) == audio_track_id)
            .filter_map(|t| length_us(t.duration, t.time_base))
            .max()
            .filter(|&us| us > 0)
            .or_else(|| length_us(media.duration, media.time_base))
            .unwrap_or(0);

        if video_track_id.is_none() && audio_track_id.is_none() {
            return Err("no supported video or audio track found");
        }

        self.demux = Some(DemuxerState::Symphonia {
            format,
            video_track_id,
            video_tb,
            audio_track_id,
            audio_tb,
            audio_dec,
            audio_resampler: AudioResampler::new(audio_rate),
            audio_rate,
            audio_channels,
            next_audio_pts_us: None,
        });
        Ok(self.info)
    }

    /// Seek to `target_us` microseconds, flushing ALL codec states (including `libvpx`)
    /// and returning the actual seeked position strictly in **microseconds**.
    pub fn seek(&mut self, target_us: u64) -> Result<u64, &'static str> {
        (self.drained, self.idle, self.without_video) = (false, 0, false);
        if let Some(video) = self.video.as_mut() {
            video.flush();
        }
        let Some(demux) = self.demux.as_mut() else {
            return Err("not open");
        };
        match demux {
            DemuxerState::Symphonia {
                format,
                video_track_id,
                video_tb,
                audio_track_id,
                audio_tb,
                audio_dec,
                audio_resampler,
                next_audio_pts_us,
                ..
            } => {
                if let Some(ad) = audio_dec.as_mut() {
                    ad.reset();
                }
                audio_resampler.reset();
                *next_audio_pts_us = None;

                let time = Time::try_from_nanos_u128(u128::from(target_us) * 1000)
                    .ok_or("seek out of range")?;
                let seek_track = video_track_id.or(*audio_track_id);
                let tb = if video_track_id.is_some() {
                    *video_tb
                } else {
                    *audio_tb
                };
                let seeked = format
                    .seek(
                        SeekMode::Coarse,
                        SeekTo::Time {
                            time,
                            track_id: seek_track,
                        },
                    )
                    .map_err(|_| "seek failed")?;
                Ok(ts_to_us(seeked.actual_ts.get().max(0) as u64, tb))
            }
            DemuxerState::Ivf { pos, .. } => {
                *pos = 32;
                Ok(0)
            }
            DemuxerState::AnnexB { idx, .. } => {
                *idx = 0;
                Ok(0)
            }
            DemuxerState::Still => Ok(0),
        }
    }

    /// Decode the next video frame or audio block, in the input's order.
    pub fn step(&mut self) -> DecodedOutput {
        if self.demux.is_none() {
            return DecodedOutput::NeedMoreData;
        }
        loop {
            if let Some(frame) = self.video.as_mut().and_then(VideoTrack::take) {
                return DecodedOutput::Video {
                    pts_us: frame.pts_us,
                    width: frame.width,
                    height: frame.height,
                    stride: frame.stride,
                    pixel_format: frame.pixel_format,
                    pixels: frame.pixels,
                };
            }
            match self.read() {
                Read::Video { pts_us, data } => {
                    if let Some(video) = self.video.as_mut() {
                        video.decode(&data, pts_us);
                        if video.is_hopeless() {
                            self.give_up_video();
                        }
                    }
                }
                Read::Audio {
                    pts_us,
                    pcm_stereo_i16,
                } => {
                    return DecodedOutput::Audio {
                        pts_us,
                        pcm_stereo_i16,
                    };
                }
                Read::Stopped => return DecodedOutput::NeedMoreData,
                Read::End if self.drained => return DecodedOutput::EndOfStream,
                Read::End => {
                    self.drained = true;
                    if let Some(video) = self.video.as_mut() {
                        video.drain();
                    }
                }
            }
        }
    }

    /// Read the input's next packet. Audio is decoded at once; video is for
    /// the track's decoder ([`Self::take_video`]).
    pub fn read(&mut self) -> Read {
        let Some(demux) = self.demux.as_mut() else {
            return Read::End;
        };
        loop {
            if self.idle > MAX_IDLE_PACKETS {
                return Read::End;
            }
            self.idle += 1;
            match demux {
                DemuxerState::Still => return Read::End,
                DemuxerState::Ivf {
                    data,
                    pos,
                    fps_num,
                    fps_den,
                } => {
                    let Some(header) = data.get(*pos..*pos + 12) else {
                        return Read::End;
                    };
                    let len = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
                    let ticks = u64::from_le_bytes(header[4..].try_into().unwrap());
                    let start = *pos + 12;
                    let packet = data.get(start..start.saturating_add(len));
                    let Some(packet) = packet.filter(|p| p.len() <= MAX_PACKET_BYTES) else {
                        self.errors = self.errors.saturating_add(1);
                        return Read::End;
                    };
                    *pos = start + len;
                    self.idle = 0;
                    let pts_us = (u128::from(ticks) * u128::from(*fps_den) * 1_000_000
                        / u128::from((*fps_num).max(1))) as u64;
                    if self.without_video {
                        return Read::End;
                    }
                    return Read::Video {
                        pts_us,
                        data: packet.into(),
                    };
                }
                DemuxerState::AnnexB { units, idx } => {
                    let Some(unit) = units.get(*idx) else {
                        return Read::End;
                    };
                    if self.without_video {
                        return Read::End;
                    }
                    let pts_us = (*idx as u64) * 33_333;
                    *idx += 1;
                    self.idle = 0;
                    return Read::Video {
                        pts_us,
                        data: unit.as_slice().into(),
                    };
                }
                DemuxerState::Symphonia {
                    format,
                    video_track_id,
                    video_tb,
                    audio_track_id,
                    audio_tb,
                    audio_dec,
                    audio_resampler,
                    audio_rate,
                    audio_channels,
                    next_audio_pts_us,
                } => {
                    let pkt = match format.next_packet() {
                        Ok(Some(p)) => p,
                        Ok(None) | Err(SymphoniaError::IoError(_)) => {
                            let stopped = self.pipe.as_ref().is_some_and(|p| p.is_stopped());
                            return if stopped { Read::Stopped } else { Read::End };
                        }
                        Err(_) => {
                            self.errors = self.errors.saturating_add(1);
                            // A reader that cannot go on says so for ever.
                            if self.errors > MAX_ERRORS {
                                return Read::End;
                            }
                            continue;
                        }
                    };
                    if pkt.data.len() > MAX_PACKET_BYTES {
                        self.errors = self.errors.saturating_add(1);
                        continue;
                    }
                    if Some(pkt.track_id) == *video_track_id {
                        if self.without_video || pkt.data.is_empty() {
                            continue;
                        }
                        self.idle = 0;
                        return Read::Video {
                            pts_us: ts_to_us(pkt.pts.get().max(0) as u64, *video_tb),
                            data: pkt.data,
                        };
                    }
                    if Some(pkt.track_id) == *audio_track_id
                        && let Some(dec) = audio_dec.as_mut()
                    {
                        match dec.decode(&pkt) {
                            Ok(decoded) => {
                                let spec = decoded.spec();
                                let rate = spec.rate();
                                let ch = spec.channels().count().max(1);
                                *audio_rate = rate;
                                *audio_channels = ch;
                                let mut samples = vec![f32::MID; decoded.samples_interleaved()];
                                decoded.copy_to_slice_interleaved(&mut samples);
                                // What a codec puts out before the first sample of its
                                // input, and what fills up its last packet, is not sound.
                                let frames = samples.len() / ch;
                                let to_frames =
                                    |ticks: u64| ts_to_rate(ticks, *audio_tb, rate).min(frames);
                                let early = pkt.pts.get().min(0).unsigned_abs();
                                let skip = to_frames(early.max(pkt.trim_start.get()));
                                let end = frames - to_frames(pkt.trim_end.get());
                                if skip >= end {
                                    continue;
                                }
                                let first_us = skip as u64 * 1_000_000 / u64::from(rate.max(1));
                                let at_us = ts_to_us(pkt.pts.get().max(0) as u64, *audio_tb)
                                    + if pkt.pts.get() < 0 { 0 } else { first_us };
                                let mut pcm = Vec::new();
                                audio_resampler.process(
                                    &samples[skip * ch..end * ch],
                                    rate,
                                    ch,
                                    &mut pcm,
                                );
                                // Packets follow each other without a gap; containers round
                                // their times, some to a millisecond.
                                let pts_us = next_audio_pts_us
                                    .filter(|next| next.abs_diff(at_us) < AUDIO_JITTER_US)
                                    .unwrap_or(at_us);
                                let out_frames = (pcm.len() / 2) as u64;
                                let dur_us =
                                    (out_frames * 1_000_000) / u64::from(OUTPUT_SAMPLE_RATE_HZ);
                                *next_audio_pts_us = Some(pts_us.saturating_add(dur_us));
                                if !pcm.is_empty() {
                                    self.idle = 0;
                                    return Read::Audio {
                                        pts_us,
                                        pcm_stereo_i16: pcm,
                                    };
                                }
                            }
                            Err(_) => {
                                self.errors = self.errors.saturating_add(1);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn vpx_chroma_to_ring(c: VpxChroma) -> ChromaLayout {
    match c {
        VpxChroma::I420 => ChromaLayout::I420,
        VpxChroma::I422 => ChromaLayout::I422,
        VpxChroma::I444 => ChromaLayout::I444,
    }
}

fn vpx_matrix_to_ring(m: VpxColorMatrix) -> ColorMatrix {
    match m {
        VpxColorMatrix::Bt601 => ColorMatrix::Bt601,
        VpxColorMatrix::Bt709 => ColorMatrix::Bt709,
        VpxColorMatrix::Bt2020 => ColorMatrix::Bt2020,
    }
}

fn ts_to_us(pts: u64, tb: (u32, u32)) -> u64 {
    ((u128::from(pts) * u128::from(tb.0) * 1_000_000) / u128::from(tb.1.max(1))) as u64
}

/// A duration as a number of audio frames.
fn ts_to_rate(ticks: u64, tb: (u32, u32), rate: u32) -> usize {
    let frames = u128::from(ticks) * u128::from(tb.0) * u128::from(rate);
    (frames / u128::from(tb.1.max(1))).min(usize::MAX as u128) as usize
}

fn classify_audio_codec(id: symphonia::core::codecs::audio::AudioCodecId) -> AudioKind {
    use symphonia::core::codecs::audio::well_known::*;
    match id {
        CODEC_ID_OPUS => AudioKind::Opus,
        CODEC_ID_AAC => AudioKind::Aac,
        CODEC_ID_VORBIS => AudioKind::Vorbis,
        CODEC_ID_MP1 | CODEC_ID_MP2 | CODEC_ID_MP3 => AudioKind::Mp3,
        CODEC_ID_FLAC => AudioKind::Flac,
        _ => AudioKind::Pcm,
    }
}

fn looks_like_avif(data: &[u8]) -> bool {
    if data.len() < 16 || &data[4..8] != b"ftyp" {
        return false;
    }
    let box_len = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if box_len < 12 || box_len > data.len() {
        return false;
    }
    let major = &data[8..12];
    if major == b"avif" || major == b"avis" {
        return true;
    }
    let mut off = 16;
    while off + 4 <= box_len {
        if &data[off..off + 4] == b"avif" || &data[off..off + 4] == b"avis" {
            return true;
        }
        off += 4;
    }
    false
}

fn looks_like_raw_annexb(data: &[u8]) -> bool {
    (data.len() >= 5 && data[0] == 0 && data[1] == 0 && data[2] == 0 && data[3] == 1)
        || (data.len() >= 4 && data[0] == 0 && data[1] == 0 && data[2] == 1)
}

/// Split an H.264 Annex-B byte stream into Access Units (frames), properly keeping
/// multi-slice frames (`first_mb_in_slice != 0`) grouped into a SINGLE access unit!
///
/// Per ITU-T H.264 §7.4.1.2.4, a new Access Unit begins on:
/// - Access Unit Delimiter (`nal_type == 9`) or parameter sets (`7`/`8`/`6`) following VCL slices, OR
/// - A VCL slice (`nal_type in {1, 2, 5}`) whose Exp-Golomb `first_mb_in_slice == 0`
///   (bit 7 of the first byte after the NAL header is `1`!).
pub fn split_annexb_access_units(data: &[u8]) -> Vec<Vec<u8>> {
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i + 3 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push((i, 3usize));
            i += 3;
        } else if i + 4 < data.len()
            && data[i] == 0
            && data[i + 1] == 0
            && data[i + 2] == 0
            && data[i + 3] == 1
        {
            starts.push((i, 4usize));
            i += 4;
        } else {
            i += 1;
        }
    }
    if starts.is_empty() {
        return Vec::new();
    }

    let mut units = Vec::new();
    let mut cur = Vec::new();
    let mut has_vcl = false;

    for s_idx in 0..starts.len() {
        let (start, sc_len) = starts[s_idx];
        let end = starts.get(s_idx + 1).map_or(data.len(), |&(p, _)| p);
        let nal = &data[start..end];
        let nal_type = data.get(start + sc_len).map_or(0, |&b| b & 0x1F);
        let is_vcl = matches!(nal_type, 1 | 2 | 5);
        let is_new_au_non_vcl = matches!(nal_type, 6..=9);
        // Exp-Golomb ue(v) == 0 encodes as a single leading '1' bit (MSB = 0x80).
        let is_first_slice = data
            .get(start + sc_len + 1)
            .is_some_and(|&b| (b & 0x80) != 0);

        if has_vcl && (is_new_au_non_vcl || (is_vcl && is_first_slice)) {
            units.push(core::mem::take(&mut cur));
            has_vcl = false;
        }
        cur.extend_from_slice(nal);
        if is_vcl {
            has_vcl = true;
        }
    }
    if !cur.is_empty() {
        units.push(cur);
    }
    units
}
