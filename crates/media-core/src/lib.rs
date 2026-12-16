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
use symphonia::core::units::Time;
use symphonia_opus::OpusDecoder;

/// Maximum compressed packet size accepted by the pipeline (8 MiB).
pub const MAX_PACKET_BYTES: usize = 8 * 1024 * 1024;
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

enum VideoEngine {
    Av1(Av1Decoder),
    Vpx(VpxDecoder),
    H264(H264Decoder),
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
        drained: bool,
    },
    AnnexB {
        units: Vec<Vec<u8>>,
        idx: usize,
        drained: bool,
    },
    SingleFrameEos,
}

/// Complete bounded media demuxer & multi-codec decoder pipeline.
pub struct MediaPipeline {
    pixel_format: PixelFmt,
    max_width: u32,
    max_height: u32,
    info: DiscoveredStream,
    video: Option<VideoEngine>,
    demux: Option<DemuxerState>,
    pending_outputs: Vec<DecodedOutput>,
    decode_errors: u32,
    last_video_pts_us: u64,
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
            pending_outputs: Vec::new(),
            decode_errors: 0,
            last_video_pts_us: 0,
        }
    }

    pub fn reconfigure_video(&mut self, pixel_format: PixelFmt, max_width: u32, max_height: u32) {
        self.pixel_format = pixel_format;
        self.max_width = max_width.clamp(16, MAX_VIDEO_WIDTH);
        self.max_height = max_height.clamp(16, MAX_VIDEO_HEIGHT);
    }

    pub fn info(&self) -> DiscoveredStream {
        self.info
    }

    pub fn decode_errors(&self) -> u32 {
        self.decode_errors
    }

    /// Open a live streaming `StreamPipe` with zero whole-file size cap and zero
    /// 256 KiB truncation: sniffs the initial header prefix and streams MP4/WebM/MKV/Ogg/FLAC/MP3
    /// directly through Symphonia's `MediaSource` (or decodes small still/IVF/Annex-B streams).
    pub fn open_streaming(
        &mut self,
        pipe: Arc<StreamPipe>,
    ) -> Result<DiscoveredStream, &'static str> {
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
            let mut src = RingMediaSource::new(pipe);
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

        self.pending_outputs.clear();
        self.video = None;
        self.demux = None;
        self.info = DiscoveredStream::default();
        self.last_video_pts_us = 0;

        self.open_symphonia_source(Box::new(RingMediaSource::new(pipe)))
    }

    /// Initialize demuxers and codecs from in-memory container bytes (`<= MAX_BUFFER_BYTES`).
    pub fn open_bytes(&mut self, data: Vec<u8>) -> Result<DiscoveredStream, &'static str> {
        if data.is_empty() || data.len() > MAX_BUFFER_BYTES {
            return Err("invalid input size");
        }
        self.pending_outputs.clear();
        self.video = None;
        self.demux = None;
        self.info = DiscoveredStream::default();
        self.last_video_pts_us = 0;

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
            self.pending_outputs.push(DecodedOutput::Video {
                pts_us: 0,
                width: img.width,
                height: img.height,
                stride: img.width * 4,
                pixel_format: PixelFmt::Bgra8888,
                pixels: img.bgra,
            });
            self.demux = Some(DemuxerState::SingleFrameEos);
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
        self.video = Some(engine);
        self.demux = Some(DemuxerState::Ivf {
            data,
            pos: 32,
            fps_num,
            fps_den,
            drained: false,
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
        self.video = Some(VideoEngine::H264(dec));
        self.demux = Some(DemuxerState::AnnexB {
            units,
            idx: 0,
            drained: false,
        });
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
                        let (num, den) = (tb.numer.get(), tb.denom.get());
                        video_tb = (num, den);
                        if let Some(dur) = track.num_frames {
                            let us =
                                (u128::from(dur) * u128::from(num) * 1_000_000) / u128::from(den);
                            self.info.duration_us = self.info.duration_us.max(us as u64);
                        }
                    }
                    self.video = Some(engine);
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
                        self.info.audio_channels = OUTPUT_CHANNELS;
                        if let Some(tb) = track.time_base {
                            let (num, den) = (tb.numer.get(), tb.denom.get());
                            audio_tb = (num, den);
                            if let Some(dur) = track.num_frames {
                                let us = (u128::from(dur) * u128::from(num) * 1_000_000)
                                    / u128::from(den);
                                self.info.duration_us = self.info.duration_us.max(us as u64);
                            }
                        }
                        audio_dec = Some(dec);
                        audio_track_id = Some(track.id);
                    }
                }
                _ => {}
            }
        }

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
        self.pending_outputs.clear();
        self.last_video_pts_us = target_us;
        if let Some(v) = self.video.as_mut() {
            match v {
                VideoEngine::Av1(d) => d.flush(),
                VideoEngine::H264(d) => d.reset(),
                VideoEngine::Vpx(d) => {
                    let _ = d.reset();
                }
            }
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
            DemuxerState::Ivf { pos, drained, .. } => {
                *pos = 32;
                *drained = false;
                Ok(0)
            }
            DemuxerState::AnnexB { idx, drained, .. } => {
                *idx = 0;
                *drained = false;
                Ok(0)
            }
            DemuxerState::SingleFrameEos => Ok(0),
        }
    }

    /// Decode the next video frame or audio PCM block.
    pub fn step(&mut self) -> DecodedOutput {
        if !self.pending_outputs.is_empty() {
            return self.pending_outputs.remove(0);
        }
        let Some(mut demux) = self.demux.take() else {
            return DecodedOutput::NeedMoreData;
        };

        let result = loop {
            match &mut demux {
                DemuxerState::Ivf {
                    data,
                    pos,
                    fps_num,
                    fps_den,
                    drained,
                } => {
                    if *pos + 12 > data.len() {
                        if !*drained {
                            *drained = true;
                            self.drain_video();
                            if !self.pending_outputs.is_empty() {
                                break self.pending_outputs.remove(0);
                            }
                        }
                        break DecodedOutput::EndOfStream;
                    }
                    let frame_len = u32::from_le_bytes([
                        data[*pos],
                        data[*pos + 1],
                        data[*pos + 2],
                        data[*pos + 3],
                    ]) as usize;
                    let pts_ticks =
                        u64::from_le_bytes(data[*pos + 4..*pos + 12].try_into().unwrap());
                    *pos += 12;
                    if frame_len > MAX_PACKET_BYTES || *pos + frame_len > data.len() {
                        self.decode_errors = self.decode_errors.saturating_add(1);
                        break DecodedOutput::EndOfStream;
                    }
                    let pkt = &data[*pos..*pos + frame_len];
                    *pos += frame_len;
                    let pts_us = (u128::from(pts_ticks) * u128::from(*fps_den) * 1_000_000
                        / u128::from((*fps_num).max(1))) as u64;
                    self.decode_video_packet(pkt, pts_us);
                    if !self.pending_outputs.is_empty() {
                        break self.pending_outputs.remove(0);
                    }
                }
                DemuxerState::AnnexB {
                    units,
                    idx,
                    drained,
                } => {
                    if *idx >= units.len() {
                        if !*drained {
                            *drained = true;
                            self.drain_video();
                            if !self.pending_outputs.is_empty() {
                                break self.pending_outputs.remove(0);
                            }
                        }
                        break DecodedOutput::EndOfStream;
                    }
                    let pts_us = (*idx as u64) * 33_333;
                    let pkt = units[*idx].clone();
                    *idx += 1;
                    self.decode_video_packet(&pkt, pts_us);
                    if !self.pending_outputs.is_empty() {
                        break self.pending_outputs.remove(0);
                    }
                }
                DemuxerState::SingleFrameEos => {
                    break DecodedOutput::EndOfStream;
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
                            self.drain_video();
                            if !self.pending_outputs.is_empty() {
                                break self.pending_outputs.remove(0);
                            }
                            break DecodedOutput::EndOfStream;
                        }
                        Err(_) => {
                            self.decode_errors = self.decode_errors.saturating_add(1);
                            continue;
                        }
                    };
                    if pkt.data.len() > MAX_PACKET_BYTES {
                        self.decode_errors = self.decode_errors.saturating_add(1);
                        continue;
                    }
                    if Some(pkt.track_id) == *video_track_id {
                        let pts_us = ts_to_us(pkt.pts.get().max(0) as u64, *video_tb);
                        self.decode_video_packet(&pkt.data, pts_us);
                        if !self.pending_outputs.is_empty() {
                            break self.pending_outputs.remove(0);
                        }
                    } else if Some(pkt.track_id) == *audio_track_id
                        && let Some(dec) = audio_dec.as_mut()
                    {
                        let pkt_pts_us = ts_to_us(pkt.pts.get().max(0) as u64, *audio_tb);
                        let pts_us = if pkt.pts.get() >= 0 {
                            pkt_pts_us
                        } else {
                            next_audio_pts_us.unwrap_or(0)
                        };
                        match dec.decode(&pkt) {
                            Ok(decoded) => {
                                let spec = decoded.spec();
                                let rate = spec.rate();
                                let ch = spec.channels().count().max(1);
                                *audio_rate = rate;
                                *audio_channels = ch;
                                let mut samples = vec![f32::MID; decoded.samples_interleaved()];
                                decoded.copy_to_slice_interleaved(&mut samples);
                                let mut pcm = Vec::new();
                                audio_resampler.process(&samples, rate, ch, &mut pcm);
                                let out_frames = (pcm.len() / 2) as u64;
                                let dur_us =
                                    (out_frames * 1_000_000) / u64::from(OUTPUT_SAMPLE_RATE_HZ);
                                *next_audio_pts_us = Some(pts_us.saturating_add(dur_us));
                                if !pcm.is_empty() {
                                    break DecodedOutput::Audio {
                                        pts_us,
                                        pcm_stereo_i16: pcm,
                                    };
                                }
                            }
                            Err(_) => {
                                self.decode_errors = self.decode_errors.saturating_add(1);
                            }
                        }
                    }
                }
            }
        };

        self.demux = Some(demux);
        result
    }

    fn decode_video_packet(&mut self, pkt: &[u8], pts_us: u64) {
        let Some(mut engine) = self.video.take() else {
            return;
        };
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
                    Err(_) => self.decode_errors = self.decode_errors.saturating_add(1),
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
                    Err(_) => self.decode_errors = self.decode_errors.saturating_add(1),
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
                    Err(_) => self.decode_errors = self.decode_errors.saturating_add(1),
                }
            }
        }
        self.video = Some(engine);
    }

    /// Drain ALL buffered tail frames across AV1 (`rav1d`), VP8/VP9 (`libvpx`), and H.264 (`openh264`).
    fn drain_video(&mut self) {
        let Some(mut engine) = self.video.take() else {
            return;
        };
        let fallback_pts = self.last_video_pts_us;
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
        self.video = Some(engine);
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
        self.info.width = width;
        self.info.height = height;
        self.last_video_pts_us = pts_us;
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
        self.pending_outputs.push(DecodedOutput::Video {
            pts_us,
            width,
            height,
            stride,
            pixel_format: self.pixel_format,
            pixels,
        });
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
        let is_new_au_non_vcl = matches!(nal_type, 6 | 7 | 8 | 9);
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
