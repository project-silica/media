//! Real upstream Cisco OpenH264 (`openh264 0.9.10`) H.264 video decoder & real-time encoder.
//!
//! Handles both Annex-B byte streams (`00 00 00 01` start codes) and MP4/ISOBMFF
//! `avcC` length-prefixed NAL packets, with display-order B-frame PTS reordering,
//! full EOS `flush_remaining()` draining, and real-time camera/screen-share encoding.

use media_ring::{MAX_VIDEO_HEIGHT, MAX_VIDEO_WIDTH};
use openh264::OpenH264API;
use openh264::decoder::{DecodedYUV, Decoder, DecoderConfig, Flush};
use openh264::encoder::{BitRate, Encoder, EncoderConfig, FrameRate, UsageType};
use openh264::formats::{YUVSlices, YUVSource};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// One decoded 8-bit YUV420 frame from OpenH264.
#[derive(Clone, Debug)]
pub struct H264Frame {
    pub width: u32,
    pub height: u32,
    pub pts_us: Option<u64>,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub y_stride: usize,
    pub uv_stride: usize,
}

/// Owned OpenH264 decoder with optional MP4 `avcC` -> Annex-B translator and PTS reorder queue.
pub struct H264Decoder {
    decoder: Decoder,
    nal_length_size: usize,
    sent_extradata: bool,
    extradata_annexb: Vec<u8>,
    pts_queue: BinaryHeap<Reverse<u64>>,
}

/// A decoder that gives a frame out when it is its turn. The default asks for
/// one after every packet, which takes frames out of the order B frames are
/// decoded in: most of the stream is then lost.
fn new_decoder() -> Result<Decoder, &'static str> {
    Decoder::with_api_config(
        OpenH264API::from_source(),
        DecoderConfig::new().flush_after_decode(Flush::NoFlush),
    )
    .map_err(|_| "openh264 init failed")
}

impl H264Decoder {
    pub fn new(avcc_extra: Option<&[u8]>) -> Result<Self, &'static str> {
        let decoder = new_decoder()?;
        let (nal_length_size, extradata_annexb) = match avcc_extra {
            Some(extra) if extra.len() >= 7 && extra[0] == 1 => parse_avcc(extra),
            _ => (0, Vec::new()),
        };
        Ok(Self {
            decoder,
            nal_length_size,
            sent_extradata: false,
            extradata_annexb,
            pts_queue: BinaryHeap::new(),
        })
    }

    pub fn reset(&mut self) {
        if let Ok(d) = new_decoder() {
            self.decoder = d;
            self.sent_extradata = false;
            self.pts_queue.clear();
        }
    }

    /// Decode one H.264 access unit (either Annex-B or MP4 AVCC) with B-frame PTS reordering.
    pub fn decode_with_pts(
        &mut self,
        packet: &[u8],
        pts_us: u64,
        max_width: u32,
        max_height: u32,
    ) -> Result<Option<H264Frame>, &'static str> {
        if packet.is_empty() {
            return Ok(None);
        }
        if self.pts_queue.len() < 64 {
            self.pts_queue.push(Reverse(pts_us));
        }

        let mut annexb = Vec::new();
        if !self.sent_extradata && !self.extradata_annexb.is_empty() {
            annexb.extend_from_slice(&self.extradata_annexb);
            self.sent_extradata = true;
        }
        let input: &[u8] = if self.nal_length_size > 0 && !looks_like_annexb(packet) {
            convert_avcc_packet(packet, self.nal_length_size, &mut annexb);
            &annexb
        } else if !annexb.is_empty() {
            annexb.extend_from_slice(packet);
            &annexb
        } else {
            packet
        };

        let Some(yuv) = self
            .decoder
            .decode(input)
            .map_err(|_| "openh264 decode failed")?
        else {
            return Ok(None);
        };
        let out_pts = self.pts_queue.pop().map(|r| r.0).or(Some(pts_us));
        extract_yuv(&yuv, out_pts, max_width, max_height).map(Some)
    }

    /// Backwards-compatible decode without explicit PTS.
    pub fn decode(
        &mut self,
        packet: &[u8],
        max_width: u32,
        max_height: u32,
    ) -> Result<Option<H264Frame>, &'static str> {
        self.decode_with_pts(packet, 0, max_width, max_height)
    }

    /// Drain any buffered tail frames at end-of-stream via `Decoder::flush_remaining()`.
    pub fn drain(
        &mut self,
        max_width: u32,
        max_height: u32,
    ) -> Result<Vec<H264Frame>, &'static str> {
        let remaining = self
            .decoder
            .flush_remaining()
            .map_err(|_| "openh264 flush failed")?;
        let mut out = Vec::with_capacity(remaining.len());
        for yuv in &remaining {
            let pts = self.pts_queue.pop().map(|r| r.0);
            if let Ok(frame) = extract_yuv(yuv, pts, max_width, max_height) {
                out.push(frame);
            }
        }
        self.pts_queue.clear();
        Ok(out)
    }
}

fn extract_yuv(
    yuv: &DecodedYUV<'_>,
    pts_us: Option<u64>,
    max_width: u32,
    max_height: u32,
) -> Result<H264Frame, &'static str> {
    let (w, h) = yuv.dimensions();
    let w = u32::try_from(w).map_err(|_| "invalid h264 width")?;
    let h = u32::try_from(h).map_err(|_| "invalid h264 height")?;
    if w == 0
        || h == 0
        || w > max_width.min(MAX_VIDEO_WIDTH)
        || h > max_height.min(MAX_VIDEO_HEIGHT)
    {
        return Err("h264 dimensions exceed bounds");
    }
    let (y_stride, u_stride, v_stride) = yuv.strides();
    let uv_w = (w as usize).div_ceil(2);
    let uv_h = (h as usize).div_ceil(2);

    let y_src = yuv.y();
    let u_src = yuv.u();
    let v_src = yuv.v();

    let mut y = vec![0u8; w as usize * h as usize];
    for row in 0..h as usize {
        let start = row * y_stride;
        let end = start + w as usize;
        if end > y_src.len() {
            return Err("truncated h264 y plane");
        }
        y[row * w as usize..(row + 1) * w as usize].copy_from_slice(&y_src[start..end]);
    }
    let mut u = vec![0u8; uv_w * uv_h];
    let mut v = vec![0u8; uv_w * uv_h];
    for row in 0..uv_h {
        let us = row * u_stride;
        let vs = row * v_stride;
        if us + uv_w > u_src.len() || vs + uv_w > v_src.len() {
            return Err("truncated h264 uv plane");
        }
        u[row * uv_w..(row + 1) * uv_w].copy_from_slice(&u_src[us..us + uv_w]);
        v[row * uv_w..(row + 1) * uv_w].copy_from_slice(&v_src[vs..vs + uv_w]);
    }

    Ok(H264Frame {
        width: w,
        height: h,
        pts_us,
        y,
        u,
        v,
        y_stride: w as usize,
        uv_stride: uv_w,
    })
}

/// Real-time Cisco OpenH264 encoder for WebRTC camera & screen-share transmit.
pub struct H264Encoder {
    encoder: Encoder,
    width: usize,
    height: usize,
}

impl H264Encoder {
    pub fn new(
        width: u32,
        height: u32,
        fps: f32,
        bitrate_bps: u32,
        screen_content: bool,
    ) -> Result<Self, &'static str> {
        if width < 16
            || height < 16
            || width > MAX_VIDEO_WIDTH
            || height > MAX_VIDEO_HEIGHT
            || !width.is_multiple_of(2)
            || !height.is_multiple_of(2)
        {
            return Err("invalid H.264 encoder dimensions");
        }
        let cfg = EncoderConfig::new()
            .bitrate(BitRate::from_bps(bitrate_bps.clamp(64_000, 50_000_000)))
            .max_frame_rate(FrameRate::from_hz(fps.clamp(1.0, 120.0)))
            .usage_type(if screen_content {
                UsageType::ScreenContentRealTime
            } else {
                UsageType::CameraVideoRealTime
            })
            .skip_frames(false);
        let encoder = Encoder::with_api_config(OpenH264API::from_source(), cfg)
            .map_err(|_| "openh264 encoder init failed")?;
        Ok(Self {
            encoder,
            width: width as usize,
            height: height as usize,
        })
    }

    /// Encode one 8-bit planar I420 frame into an H.264 Annex-B access unit.
    pub fn encode_i420(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        force_keyframe: bool,
    ) -> Result<Vec<u8>, &'static str> {
        let uv_w = self.width / 2;
        let uv_h = self.height / 2;
        if y.len() < self.width * self.height || u.len() < uv_w * uv_h || v.len() < uv_w * uv_h {
            return Err("truncated I420 input planes");
        }
        if force_keyframe {
            self.encoder.force_intra_frame();
        }
        let yuv = YUVSlices::new(
            (y, u, v),
            (self.width, self.height),
            (self.width, uv_w, uv_w),
        );
        let bs = self
            .encoder
            .encode(&yuv)
            .map_err(|_| "openh264 encode failed")?;
        Ok(bs.to_vec())
    }
}

fn looks_like_annexb(data: &[u8]) -> bool {
    (data.len() >= 4 && data[0] == 0 && data[1] == 0 && data[2] == 0 && data[3] == 1)
        || (data.len() >= 3 && data[0] == 0 && data[1] == 0 && data[2] == 1)
}

fn parse_avcc(extra: &[u8]) -> (usize, Vec<u8>) {
    let nal_len_size = usize::from((extra[4] & 0x03) + 1);
    let mut out = Vec::new();
    let num_sps = usize::from(extra[5] & 0x1F);
    let mut off = 6usize;
    for _ in 0..num_sps {
        if off + 2 > extra.len() {
            return (nal_len_size, out);
        }
        let len = usize::from(u16::from_be_bytes([extra[off], extra[off + 1]]));
        off += 2;
        if off + len > extra.len() {
            return (nal_len_size, out);
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&extra[off..off + len]);
        off += len;
    }
    if off >= extra.len() {
        return (nal_len_size, out);
    }
    let num_pps = usize::from(extra[off]);
    off += 1;
    for _ in 0..num_pps {
        if off + 2 > extra.len() {
            return (nal_len_size, out);
        }
        let len = usize::from(u16::from_be_bytes([extra[off], extra[off + 1]]));
        off += 2;
        if off + len > extra.len() {
            return (nal_len_size, out);
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&extra[off..off + len]);
        off += len;
    }
    (nal_len_size, out)
}

fn convert_avcc_packet(pkt: &[u8], nal_len_size: usize, out: &mut Vec<u8>) {
    let mut off = 0usize;
    while off + nal_len_size <= pkt.len() {
        let mut nal_len = 0usize;
        for &b in &pkt[off..off + nal_len_size] {
            nal_len = (nal_len << 8) | usize::from(b);
        }
        off += nal_len_size;
        if nal_len == 0 || off + nal_len > pkt.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&pkt[off..off + nal_len]);
        off += nal_len;
    }
}
