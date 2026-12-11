//! Real upstream Cisco OpenH264 (`openh264 0.9.10`) H.264 video decoder.
//!
//! Handles both Annex-B byte streams (`00 00 00 01` start codes) and MP4/ISOBMFF
//! `avcC` length-prefixed NAL packets.

use media_ring::{MAX_VIDEO_HEIGHT, MAX_VIDEO_WIDTH};
use openh264::decoder::Decoder;
use openh264::formats::YUVSource;

/// One decoded 8-bit YUV420 frame from OpenH264.
#[derive(Clone, Debug)]
pub struct H264Frame {
    pub width: u32,
    pub height: u32,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub y_stride: usize,
    pub uv_stride: usize,
}

/// Owned OpenH264 decoder with optional MP4 `avcC` -> Annex-B translator.
pub struct H264Decoder {
    decoder: Decoder,
    nal_length_size: usize,
    sent_extradata: bool,
    extradata_annexb: Vec<u8>,
}

impl H264Decoder {
    pub fn new(avcc_extra: Option<&[u8]>) -> Result<Self, &'static str> {
        let decoder = Decoder::new().map_err(|_| "openh264 init failed")?;
        let (nal_length_size, extradata_annexb) = match avcc_extra {
            Some(extra) if extra.len() >= 7 && extra[0] == 1 => parse_avcc(extra),
            _ => (0, Vec::new()),
        };
        Ok(Self {
            decoder,
            nal_length_size,
            sent_extradata: false,
            extradata_annexb,
        })
    }

    pub fn reset(&mut self) {
        if let Ok(d) = Decoder::new() {
            self.decoder = d;
            self.sent_extradata = false;
        }
    }

    /// Decode one H.264 access unit (either Annex-B or MP4 AVCC length-prefixed).
    pub fn decode(&mut self, packet: &[u8], max_width: u32, max_height: u32) -> Result<Option<H264Frame>, &'static str> {
        if packet.is_empty() {
            return Ok(None);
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

        let Some(yuv) = self.decoder.decode(input).map_err(|_| "openh264 decode failed")? else {
            return Ok(None);
        };
        let (w, h) = yuv.dimensions();
        let w = u32::try_from(w).map_err(|_| "invalid h264 width")?;
        let h = u32::try_from(h).map_err(|_| "invalid h264 height")?;
        if w == 0 || h == 0 || w > max_width.min(MAX_VIDEO_WIDTH) || h > max_height.min(MAX_VIDEO_HEIGHT) {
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

        Ok(Some(H264Frame {
            width: w,
            height: h,
            y,
            u,
            v,
            y_stride: w as usize,
            uv_stride: uv_w,
        }))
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
