//! Safe Rust wrapper around real upstream Xiph `libopus` (`1.5.2`) for
//! real-time Opus encoding (microphone / WebRTC audio transmit) and decoding.

use audiopus_sys as ffi;
use core::ffi::{c_int, c_uchar};

/// Opus encoder tuning mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpusApplication {
    /// Low-delay speech/voice (WebRTC microphone transmit).
    Voip,
    /// Full-band music / general audio.
    Audio,
    /// Ultra-low-latency streaming.
    LowDelay,
}

impl OpusApplication {
    const fn to_raw(self) -> c_int {
        match self {
            Self::Voip => ffi::OPUS_APPLICATION_VOIP as c_int,
            Self::Audio => ffi::OPUS_APPLICATION_AUDIO as c_int,
            Self::LowDelay => ffi::OPUS_APPLICATION_RESTRICTED_LOWDELAY as c_int,
        }
    }
}

/// Safe owned `libopus` real-time encoder.
pub struct OpusEncoder {
    raw: *mut ffi::OpusEncoder,
    sample_rate_hz: u32,
    channels: usize,
}

// SAFETY: `OpusEncoder` owns its `ffi::OpusEncoder` exclusively (`&mut self`).
unsafe impl Send for OpusEncoder {}

impl OpusEncoder {
    /// Create a new Opus encoder (`sample_rate_hz` in `{8000, 12000, 16000, 24000, 48000}`,
    /// `channels` in `{1, 2}`).
    pub fn new(sample_rate_hz: u32, channels: u32, app: OpusApplication) -> Result<Self, i32> {
        if !matches!(sample_rate_hz, 8_000 | 12_000 | 16_000 | 24_000 | 48_000)
            || !matches!(channels, 1 | 2)
        {
            return Err(ffi::OPUS_BAD_ARG);
        }
        let mut err: c_int = 0;
        let raw = unsafe {
            ffi::opus_encoder_create(
                sample_rate_hz as i32,
                channels as c_int,
                app.to_raw(),
                &mut err,
            )
        };
        if raw.is_null() || err != ffi::OPUS_OK as c_int {
            return Err(err);
        }
        Ok(Self {
            raw,
            sample_rate_hz,
            channels: channels as usize,
        })
    }

    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Encode one interleaved `i16` PCM frame (`frame_size` samples per channel,
    /// e.g. 960 = 20 ms at 48 kHz) into an Opus packet.
    pub fn encode_i16(&mut self, pcm: &[i16], max_packet_bytes: usize) -> Result<Vec<u8>, i32> {
        if pcm.is_empty() || !pcm.len().is_multiple_of(self.channels) || max_packet_bytes < 16 {
            return Err(ffi::OPUS_BAD_ARG);
        }
        let frame_size = (pcm.len() / self.channels) as c_int;
        let mut out = vec![0u8; max_packet_bytes.min(4096)];
        let n = unsafe {
            ffi::opus_encode(
                self.raw,
                pcm.as_ptr(),
                frame_size,
                out.as_mut_ptr() as *mut c_uchar,
                out.len() as i32,
            )
        };
        if n < 0 {
            return Err(n);
        }
        out.truncate(n as usize);
        Ok(out)
    }

    /// Encode one interleaved `f32` PCM frame into an Opus packet.
    pub fn encode_f32(&mut self, pcm: &[f32], max_packet_bytes: usize) -> Result<Vec<u8>, i32> {
        if pcm.is_empty() || !pcm.len().is_multiple_of(self.channels) || max_packet_bytes < 16 {
            return Err(ffi::OPUS_BAD_ARG);
        }
        let frame_size = (pcm.len() / self.channels) as c_int;
        let mut out = vec![0u8; max_packet_bytes.min(4096)];
        let n = unsafe {
            ffi::opus_encode_float(
                self.raw,
                pcm.as_ptr(),
                frame_size,
                out.as_mut_ptr() as *mut c_uchar,
                out.len() as i32,
            )
        };
        if n < 0 {
            return Err(n);
        }
        out.truncate(n as usize);
        Ok(out)
    }
}

impl Drop for OpusEncoder {
    fn drop(&mut self) {
        unsafe { ffi::opus_encoder_destroy(self.raw) };
    }
}

/// Safe owned `libopus` decoder (for verifying encoded WebRTC voice packets or standalone Opus decode).
pub struct OpusRawDecoder {
    raw: *mut ffi::OpusDecoder,
    channels: usize,
}

unsafe impl Send for OpusRawDecoder {}

impl OpusRawDecoder {
    pub fn new(sample_rate_hz: u32, channels: u32) -> Result<Self, i32> {
        if !matches!(sample_rate_hz, 8_000 | 12_000 | 16_000 | 24_000 | 48_000)
            || !matches!(channels, 1 | 2)
        {
            return Err(ffi::OPUS_BAD_ARG);
        }
        let mut err: c_int = 0;
        let raw =
            unsafe { ffi::opus_decoder_create(sample_rate_hz as i32, channels as c_int, &mut err) };
        if raw.is_null() || err != ffi::OPUS_OK as c_int {
            return Err(err);
        }
        Ok(Self {
            raw,
            channels: channels as usize,
        })
    }

    /// Decode one Opus packet into interleaved `i16` PCM (`max_frame_size` samples/channel).
    pub fn decode_i16(&mut self, packet: &[u8], max_frame_size: usize) -> Result<Vec<i16>, i32> {
        let mut out = vec![0i16; max_frame_size.saturating_mul(self.channels)];
        let n = unsafe {
            ffi::opus_decode(
                self.raw,
                if packet.is_empty() {
                    core::ptr::null()
                } else {
                    packet.as_ptr()
                },
                packet.len() as i32,
                out.as_mut_ptr(),
                max_frame_size as c_int,
                0,
            )
        };
        if n < 0 {
            return Err(n);
        }
        out.truncate((n as usize) * self.channels);
        Ok(out)
    }
}

impl Drop for OpusRawDecoder {
    fn drop(&mut self) {
        unsafe { ffi::opus_decoder_destroy(self.raw) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opus_encode_decode_roundtrip_48khz_stereo() {
        let mut enc =
            OpusEncoder::new(48_000, 2, OpusApplication::Voip).expect("create OpusEncoder");
        let mut dec = OpusRawDecoder::new(48_000, 2).expect("create OpusRawDecoder");

        // 20 ms 440 Hz stereo sine wave (960 frames * 2 ch = 1920 samples).
        let mut pcm = Vec::with_capacity(960 * 2);
        for i in 0..960 {
            let s =
                ((i as f32 * 440.0 * core::f32::consts::TAU / 48_000.0).sin() * 12_000.0) as i16;
            pcm.push(s);
            pcm.push(s);
        }
        // Encode two frames so Opus internal filter settles.
        let _ = enc.encode_i16(&pcm, 1276).expect("encode frame 1");
        let pkt = enc.encode_i16(&pcm, 1276).expect("encode frame 2");
        assert!(!pkt.is_empty() && pkt.len() < 1276);

        let decoded = dec.decode_i16(&pkt, 960).expect("decode frame 2");
        assert_eq!(decoded.len(), 960 * 2);
        assert!(
            decoded.iter().any(|&s| s.abs() > 1000),
            "decoded Opus must preserve signal energy"
        );
    }
}
