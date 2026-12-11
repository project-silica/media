//! Host integration & adversarial tests across ALL real upstream codecs:
//! AV1 (`rav1d`), VP9 & VP8 (`libvpx`), H.264 (`openh264`), Opus (`symphonia-opus`),
//! AAC, Vorbis, MP3, FLAC (`symphonia`), and AVIF (`rav1d` + ISOBMFF).

use media_core::av1::decode_avif;
use media_core::{AudioKind, DecodedOutput, MediaPipeline, VideoKind};
use media_ring::PixelFmt;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn gen_ffmpeg(name: &str, args: &[&str]) -> Vec<u8> {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    fs::create_dir_all(&dir).unwrap();
    let out = dir.join(name);
    let status = Command::new("ffmpeg")
        .arg("-y")
        .arg("-loglevel")
        .arg("error")
        .args(args)
        .arg(&out)
        .status()
        .expect("ffmpeg must be installed on host for codec conformance tests");
    assert!(status.success(), "ffmpeg failed generating {name}");
    fs::read(&out).unwrap()
}

fn decode_all(bytes: Vec<u8>, pf: PixelFmt) -> (media_core::DiscoveredStream, usize, usize, Vec<u8>, Vec<i16>) {
    let mut pipe = MediaPipeline::new(pf, 1920, 1080);
    let info = pipe.open_bytes(bytes).expect("open_bytes");
    let mut v_frames = 0usize;
    let mut a_frames = 0usize;
    let mut last_pixels = Vec::new();
    let mut pcm = Vec::new();
    for _ in 0..5000 {
        match pipe.step() {
            DecodedOutput::Video { pixels, width, height, .. } => {
                assert!(width >= 16 && height >= 16);
                v_frames += 1;
                last_pixels = pixels;
            }
            DecodedOutput::Audio { pcm_stereo_i16, .. } => {
                a_frames += pcm_stereo_i16.len() / 2;
                if pcm.len() < 48_000 * 2 {
                    pcm.extend_from_slice(&pcm_stereo_i16);
                }
            }
            DecodedOutput::NeedMoreData | DecodedOutput::EndOfStream => break,
        }
    }
    (info, v_frames, a_frames, last_pixels, pcm)
}

#[test]
fn av1_opus_webm_real_decode() {
    let bytes = gen_ffmpeg(
        "test_av1_opus.webm",
        &[
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=15:duration=0.4",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.4",
            "-c:v", "libaom-av1", "-cpu-used", "8", "-pix_fmt", "yuv420p",
            "-c:a", "libopus", "-b:a", "64k",
        ],
    );
    let (info, vf, af, pixels, pcm) = decode_all(bytes, PixelFmt::Bgra8888);
    assert_eq!(info.video_codec, VideoKind::Av1);
    assert_eq!(info.audio_codec, AudioKind::Opus);
    assert!(vf >= 3, "expected >= 3 AV1 frames, got {vf}");
    assert!(af >= 4800, "expected >= 4800 Opus frames, got {af}");
    assert!(pixels.iter().any(|&b| b != 0));
    assert!(pcm.iter().any(|&s| s.abs() > 500));
}

#[test]
fn vp9_opus_webm_and_nv12_real_decode() {
    let bytes = gen_ffmpeg(
        "test_vp9_opus.webm",
        &[
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=15:duration=0.4",
            "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=0.4",
            "-c:v", "libvpx-vp9", "-speed", "8", "-pix_fmt", "yuv420p",
            "-c:a", "libopus", "-b:a", "64k",
        ],
    );
    let (info, vf, af, pixels, pcm) = decode_all(bytes, PixelFmt::Nv12);
    assert_eq!(info.video_codec, VideoKind::Vp9);
    assert_eq!(info.audio_codec, AudioKind::Opus);
    assert!(vf >= 3, "expected >= 3 VP9 frames, got {vf}");
    assert!(af >= 4800, "expected >= 4800 Opus frames, got {af}");
    assert_eq!(pixels.len(), 160 * 120 + 160 * 60);
    assert!(pcm.iter().any(|&s| s.abs() > 500));
}

#[test]
fn vp8_ivf_real_decode() {
    let bytes = gen_ffmpeg(
        "test_vp8.ivf",
        &[
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=15:duration=0.4",
            "-c:v", "libvpx", "-pix_fmt", "yuv420p", "-f", "ivf",
        ],
    );
    let (info, vf, _af, pixels, _pcm) = decode_all(bytes, PixelFmt::Bgra8888);
    assert_eq!(info.video_codec, VideoKind::Vp8);
    assert!(vf >= 3, "expected >= 3 VP8 frames, got {vf}");
    assert_eq!(pixels.len(), 160 * 120 * 4);
}

#[test]
fn h264_aac_mp4_real_decode() {
    let bytes = gen_ffmpeg(
        "test_h264_aac.mp4",
        &[
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=15:duration=0.4",
            "-f", "lavfi", "-i", "sine=frequency=523:sample_rate=44100:duration=0.4",
            "-c:v", "libx264", "-profile:v", "baseline", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k",
        ],
    );
    let (info, vf, af, pixels, pcm) = decode_all(bytes, PixelFmt::Bgra8888);
    assert_eq!(info.video_codec, VideoKind::H264);
    assert_eq!(info.audio_codec, AudioKind::Aac);
    assert!(vf >= 3, "expected >= 3 H.264 frames, got {vf}");
    assert!(af >= 4800, "expected >= 4800 AAC frames, got {af}");
    assert_eq!(pixels.len(), 160 * 120 * 4);
    assert!(pcm.iter().any(|&s| s.abs() > 500));
}

#[test]
fn ogg_vorbis_flac_mp3_real_decode() {
    for (name, codec_args, expected_kind) in [
        ("test_vorbis.ogg", &["-c:a", "libvorbis"][..], AudioKind::Vorbis),
        ("test_flac.flac", &["-c:a", "flac"][..], AudioKind::Flac),
        ("test_mp3.mp3", &["-c:a", "libmp3lame"][..], AudioKind::Mp3),
    ] {
        let mut args = vec!["-f", "lavfi", "-i", "sine=frequency=660:sample_rate=44100:duration=0.4"];
        args.extend_from_slice(codec_args);
        let bytes = gen_ffmpeg(name, &args);
        let (info, vf, af, _, pcm) = decode_all(bytes, PixelFmt::Bgra8888);
        assert_eq!(vf, 0);
        assert_eq!(info.audio_codec, expected_kind, "codec mismatch for {name}");
        assert!(af >= 4800, "expected >= 4800 frames for {name}, got {af}");
        assert!(pcm.iter().any(|&s| s.abs() > 500), "silent output for {name}");
    }
}

#[test]
fn avif_still_image_real_decode() {
    let bytes = gen_ffmpeg(
        "test.avif",
        &[
            "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=1:duration=1",
            "-frames:v", "1", "-c:v", "libaom-av1", "-cpu-used", "8", "-still-picture", "1",
            "-pix_fmt", "yuv420p",
        ],
    );
    let img = decode_avif(&bytes).expect("decode real AVIF");
    assert_eq!(img.width, 96);
    assert_eq!(img.height, 64);
    assert_eq!(img.bgra.len(), 96 * 64 * 4);
    assert!(img.bgra.iter().any(|&b| b != 0));
}

#[test]
fn hostile_and_oversized_bitstreams_fail_closed() {
    // 1. Oversized IVF dimensions (> 4K UHD) must be rejected immediately.
    let mut bad_ivf = vec![0u8; 44];
    bad_ivf[0..4].copy_from_slice(b"DKIF");
    bad_ivf[8..12].copy_from_slice(b"AV01");
    bad_ivf[12..14].copy_from_slice(&8192u16.to_le_bytes());
    bad_ivf[14..16].copy_from_slice(&4320u16.to_le_bytes());
    let mut pipe = MediaPipeline::new(PixelFmt::Bgra8888, 3840, 2160);
    assert!(pipe.open_bytes(bad_ivf).is_err());

    // 2. Truncated / garbage containers must never panic.
    for garbage in [
        vec![],
        vec![0xFFu8; 64],
        b"DKIF\x00\x00\x20\x00AV01\x40\x00\x40\x00\x1e\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\xff\xff\xff\x7f\x00\x00\x00\x00\x00\x00\x00\x00".to_vec(),
        b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00avif\x00\x00\x00\x00\x00\x00\x00\x08mdat".to_vec(),
    ] {
        let mut p = MediaPipeline::new(PixelFmt::Bgra8888, 1920, 1080);
        if p.open_bytes(garbage.clone()).is_ok() {
            for _ in 0..16 {
                if matches!(p.step(), DecodedOutput::EndOfStream | DecodedOutput::NeedMoreData) {
                    break;
                }
            }
        }
        let _ = decode_avif(&garbage);
    }
}
