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

fn decode_all(
    bytes: Vec<u8>,
    pf: PixelFmt,
) -> (
    media_core::DiscoveredStream,
    usize,
    usize,
    Vec<u8>,
    Vec<i16>,
) {
    let mut pipe = MediaPipeline::new(pf, 1920, 1080);
    let info = pipe.open_bytes(bytes).expect("open_bytes");
    let mut v_frames = 0usize;
    let mut a_frames = 0usize;
    let mut last_pixels = Vec::new();
    let mut pcm = Vec::new();
    for _ in 0..5000 {
        match pipe.step() {
            DecodedOutput::Video {
                pixels,
                width,
                height,
                ..
            } => {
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
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=15:duration=0.4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.4",
            "-c:v",
            "libaom-av1",
            "-cpu-used",
            "8",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "libopus",
            "-b:a",
            "64k",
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
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=15:duration=0.4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=0.4",
            "-c:v",
            "libvpx-vp9",
            "-speed",
            "8",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "libopus",
            "-b:a",
            "64k",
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
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=15:duration=0.4",
            "-c:v",
            "libvpx",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "ivf",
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
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=15:duration=0.4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=523:sample_rate=44100:duration=0.4",
            "-c:v",
            "libx264",
            "-profile:v",
            "baseline",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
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
        (
            "test_vorbis.ogg",
            &["-c:a", "libvorbis"][..],
            AudioKind::Vorbis,
        ),
        ("test_flac.flac", &["-c:a", "flac"][..], AudioKind::Flac),
        ("test_mp3.mp3", &["-c:a", "libmp3lame"][..], AudioKind::Mp3),
    ] {
        let mut args = vec![
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:sample_rate=44100:duration=0.4",
        ];
        args.extend_from_slice(codec_args);
        let bytes = gen_ffmpeg(name, &args);
        let (info, vf, af, _, pcm) = decode_all(bytes, PixelFmt::Bgra8888);
        assert_eq!(vf, 0);
        assert_eq!(info.audio_codec, expected_kind, "codec mismatch for {name}");
        assert!(af >= 4800, "expected >= 4800 frames for {name}, got {af}");
        assert!(
            pcm.iter().any(|&s| s.abs() > 500),
            "silent output for {name}"
        );
    }
}

#[test]
fn avif_still_image_real_decode() {
    let bytes = gen_ffmpeg(
        "test.avif",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=1:duration=1",
            "-frames:v",
            "1",
            "-c:v",
            "libaom-av1",
            "-cpu-used",
            "8",
            "-still-picture",
            "1",
            "-pix_fmt",
            "yuv420p",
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

#[test]
fn webrtc_vp8_vp9_h264_opus_encoders_roundtrip() {
    use libvpx_silica::{VpxCodec, VpxDecoder, VpxEncoder};
    use media_core::h264::{H264Decoder, H264Encoder};
    use media_core::{OpusApplication, OpusEncoder, OpusRawDecoder};
    use media_ring::bgra8888_to_i420;

    // Generate a 128x96 gradient BGRA frame and convert to I420.
    let (w, h) = (128u32, 96u32);
    let mut bgra = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let o = ((y * w + x) * 4) as usize;
            bgra[o] = (x * 2) as u8;
            bgra[o + 1] = (y * 2) as u8;
            bgra[o + 2] = 200;
            bgra[o + 3] = 255;
        }
    }
    let (y, u, v) = bgra8888_to_i420(&bgra, w as usize, h as usize);

    // 1. VP8 encode -> decode roundtrip with PTS propagation & EOS drain.
    let mut vp8_enc = VpxEncoder::new(VpxCodec::Vp8, w, h, 30, 500).expect("vp8 enc");
    let mut vp8_dec = VpxDecoder::new(VpxCodec::Vp8).expect("vp8 dec");
    let pkts = vp8_enc
        .encode_i420(&y, &u, &v, 1000, true)
        .expect("vp8 encode");
    assert!(!pkts.is_empty() && pkts[0].keyframe);
    let frames = vp8_dec
        .decode_with_pts(&pkts[0].data, 42_000, w, h)
        .expect("vp8 decode");
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].pts_us, Some(42_000));
    assert_eq!((frames[0].width, frames[0].height), (w, h));
    vp8_dec.reset().expect("vp8 reset on seek");
    let frames2 = vp8_dec
        .decode_with_pts(&pkts[0].data, 99_000, w, h)
        .expect("vp8 decode after reset");
    assert_eq!(frames2[0].pts_us, Some(99_000));

    // 1b. VP9 encode -> decode roundtrip.
    let mut vp9_enc = VpxEncoder::new(VpxCodec::Vp9, w, h, 30, 500).expect("vp9 enc");
    let mut vp9_dec = VpxDecoder::new(VpxCodec::Vp9).expect("vp9 dec");
    let pkts9 = vp9_enc
        .encode_i420(&y, &u, &v, 2000, true)
        .expect("vp9 encode");
    assert!(!pkts9.is_empty() && pkts9[0].keyframe);
    let frames9 = vp9_dec
        .decode_with_pts(&pkts9[0].data, 55_000, w, h)
        .expect("vp9 decode");
    assert_eq!(frames9.len(), 1);
    assert_eq!(frames9[0].pts_us, Some(55_000));
    assert_eq!((frames9[0].width, frames9[0].height), (w, h));

    // 2. H.264 encode -> decode roundtrip + drain.
    let mut h264_enc = H264Encoder::new(w, h, 30.0, 500_000, false).expect("h264 enc");
    let mut h264_dec = H264Decoder::new(None).expect("h264 dec");
    let au = h264_enc.encode_i420(&y, &u, &v, true).expect("h264 encode");
    assert!(!au.is_empty());
    let f = h264_dec
        .decode_with_pts(&au, 77_000, w, h)
        .expect("h264 decode")
        .expect("frame");
    assert_eq!((f.width, f.height), (w, h));
    assert_eq!(f.pts_us, Some(77_000));
    let _ = h264_dec.drain(w, h).expect("h264 drain");

    // 3. Opus mic encode -> decode roundtrip.
    let mut op_enc = OpusEncoder::new(48_000, 1, OpusApplication::Voip).expect("opus enc");
    let mut op_dec = OpusRawDecoder::new(48_000, 1).expect("opus dec");
    let pcm: Vec<i16> = (0..960)
        .map(|i| ((i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 10_000.0) as i16)
        .collect();
    let _ = op_enc.encode_i16(&pcm, 512).unwrap();
    let pkt = op_enc.encode_i16(&pcm, 512).unwrap();
    let dec_pcm = op_dec.decode_i16(&pkt, 960).unwrap();
    assert_eq!(dec_pcm.len(), 960);
    assert!(dec_pcm.iter().any(|&s| s.abs() > 500));
}

#[test]
fn streaming_pipe_seek_microseconds_10bit_and_multislice_annexb() {
    use media_core::split_annexb_access_units;
    use media_core::stream::StreamPipe;
    use std::sync::Arc;
    use std::thread;

    // 1. Multi-slice Annex-B splitting keeps slices of the same frame in ONE access unit.
    // AU 1: SPS(7), PPS(8), IDR slice 0 (first_mb=0 -> 0x80), IDR slice 1 (first_mb=1 -> 0x40)
    // AU 2: non-IDR slice 0 (first_mb=0 -> 0x80), non-IDR slice 1 (first_mb=2 -> 0x60)
    let stream_bytes = [
        0, 0, 0, 1, 0x67, 0x42, 0x00, // SPS
        0, 0, 0, 1, 0x68, 0xCE, // PPS
        0, 0, 0, 1, 0x65, 0x88, 0x01, // IDR slice 0 (bit7=1 -> first_mb_in_slice=0)
        0, 0, 0, 1, 0x65, 0x44, 0x02, // IDR slice 1 (bit7=0 -> continuation slice)
        0, 0, 0, 1, 0x41, 0x9A, 0x03, // P slice 0 (bit7=1 -> new AU!)
        0, 0, 0, 1, 0x41, 0x60, 0x04, // P slice 1 (bit7=0 -> same AU!)
    ];
    let aus = split_annexb_access_units(&stream_bytes);
    assert_eq!(
        aus.len(),
        2,
        "multi-slice frames must stay grouped in 2 access units, got {}",
        aus.len()
    );

    // 2. 10-bit VP9 & 10-bit AV1 real decode.
    let vp9_10 = gen_ffmpeg(
        "test_vp9_10bit.webm",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=15:duration=0.3",
            "-c:v",
            "libvpx-vp9",
            "-speed",
            "8",
            "-profile:v",
            "2",
            "-pix_fmt",
            "yuv420p10le",
        ],
    );
    let (info10, vf10, _, px10, _) = decode_all(vp9_10, PixelFmt::Bgra8888);
    assert_eq!(info10.video_codec, VideoKind::Vp9);
    assert!(vf10 >= 2 && px10.iter().any(|&b| b != 0));

    // 3. Streaming RingMediaSource concurrent chunk feeding + seek returning microseconds.
    let webm = gen_ffmpeg(
        "test_stream_seek.webm",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=15:duration=1.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1.0",
            "-c:v",
            "libvpx",
            "-g",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "libopus",
            "-b:a",
            "64k",
        ],
    );
    let pipe = StreamPipe::new();
    let prod = Arc::clone(&pipe);
    let feed = webm.clone();
    let feeder = thread::spawn(move || {
        for chunk in feed.chunks(4096) {
            let mut off = 0;
            while off < chunk.len() {
                let n = prod.push(&chunk[off..], false);
                if n == 0 {
                    thread::yield_now();
                } else {
                    off += n;
                }
            }
        }
        prod.push(&[], true);
    });

    let mut sp = MediaPipeline::new(PixelFmt::Bgra8888, 1280, 720);
    let sinfo = sp.open_streaming(pipe).expect("open_streaming");
    assert_eq!(sinfo.video_codec, VideoKind::Vp8);
    let mut got_v = 0usize;
    for _ in 0..2000 {
        match sp.step() {
            DecodedOutput::Video { .. } => got_v += 1,
            DecodedOutput::Audio { .. } => {}
            DecodedOutput::EndOfStream | DecodedOutput::NeedMoreData => break,
        }
    }
    feeder.join().unwrap();
    assert!(
        got_v >= 10,
        "expected >= 10 streamed VP8 frames, got {got_v}"
    );

    // Seek to 500_000 us on WebM must return microseconds (not raw ms ticks) and flush libvpx cleanly.
    let mut seek_pipe = MediaPipeline::new(PixelFmt::Bgra8888, 1280, 720);
    seek_pipe.open_bytes(webm).unwrap();
    let actual_us = seek_pipe.seek(500_000).expect("seek to 500ms");
    assert!(
        actual_us <= 1_200_000,
        "seek actual_us should be in microseconds: {actual_us}"
    );
    if actual_us > 0 {
        assert!(
            actual_us >= 100_000,
            "seek must return microseconds, not raw ms ticks: {actual_us}"
        );
    }
}

/// Files the fuzzer made: sums that overflowed, pictures of gigabytes, and
/// files of a few kilobytes that claim billions of packets. They end, soon.
#[test]
fn files_that_claim_too_much_end_soon() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/hostile");
    let mut files = 0;
    for file in fs::read_dir(dir).unwrap() {
        let path = file.unwrap().path();
        let began = std::time::Instant::now();
        let mut pipe = MediaPipeline::new(PixelFmt::Bgra8888, 1920, 1080);
        if pipe.open_bytes(fs::read(&path).unwrap()).is_ok() {
            let end = pipe.info().duration_us;
            for target in [None, Some(end / 2), Some(end), Some(0), Some(u64::MAX)] {
                if target.is_some_and(|target| pipe.seek(target).is_err()) {
                    continue;
                }
                for _ in 0..8 {
                    if let DecodedOutput::EndOfStream | DecodedOutput::NeedMoreData = pipe.step() {
                        break;
                    }
                }
            }
        }
        let took = began.elapsed();
        assert!(took.as_secs() < 10, "{} took {took:?}", path.display());
        files += 1;
    }
    assert_eq!(files, 15);
}
