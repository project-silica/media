//! In-OS Silica QEMU end-to-end verification harness for `media-decoder` (`silica.media.Session`).
//!
//! Spawns `media-decoder` directly from `/ro/media-decoder.elf` using `ChildProc::spawn`
//! with **only** the `silica.media.Session` endpoint grant (zero FS, zero Net, zero UI,
//! zero Audio), decodes real AV1/VP9/H.264/Opus/AAC/Vorbis streams over caller-lent
//! shared-memory frames, tests hostile/truncated bitstreams, and tests kernel fault-message
//! isolation + O(1) Untyped reclamation + respawn.

#![allow(unexpected_cfgs)]
#[cfg(target_os = "silica")]
use media_core::av1::decode_avif;
#[cfg(target_os = "silica")]
use media_ring::PixelFmt;
#[cfg(target_os = "silica")]
use media_ring::{AudioRing, BitstreamRing, VideoPool};
#[cfg(target_os = "silica")]
use silica_native::{
    CapHandle, ChildProc, ChildSpec, NativeChannel, NativeGrant, ObjectType, OwnedMem, OwnedObject,
    WaitMode, rights, wait_notification,
};
#[cfg(target_os = "silica")]
use silica_native::{FAULT_BADGE, PeerMem, grant_slot, raw_recv};
#[cfg(target_os = "silica")]
use silica_protocols::media::session::{self, Container, PixelFormat};
#[cfg(target_os = "silica")]
use std::collections::BTreeMap;
#[cfg(target_os = "silica")]
use std::fs;
#[cfg(target_os = "silica")]
use std::time::Duration;

#[cfg(target_os = "silica")]
fn decode_stream_over_ipc(
    client: &mut session::Client<NativeChannel, CapHandle>,
    bitstream_mem: &OwnedMem,
    bitstream_ring: &BitstreamRing,
    video_mem: &OwnedMem,
    video_pool: &VideoPool,
    audio_mem: &OwnedMem,
    audio_ring: &AudioRing,
    wake: &OwnedObject,
    data: &[u8],
    pixel_fmt: PixelFormat,
) -> Result<(u64, u64, Vec<u8>, Vec<i16>), String> {
    bitstream_ring.reset();
    audio_ring.reset();

    let bs_cap = bitstream_mem.derive_frame(true).ok_or("derive bitstream")?;
    let vp_cap = video_mem.derive_frame(true).ok_or("derive video")?;
    let ar_cap = audio_mem.derive_frame(true).ok_or("derive audio")?;
    let wake_cap = wake.derive(rights::WRITE, 1).ok_or("derive wake")?;

    client
        .open(
            Container::Auto,
            pixel_fmt,
            1280,
            720,
            bs_cap,
            vp_cap,
            ar_cap,
            wake_cap,
        )
        .map_err(|e| format!("open failed: {e:?}"))?;
    client
        .set_playing(true)
        .map_err(|e| format!("set_playing failed: {e:?}"))?;

    // Stream input bytes into the caller-lent bitstream ring.
    let mut off = 0usize;
    while off < data.len() {
        let wrote = bitstream_ring.write(&data[off..]);
        off += wrote;
        let is_eos = off >= data.len();
        if is_eos {
            bitstream_ring.set_eos(true);
        }
        client
            .push_data(wrote as u32, is_eos)
            .map_err(|e| format!("push_data failed: {e:?}"))?;
        if wrote == 0 {
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    let mut last_seq = 0u64;
    let mut last_pixels = Vec::new();
    let mut pcm_out = Vec::new();
    let mut pcm_tmp = [0i16; 4096];

    for _ in 0..400 {
        let _ = wait_notification(wake.slot(), WaitMode::TimeoutNs(20_000_000));
        if let Some(meta) = video_pool.read_latest(last_seq, &mut last_pixels) {
            last_seq = meta.seq;
        }
        loop {
            let n = audio_ring.read_stereo_i16(&mut pcm_tmp);
            if n == 0 {
                break;
            }
            if pcm_out.len() < 48_000 * 2 {
                pcm_out.extend_from_slice(&pcm_tmp[..n * 2]);
            }
        }
        let st = client
            .poll_status()
            .map_err(|e| format!("poll_status failed: {e:?}"))?
            .status;
        if st.eos {
            // Drain any final video/audio output.
            let _ = video_pool.read_latest(last_seq, &mut last_pixels);
            loop {
                let n = audio_ring.read_stereo_i16(&mut pcm_tmp);
                if n == 0 {
                    break;
                }
                if pcm_out.len() < 48_000 * 2 {
                    pcm_out.extend_from_slice(&pcm_tmp[..n * 2]);
                }
            }
            let _ = client.close();
            return Ok((
                st.video_frames_decoded,
                st.audio_frames_decoded,
                last_pixels,
                pcm_out,
            ));
        }
    }
    let _ = client.close();
    Err("timeout waiting for EOS".into())
}

#[cfg(target_os = "silica")]
fn spawn_decoder(
    image: &[u8],
    id: u64,
    exit_ep: &OwnedObject,
    fault_ep: &OwnedObject,
) -> Option<(ChildProc, OwnedObject)> {
    let ep = OwnedObject::new(ObjectType::Endpoint, 0)?;
    // Zero ambient authority: ONLY the media session endpoint at FIRST_GRANT + 0.
    let grants = [NativeGrant::lend(
        ep.slot(),
        rights::READ | rights::WRITE | rights::GRANT,
    )];
    let spec = ChildSpec {
        image,
        mem_bits: 26,    // 64 MiB bounded Untyped sandbox
        aspace_bits: 19, // 512 KiB page tables
        space_bits: 10,  // 1024 CapSpace slots
        stack_bits: 20,  // 1 MiB stack for C/C++ codecs
        id,
        exit_ep: exit_ep.slot(),
        fault_ep: fault_ep.slot(),
        grants: &grants,
        args: [0; 8],
        options: b"name=media-decoder",
    };
    let child = ChildProc::spawn(&spec).ok()?;
    Some((child, ep))
}

fn main() {
    #[cfg(not(target_os = "silica"))]
    {
        eprintln!("media-check runs inside Silica QEMU");
        return;
    }

    #[cfg(target_os = "silica")]
    {
        let mut pack: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        if fs::metadata("/ro/media-decoder.elf").is_err() {
            // Read length-prefixed asset pack (`SMPC` magic) from read-only Frame at FIRST_GRANT + 0.
            let pack_cap =
                CapHandle::derive(grant_slot(0), rights::READ, 0).expect("derive media-pack frame");
            let mem = PeerMem::map(pack_cap, false).expect("map media-pack frame");
            let raw = unsafe { core::slice::from_raw_parts(mem.as_ptr(), mem.len()) };
            assert!(
                raw.len() >= 8 && &raw[0..4] == b"SMPC",
                "bad media-pack magic"
            );
            let count = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
            let mut off = 8usize;
            for _ in 0..count {
                let nlen = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
                off += 4;
                let name = core::str::from_utf8(&raw[off..off + nlen])
                    .unwrap()
                    .to_string();
                off += nlen;
                let dlen = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
                off += 4;
                pack.insert(name, raw[off..off + dlen].to_vec());
                off += dlen;
            }
        }
        let load = |name: &str| -> Option<Vec<u8>> {
            if let Some(v) = pack.get(name) {
                Some(v.clone())
            } else {
                fs::read(format!("/ro/{name}")).ok()
            }
        };

        println!("media-check: loading isolated media-decoder ELF");
        let decoder_elf = load("media-decoder.elf").expect("read media-decoder.elf");
        let exit_ep = OwnedObject::new(ObjectType::Endpoint, 0).expect("exit ep");
        let fault_ep = OwnedObject::new(ObjectType::Endpoint, 0).expect("fault ep");

        // Allocate caller-paid shared-memory rings (Move #3: holder pays).
        let bitstream_mem = OwnedMem::new(19).expect("bitstream 512 KiB frame"); // 512 KiB
        let video_mem = OwnedMem::new(22).expect("video pool 4 MiB frame"); // 4 MiB (3x >1MiB slots)
        let audio_mem = OwnedMem::new(18).expect("audio ring 256 KiB frame"); // 256 KiB
        let wake = OwnedObject::new(ObjectType::Notification, 0).expect("wake note");

        let bs_ring = unsafe {
            BitstreamRing::init(bitstream_mem.as_mut_ptr(), bitstream_mem.len()).unwrap()
        };
        let vp_bgra = unsafe {
            VideoPool::init(video_mem.as_mut_ptr(), video_mem.len(), PixelFmt::Bgra8888).unwrap()
        };
        let ar_ring = unsafe { AudioRing::init(audio_mem.as_mut_ptr(), audio_mem.len()).unwrap() };

        let (child, ep) =
            spawn_decoder(&decoder_elf, 1, &exit_ep, &fault_ep).expect("spawn media-decoder");
        let mut client =
            session::Client::<NativeChannel, CapHandle>::from(NativeChannel::new(ep.slot()));

        // 1. Real AV1 + Opus WebM stream
        let av1_webm = load("test_av1_opus.webm").expect("read test_av1_opus.webm");
        let (vf, af, pixels, pcm) = decode_stream_over_ipc(
            &mut client,
            &bitstream_mem,
            &bs_ring,
            &video_mem,
            &vp_bgra,
            &audio_mem,
            &ar_ring,
            &wake,
            &av1_webm,
            PixelFormat::Bgra8888,
        )
        .expect("decode AV1+Opus WebM");
        assert!(vf >= 1, "AV1 decoded 0 video frames");
        assert!(af >= 480, "Opus decoded 0 audio frames");
        assert!(pixels.iter().any(|&b| b != 0), "AV1 pixels all zero");
        assert!(pcm.iter().any(|&s| s != 0), "Opus PCM all silent");
        println!("media-check: AV1+Opus WebM PASS (video={vf} frames, audio={af} frames)");

        // 2. Real VP9 + Opus WebM stream (NV12 output check too!)
        let vp_nv12 = unsafe {
            VideoPool::init(video_mem.as_mut_ptr(), video_mem.len(), PixelFmt::Nv12).unwrap()
        };
        let vp9_webm = load("test_vp9_opus.webm").expect("read test_vp9_opus.webm");
        let (vf, af, pixels, pcm) = decode_stream_over_ipc(
            &mut client,
            &bitstream_mem,
            &bs_ring,
            &video_mem,
            &vp_nv12,
            &audio_mem,
            &ar_ring,
            &wake,
            &vp9_webm,
            PixelFormat::Nv12,
        )
        .expect("decode VP9+Opus WebM");
        assert!(
            vf >= 1 && af >= 480 && pixels.iter().any(|&b| b != 0) && pcm.iter().any(|&s| s != 0)
        );
        println!("media-check: VP9+Opus WebM (NV12) PASS (video={vf} frames, audio={af} frames)");

        // 3. Real H.264 + AAC MP4 stream
        let vp_bgra = unsafe {
            VideoPool::init(video_mem.as_mut_ptr(), video_mem.len(), PixelFmt::Bgra8888).unwrap()
        };
        let h264_mp4 = load("test_h264_aac.mp4").expect("read test_h264_aac.mp4");
        let (vf, af, pixels, pcm) = decode_stream_over_ipc(
            &mut client,
            &bitstream_mem,
            &bs_ring,
            &video_mem,
            &vp_bgra,
            &audio_mem,
            &ar_ring,
            &wake,
            &h264_mp4,
            PixelFormat::Bgra8888,
        )
        .expect("decode H.264+AAC MP4");
        assert!(
            vf >= 1 && af >= 480 && pixels.iter().any(|&b| b != 0) && pcm.iter().any(|&s| s != 0)
        );
        println!("media-check: H.264+AAC MP4 PASS (video={vf} frames, audio={af} frames)");

        // 4. Real Ogg Vorbis audio stream
        let ogg_vorbis = load("test_vorbis.ogg").expect("read test_vorbis.ogg");
        let (_vf, af, _pixels, pcm) = decode_stream_over_ipc(
            &mut client,
            &bitstream_mem,
            &bs_ring,
            &video_mem,
            &vp_bgra,
            &audio_mem,
            &ar_ring,
            &wake,
            &ogg_vorbis,
            PixelFormat::Bgra8888,
        )
        .expect("decode Ogg Vorbis");
        assert!(af >= 480 && pcm.iter().any(|&s| s != 0));
        println!("media-check: Ogg Vorbis PASS (audio={af} frames)");

        // 5. Real AVIF still image decode (rav1d; run with 1 MiB stack for rav1d tile scratch)
        let avif_bytes = load("test.avif").expect("read test.avif");
        let img = std::thread::Builder::new()
            .stack_size(1024 * 1024)
            .spawn(move || decode_avif(&avif_bytes))
            .expect("spawn avif thread")
            .join()
            .expect("join avif thread")
            .expect("decode AVIF");
        assert!(img.width >= 16 && img.height >= 16 && img.bgra.iter().any(|&b| b != 0));
        println!(
            "media-check: AVIF still image PASS ({}x{})",
            img.width, img.height
        );

        // 6. Hostile / malformed bitstream test (must NOT crash decoder!)
        let hostile = vec![0xFFu8; 4096];
        let (vf, af, _, _) = decode_stream_over_ipc(
            &mut client,
            &bitstream_mem,
            &bs_ring,
            &video_mem,
            &vp_bgra,
            &audio_mem,
            &ar_ring,
            &wake,
            &hostile,
            PixelFormat::Bgra8888,
        )
        .expect("hostile bitstream cleanly handled");
        assert_eq!(vf, 0);
        assert_eq!(af, 0);
        println!("media-check: hostile bitstream safely rejected PASS");

        // 7. Fault-isolation & O(1) Untyped reclamation test (Move #5 fault-hook binary if present).
        drop(client);
        assert!(child.destroy(), "destroy primary decoder");
        if let Some(fault_elf) = load("media-decoder-fault.elf") {
            let (fault_child, fault_srv_ep) =
                spawn_decoder(&fault_elf, 2, &exit_ep, &fault_ep).expect("spawn fault decoder");
            let mut fc = session::Client::<NativeChannel, CapHandle>::from(NativeChannel::within(
                fault_srv_ep.slot(),
                2_000_000_000,
            ));
            let bs_cap = bitstream_mem.derive_frame(true).unwrap();
            let vp_cap = video_mem.derive_frame(true).unwrap();
            let ar_cap = audio_mem.derive_frame(true).unwrap();
            let wake_cap = wake.derive(rights::WRITE, 1).unwrap();
            fc.open(
                Container::Auto,
                PixelFormat::Bgra8888,
                640,
                480,
                bs_cap,
                vp_cap,
                ar_cap,
                wake_cap,
            )
            .unwrap();
            // Trigger harness-only fault hook in a separate thread so we receive the kernel fault message!
            let ep_slot = fault_srv_ep.slot();
            let t = std::thread::spawn(move || {
                let mut c = session::Client::<NativeChannel, CapHandle>::from(
                    NativeChannel::within(ep_slot, 500_000_000),
                );
                let _ = c.push_data(0xDEAD_BEEF, false);
            });
            let fmsg = raw_recv(fault_ep.slot(), WaitMode::TimeoutNs(2_000_000_000))
                .expect("kernel fault message");
            assert_eq!(
                fmsg.badge,
                FAULT_BADGE | 2,
                "expected FAULT_BADGE | child_id"
            );
            assert!(
                fault_child.destroy(),
                "O(1) Untyped reclaim after child fault"
            );
            let _ = t.join();
            println!("media-check: fault isolation + O(1) Untyped reclaim PASS");

            // Respawn clean decoder after fault and verify fresh decode succeeds!
            let (clean_child, clean_ep) =
                spawn_decoder(&decoder_elf, 3, &exit_ep, &fault_ep).expect("respawn clean decoder");
            let mut cc = session::Client::<NativeChannel, CapHandle>::from(NativeChannel::new(
                clean_ep.slot(),
            ));
            let (vf, _, _, _) = decode_stream_over_ipc(
                &mut cc,
                &bitstream_mem,
                &bs_ring,
                &video_mem,
                &vp_bgra,
                &audio_mem,
                &ar_ring,
                &wake,
                &av1_webm,
                PixelFormat::Bgra8888,
            )
            .expect("respawned decoder works");
            assert!(vf >= 1);
            assert!(clean_child.destroy());
            println!("media-check: post-fault respawn decode PASS");
        }

        println!("SILICA-MEDIA-SANDBOX: PASS");
    }
}
