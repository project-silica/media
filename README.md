# Silica Isolated Media Codec Sandbox (`project-silica/media`)

Capability-native, zero-authority media demuxing and decoding sandbox for Silica OS, serving `silica.media.Session` (`v1`).

## Security & Resource Model

- **Zero ambient authority:** `media-decoder` holds **only** its `silica.media.Session` server endpoint at `slots::FIRST_GRANT + 0` — zero filesystem, zero network, zero UI, zero audio, and zero device capabilities.
- **Caller-paid shared memory (Move #3):** Bitstream input (`BitstreamRing`), a queue of video frames (`VideoPool`, `BGRA8888` or `NV12`), and 48 kHz stereo S16LE audio (`AudioRing`) all live in caller-lent `Frame` capabilities.
- **Zero idle wakeups (Move #2):** While paused or awaiting input, the decoder parks on its IPC endpoint and `Condvar` with strictly zero timers or polling; output readiness signals the caller's `Notification`.
- **O(1) fault isolation:** Any crash or memory fault in a C/C++ codec delivers a kernel fault message (`FAULT_BADGE | child_id`) to the caller, which revokes the decoder's `Untyped` to reclaim 100% of its memory in O(1) and respawns a clean decoder without affecting any browser tab.
- **Hard input ceilings:** Max video resolution `3840x2160` (4K UHD), max compressed packet `8 MiB`, streaming sliding-window `StreamPipe` (`4 MiB` bounded window, supports streams > `32 MiB` with backpressure).

## Upstream Codecs & Containers

| Category | Formats | Upstream Engine |
| --- | --- | --- |
| Containers | MP4/ISOBMFF, WebM/Matroska, Ogg, ADTS/MP3/FLAC/WAV, IVF, multi-slice Annex-B | `symphonia 0.6.1` + streaming `RingMediaSource` + bounded ISOBMFF/IVF/Annex-B parsers |
| Video (Decode) | AV1 (8/10/12-bit, I400/I420/I422/I444), VP9, VP8, H.264 (AVX2/NASM SIMD + MT, BT.601/709/2020) | `rav1d 1.1.0` (`asm`), Google `libvpx v1.15.2` (`x86_64-silica-gcc`), Cisco `openh264` (NASM) |
| Video & Audio (Encode) | VP8, VP9, H.264, Opus (real-time WebRTC transmit) | Google `libvpx v1.15.2`, Cisco `openh264`, `audiopus_sys` (`libopus`) |
| Audio (Decode) | Opus, AAC, Vorbis, MP3, FLAC, PCM (ITU-R BS.775 downmix + Catmull-Rom resampler to 48 kHz stereo S16LE) | `symphonia-opus 0.1.3` (RFC 6716/7845/8251) + `symphonia 0.6.1` |
| Still & Animated Images | AVIF (multi-extent `iloc`, `grid` tiles, `auxl` alpha, `clap`/`irot`/`imir`, `avis` animated) | Bounded ISOBMFF parser + `rav1d 1.1.0` |

## Building from Docs

The repository is cloned in a workspace of `project-silica/workshop`, beside `idl`, `kernel`, `system` and `mlibc`, at the commits `workspace.toml` there names (`dev sync media`). The tests make their streams with `ffmpeg`; the codecs are built with `cmake` and `nasm`.

### Host Unit & Codec Conformance Tests
```sh
cargo test --locked
```

`dev test media` runs these and everything else a change must hold.

### Cross-Compile for Silica (`amd64-projectsilica-silica`)
`SILICA_CARGO` names the cargo that builds for Silica. It comes with the compiler for Silica, which is in `../target/llvm-silica`, `../target/sysroot-amd64-projectsilica-silica` and the toolchain `silica-native`.

```sh
CARGO_TARGET_DIR="$PWD/../target/media" "$SILICA_CARGO" build --locked --release --target amd64-projectsilica-silica -p media-decoder -p media-check
```

### Fuzzing (Host `cargo-fuzz`)
```sh
cd fuzz && cargo +nightly fuzz run demux_and_avif
```

License: MIT OR Apache-2.0 (bundled upstream codecs retain their BSD-2-Clause / BSD-3-Clause / MPL-2.0 licenses).
