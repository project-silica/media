# Silica Isolated Media Codec Sandbox (`project-silica/media`)

Capability-native, zero-authority media demuxing and decoding sandbox for Silica OS, serving `silica.media.Session` (`v1`).

## Security & Resource Model

- **Zero ambient authority:** `media-decoder` holds **only** its `silica.media.Session` server endpoint at `slots::FIRST_GRANT + 0` — zero filesystem, zero network, zero UI, zero audio, and zero device capabilities.
- **Caller-paid shared memory (Move #3):** Bitstream input (`BitstreamRing`), triple-buffered video frames (`VideoPool`, `BGRA8888` or `NV12`), and 48 kHz stereo S16LE audio (`AudioRing`) all live in caller-lent `Frame` capabilities.
- **Zero idle wakeups (Move #2):** While paused or awaiting input, the decoder parks on its IPC endpoint and `Condvar` with strictly zero timers or polling; output readiness signals the caller's `Notification`.
- **O(1) fault isolation:** Any crash or memory fault in a C/C++ codec delivers a kernel fault message (`FAULT_BADGE | child_id`) to the caller, which revokes the decoder's `Untyped` to reclaim 100% of its memory in O(1) and respawns a clean decoder without affecting any browser tab.
- **Hard input ceilings:** Max video resolution `3840x2160` (4K UHD), max compressed packet `8 MiB`, max buffered bitstream `32 MiB`.

## Upstream Codecs & Containers

| Category | Formats | Upstream Engine |
| --- | --- | --- |
| Containers | MP4/ISOBMFF, WebM/Matroska, Ogg, ADTS/MP3/FLAC/WAV, IVF, Annex-B | `symphonia 0.6.1` + bounded ISOBMFF/IVF/Annex-B parsers |
| Video | AV1 (8/10-bit), VP9, VP8, H.264 | `rav1d 1.1.0` (Rust `dav1d`), Google `libvpx v1.15.2`, Cisco `openh264` |
| Audio | Opus, AAC, Vorbis, MP3, FLAC, PCM (resampled to 48 kHz stereo S16LE) | `symphonia-opus 0.1.3` (RFC 6716/7845/8251) + `symphonia 0.6.1` |
| Still Images | AVIF | Bounded ISOBMFF primary-item parser + `rav1d 1.1.0` |

## Building from Docs

Prerequisites:
1. Build Silica's C11/C++20 sysroot (`project-silica/mlibc`) into `../target/sysroot-x86_64-silica`.
2. Build and link Silica's Rust toolchain (`project-silica/rust`) as `silica-x86_64`.

### Host Unit & Codec Conformance Tests
```sh
RUSTC_WRAPPER="" cargo test --workspace
```

### Cross-Compile for Silica (`x86_64-unknown-silica`)
```sh
RUSTC_WRAPPER="" cargo +silica-x86_64 build --release --target x86_64-unknown-silica -p media-decoder -p media-check
```

### Fuzzing (Host `cargo-fuzz`)
```sh
cd fuzz && cargo +nightly fuzz run demux_and_avif
```

License: MIT OR Apache-2.0 (bundled upstream codecs retain their BSD-2-Clause / BSD-3-Clause / MPL-2.0 licenses).
