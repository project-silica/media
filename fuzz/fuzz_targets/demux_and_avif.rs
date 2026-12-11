#![no_main]

use libfuzzer_sys::fuzz_target;
use media_core::av1::decode_avif;
use media_core::{DecodedOutput, MediaPipeline};
use media_ring::PixelFmt;

fuzz_target!(|data: &[u8]| {
    // Fuzz AVIF ISOBMFF box parser + rav1d decode.
    let _ = decode_avif(data);

    // Fuzz container probing (MP4/WebM/Ogg/IVF/Annex-B/FLAC/MP3) + bounded stepping.
    let mut pipe = MediaPipeline::new(PixelFmt::Bgra8888, 1920, 1080);
    if pipe.open_bytes(data.to_vec()).is_ok() {
        for _ in 0..8 {
            match pipe.step() {
                DecodedOutput::EndOfStream | DecodedOutput::NeedMoreData => break,
                _ => {}
            }
        }
    }
});
