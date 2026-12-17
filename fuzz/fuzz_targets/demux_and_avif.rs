#![no_main]

use libfuzzer_sys::fuzz_target;
use media_core::av1::decode_avif;
use media_core::{DecodedOutput, MediaPipeline};
use media_ring::PixelFmt;

fuzz_target!(|data: &[u8]| {
    // Fuzz AVIF ISOBMFF box parser + rav1d decode.
    let _ = decode_avif(data);

    // Fuzz container probing (MP4/WebM/Ogg/IVF/Annex-B/FLAC/MP3), bounded
    // stepping, and going on from elsewhere, also after the end.
    let mut pipe = MediaPipeline::new(PixelFmt::Bgra8888, 1920, 1080);
    if pipe.open_bytes(data.to_vec()).is_ok() {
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
});
