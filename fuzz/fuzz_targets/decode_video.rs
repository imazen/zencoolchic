#![no_main]

use libfuzzer_sys::fuzz_target;
use zencoolchic::{DecodedImage, Limits, decode_video};

/// Eight frames covers every frame-type/reference combination while keeping a
/// well-formed input fast; the pixel cap is the same one `decode_still` uses.
const LIMITS: Limits = Limits {
    max_pixels: 1 << 20,
    max_frames: 8,
};

fn check_picture(pic: &DecodedImage) {
    for i in 0..3 {
        let (w, h) = pic.plane_dimensions(i).unwrap();
        let Some(plane) = pic.plane(i) else {
            assert!(w == 0 || h == 0);
            continue;
        };
        assert_eq!((plane.width(), plane.height()), (w, h));
        let bytes = usize::from(plane.format().sample().bits() / 8);
        assert_eq!(bytes, if pic.bitdepth() <= 8 { 1 } else { 2 });
        assert!(plane.as_view().rows().all(|row| row.len() == w as usize * bytes));
    }
}


fuzz_target!(|data: &[u8]| {
    if let Ok(frames) = decode_video(data, &LIMITS, None) {
        assert!(frames.len() <= LIMITS.max_frames as usize);
        for pic in &frames {
            check_picture(pic);
        }
    }
});
