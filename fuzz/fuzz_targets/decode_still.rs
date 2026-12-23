#![no_main]

use libfuzzer_sys::fuzz_target;
use zencoolchic::{DecodedImage, Limits, decode, decode_with_details};

/// Fuzz-tight bounds: small well-formed streams still reach the entropy and
/// synthesis stages; anything claiming more work is refused at the limits
/// check before picture-sized allocation.
const LIMITS: Limits = Limits {
    max_pixels: 1 << 20,
    max_frames: 1,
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
    if let Ok(pic) = decode(data, &LIMITS, None) {
        check_picture(&pic);
        // A successful parse must also succeed through the details path: both
        // share the same typed output path, so any divergence is a bug.
        decode_with_details(data, &LIMITS, None).expect("decode_with_details diverged");
    }
});
