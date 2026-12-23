#![cfg(feature = "encoder")]

use zencoolchic::Error;
use zenpixels::{BitPacking, PlaneRole, SampleType};

#[test]
fn strided_native_yuv_encodes_like_tight_native_codes() {
    use zencoolchic::unstable::{TrainOptions, VideoOptions, encode_planar, encode_planar_video};
    use zenpixels::{PlanarView, PlaneFormat, PlaneView, SampleStride, SignalRange};

    let opt = TrainOptions {
        arch: 3,
        n_itr: 2000,
        rdoq: false,
        ..Default::default()
    };
    for (depth, packing, max) in [
        (10, BitPacking::U10_LSB, 1023u16),
        (16, BitPacking::Full, 65535),
    ] {
        let y = [0, max, 256, 257, max, 255, 1, 0];
        let cb = [max, 0];
        let cr = [256, 257];
        // Padding is out of range at 10 bits and must be skipped, including between chroma rows.
        let padded_y = [0, max, 65535, 256, 257, 65535, max, 255, 65535, 1, 0];
        let padded_cb = [max, 65535, 0];
        let padded_cr = [256, 65535, 257];
        let make = |samples, width, stride, role| {
            let fmt = PlaneFormat::new(role, SampleType::U16)
                .try_with_packing(packing)
                .unwrap();
            let fmt = if role == PlaneRole::Y {
                fmt
            } else {
                fmt.with_subsampling_420()
            };
            PlaneView::from_samples_strided(
                samples,
                width,
                if width == 2 { 4 } else { 2 },
                SampleStride(stride),
                fmt,
            )
        };
        // A narrow 2×4 luma frame gives two 1×2 chroma planes.
        let planes = [
            // Use a separate strided representation of the same active codes.
            make(&padded_y, 2, 3, PlaneRole::Y).unwrap(),
            make(&padded_cb, 1, 2, PlaneRole::Cb).unwrap(),
            make(&padded_cr, 1, 2, PlaneRole::Cr).unwrap(),
        ];
        let view = PlanarView::new(2, 4, &[planes[2], planes[0], planes[1]]).unwrap();
        let tight = PlanarView::new(
            2,
            4,
            &[
                make(&y, 2, 2, PlaneRole::Y).unwrap(),
                make(&cb, 1, 1, PlaneRole::Cb).unwrap(),
                make(&cr, 1, 1, PlaneRole::Cr).unwrap(),
            ],
        )
        .unwrap();
        let expected = encode_planar(tight, &opt, &mut |_| {}).unwrap();
        let actual = encode_planar(view.clone(), &opt, &mut |_| {}).unwrap();
        assert_eq!(actual.bitstream, expected.bitstream);
        let picture = zencoolchic::decode(&actual.bitstream, &Default::default(), None).unwrap();
        let decoded = picture.as_planar().unwrap().as_view();
        assert_eq!(picture.bitdepth(), depth);
        assert_eq!(decoded.crop_origin(), (0, 0));
        assert_eq!(decoded.effective_range(), None);
        assert!(decoded.color().is_none());
        for (plane, source) in decoded.planes().iter().zip(planes) {
            assert_eq!(plane.format(), source.format());
            assert_eq!(
                (plane.width(), plane.height()),
                (source.width(), source.height())
            );
        }
        assert!(matches!(
            encode_planar(
                view.clone().with_range_override(SignalRange::Narrow),
                &opt,
                &mut |_| {}
            ),
            Err(Error::InvalidArgument(_))
        ));
        if depth == 10 {
            let high_y = padded_y.map(|value| value | 0xfc00);
            let high_cb = padded_cb.map(|value| value | 0xfc00);
            let high_cr = padded_cr.map(|value| value | 0xfc00);
            let high_planes = [
                make(&high_y, 2, 3, PlaneRole::Y).unwrap(),
                make(&high_cb, 1, 2, PlaneRole::Cb).unwrap(),
                make(&high_cr, 1, 2, PlaneRole::Cr).unwrap(),
            ];
            let high_view = PlanarView::new(2, 4, &high_planes).unwrap();
            let padded = encode_planar(high_view.clone(), &opt, &mut |_| {}).unwrap();
            assert_eq!(padded.bitstream, actual.bitstream);

            let video = |frames: &[PlanarView<'_>], p_pos: &[u32]| {
                encode_planar_video(
                    frames,
                    &[0],
                    p_pos,
                    &opt,
                    &mut VideoOptions::default(),
                    &mut |_| {},
                )
                .unwrap()
                .bitstream
            };
            assert_eq!(video(core::slice::from_ref(&view), &[]), expected.bitstream);
            let clean_frames = [view.clone(), view];
            let high_frames = [high_view.clone(), high_view];
            assert_eq!(video(&high_frames, &[1]), video(&clean_frames, &[1]));

            let format = PlaneFormat::new(PlaneRole::Y, SampleType::U16);
            let wrong_depth = PlaneView::from_samples(&high_y[..8], 2, 4, format).unwrap();
            let inconsistent =
                PlanarView::new(2, 4, &[wrong_depth, high_planes[1], high_planes[2]]).unwrap();
            assert!(matches!(
                encode_planar(inconsistent.clone(), &opt, &mut |_| {}),
                Err(Error::InvalidArgument(
                    "plane subsampling or sample precision"
                ))
            ));
            assert!(matches!(
                encode_planar_video(
                    &[inconsistent],
                    &[0],
                    &[],
                    &opt,
                    &mut VideoOptions::default(),
                    &mut |_| {}
                ),
                Err(Error::InvalidArgument(
                    "plane subsampling or sample precision"
                ))
            ));
        }
    }
}

#[test]
fn packed_and_planar_rgb_read_only_the_active_rows() {
    use zencoolchic::unstable::{TrainOptions, encode_pixels, encode_planar};
    use zenpixels::{PixelFormat, PixelView, PlanarView, PlaneFormat, PlaneView};

    let opt = TrainOptions {
        arch: 3,
        n_itr: 2000,
        rdoq: false,
        ..Default::default()
    };
    let tight = [0, 255, 7, 255, 0, 19, 23, 127, 255];
    let padded = [0, 255, 7, 155, 155, 255, 0, 19, 155, 155, 23, 127, 255];
    let view = PixelView::new(&padded, 1, 3, 5, PixelFormat::RGB8_SRGB).unwrap();
    let tight = PixelView::from_bytes(&tight, 1, 3, PixelFormat::RGB8_SRGB).unwrap();
    let expected = encode_pixels(tight, &opt, &mut |_| {}).unwrap();
    let actual = encode_pixels(view, &opt, &mut |_| {}).unwrap();
    assert_eq!(actual.bitstream, expected.bitstream);
    let plane = |bytes, role| {
        PlaneView::new(bytes, 1, 3, 2, PlaneFormat::new(role, SampleType::U8)).unwrap()
    };
    let planes = [
        plane(&[7, 155, 19, 155, 255], PlaneRole::B),
        plane(&[0, 155, 255, 155, 23], PlaneRole::R),
        plane(&[255, 155, 0, 155, 127], PlaneRole::G),
    ];
    let frame = PlanarView::new(1, 3, &planes).unwrap();
    let (actual, mut info) = zencoolchic::unstable::encode_planar_with_info(
        frame.with_color(zenpixels::ColorSpace::SRGB),
        &opt,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(actual.bitstream, expected.bitstream);
    assert!(
        info.planar_info()
            .unwrap()
            .planes
            .iter()
            .all(|p| p.sample() == SampleType::U8)
    );
    let limits = zencoolchic::Limits::default();
    let owned = zencoolchic::decode(&actual.bitstream, &limits, Some(&info))
        .unwrap()
        .into_planar()
        .unwrap();
    let plain = zencoolchic::decode(&actual.bitstream, &limits, None).unwrap();
    let plain = plain.as_planar().unwrap();
    assert_eq!(owned.color(), Some(&zenpixels::ColorSpace::SRGB));
    for (tagged, untagged) in owned.planes().iter().zip(plain.planes()) {
        assert!(tagged.as_view().rows().eq(untagged.as_view().rows()));
    }
    assert_eq!(
        encode_planar(owned.as_view(), &opt, &mut |_| {})
            .unwrap()
            .bitstream,
        encode_planar(plain.as_view(), &opt, &mut |_| {})
            .unwrap()
            .bitstream
    );

    // U16 with eight stored code bits declares the same precision as U8.
    let zenpixels::SignalInfo::Planar(planar) = &mut info.signal else {
        unreachable!()
    };
    planar.planes = [PlaneRole::R, PlaneRole::G, PlaneRole::B]
        .map(|role| {
            PlaneFormat::new(role, SampleType::U16)
                .try_with_packing(BitPacking::lsb(8).unwrap())
                .unwrap()
        })
        .to_vec()
        .into();
    let compat = zencoolchic::decode(&actual.bitstream, &limits, Some(&info)).unwrap();
    assert_eq!(compat.planes()[0].format().sample(), SampleType::U8);
    assert!(
        compat.planes()[0]
            .as_view()
            .rows()
            .eq(owned.planes()[0].as_view().rows())
    );
}

#[test]
fn typed_inter_video_rejects_different_reference_dimensions() {
    use zencoolchic::unstable::{TrainOptions, VideoOptions, encode_planar_video};
    use zenpixels::{PlanarBuf, PlaneFormat, RowAlign};

    let formats = [PlaneRole::R, PlaneRole::G, PlaneRole::B]
        .map(|role| PlaneFormat::new(role, SampleType::U8));
    let reference = PlanarBuf::new_zeroed(2, 4, &formats, RowAlign::Tight).unwrap();
    let predicted = PlanarBuf::new_zeroed(4, 2, &formats, RowAlign::Tight).unwrap();
    assert!(matches!(
        encode_planar_video(
            &[reference.as_view(), predicted.as_view()],
            &[0],
            &[1],
            &TrainOptions::default(),
            &mut VideoOptions::default(),
            &mut |_| {},
        ),
        Err(Error::InvalidArgument(
            "inter frame dimensions differ from a reference"
        ))
    ));
}
