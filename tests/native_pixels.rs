use zencoolchic::{Error, FrameDataType, Picture};
use zenpixels::{BitPacking, PlaneRole, SampleType};

#[test]
fn native_plane_views_keep_odd_420_geometry_and_code_values() {
    let mut picture = Picture {
        width: 5,
        height: 3,
        bitdepth: 10,
        data_type: FrameDataType::Yuv420,
        planes: vec![
            (0..15).map(|v| v * 73).collect(),
            vec![0, 1023],
            vec![256, 257],
        ],
        plane_dims: vec![(5, 3), (2, 1), (2, 1)],
    };
    for (index, role) in [PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr]
        .into_iter()
        .enumerate()
    {
        let plane = picture.plane(index).unwrap();
        assert_eq!((plane.width(), plane.height()), picture.plane_dims[index]);
        assert_eq!(plane.format().role(), role);
        assert_eq!(plane.format().sample(), SampleType::U16);
        assert_eq!(plane.format().packing(), BitPacking::U10_LSB);
        assert_eq!(
            plane.format().subsampling_divisors(),
            if index == 0 { (1, 1) } else { (2, 2) }
        );
        assert_eq!(
            plane.row_as::<u16>(0).unwrap().as_ptr(),
            picture.planes[index].as_ptr()
        );
    }
    assert_eq!(
        picture.plane(1).unwrap().row_as::<u16>(0).unwrap(),
        [0, 1023]
    );
    assert_eq!(
        picture.plane(2).unwrap().row_as::<u16>(0).unwrap(),
        [256, 257]
    );
    assert!(matches!(
        picture.as_planar_view(),
        Err(Error::Unsupported(_))
    ));
    // A one-pixel luma width leaves zero stored chroma columns.
    picture.width = 1;
    picture.planes = vec![vec![0, 512, 1023], vec![], vec![]];
    picture.plane_dims = vec![(1, 3), (0, 1), (0, 1)];
    assert_eq!(picture.plane(0).unwrap().row_as::<u16>(2).unwrap(), [1023]);
    assert!(picture.plane(1).is_none());
    assert!(picture.plane(3).is_none());
}

#[cfg(feature = "encoder")]
#[test]
fn strided_native_yuv_encodes_like_tight_native_codes() {
    use zencoolchic::unstable::{
        Plane, TrainOptions, VideoOptions, encode_frame, encode_planar, encode_planar_video,
        encode_video,
    };
    use zenpixels::{PlanarView, PlaneFormat, PlaneView, SampleStride, SignalRange};

    let opt = TrainOptions {
        arch: 3,
        n_itr: 2000,
        rdoq: false,
        ..Default::default()
    };
    for (depth, packing, max) in [
        (10, BitPacking::U10_LSB, 1023),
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
        let tight = [
            Plane {
                width: 2,
                height: 4,
                samples: &y,
            },
            Plane {
                width: 1,
                height: 2,
                samples: &cb,
            },
            Plane {
                width: 1,
                height: 2,
                samples: &cr,
            },
        ];
        let expected =
            encode_frame(FrameDataType::Yuv420, depth, &tight, &opt, &mut |_| {}).unwrap();
        let actual = encode_planar(view.clone(), &opt, &mut |_| {}).unwrap();
        assert_eq!(actual.bitstream, expected.bitstream);
        let picture = zencoolchic::decode(&actual.bitstream, &Default::default()).unwrap();
        let decoded = picture.as_planar_view().unwrap();
        assert_eq!(picture.bitdepth, u32::from(depth));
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

            let out_of_range = y.map(|value| value | 0xfc00);
            let raw = [
                Plane {
                    samples: &out_of_range,
                    ..tight[0]
                },
                tight[1],
                tight[2],
            ];
            assert!(matches!(
                encode_frame(FrameDataType::Yuv420, depth, &raw, &opt, &mut |_| {}),
                Err(Error::InvalidArgument("sample exceeds the bitdepth range"))
            ));
            assert!(matches!(
                encode_video(
                    FrameDataType::Yuv420,
                    depth,
                    &[&raw],
                    &[0],
                    &[],
                    &opt,
                    &mut VideoOptions::default(),
                    &mut |_| {},
                ),
                Err(Error::InvalidArgument("sample exceeds the bitdepth range"))
            ));
        }
    }
}

#[cfg(feature = "encoder")]
#[test]
fn packed_and_planar_rgb_read_only_the_active_rows() {
    use zencoolchic::unstable::{TrainOptions, encode_pixels, encode_planar, encode_rgb8};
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
    let expected = encode_rgb8(&tight, 1, 3, &opt, &mut |_| {}).unwrap();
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
    let owned = zencoolchic::decode_planar(&actual.bitstream, &limits, Some(&info)).unwrap();
    let legacy = zencoolchic::decode(&actual.bitstream, &limits).unwrap();
    let compatible = legacy.as_planar_view_with_info(&info).unwrap();
    assert_eq!(owned.color(), Some(&zenpixels::ColorSpace::SRGB));
    assert_eq!(
        encode_planar(owned.as_view(), &opt, &mut |_| {})
            .unwrap()
            .bitstream,
        encode_planar(compatible, &opt, &mut |_| {})
            .unwrap()
            .bitstream
    );

    // Declarations returned by older callers used eight code bits in U16.
    let zenpixels::SignalInfo::Planar(planar) = &mut info.signal else {
        unreachable!()
    };
    planar.planes = vec![
        legacy.plane(0).unwrap().format(),
        legacy.plane(1).unwrap().format(),
        legacy.plane(2).unwrap().format(),
    ]
    .into();
    let compat_owned = zencoolchic::decode_planar(&actual.bitstream, &limits, Some(&info)).unwrap();
    assert_eq!(compat_owned.planes()[0].format().sample(), SampleType::U8);
}

#[cfg(feature = "encoder")]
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
