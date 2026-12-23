#![cfg(feature = "encoder")]

use zencoolchic::unstable::{
    TrainOptions, VideoOptions, encode_planar, encode_planar_video, encode_planar_video_with_info,
    encode_planar_with_info,
};
use zencoolchic::{
    DecodedImage, Error, FrameDataType, Limits, decode, decode_video, decode_with_details,
};
use zenpixels::{
    AlphaMode, BitPacking, ChromaSiting, Cicp, ColorOrigin, ColorSpace, ContentLightLevel,
    DiffuseWhite, HdrMetadata, HlgMode, MasteringDisplay, MatrixCoefficients, PlanarView,
    PlaneFormat, PlaneRole, PlaneView, Primaries, SampleStride, SampleType, SignalRange, Transfer,
};

#[test]
fn hdr_planar_still_and_inter_video_keep_an_external_declaration() {
    let settings = TrainOptions {
        arch: 3,
        n_itr: 2000,
        rdoq: false,
        ..Default::default()
    };
    let origin = ColorOrigin::from_cicp(Cicp::SRGB);
    let hdr = HdrMetadata::new(
        Some(ContentLightLevel::new(1345, 367)),
        Some(MasteringDisplay::new(
            [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]],
            [0.3127, 0.3290],
            2000.0,
            0.0075,
        )),
    );

    for (depth, transfer, range, tc) in [
        (10u8, Transfer::Pq, SignalRange::Narrow, 16),
        (12u8, Transfer::Hlg(HlgMode::Scene), SignalRange::Full, 18),
    ] {
        let max = (1u16 << depth) - 1;
        let view = |y_buf, cb_buf, cr_buf| {
            let format = |role| {
                let f = PlaneFormat::new(role, SampleType::U16)
                    .try_with_packing(BitPacking::lsb(depth).unwrap())
                    .unwrap();
                if role == PlaneRole::Y {
                    f
                } else {
                    f.with_subsampling_420()
                }
            };
            let y =
                PlaneView::from_samples_strided(y_buf, 2, 4, SampleStride(3), format(PlaneRole::Y))
                    .unwrap();
            let cb = PlaneView::from_samples_strided(
                cb_buf,
                1,
                2,
                SampleStride(2),
                format(PlaneRole::Cb),
            )
            .unwrap();
            let cr = PlaneView::from_samples_strided(
                cr_buf,
                1,
                2,
                SampleStride(2),
                format(PlaneRole::Cr),
            )
            .unwrap();
            PlanarView::new(2, 4, &[y, cb, cr]).unwrap()
        };
        let y = [0, max, 65535, max - 1, 64, 65535, max - 1, max, 65535, 0, 1];
        let y_next = [max, 0, 65535, 64, max - 1, 65535, max, max - 1, 65535, 1, 0];
        let cb = [0, 65535, max];
        let cr = [max, 65535, 0];
        let clean = [view(&y, &cb, &cr), view(&y_next, &cr, &cb)];
        let expected_color = ColorSpace::rgb(
            Primaries::Bt2020,
            transfer,
            range,
            AlphaMode::None,
            Some(DiffuseWhite::BT2408),
        );
        let tagged = clean.clone().map(|frame| {
            frame
                .with_color(expected_color.clone())
                .with_range_override(range)
                .with_matrix_coefficients(MatrixCoefficients::BT2020_NCL)
                .with_chroma_siting(ChromaSiting::TopLeft)
                .with_hdr(hdr.clone())
                .with_origin(&origin)
        });
        let legacy = encode_planar(clean[0].clone(), &settings, &mut |_| {}).unwrap();
        let (still, info) =
            encode_planar_with_info(tagged[0].clone(), &settings, &mut |_| {}).unwrap();
        assert_eq!(still.bitstream, legacy.bitstream);
        // The base single-I video header occupies eight bytes. The frame header
        // starts with display index (12), frame kind (2), data kind (2), and depth index (4).
        assert_eq!(still.bitstream[9] & 0b11, 1);
        assert_eq!(still.bitstream[10] >> 4, depth - 8);

        let compare = |plain: &DecodedImage, tagged: &DecodedImage| {
            assert_eq!(plain.data_type(), FrameDataType::Yuv420);
            assert_eq!(plain.bitdepth(), u32::from(depth));
            assert_eq!(tagged.data_type(), plain.data_type());
            assert_eq!(tagged.bitdepth(), plain.bitdepth());
            let plain = plain.as_planar().unwrap().as_view();
            assert!(plain.color().is_none());
            assert!(plain.matrix_coefficients().is_none());
            assert!(plain.effective_range().is_none());
            assert!(plain.hdr().is_empty());
            let restored = tagged.as_planar().unwrap().as_view();
            let color = restored.color().unwrap();
            assert_eq!(color.primaries(), Some(Primaries::Bt2020));
            assert_eq!(color.transfer().and_then(Transfer::to_cicp), Some(tc));
            assert_eq!(color.diffuse_white().unwrap().nits(), 203.0);
            assert_eq!(restored.effective_range(), Some(range));
            assert_eq!(
                restored.matrix_coefficients(),
                Some(MatrixCoefficients::BT2020_NCL)
            );
            assert_eq!(restored.chroma_siting(), ChromaSiting::TopLeft);
            assert_eq!(restored.origin().unwrap().cicp(), Some(Cicp::SRGB));
            let cll = restored.hdr().content_light_level.unwrap();
            assert_eq!(
                (
                    cll.max_content_light_level,
                    cll.max_frame_average_light_level
                ),
                (1345, 367)
            );
            let mastering = restored.hdr().mastering.unwrap();
            assert_eq!(
                (mastering.max_luminance, mastering.min_luminance),
                (2000.0, 0.0075)
            );
            assert_eq!(mastering.primaries_xy[0], [0.680, 0.320]);
            for (raw, typed) in plain.planes().iter().zip(restored.planes()) {
                assert_eq!(typed.format().packing(), BitPacking::lsb(depth).unwrap());
                for row in 0..raw.height() {
                    assert_eq!(
                        raw.row_as::<u16>(row).unwrap(),
                        typed.row_as::<u16>(row).unwrap()
                    );
                }
            }
        };
        let limits = Limits::default();
        let untagged = decode(&still.bitstream, &limits, None).unwrap();
        let (tagged_still, details) =
            decode_with_details(&still.bitstream, &limits, Some(&info)).unwrap();
        assert!(!details.grids.is_empty());
        let owned = decode(&still.bitstream, &limits, Some(&info)).unwrap();
        compare(&untagged, &tagged_still);
        compare(&untagged, &owned);
        let owned = owned.as_planar().unwrap();
        assert_eq!(owned.hdr(), hdr);
        assert_eq!(owned.color(), Some(&expected_color));
        assert_eq!(owned.effective_range(), Some(range));
        assert_eq!(
            owned.matrix_coefficients(),
            Some(MatrixCoefficients::BT2020_NCL)
        );
        assert_eq!(owned.origin().unwrap().cicp(), Some(Cicp::SRGB));
        let plain_view = untagged.as_planar().unwrap().as_view();
        let (again, _) = encode_planar_with_info(owned.as_view(), &settings, &mut |_| {}).unwrap();
        assert_eq!(
            again.bitstream,
            encode_planar(plain_view, &settings, &mut |_| {})
                .unwrap()
                .bitstream
        );

        let mut conflicting = info.clone();
        let zenpixels::SignalInfo::Planar(planar) = &mut conflicting.signal else {
            unreachable!()
        };
        planar.matrix_coefficients = Some(MatrixCoefficients::IDENTITY);
        assert!(matches!(
            decode(&still.bitstream, &limits, Some(&conflicting)),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            decode_with_details(&still.bitstream, &limits, Some(&conflicting)),
            Err(Error::InvalidArgument(_))
        ));
        let opposite = if range == SignalRange::Full {
            SignalRange::Narrow
        } else {
            SignalRange::Full
        };
        assert!(matches!(
            encode_planar_with_info(
                tagged[0].clone().with_range_override(opposite),
                &settings,
                &mut |_| {}
            ),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            encode_planar(tagged[0].clone(), &settings, &mut |_| {}),
            Err(Error::InvalidArgument(_))
        ));

        let legacy_video = encode_planar_video(
            &clean,
            &[0],
            &[1],
            &settings,
            &mut VideoOptions::default(),
            &mut |_| {},
        )
        .unwrap();
        let (video, infos) = encode_planar_video_with_info(
            &tagged,
            &[0],
            &[1],
            &settings,
            &mut VideoOptions::default(),
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(video.bitstream, legacy_video.bitstream);
        let limits = Limits {
            max_frames: 2,
            ..limits
        };
        let frames = decode_video(&video.bitstream, &limits, None).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(infos.len(), 2);
        assert!(matches!(
            decode_video(&video.bitstream, &limits, Some(&infos[..1])),
            Err(Error::InvalidArgument("external frame declaration count"))
        ));
        let owned = decode_video(&video.bitstream, &limits, Some(&infos)).unwrap();
        for (plain, tagged) in frames.iter().zip(&owned) {
            compare(plain, tagged);
        }
        let views: Vec<_> = owned
            .iter()
            .map(|frame| frame.as_planar().unwrap().as_view())
            .collect();
        let plain: Vec<_> = frames
            .iter()
            .map(|frame| frame.as_planar().unwrap().as_view())
            .collect();
        let (tagged_again, _) = encode_planar_video_with_info(
            &views,
            &[0],
            &[1],
            &settings,
            &mut VideoOptions::default(),
            &mut |_| {},
        )
        .unwrap();
        let plain_again = encode_planar_video(
            &plain,
            &[0],
            &[1],
            &settings,
            &mut VideoOptions::default(),
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(tagged_again.bitstream, plain_again.bitstream);
    }
}
