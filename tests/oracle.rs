//! Differential test against the upstream Python decoder.
//!
//! Frozen references are checked in; a shared helper decompresses and verifies them
//! during the test. `ZENCOOLCHIC_ORACLE_DIR` explicitly selects raw regenerated dumps.
#![cfg(feature = "oracle")]

#[path = "support/oracle_fixtures.rs"]
mod oracle_fixtures;

fn read_i64(data: &[u8]) -> Vec<i64> {
    assert!(data.len().is_multiple_of(8), "unaligned I64 reference");
    data.as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

fn read_f32(data: &[u8]) -> Vec<f32> {
    assert!(data.len().is_multiple_of(4), "unaligned F32 reference");
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_u16(data: &[u8]) -> Vec<u16> {
    assert!(data.len().is_multiple_of(2), "unaligned U16 reference");
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn native_codes(image: &zencoolchic::DecodedImage) -> Vec<u16> {
    use zenpixels::{BitPacking, PlaneRole, SampleType};
    let roles = match image.data_type() {
        zencoolchic::FrameDataType::Rgb => [PlaneRole::R, PlaneRole::G, PlaneRole::B],
        _ => [PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr],
    };
    let mut codes = Vec::new();
    let native = image.as_planar().unwrap().as_view();
    assert!(native.color().is_none());
    for (i, plane) in image.planes().iter().enumerate() {
        assert_eq!(plane.format().role(), roles[i]);
        let expected_grid = if image.data_type() == zencoolchic::FrameDataType::Yuv420 && i > 0 {
            (2, 2)
        } else {
            (1, 1)
        };
        assert_eq!(plane.format().subsampling_divisors(), expected_grid);
        assert_eq!(plane.row(0).as_ptr(), native.planes()[i].row(0).as_ptr());
        if image.bitdepth() == 8 {
            assert_eq!(plane.format().sample(), SampleType::U8);
            assert_eq!(plane.format().packing(), BitPacking::Full);
            for y in 0..plane.height() {
                codes.extend(plane.row(y).iter().copied().map(u16::from));
            }
        } else {
            assert_eq!(plane.format().sample(), SampleType::U16);
            let packing = if image.bitdepth() == 16 {
                BitPacking::Full
            } else {
                BitPacking::lsb(image.bitdepth() as u8).unwrap()
            };
            assert_eq!(plane.format().packing(), packing);
            for y in 0..plane.height() {
                codes.extend_from_slice(plane.row_as::<u16>(y).unwrap());
            }
        }
    }
    codes
}

#[test]
fn matches_upstream_decoder() {
    for name in oracle_fixtures::cases("decoder") {
        let with = |ext: &str| oracle_fixtures::read("decoder", &format!("{name}.{ext}"));
        let data = with("cool");
        let meta: serde_json::Value = serde_json::from_slice(&with("json")).unwrap();
        let (pic, det) =
            zencoolchic::decode_with_details(&data, &zencoolchic::Limits::default(), None).unwrap();

        let ordinary = zencoolchic::decode(&data, &Default::default(), None).unwrap();
        assert_eq!(native_codes(&ordinary), native_codes(&pic));
        let want_lat = read_i64(&with("latents.i64"));
        let got_lat: Vec<i64> = det.grids.iter().flat_map(|g| g.2.iter().copied()).collect();
        assert_eq!(got_lat.len(), want_lat.len(), "{name}: latent count");
        let shapes = meta["latent_shapes"].as_array().unwrap();
        assert_eq!(det.grids.len(), shapes.len(), "{name}: latent grids");
        for ((h, w, samples), shape) in det.grids.iter().zip(shapes) {
            assert_eq!(*h as u64, shape[0].as_u64().unwrap(), "{name}: grid height");
            assert_eq!(*w as u64, shape[1].as_u64().unwrap(), "{name}: grid width");
            assert_eq!(samples.len(), h * w, "{name}: grid samples");
        }
        let lat_mismatch = got_lat
            .iter()
            .zip(&want_lat)
            .filter(|(a, b)| a != b)
            .count();

        let want_raw = read_f32(&with("raw.f32"));
        assert_eq!(det.raw.len(), want_raw.len(), "{name}: raw sample count");
        let raw_shape = meta["raw_shape"].as_array().unwrap();
        assert_eq!(det.raw_channels as u64, raw_shape[0].as_u64().unwrap());
        assert_eq!(pic.height() as u64, raw_shape[1].as_u64().unwrap());
        assert_eq!(pic.width() as u64, raw_shape[2].as_u64().unwrap());
        let max_raw = det
            .raw
            .iter()
            .zip(&want_raw)
            .map(|(a, b)| {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{name}: nonfinite reconstruction"
                );
                (a - b).abs()
            })
            .fold(0f32, f32::max);

        let want_px = read_u16(&with("planes.u16"));
        let got_px = native_codes(&pic);
        assert_eq!(got_px.len(), want_px.len(), "{name}: pixel count");
        assert_eq!(pic.bitdepth() as u64, meta["bitdepth"].as_u64().unwrap());
        let data_type = match pic.data_type() {
            zencoolchic::FrameDataType::Rgb => "rgb",
            zencoolchic::FrameDataType::Yuv420 => "yuv420",
            zencoolchic::FrameDataType::Yuv444 => "yuv444",
            zencoolchic::FrameDataType::Flow => "flow",
        };
        assert_eq!(
            Some(data_type),
            meta["frame_data_type"].as_str(),
            "{name}: color model"
        );
        let shapes = meta["plane_shapes"].as_array().unwrap();
        assert_eq!(pic.planes().len(), shapes.len(), "{name}: plane count");
        for (plane, shape) in pic.planes().iter().zip(shapes) {
            let (w, h) = (plane.width(), plane.height());
            assert_eq!(h as u64, shape[0].as_u64().unwrap(), "{name}: plane height");
            assert_eq!(w as u64, shape[1].as_u64().unwrap(), "{name}: plane width");
            assert_eq!(
                plane.as_view().rows().map(|r| r.len()).sum::<usize>(),
                h as usize * w as usize * plane.format().sample().byte_size()
            );
        }
        let mut hist = [0usize; 4];
        for (a, b) in got_px.iter().zip(&want_px) {
            hist[(a.abs_diff(*b) as usize).min(3)] += 1;
        }
        eprintln!(
            "{name}: latent mismatches {lat_mismatch}/{}; raw max |Δ| {max_raw:e}; \
             sample |Δ| histogram 0:{} 1:{} 2:{} >=3:{} (of {})",
            want_lat.len(),
            hist[0],
            hist[1],
            hist[2],
            hist[3],
            got_px.len()
        );
        assert_eq!(
            lat_mismatch, 0,
            "{name}: integer latents must match exactly"
        );
        assert!(
            max_raw <= 9.3e-7,
            "{name}: raw error {max_raw:e} exceeds recorded bound"
        );
        assert_eq!(
            hist[2] + hist[3],
            0,
            "{name}: sample difference exceeds one step"
        );
    }
}

#[test]
fn matches_upstream_video_decoder() {
    for name in oracle_fixtures::cases("video") {
        let data = oracle_fixtures::read("video", &format!("{name}.cool"));
        let meta: serde_json::Value =
            serde_json::from_slice(&oracle_fixtures::read("video", &format!("{name}.json")))
                .unwrap();
        let n_frames = meta["n_frames"].as_u64().unwrap() as usize;
        let limits = zencoolchic::Limits {
            max_frames: n_frames as u32,
            ..Default::default()
        };
        let pics = zencoolchic::decode_video(&data, &limits, None).unwrap();
        assert_eq!(pics.len(), n_frames, "{name}: frame count");
        for (i, pic) in pics.iter().enumerate() {
            let want_px = read_u16(&oracle_fixtures::read(
                "video",
                &format!("{name}.{i}.planes.u16"),
            ));
            let got_px = native_codes(pic);
            assert_eq!(got_px.len(), want_px.len(), "{name} frame {i}: pixel count");
            let fmeta = &meta["frames"][i];
            assert_eq!(pic.bitdepth() as u64, fmeta["bitdepth"].as_u64().unwrap());
            let data_type = match pic.data_type() {
                zencoolchic::FrameDataType::Rgb => "rgb",
                zencoolchic::FrameDataType::Yuv420 => "yuv420",
                zencoolchic::FrameDataType::Yuv444 => "yuv444",
                zencoolchic::FrameDataType::Flow => "flow",
            };
            assert_eq!(
                Some(data_type),
                fmeta["frame_data_type"].as_str(),
                "{name} frame {i}: color model"
            );
            let shapes = fmeta["plane_shapes"].as_array().unwrap();
            assert_eq!(pic.planes().len(), shapes.len(), "{name} frame {i}: planes");
            for (plane, shape) in pic.planes().iter().zip(shapes) {
                let (w, h) = (plane.width(), plane.height());
                assert_eq!(h as u64, shape[0].as_u64().unwrap());
                assert_eq!(w as u64, shape[1].as_u64().unwrap());
                assert_eq!(
                    plane.as_view().rows().map(|r| r.len()).sum::<usize>(),
                    h as usize * w as usize * plane.format().sample().byte_size()
                );
            }
            let frame_type = fmeta["frame_type"].as_str().unwrap_or("I");
            let mut hist = [0usize; 4];
            for (a, b) in got_px.iter().zip(&want_px) {
                hist[(a.abs_diff(*b) as usize).min(3)] += 1;
            }
            // Intra samples are bit-exact. Inter samples go through the float
            // warper whose accumulation order differs from torch's at the ulp
            // level, so a sample may land one quantization step away.
            if frame_type == "I" {
                assert_eq!(
                    hist[1] + hist[2] + hist[3],
                    0,
                    "{name} frame {i}: intra samples differ"
                );
            } else {
                assert_eq!(
                    hist[2] + hist[3],
                    0,
                    "{name} frame {i} ({frame_type}): sample difference exceeds one step \
                     (1-step: {})",
                    hist[1]
                );
            }
            eprintln!(
                "{name} frame {i} ({frame_type}): sample |Δ| histogram 0:{} 1:{} 2:{} >=3:{}",
                hist[0], hist[1], hist[2], hist[3]
            );
        }
        eprintln!("{name}: {n_frames} frames decoded");
    }
}
