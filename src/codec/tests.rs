use super::*;
use alloc::{sync::Arc, vec};
use core::sync::atomic::{AtomicUsize, Ordering};
use zencodec::animation::FrameDuration;
use zencodec::decode::{AnimationFrameDecoder, StreamingDecode};
use zencodec::encode::{AnimationFrameEncoder, EncodeJob, Encoder, EncoderConfig};
use zenpixels::PixelBuf;

fn fixture(kind: FrameDataType, depth: u32) -> Vec<u8> {
    fixture_at(kind, depth, 3, 4)
}

fn fixture_at(kind: FrameDataType, depth: u32, h: u32, w: u32) -> Vec<u8> {
    fixture_with_bias(kind, depth, h, w, [0.125, 0.333, 0.722])
}

fn fixture_with_bias(kind: FrameDataType, depth: u32, h: u32, w: u32, bias: [f32; 3]) -> Vec<u8> {
    let mut h = crate::train::config::header(crate::train::config::Arch::Low, h, w);
    let a = crate::decode::arch(&h).unwrap();
    let shape = crate::train::Shape::new(&h, &a).unwrap();
    let mut p = shape.zero_params(&h, &a);
    p.out_transform.b.copy_from_slice(&bias);
    let mut q = crate::train::quantize::NnQuant {
        shift: [Some([0, 0]); 4],
        ..Default::default()
    };
    q.shift[3] = Some([-10, -10]);
    crate::train::quantize::apply_to_header(&mut h, &q);
    let (values, latents) = crate::train::quantize::to_stream(&p, &q, 16.0);
    let grids = a
        .size_per_latent
        .iter()
        .zip(latents)
        .map(|(&(h, w), data)| crate::latent::Grid { h, w, data })
        .collect::<Vec<_>>();
    crate::write::write_image(&h, kind, depth, &values, &grids).unwrap()
}

/// A three-frame RGB video (I0, B1, P2) with different coding and display order.
fn video_fixture() -> Vec<u8> {
    use crate::unstable::{TrainOptions, VideoOptions, encode_planar_video};
    use zenpixels::{PlanarBuf, PlaneFormat, PlaneRole, RowAlign};
    let formats = [PlaneRole::R, PlaneRole::G, PlaneRole::B]
        .map(|role| PlaneFormat::new(role, SampleType::U8));
    let frames: Vec<_> = (0..3)
        .map(|shift| {
            let mut frame = PlanarBuf::new_zeroed(16, 16, &formats, RowAlign::Tight).unwrap();
            for (c, plane) in frame.planes_mut().iter_mut().enumerate() {
                for y in 0..16 {
                    for (x, code) in plane.row_mut(y).iter_mut().enumerate() {
                        let i = c * 256 + y as usize * 16 + x;
                        *code = ((i * 5 + shift * 41) % 256) as u8;
                    }
                }
            }
            frame
        })
        .collect();
    let views: Vec<_> = frames.iter().map(PlanarBuf::as_view).collect();
    let opt = TrainOptions {
        arch: 3,
        n_itr: 2000,
        rdoq: false,
        ..Default::default()
    };
    encode_planar_video(
        &views,
        &[0],
        &[2],
        &opt,
        &mut VideoOptions::default(),
        &mut |_| {},
    )
    .unwrap()
    .bitstream
}

fn packed_rgb_codes(image: &crate::DecodedImage) -> Vec<u8> {
    let mut bytes = Vec::new();
    let sample_bytes = if image.bitdepth() == 8 { 1 } else { 2 };
    for y in 0..image.height() {
        for x in 0..image.width() as usize {
            for plane in image.planes() {
                bytes.extend_from_slice(&plane.row(y)[x * sample_bytes..(x + 1) * sample_bytes]);
            }
        }
    }
    bytes
}

fn fast_config() -> CoolChicEncoderConfig {
    CoolChicEncoderConfig::default()
        .with_iterations(2000)
        .with_architecture(Architecture::Low)
        .with_rdoq(false)
}

fn category(e: At<CodecError>) -> ErrorCategory {
    e.error().category()
}

#[test]
fn registration_uses_the_serialized_header() {
    let bytes = fixture(FrameDataType::Rgb, 8);
    let registry = zencodec::ImageFormatRegistry::from_vec(vec![&COOLCHIC_FORMAT_DEFINITION]);
    assert_eq!(registry.detect(&bytes), Some(coolchic_format()));
    for n in 0..8 {
        assert_eq!(registry.detect(&bytes[..n]), None);
    }
    assert_eq!(registry.detect(&[0; 32]), None);
    assert_eq!(registry.detect(&[0, 0x10, 1, 0, 0, 8, 0, 0]), None);
}

#[test]
fn error_categories_and_erased_envelope() {
    assert_eq!(
        Error::Truncated("x").category(),
        ImageError::UnexpectedEof.into()
    );
    assert_eq!(Error::Invalid("x").category(), ImageError::Malformed.into());
    assert_eq!(
        Error::Unsupported("x").category(),
        ImageError::Unsupported(UnsupportedImageKind::Feature).into()
    );
    assert_eq!(
        Error::InvalidArgument("x").category(),
        RequestError::Invalid(InvalidKind::Parameters).into()
    );
    assert_eq!(
        Error::LimitExceeded("frames").category(),
        ResourceError::Limits(LimitKind::Frames).into()
    );
    assert_eq!(
        Error::Cancelled(enough::StopReason::TimedOut).category(),
        ErrorCategory::Stopped(enough::StopReason::TimedOut)
    );
    zencodec_testkit::assert_uses_codec_error_envelope::<
        CoolChicEncoderConfig,
        CoolChicDecoderConfig,
    >();
    zencodec_testkit::check_decode_error_envelope(CoolChicDecoderConfig, &[0]).unwrap();
}

#[test]
fn probe_needs_headers_only_and_refuses_yuv() {
    let bytes = fixture(FrameDataType::Rgb, 8);
    let (_, r) = VideoHeader::parse(&bytes).unwrap();
    let (_, r) = FrameHeader::parse(r).unwrap();
    let (_, r) = CoolChicHeader::parse(r).unwrap();
    let header_len = bytes.len() - r.len();
    let job = CoolChicDecoderConfig.job();
    let i = job.probe(&bytes[..header_len]).unwrap();
    assert_eq!((i.width, i.height), (4, 3));
    assert_eq!(i.source_color.bit_depth, Some(8));
    assert!(
        job.clone()
            .decoder(Cow::Borrowed(&bytes[..header_len]), &[])
            .unwrap()
            .decode()
            .is_err()
    );
    for kind in [FrameDataType::Yuv420, FrameDataType::Yuv444] {
        assert_eq!(
            category(job.probe(&fixture(kind, 8)).unwrap_err()),
            ImageError::Unsupported(UnsupportedImageKind::Feature).into()
        );
    }
}

#[test]
fn trait_decode_matches_native_and_u16_negotiation() {
    for depth in [8, 10, 16] {
        let bytes = fixture(FrameDataType::Rgb, depth);
        let native = crate::decode(&bytes, &crate::Limits::default(), None).unwrap();
        let out = CoolChicDecoderConfig
            .job()
            .decoder(Cow::Borrowed(&bytes), &[])
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!((out.width(), out.height()), (4, 3));
        if depth == 8 {
            assert_eq!(
                out.pixels().as_contiguous_bytes().unwrap(),
                packed_rgb_codes(&native)
            );
            let wide = CoolChicDecoderConfig
                .job()
                .decoder(Cow::Borrowed(&bytes), &[PixelFormat::RGB16_SRGB])
                .unwrap()
                .decode()
                .unwrap();
            let want: Vec<u8> = packed_rgb_codes(&native)
                .iter()
                .flat_map(|&v| (u16::from(v) * 257).to_ne_bytes())
                .collect();
            assert_eq!(wide.pixels().as_contiguous_bytes().unwrap(), want);
        } else {
            let pixels = out.pixels();
            assert!(matches!(
                pixels.format().color(),
                ColorSpace::Untagged { .. }
            ));
            let packing = if depth == 16 {
                BitPacking::Full
            } else {
                BitPacking::U10_LSB
            };
            assert_eq!(pixels.format().layout().packing(), packing);
            let expected = packed_rgb_codes(&native);
            assert_eq!(out.pixels().as_contiguous_bytes().unwrap(), expected);
            assert!(expected.iter().any(|&b| b != 0));
        }
        zencodec_testkit::check_decode_truncation_series(CoolChicDecoderConfig, &bytes).unwrap();
    }
}

#[test]
fn decoder_caps_reject_before_pixel_work() {
    let bytes = fixture(FrameDataType::Rgb, 8);
    for (l, kind) in [
        (ResourceLimits::none().with_max_width(3), LimitKind::Width),
        (ResourceLimits::none().with_max_height(2), LimitKind::Height),
        (
            ResourceLimits::none().with_max_pixels(11),
            LimitKind::Pixels,
        ),
        (ResourceLimits::none().with_max_frames(0), LimitKind::Frames),
        (
            ResourceLimits::none().with_max_input_bytes(1),
            LimitKind::InputSize,
        ),
        (
            ResourceLimits::none().with_max_total_pixels(11),
            LimitKind::TotalPixels,
        ),
    ] {
        let e = CoolChicDecoderConfig
            .job()
            .with_limits(l)
            .probe(&bytes)
            .unwrap_err();
        assert_eq!(e.error().codec(), Some("zencoolchic"));
        assert!(e.error().detail().unwrap().is::<zencodec::LimitExceeded>());
        assert_eq!(category(e), ResourceError::Limits(kind).into());
    }
    let job = CoolChicDecoderConfig
        .job()
        .with_limits(ResourceLimits::none().with_max_output(35));
    let e = job.decoder(Cow::Borrowed(&bytes), &[]).err().unwrap();
    assert_eq!(
        category(e),
        ResourceError::Limits(LimitKind::OutputSize).into()
    );
    let e = CoolChicDecoderConfig
        .job()
        .with_limits(ResourceLimits::none().with_max_memory(1))
        .decoder(Cow::Borrowed(&bytes), &[])
        .err()
        .unwrap();
    assert_eq!(category(e), ResourceError::Limits(LimitKind::Memory).into());
}

#[test]
fn decode_memory_budget_is_pre_flight_estimate() {
    let bytes = fixture(FrameDataType::Rgb, 8);
    // A budget above the enumerated working set lets the decode proceed;
    // below it the job fails with Memory before any pixel work.
    let out = CoolChicDecoderConfig
        .job()
        .with_limits(ResourceLimits::none().with_max_memory(1 << 20))
        .decoder(Cow::Borrowed(&bytes), &[])
        .unwrap()
        .decode()
        .unwrap();
    assert_eq!((out.width(), out.height()), (4, 3));
    for executor in [
        CoolChicDecoderConfig
            .job()
            .with_limits(ResourceLimits::none().with_max_memory(1))
            .decoder(Cow::Borrowed(&bytes), &[])
            .err(),
        CoolChicDecoderConfig
            .job()
            .with_limits(ResourceLimits::none().with_max_memory(1))
            .streaming_decoder(Cow::Borrowed(&bytes), &[])
            .err(),
    ] {
        assert_eq!(
            category(executor.unwrap()),
            ResourceError::Limits(LimitKind::Memory).into()
        );
    }
    let stream = video_fixture();
    let mut dec = CoolChicDecoderConfig
        .job()
        .with_limits(ResourceLimits::none().with_max_memory(1 << 20))
        .animation_frame_decoder(Cow::Borrowed(&stream[..]), &[])
        .unwrap();
    assert!(dec.render_next_frame(None).unwrap().is_some());
    let e = CoolChicDecoderConfig
        .job()
        .with_limits(ResourceLimits::none().with_max_memory(1))
        .animation_frame_decoder(Cow::Borrowed(&stream[..]), &[])
        .err()
        .unwrap();
    assert_eq!(category(e), ResourceError::Limits(LimitKind::Memory).into());
}

#[test]
fn animation_encode_round_trips_through_animation_decoder() {
    let (w, h) = (16u32, 16u32);
    let frame = |seed: u8| -> Vec<u8> {
        (0..w * h)
            .flat_map(|i| [seed ^ i as u8, seed.wrapping_add(i as u8 / 3), seed])
            .collect()
    };
    let frames: Vec<Vec<u8>> = (0..3).map(|f| frame(40 * f + 7)).collect();
    let mut enc = fast_config()
        .job()
        .with_limits(ResourceLimits::none().with_max_frames(3))
        .animation_frame_encoder()
        .unwrap();
    for (i, f) in frames.iter().enumerate() {
        let buf = PixelBuf::from_bytes(f.clone(), w, h, PixelFormat::RGB8_SRGB).unwrap();
        enc.push_frame(
            buf.as_view(),
            FrameDuration::from_millis(if i == 0 { 100 } else { 50 }),
            None,
        )
        .unwrap();
    }
    let out = enc.finish(None).unwrap();
    let stream = out.data();
    // The stream is a 3-frame video: intra at 0, B at 1, P at 2.
    let mut dec = CoolChicDecoderConfig
        .job()
        .animation_frame_decoder(Cow::Borrowed(stream), &[])
        .unwrap();
    assert_eq!(dec.frame_count(), Some(3));
    for i in 0..3 {
        let f = dec.render_next_frame(None).unwrap().expect("frame");
        assert_eq!(f.frame_index(), i as u32);
        let got = f.pixels();
        assert_eq!((got.width(), got.height()), (w, h));
    }
    assert!(dec.render_next_frame(None).unwrap().is_none());
}

#[test]
fn animation_encode_rejects_mismatched_dims_and_zero_frames() {
    let (w, h) = (8u32, 8u32);
    let rgb = vec![9u8; (3 * w * h) as usize];
    let mut enc = fast_config().job().animation_frame_encoder().unwrap();
    let buf = PixelBuf::from_bytes(rgb.clone(), w, h, PixelFormat::RGB8_SRGB).unwrap();
    enc.push_frame(buf.as_view(), FrameDuration::from_millis(0), None)
        .unwrap();
    let other = PixelBuf::from_bytes(
        {
            let mut v = rgb;
            v.resize(3 * w as usize * (h as usize + 2), 0);
            v
        },
        w,
        h + 2,
        PixelFormat::RGB8_SRGB,
    )
    .unwrap();
    assert!(
        enc.push_frame(other.as_view(), FrameDuration::from_millis(0), None)
            .is_err()
    );
    let e = fast_config()
        .job()
        .animation_frame_encoder()
        .unwrap()
        .finish(None)
        .err()
        .unwrap();
    assert_eq!(
        category(e),
        RequestError::Invalid(InvalidKind::Parameters).into()
    );
}

#[test]
fn encode_memory_budget_checked_once_dims_known() {
    let (w, h) = (8u32, 8u32);
    let buf = PixelBuf::from_bytes(
        vec![3u8; (3 * w * h) as usize],
        w,
        h,
        PixelFormat::RGB8_SRGB,
    )
    .unwrap();
    // Tiny budgets refuse at encode() time — after dims are parsed, before
    // training — with the Memory limit kind.
    let e = fast_config()
        .job()
        .with_limits(ResourceLimits::none().with_max_memory(1))
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .err()
        .unwrap();
    assert_eq!(category(e), ResourceError::Limits(LimitKind::Memory).into());
    // A generous budget lets the encode run.
    fast_config()
        .job()
        .with_limits(ResourceLimits::none().with_max_memory(1 << 26))
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .unwrap();
    // Animation: the check lands on finish(), once the frame count is known.
    let mut enc = fast_config()
        .job()
        .with_limits(ResourceLimits::none().with_max_memory(1))
        .animation_frame_encoder()
        .unwrap();
    enc.push_frame(buf.as_view(), FrameDuration::from_millis(0), None)
        .unwrap();
    let e = enc.finish(None).err().unwrap();
    assert_eq!(category(e), ResourceError::Limits(LimitKind::Memory).into());
}

#[derive(Clone)]
struct CancelAfter {
    polls: Arc<AtomicUsize>,
    max: usize,
}
impl Stop for CancelAfter {
    fn check(&self) -> Result<(), enough::StopReason> {
        if self.polls.fetch_add(1, Ordering::SeqCst) >= self.max {
            Err(enough::StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn cancellation_reaches_the_training_loop_and_decode_grid_loop() {
    let polls = Arc::new(AtomicUsize::new(0));
    let stop = SharedPulse::new(zencodec::how_far::StopOnly::new(CancelAfter {
        polls: polls.clone(),
        max: 24,
    }));
    let data = [128u8; 36];
    let pixels = PixelView::new(&data, 4, 3, 12, PixelFormat::RGB8_SRGB).unwrap();
    let e = fast_config()
        .job()
        .with_pulse(stop)
        .encoder()
        .unwrap()
        .encode(pixels)
        .unwrap_err();
    assert_eq!(
        category(e),
        ErrorCategory::Stopped(enough::StopReason::Cancelled)
    );
    assert_eq!(polls.load(Ordering::SeqCst), 25);
    let bytes = fixture(FrameDataType::Rgb, 8);
    let polls = Arc::new(AtomicUsize::new(0));
    let stop = SharedPulse::new(zencodec::how_far::StopOnly::new(CancelAfter {
        polls: polls.clone(),
        max: 5,
    }));
    let e = CoolChicDecoderConfig
        .job()
        .with_pulse(stop)
        .decoder(Cow::Borrowed(&bytes), &[])
        .unwrap()
        .decode()
        .unwrap_err();
    assert_eq!(
        category(e),
        ErrorCategory::Stopped(enough::StopReason::Cancelled)
    );
    assert_eq!(polls.load(Ordering::SeqCst), 6);
}

#[test]
fn quality_effort_and_invalid_config() {
    let mut prev = f32::INFINITY;
    for q in 0..=100 {
        let c = fast_config().with_generic_quality(q as f32);
        assert!(c.lambda() < prev);
        prev = c.lambda();
        assert_eq!(c.generic_quality(), Some(q as f32));
    }
    assert_eq!(fast_config().with_generic_effort(0).iterations(), 2000);
    assert_eq!(fast_config().with_generic_effort(10).iterations(), 22000);
    for c in [
        fast_config().with_lambda(0.0),
        fast_config().with_lambda(f32::NAN),
        fast_config().with_iterations(1999),
        fast_config().with_generic_quality(f32::INFINITY),
        fast_config().with_learning_rate(-1.0),
    ] {
        assert_eq!(
            category(c.job().encoder().err().unwrap()),
            RequestError::Invalid(InvalidKind::Parameters).into()
        );
    }
}

#[test]
fn encoder_input_and_limits_are_checked() {
    for d in [
        PixelFormat::RGB16_SRGB,
        PixelFormat::new(
            zenpixels::SampleLayout::RGB8,
            zenpixels::ColorSpace::rgb_full(
                zenpixels::Primaries::Unknown,
                zenpixels::Transfer::Unknown,
            ),
        )
        .unwrap(),
        PixelFormat::RGBF32_LINEAR,
        PixelFormat::RGBA8_SRGB,
    ] {
        let buf = PixelBuf::new(4, 3, d).unwrap();
        let e = fast_config()
            .job()
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .unwrap_err();
        assert_eq!(
            category(e),
            RequestError::Unsupported(UnsupportedOperation::PixelFormat).into()
        );
    }
    let buf = PixelBuf::new(4, 3, PixelFormat::RGB8_SRGB).unwrap();
    for (l, k) in [
        (
            ResourceLimits::none().with_max_pixels(11),
            LimitKind::Pixels,
        ),
        (
            ResourceLimits::none().with_max_output(0),
            LimitKind::OutputSize,
        ),
        (
            ResourceLimits::none().with_max_input_bytes(1),
            LimitKind::InputSize,
        ),
    ] {
        let e = fast_config()
            .job()
            .with_limits(l)
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .unwrap_err();
        assert_eq!(category(e), ResourceError::Limits(k).into());
    }
}

#[test]
fn tiny_encode_round_trip_and_stride_determinism() {
    let packed: Vec<u8> = (0..36).map(|i| (i * 7) as u8).collect();
    let mut strided = vec![0xff; 45];
    for y in 0..3 {
        strided[y * 15..y * 15 + 12].copy_from_slice(&packed[y * 12..y * 12 + 12]);
    }
    let run = |pixels| {
        fast_config()
            .job()
            .encoder()
            .unwrap()
            .encode(pixels)
            .unwrap()
    };
    let a = run(PixelView::new(&packed, 4, 3, 12, PixelFormat::RGB8_SRGB).unwrap());
    let b = run(PixelView::new(&strided, 4, 3, 15, PixelFormat::RGB8_SRGB).unwrap());
    assert_eq!(a.data(), b.data());
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let parallel = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let one =
        single.install(|| run(PixelView::new(&packed, 4, 3, 12, PixelFormat::RGB8_SRGB).unwrap()));
    let four = parallel
        .install(|| run(PixelView::new(&packed, 4, 3, 12, PixelFormat::RGB8_SRGB).unwrap()));
    assert_eq!(one.data(), four.data());
    let native = crate::decode(a.data(), &crate::Limits::default(), None).unwrap();
    let out = CoolChicDecoderConfig
        .job()
        .decoder(Cow::Borrowed(a.data()), &[])
        .unwrap()
        .decode()
        .unwrap();
    assert_eq!(
        out.pixels().as_contiguous_bytes().unwrap(),
        packed_rgb_codes(&native)
    );
    assert_eq!((out.width(), out.height()), (4, 3));
    // A finite nonzero output cap must still be checked after writing.
    let e = fast_config()
        .job()
        .with_limits(ResourceLimits::none().with_max_output(1))
        .encoder()
        .unwrap()
        .encode(PixelView::new(&packed, 4, 3, 12, PixelFormat::RGB8_SRGB).unwrap())
        .unwrap_err();
    assert_eq!(
        category(e),
        ResourceError::Limits(LimitKind::OutputSize).into()
    );
}

#[test]
fn applicable_testkit_contracts() {
    let img = zencodec_testkit::TestImage::rgb8_gradient(4, 3);
    zencodec_testkit::check_capability_honesty(fast_config(), CoolChicDecoderConfig, &img).unwrap();
    zencodec_testkit::check_metadata_no_leak(fast_config(), CoolChicDecoderConfig, &img).unwrap();
    // The published orientation check, like pixel_roundtrip, requires source pixel
    // identity. The lossy codec uses the exact oriented/preoriented stream comparison
    // below instead (user approved 2026-10-17).
    // Published testkit 0.1.0's pixel_roundtrip/cross_path require lossless input identity;
    // those checks do not apply to an overfitted lossy encoder. Native/trait parity above
    // tests decoded identity instead, including the push-sink path separately.
}

#[test]
fn push_sink_preserves_pixels_with_strided_destination() {
    struct Sink {
        bytes: Vec<u8>,
        stride: usize,
        finished: bool,
    }
    impl DecodeRowSink for Sink {
        fn provide_next_buffer(
            &mut self,
            strip: zencodec::decode::RowStrip,
            format: &PixelFormat,
        ) -> Result<zenpixels::PixelViewMut<'_>, zencodec::decode::SinkError> {
            let start = strip.y as usize * self.stride;
            Ok(zenpixels::PixelViewMut::new(
                &mut self.bytes[start..],
                strip.width,
                strip.height,
                self.stride,
                format.clone(),
            )
            .unwrap())
        }
        fn finish(&mut self) -> Result<(), zencodec::decode::SinkError> {
            self.finished = true;
            Ok(())
        }
    }
    let bytes = fixture(FrameDataType::Rgb, 8);
    let one = CoolChicDecoderConfig
        .job()
        .decoder(Cow::Borrowed(&bytes), &[])
        .unwrap()
        .decode()
        .unwrap();
    let mut sink = Sink {
        bytes: vec![0xaa; 45],
        stride: 15,
        finished: false,
    };
    CoolChicDecoderConfig
        .job()
        .push_decoder(Cow::Borrowed(&bytes), &mut sink, &[])
        .unwrap();
    assert!(sink.finished);
    for y in 0..3 {
        assert_eq!(&sink.bytes[y * 15..y * 15 + 12], one.pixels().row(y as u32));
        assert_eq!(&sink.bytes[y * 15 + 12..(y + 1) * 15], &[0xaa; 3]);
    }
}

#[test]
fn animation_decoder_yields_display_order_frames() {
    let stream = video_fixture();
    let native = crate::decode_video(
        &stream,
        &crate::Limits {
            max_frames: 8,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(native.len(), 3);
    let mut dec = CoolChicDecoderConfig
        .job()
        .animation_frame_decoder(Cow::Borrowed(&stream[..]), &[])
        .unwrap();
    assert_eq!(dec.frame_count(), Some(3));
    assert_eq!(dec.loop_count(), None);
    assert_eq!((dec.info().width, dec.info().height), (16, 16));
    for (i, want) in native.iter().enumerate() {
        let f = dec.render_next_frame(None).unwrap().unwrap();
        assert_eq!(f.frame_index(), i as u32);
        assert_eq!(f.duration(), FrameDuration::from_millis(0));
        let got = f.pixels();
        assert_eq!((got.width(), got.height()), (16, 16));
        assert_eq!(got.format(), &PixelFormat::RGB8_SRGB);
        assert_eq!(
            got.as_contiguous_bytes().unwrap(),
            packed_rgb_codes(want).as_slice()
        );
    }
    assert!(dec.render_next_frame(None).unwrap().is_none());
}

#[test]
fn animation_decoder_rejects_yuv_and_honors_limits() {
    // A single-frame still is a degenerate animation: it yields once.
    let still = fixture(FrameDataType::Rgb, 8);
    let mut dec = CoolChicDecoderConfig
        .job()
        .animation_frame_decoder(Cow::Borrowed(&still[..]), &[])
        .unwrap();
    assert_eq!(dec.frame_count(), Some(1));
    let f = dec.render_next_frame(None).unwrap().unwrap();
    assert_eq!((f.pixels().width(), f.pixels().height()), (4, 3));
    assert!(dec.render_next_frame(None).unwrap().is_none());
    for kind in [FrameDataType::Yuv420, FrameDataType::Yuv444] {
        let bytes = fixture(kind, 8);
        let e = CoolChicDecoderConfig
            .job()
            .animation_frame_decoder(Cow::Borrowed(&bytes[..]), &[])
            .err()
            .unwrap();
        assert_eq!(
            category(e),
            ImageError::Unsupported(UnsupportedImageKind::Feature).into()
        );
    }
    let stream = video_fixture();
    let e = CoolChicDecoderConfig
        .job()
        .with_limits(ResourceLimits::none().with_max_frames(2))
        .animation_frame_decoder(Cow::Borrowed(&stream[..]), &[])
        .err()
        .unwrap();
    assert_eq!(category(e), ResourceError::Limits(LimitKind::Frames).into());
}

#[test]
fn streaming_batches_cover_the_one_shot_decode() {
    // 70 rows → two batches (64 + 6), exercising the strip boundary.
    let bytes = fixture_at(FrameDataType::Rgb, 8, 70, 4);
    let mut s = CoolChicDecoderConfig
        .job()
        .streaming_decoder(Cow::Borrowed(&bytes[..]), &[])
        .unwrap();
    assert_eq!((s.info().width, s.info().height), (4, 70));
    let mut buf = Vec::new();
    let mut y = 0u32;
    while let Some((off, slice)) = s.next_batch().unwrap() {
        assert_eq!(off, y);
        y += slice.height();
        buf.extend_from_slice(slice.as_contiguous_bytes().unwrap());
    }
    assert_eq!(y, 70);
    let one = CoolChicDecoderConfig
        .job()
        .decoder(Cow::Borrowed(&bytes[..]), &[])
        .unwrap()
        .decode()
        .unwrap();
    assert_eq!(buf, one.pixels().as_contiguous_bytes().unwrap());
}

#[test]
fn sequential_threading_encodes_identical_bytes() {
    let packed: Vec<u8> = (0..36).map(|i| (i * 7) as u8).collect();
    let pixels = || PixelView::new(&packed, 4, 3, 12, PixelFormat::RGB8_SRGB).unwrap();
    let parallel = fast_config()
        .job()
        .encoder()
        .unwrap()
        .encode(pixels())
        .unwrap();
    let sequential = fast_config()
        .job()
        .with_limits(ResourceLimits::none().with_threading(zencodec::ThreadingPolicy::Sequential))
        .encoder()
        .unwrap()
        .encode(pixels())
        .unwrap();
    assert_eq!(sequential.data(), parallel.data());
}

#[test]
fn orientation_is_baked_before_training_without_a_second_transform() {
    use zencodec::{Metadata, MetadataPolicy, Orientation};
    let packed: Vec<u8> = (0..36).map(|i| (i * 7) as u8).collect();
    let pixels = PixelView::new(&packed, 4, 3, 12, PixelFormat::RGB8_SRGB).unwrap();
    for ori in Orientation::ALL {
        let oriented = zenpixels_convert::orient::apply_orientation(&pixels, ori).unwrap();
        let expected = fast_config()
            .job()
            .encoder()
            .unwrap()
            .encode(oriented.as_view())
            .unwrap();
        for policy in [
            MetadataPolicy::Web,
            MetadataPolicy::ColorAndRotation,
            MetadataPolicy::PreserveExact,
        ] {
            let actual = fast_config()
                .job()
                .try_with_orientation_mode(zencodec::encode::EncodeOrientation::Bake)
                .unwrap()
                .try_with_metadata_policy(Metadata::none().with_orientation(ori), policy)
                .unwrap()
                .encoder()
                .unwrap()
                .encode(pixels.clone())
                .unwrap();
            assert_eq!(actual.data(), expected.data(), "{ori:?}");
            let picture = crate::decode(actual.data(), &crate::Limits::default(), None).unwrap();
            assert_eq!(
                (picture.width(), picture.height()),
                (oriented.width(), oriented.height())
            );
        }
    }
}

#[test]
fn animation_keeps_high_precision_when_the_first_frame_is_rgb8() {
    let mut video = VideoHeader {
        n_frames: 2,
        intra_pos: vec![0, 1],
        p_pos: vec![],
    }
    .to_bytes();
    for (index, depth) in [8, 10].into_iter().enumerate() {
        let image = fixture(FrameDataType::Rgb, depth);
        let (_, body) = VideoHeader::parse(&image).unwrap();
        let (mut frame, payload) = FrameHeader::parse(body).unwrap();
        frame.display_index = index as u32;
        video.extend(frame.to_bytes());
        video.extend_from_slice(payload);
    }
    let mut dec = CoolChicDecoderConfig
        .job()
        .animation_frame_decoder(Cow::Borrowed(&video), &[])
        .unwrap();
    let first = dec.render_next_frame(None).unwrap().unwrap();
    assert_eq!(first.pixels().format(), &PixelFormat::RGB8_SRGB);
    let second = dec.render_next_frame(None).unwrap().unwrap();
    assert!(matches!(
        second.pixels().format().color(),
        ColorSpace::Untagged { .. }
    ));
    assert_eq!(
        second.pixels().format().layout().packing(),
        BitPacking::U10_LSB
    );
    // Quantized constant synthesis biases are 128, 341 and 739 over 1024.
    // At 10-bit depth their codes round to 128, 341 and 738, respectively.
    let expected = [128, 341, 738];
    for y in 0..3 {
        let row = second
            .pixels()
            .row_samples_with::<u16>(y, zenpixels::BitPackingAccess::PassThrough)
            .unwrap();
        for &pixel in row.as_chunks::<3>().0 {
            assert_eq!(pixel, expected);
        }
    }
}

#[test]
fn hdr_rgb_bridge_keeps_codes_and_external_color_separate_from_probe() {
    use zenpixels::{
        BitPackingAccess, Cicp, ColorOrigin, ContentLightLevel, DiffuseWhite, HdrMetadata, HlgMode,
        MasteringDisplay, Primaries, SignalInfo, SignalRange, Transfer,
    };

    let bytes = fixture_with_bias(FrameDataType::Rgb, 10, 3, 4, [0.0, 1023.0 / 1024.0, 1.0]);
    let expected = [0, 1022, 1023];
    let check_words = |pixels: &PixelView<'_>| {
        assert_eq!(pixels.format().layout().packing(), BitPacking::U10_LSB);
        for y in 0..pixels.height() {
            let samples = pixels
                .row_samples_with::<u16>(y, BitPackingAccess::PassThrough)
                .unwrap();
            for &pixel in samples.as_chunks::<3>().0 {
                assert_eq!(pixel, expected);
            }
        }
    };
    let mut video = VideoHeader {
        n_frames: 2,
        intra_pos: vec![0, 1],
        p_pos: vec![],
    }
    .to_bytes();
    let (_, body) = VideoHeader::parse(&bytes).unwrap();
    let (frame, payload) = FrameHeader::parse(body).unwrap();
    for display in 0..2 {
        let mut frame = frame.clone();
        frame.display_index = display;
        video.extend(frame.to_bytes());
        video.extend_from_slice(payload);
    }

    let job = CoolChicDecoderConfig.job();
    let untagged = job
        .clone()
        .decoder(Cow::Borrowed(&bytes), &[PixelFormat::RGB16_SRGB])
        .unwrap()
        .decode()
        .unwrap();
    assert!(matches!(
        untagged.pixels().format().color(),
        ColorSpace::Untagged { .. }
    ));
    assert_eq!(untagged.pixels().format().range(), None);
    check_words(&untagged.pixels());

    let hdr = HdrMetadata::new(
        Some(ContentLightLevel::new(1327, 411)),
        Some(MasteringDisplay::new(
            [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
            [0.3127, 0.3290],
            4000.0,
            0.005,
        )),
    );
    for (transfer, expected_cicp) in [(Transfer::Pq, 16), (Transfer::Hlg(HlgMode::Scene), 18)] {
        let format = PixelFormat::new(
            SampleLayout::RGB16
                .try_with_packing(BitPacking::U10_LSB)
                .unwrap(),
            ColorSpace::rgb(
                Primaries::Bt2020,
                transfer,
                SignalRange::Full,
                AlphaMode::None,
                Some(DiffuseWhite::BT2408),
            ),
        )
        .unwrap();
        let info = FrameInfo::new(4, 3, SignalInfo::Packed(Cow::Owned(format.clone())))
            .with_hdr(hdr.clone())
            .with_origin(Some(Cow::Owned(ColorOrigin::from_cicp(Cicp::SRGB))));
        let job = job.clone().with_frame_info(info.clone());
        let probe = job.probe(&bytes).unwrap();
        assert_eq!(probe.source_color.bit_depth, Some(10));
        assert_eq!(probe.source_color.cicp, None);
        assert_eq!(probe.source_color.content_light_level, None);
        assert_eq!(job.output_info(&bytes).unwrap().native_format, format);
        let check = |pixels: &PixelView<'_>| {
            check_words(pixels);
            assert_eq!(pixels.format().primaries(), Some(Primaries::Bt2020));
            assert_eq!(
                pixels.format().transfer().and_then(Transfer::to_cicp),
                Some(expected_cicp)
            );
            assert_eq!(pixels.format().range(), Some(SignalRange::Full));
            assert_eq!(pixels.format().diffuse_white().unwrap().nits(), 203.0);
            assert_eq!(
                pixels
                    .hdr()
                    .content_light_level
                    .unwrap()
                    .max_content_light_level,
                1327
            );
            assert_eq!(pixels.hdr().mastering.unwrap().min_luminance, 0.005);
            assert_eq!(pixels.origin().unwrap().cicp(), Some(Cicp::SRGB));
        };
        let output = job
            .clone()
            .decoder(Cow::Borrowed(&bytes), &[])
            .unwrap()
            .decode()
            .unwrap();
        check(&output.pixels());
        let mut streaming = job
            .clone()
            .streaming_decoder(Cow::Borrowed(&bytes), &[])
            .unwrap();
        check(&streaming.next_batch().unwrap().unwrap().1);
        let mut animation = job
            .animation_frame_decoder(Cow::Borrowed(&video), &[])
            .unwrap();
        check(animation.render_next_frame(None).unwrap().unwrap().pixels());
        check(animation.render_next_frame(None).unwrap().unwrap().pixels());
        assert!(animation.render_next_frame(None).unwrap().is_none());

        let bad = FrameInfo::new(
            4,
            3,
            SignalInfo::Packed(Cow::Owned(PixelFormat::RGB16_BT2100_PQ)),
        );
        assert!(
            CoolChicDecoderConfig
                .job()
                .with_frame_info(bad)
                .probe(&bytes)
                .is_err()
        );
        assert_eq!(
            category(
                fast_config()
                    .job()
                    .encoder()
                    .unwrap()
                    .encode(output.pixels())
                    .unwrap_err()
            ),
            RequestError::Unsupported(UnsupportedOperation::PixelFormat).into()
        );
    }
}

#[test]
fn native_decode_keeps_real_odd_chroma_geometry() {
    use alloc::borrow::Cow;
    use zenpixels::{ChromaSiting, FrameInfo, PlanarInfo, SignalInfo};
    let bytes = fixture_at(FrameDataType::Yuv420, 8, 3, 5);
    let limits = crate::Limits::default();
    let formats = crate::decode::plane_formats(FrameDataType::Yuv420, 8, SampleType::U8).unwrap();
    let signal = PlanarInfo::new(Cow::Borrowed(&formats))
        .with_crop_origin((2, 4))
        .with_chroma_siting(ChromaSiting::TopLeft)
        .with_matrix_coefficients(Some(zenpixels::MatrixCoefficients::BT2020_NCL))
        .with_range_override(Some(zenpixels::SignalRange::Narrow));
    let info = FrameInfo::new(5, 3, SignalInfo::Planar(signal));
    let pics = [
        crate::decode(&bytes, &limits, Some(&info)).unwrap(),
        crate::decode_with_details(&bytes, &limits, Some(&info))
            .unwrap()
            .0,
        crate::decode_video(&bytes, &limits, Some(&[info]))
            .unwrap()
            .pop()
            .unwrap(),
    ];
    for pic in pics {
        assert_eq!((pic.width(), pic.height()), (5, 3));
        assert_eq!(pic.plane_dimensions(1), Some((2, 1)));
        assert_eq!(pic.plane_dimensions(2), Some((2, 1)));
        assert_eq!(pic.plane(1).unwrap().row(0), [85, 85]);
        assert_eq!(pic.plane(2).unwrap().row(0), [184, 184]);
        assert_eq!(
            pic.matrix_coefficients(),
            Some(zenpixels::MatrixCoefficients::BT2020_NCL)
        );
        assert_eq!(pic.range_override(), Some(zenpixels::SignalRange::Narrow));
        assert_eq!(pic.chroma_siting(), ChromaSiting::TopLeft);
        assert_eq!(pic.crop_origin(), (2, 4));
        assert!(pic.frame_info().is_none());
        assert!(pic.as_planar().is_none());
        let cb = pic.plane(1).unwrap().row(0).as_ptr();
        let planes = pic.into_planar().unwrap_err().into_planes();
        assert_eq!(planes.len(), 3);
        assert_eq!((planes[1].width(), planes[1].height()), (2, 1));
        assert_eq!(planes[1].row(0).as_ptr(), cb);
    }

    let empty_chroma = fixture_at(FrameDataType::Yuv420, 8, 3, 1);
    let pic = crate::decode(&empty_chroma, &limits, None).unwrap();
    assert_eq!(pic.plane_dimensions(1), Some((0, 1)));
    assert_eq!(pic.plane_dimensions(2), Some((0, 1)));
    assert!(pic.plane(1).is_none());
    assert!(pic.plane(2).is_none());
    assert_eq!(pic.plane_format(1), Some(formats[1]));
    assert_eq!(pic.plane_format(2), Some(formats[2]));
    assert!(pic.plane_format(3).is_none());
    assert!(pic.frame_info().is_none());
    assert_eq!(pic.into_planes().len(), 1);
}

#[test]
fn floor_chroma_keeps_external_hdr_without_a_shared_grid_declaration() {
    use zenpixels::{Cicp, ColorOrigin, ContentLightLevel, HdrMetadata, PlanarInfo, SignalInfo};

    let bytes = fixture_at(FrameDataType::Yuv420, 10, 3, 5);
    let formats = crate::decode::plane_formats(FrameDataType::Yuv420, 10, SampleType::U16).unwrap();
    let active = ColorSpace::BT2100_PQ;
    let origin = ColorOrigin::from_cicp(Cicp::SRGB);
    let hdr = HdrMetadata::new(Some(ContentLightLevel::new(1000, 350)), None);
    let signal = PlanarInfo::new(Cow::Borrowed(&formats)).with_color(Some(Cow::Borrowed(&active)));
    let info = FrameInfo::new(5, 3, SignalInfo::Planar(signal))
        .with_hdr(hdr.clone())
        .with_origin(Some(Cow::Borrowed(&origin)));
    let limits = crate::Limits::default();
    let tagged = crate::decode(&bytes, &limits, Some(&info)).unwrap();
    let plain = crate::decode(&bytes, &limits, None).unwrap();
    assert_eq!(tagged.color(), Some(&active));
    assert_eq!(tagged.origin(), Some(&origin));
    assert_eq!(tagged.hdr_ref(), Some(&hdr));
    assert!(tagged.frame_info().is_none());
    assert!(plain.color().is_none());
    assert!(plain.hdr_ref().is_none());
    for (tagged, plain) in tagged.planes().iter().zip(plain.planes()) {
        assert_eq!(tagged.format().packing(), BitPacking::U10_LSB);
        assert!(tagged.as_view().rows().eq(plain.as_view().rows()));
    }
}

#[test]
fn rgb8_encode_uses_active_color_and_animation_honors_canvas() {
    use zenpixels::{Cicp, ColorOrigin};

    let bytes: Vec<u8> = (0..36).map(|p| (p * 7) as u8).collect();
    let view = PixelView::from_bytes(&bytes, 4, 3, PixelFormat::RGB8_SRGB).unwrap();
    let origin = ColorOrigin::from_cicp(Cicp::new(9, 16, 0, true));
    let active_sdr = view.clone().with_origin(&origin);
    let encode = |pixels| {
        fast_config()
            .job()
            .encoder()
            .unwrap()
            .encode(pixels)
            .unwrap()
    };
    assert_eq!(
        encode(view.clone()).data(),
        encode(active_sdr.clone()).data()
    );

    assert!(
        fast_config()
            .job()
            .with_loop_count(Some(1))
            .animation_frame_encoder()
            .is_err()
    );
    let mut wrong = fast_config()
        .job()
        .with_loop_count(Some(0))
        .with_canvas_size(3, 4)
        .animation_frame_encoder()
        .unwrap();
    let duration = FrameDuration::from_millis(40);
    assert!(wrong.push_frame(view.clone(), duration, None).is_err());
    let video = |pixels| {
        let mut encoder = fast_config()
            .job()
            .with_canvas_size(4, 3)
            .animation_frame_encoder()
            .unwrap();
        assert_eq!(
            encoder.push_frame(pixels, duration, None).unwrap(),
            FrameDuration::from_millis(0)
        );
        encoder.finish(None).unwrap()
    };
    assert_eq!(video(view).data(), video(active_sdr).data());
}

#[test]
fn animation_rejects_a_frame_count_the_header_cannot_store() {
    let pixels = PixelView::from_bytes(&[1, 2, 3], 1, 1, PixelFormat::RGB8_SRGB).unwrap();
    let mut encoder = fast_config().job().animation_frame_encoder().unwrap();
    let duration = FrameDuration::from_millis(0);
    for _ in 0..4095 {
        encoder.push_frame(pixels.clone(), duration, None).unwrap();
    }
    let err = encoder.push_frame(pixels, duration, None).unwrap_err();
    assert_eq!(
        category(err),
        ResourceError::Limits(LimitKind::Frames).into()
    );
}

/// Intra frames of the given depth and height, each 4 pixels wide.
fn intra_video(frames: &[(u32, u32)]) -> Vec<u8> {
    let mut video = VideoHeader {
        n_frames: frames.len() as u32,
        intra_pos: (0..frames.len() as u32).collect(),
        p_pos: vec![],
    }
    .to_bytes();
    for (index, &(depth, height)) in frames.iter().enumerate() {
        let image = fixture_at(FrameDataType::Rgb, depth, height, 4);
        let (_, body) = VideoHeader::parse(&image).unwrap();
        let (mut frame, payload) = FrameHeader::parse(body).unwrap();
        frame.display_index = index as u32;
        video.extend(frame.to_bytes());
        video.extend_from_slice(payload);
    }
    video
}

/// Render every frame in display order, or stop at the first error.
fn render_all(video: &[u8], limits: ResourceLimits) -> (Vec<u32>, Option<ErrorCategory>) {
    let mut dec = CoolChicDecoderConfig
        .job()
        .with_limits(limits)
        .animation_frame_decoder(Cow::Borrowed(video), &[])
        .unwrap();
    let mut shown = Vec::new();
    loop {
        match dec.render_next_frame(None) {
            Ok(Some(frame)) => shown.push(frame.frame_index()),
            Ok(None) => return (shown, None),
            Err(error) => {
                assert_eq!(error.error().codec(), Some("zencoolchic"));
                return (shown, Some(category(error)));
            }
        }
    }
}

#[test]
fn animation_applies_the_rgb16_preference_to_a_later_rgb8_frame() {
    let video = intra_video(&[(10, 3), (8, 3)]);
    let render = |preferred: &[PixelFormat]| {
        let mut dec = CoolChicDecoderConfig
            .job()
            .animation_frame_decoder(Cow::Borrowed(&video), preferred)
            .unwrap();
        let first = dec.render_next_frame(None).unwrap().unwrap();
        assert_eq!(
            first.pixels().format().layout().packing(),
            BitPacking::U10_LSB
        );
        let second = dec.render_next_frame(None).unwrap().unwrap();
        (
            second.pixels().format().clone(),
            second.pixels().as_contiguous_bytes().unwrap().to_vec(),
        )
    };
    let (format, codes) = render(&[]);
    assert_eq!(format, PixelFormat::RGB8_SRGB);
    let (format, wide) = render(&[PixelFormat::RGB16_SRGB]);
    assert_eq!(format, PixelFormat::RGB16_SRGB);
    // An eight-bit code c is c * 257 in full-range sixteen-bit samples.
    let expected: Vec<u8> = codes.iter().flat_map(|&c| [c, c]).collect();
    assert_eq!(wide, expected);
}

#[test]
fn planar_declaration_keeps_its_alpha_statement() {
    use zenpixels::{PlanarInfo, SignalInfo};

    // Even 4:4:4 uses a PlanarBuf and round-trips the complete declaration.
    let bytes = fixture(FrameDataType::Yuv444, 8);
    let formats = crate::decode::plane_formats(FrameDataType::Yuv444, 8, SampleType::U8).unwrap();
    let signal =
        PlanarInfo::new(Cow::Borrowed(&formats)).with_alpha_override(Some(AlphaMode::None));
    let info = FrameInfo::new(4, 3, SignalInfo::Planar(signal));
    let image = crate::decode(&bytes, &crate::Limits::default(), Some(&info)).unwrap();
    let returned = image.frame_info().unwrap();
    assert_eq!(
        returned.planar_info().unwrap().alpha_override,
        Some(AlphaMode::None)
    );
}

#[test]
fn animation_limits_apply_to_a_later_larger_frame() {
    let grown = intra_video(&[(8, 3), (8, 400)]);
    assert_eq!(
        render_all(&grown, ResourceLimits::none()),
        (vec![0, 1], None)
    );
    let first = first_header(&grown);
    let memory = crate::decode::estimate_decode_bytes(&first, false, 2, 6).unwrap();
    for (limits, kind) in [
        (
            ResourceLimits::none().with_max_memory(memory),
            LimitKind::Memory,
        ),
        (
            ResourceLimits::none().with_max_height(10),
            LimitKind::Height,
        ),
    ] {
        let expected = ResourceError::Limits(kind).into();
        assert_eq!(render_all(&grown, limits), (vec![0], Some(expected)));
    }
}

fn first_header(video: &[u8]) -> CoolChicHeader {
    let (_, body) = VideoHeader::parse(video).unwrap();
    let (_, payload) = FrameHeader::parse(body).unwrap();
    CoolChicHeader::parse(payload).unwrap().0
}

#[test]
fn large_frame_budget_uses_wide_arithmetic() {
    let mut header = first_header(&fixture(FrameDataType::Rgb, 8));
    header.img_size = [16383, 16383];
    let decode = crate::decode::estimate_decode_bytes(&header, false, 1, 3).unwrap();
    let encode = crate::decode::estimate_encode_bytes(&header, false, 1, 3).unwrap();
    // Pin the 64-bit estimates on both architectures. The intermediate
    // synthesis buffer sizes alone can exceed a 32-bit word.
    assert_eq!(decode, 113_014_199_017);
    assert_eq!(encode, 302_740_152_545);
}

#[test]
fn animation_total_pixels_sums_frames_in_coding_order() {
    let total = |max| ResourceLimits::none().with_max_total_pixels(max);
    let exceeded = Some(ResourceError::Limits(LimitKind::TotalPixels).into());

    // Frames of 12 and 20 pixels each fit a cap of 31. Their sum does not.
    let pair = intra_video(&[(8, 3), (8, 5)]);
    assert_eq!(render_all(&pair, total(32)), (vec![0, 1], None));
    assert_eq!(render_all(&pair, total(31)), (vec![0], exceeded));

    // Three 16x16 frames, coded I0 P2 B1. Reference reuse and the separate
    // motion payloads add nothing to the 768-pixel sum.
    let inter = video_fixture();
    assert_eq!(render_all(&inter, total(768)), (vec![0, 1, 2], None));
    // Display frame 1 is coded last, so it is the one over the cap.
    assert_eq!(render_all(&inter, total(767)), (vec![0], exceeded));
}

#[test]
fn animation_memory_counts_earlier_frames_at_their_own_size() {
    let video = intra_video(&[(8, 3), (8, 400), (8, 300)]);
    let header = first_header(&intra_video(&[(8, 300)]));
    // The smaller last frame still shares memory with the 400-row frame.
    let last = crate::decode::estimate_decode_bytes(&header, false, 1, 6).unwrap();
    let retained = 12 * (4 * 3 + 4 * 400) + 6 * (4 * 400);
    let dec = |limits| {
        let mut dec = CoolChicDecoderConfig
            .job()
            .with_limits(limits)
            .animation_frame_decoder(Cow::Borrowed(&video), &[])
            .unwrap();
        // Drive the first two frames without a cap, then check the third.
        dec.dec.step(None, &mut || Ok(())).unwrap();
        dec.dec.step(None, &mut || Ok(())).unwrap();
        dec.check_next_frame().map_err(category)
    };
    let memory = |max| ResourceLimits::none().with_max_memory(max);
    assert_eq!(dec(memory(last + retained)), Ok(()));
    assert_eq!(
        dec(memory(last + retained - 1)),
        Err(ResourceError::Limits(LimitKind::Memory).into())
    );
}

#[test]
fn animation_memory_uses_the_larger_motion_network() {
    use crate::unstable::{ModuleArch, TrainOptions, VideoOptions, encode_planar_video};
    use zenpixels::{PlanarBuf, PlaneFormat, PlaneRole, RowAlign};
    let formats = [PlaneRole::R, PlaneRole::G, PlaneRole::B]
        .map(|role| PlaneFormat::new(role, SampleType::U8));
    let frame = PlanarBuf::new_zeroed(16, 16, &formats, RowAlign::Tight).unwrap();
    let video = encode_planar_video(
        &[frame.as_view(), frame.as_view()],
        &[0],
        &[1],
        &TrainOptions {
            arch: 3,
            n_itr: 2000,
            rdoq: false,
            ..Default::default()
        },
        &mut VideoOptions {
            custom_motion: Some(ModuleArch {
                layers_synthesis: Some("100-1-linear-relu,X-1-linear-none".into()),
                ..Default::default()
            }),
            ..Default::default()
        },
        &mut |_| {},
    )
    .unwrap()
    .bitstream;
    let mut dec = CoolChicDecoderConfig
        .job()
        .animation_frame_decoder(Cow::Borrowed(&video), &[])
        .unwrap();
    dec.dec.step(None, &mut || Ok(())).unwrap();
    let (residue, motion) = dec.dec.next_headers().unwrap().unwrap();
    let estimate = |h: &CoolChicHeader| {
        crate::decode::estimate_decode_bytes(h, true, 1, 6).unwrap() + (12 + 6) * 256
    };
    let (residue, motion) = (estimate(&residue), estimate(&motion.unwrap()));
    assert!(motion > residue);
    dec.job.limits = ResourceLimits::none().with_max_memory(motion - 1);
    assert_eq!(
        category(dec.check_next_frame().unwrap_err()),
        ResourceError::Limits(LimitKind::Memory).into()
    );
    dec.job.limits = ResourceLimits::none().with_max_memory(motion);
    dec.check_next_frame().unwrap();
}
