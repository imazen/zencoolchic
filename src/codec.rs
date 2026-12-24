//! `zencodec` still-image traits over the Cool-chic decoder and (with `encoder`) trainer.
//!
//! # Design mismatch
//!
//! Encoding trains a network for each image: even minimum effort is 2000 iterations.
//! `lambda = 10^(-1 - 4*q/100)`, clamping `q` to 0–100; higher quality decreases
//! the rate penalty. Measured calibration (6 CID22-512 validation images at
//! 256x256, hop, 10000 iterations, seed 0; REMAINING-WORK.md has the table):
//! q10 ~24 dB at ~0.23 bpp, q30 ~28 dB / 0.41, q50 ~33 dB / 0.89, q70 ~38 dB /
//! 1.80, q90 ~41 dB / 2.90, mean butteraugli 15.8/8.3/4.0/2.1/1.6. A second seed
//! moved results ~0.05-0.4 dB. It is a codec-specific dial, not a perceptual
//! target; content spread within one q is +-2-3 dB.
//!
//! Cool-chic has **no magic number**. Registration detects the eight-byte single-image
//! video header, a heuristic which can collide with unrelated data. Always validate headers.
//! One-shot and row decode accept a single RGB I-frame. The animation decoder accepts RGB video.
//! Use the native planar decoder for YUV streams.
//! RGB8 keeps the conventional sRGB output. Higher-depth RGB defaults to untagged
//! native codes. A caller can supply an out-of-band zenpixels frame declaration
//! to attach active color, HDR metadata and provenance without converting samples.
//!
//! The codec needs the whole image at once: the pull/streaming executor decodes fully at
//! construction and yields row batches of the result, and push decode copies the one-shot
//! output to the sink. Animation decode is lazy in coding order and yields display-order
//! frames (only RGB — `PixelFormat` cannot carry subsampled YUV); decoded frames stay
//! resident as P/B references, so long videos keep video-decoder memory.
//! Animation encode buffers `push_frame` RGB8 planes and trains the whole
//! video on `finish` with upstream's `intra_pos 0`, `p_pos <last>` GOP;
//! durations are dropped (the stream has no timing field). Metadata has no
//! carrier; the encoder bakes its orientation into pixels and drops the rest.
//! Decode cancellation is checked per ARM raster diagonal inside each latent grid,
//! per upsampling step and per synthesis output channel. Encode checks each
//! training iteration, quantization candidate and RDOQ candidate, on
//! problem-sized rayon pools.
//!
//! Dimension, pixel, frame, input and output caps are enforced. Decode honors
//! `max_memory_bytes` via a pre-flight working-set estimate (params, latents and
//! contexts, conv buffers, stored reference frames, output); encode estimates the
//! trainer peak the same way (plus gradients, SOAP state and backward activations)
//! once frame dimensions are known. A sequential threading policy runs encode on
//! one thread (identical bytes; only speed changes).

use crate::Error;
use crate::header::{CoolChicHeader, FrameDataType, FrameHeader, FrameType, VideoHeader};
use alloc::borrow::Cow;
use alloc::vec::Vec;
use enough::Stop;
use whereat::{At, ErrorAtExt};
#[cfg(feature = "encoder")]
use zencodec::UnsupportedOperation;
use zencodec::advanced::ImageFormatDefinition;
use zencodec::decode::{
    Decode, DecodeCapabilities, DecodeJob, DecodeOutput, DecodeRowSink, DecoderConfig, OutputInfo,
};
use zencodec::errors::{
    CategorizedError, CodecError, CodecIoKind, ErrorCategory, ImageError, InternalKind,
    InvalidKind, LimitKind, RequestError, ResourceError, UnsupportedImageKind,
};
use zencodec::{ImageFormat, ImageInfo, ResourceLimits, SharedPulse};
use zenpixels::{
    AlphaMode, BitPacking, ColorSpace, FrameInfo, PixelBuf, PixelFormat, PixelView, SampleLayout,
    SampleType,
};

impl CategorizedError for Error {
    fn codec_name(&self) -> Option<&'static str> {
        Some("zencoolchic")
    }
    fn category(&self) -> ErrorCategory {
        match self {
            Self::Truncated(_) => ImageError::UnexpectedEof.into(),
            Self::Invalid(_) => ImageError::Malformed.into(),
            Self::InvalidArgument(_) => RequestError::Invalid(InvalidKind::Parameters).into(),
            Self::Unsupported(_) => ImageError::Unsupported(UnsupportedImageKind::Feature).into(),
            Self::Cancelled(r) => ErrorCategory::Stopped(*r),
            Self::LimitExceeded(what) => ResourceError::Limits(match *what {
                "frames" => LimitKind::Frames,
                "memory" | "network parameter count" => LimitKind::Memory,
                _ => LimitKind::Pixels,
            })
            .into(),
        }
    }
}

impl From<Error> for At<CodecError> {
    #[track_caller]
    fn from(e: Error) -> Self {
        CodecError::of(e.start_at())
    }
}

#[cfg(feature = "encoder")]
fn unsupported(op: UnsupportedOperation) -> At<CodecError> {
    CodecError::from_parts(
        Some("zencoolchic"),
        RequestError::Unsupported(op).into(),
        alloc::boxed::Box::new(op),
    )
    .start_at()
}

fn limit(e: zencodec::LimitExceeded) -> At<CodecError> {
    CodecError::from_parts(Some("zencoolchic"), e.category(), alloc::boxed::Box::new(e)).start_at()
}

fn detect(data: &[u8]) -> bool {
    data.starts_with(&[0x00, 0x10, 0x01, 0x00, 0x00, 0x00, 0x80, 0x00])
}

/// Single-image registration. Detection is heuristic: these are header fields, not magic.
pub static COOLCHIC_FORMAT_DEFINITION: ImageFormatDefinition = ImageFormatDefinition::new(
    "coolchic",
    None,
    "Cool-chic",
    "cool",
    &["cool"],
    "image/x-coolchic",
    &["image/x-coolchic"],
    false,
    false,
    false,
    true,
    8,
    detect,
);

/// The custom format identifier for still-image Cool-chic streams.
pub fn coolchic_format() -> ImageFormat {
    ImageFormat::Custom(&COOLCHIC_FORMAT_DEFINITION)
}

/// Reusable RGB still-image decoder configuration. No external model files are needed.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct CoolChicDecoderConfig;

/// Per-image decode job, with operation limits and an owned cooperative stop token.
#[derive(Clone, Default)]
pub struct CoolChicDecodeJob {
    limits: ResourceLimits,
    pulse: SharedPulse,
    external: Option<FrameInfo<'static>>,
}

static DECODE_FORMATS: &[PixelFormat] = &[PixelFormat::RGB8_SRGB, PixelFormat::RGB16_SRGB];
static DECODE_CAPS: DecodeCapabilities = DecodeCapabilities::new()
    .with_cheap_probe(true)
    .with_stop(true)
    .with_animation(true)
    .with_streaming(true)
    .with_native_16bit(true)
    .with_enforces_max_pixels(true)
    .with_enforces_max_memory(true);

impl DecoderConfig for CoolChicDecoderConfig {
    type Error = At<CodecError>;
    type Job<'a> = CoolChicDecodeJob;
    fn formats() -> &'static [ImageFormat] {
        static FORMATS: [ImageFormat; 1] = [ImageFormat::Custom(&COOLCHIC_FORMAT_DEFINITION)];
        &FORMATS
    }
    fn supported_pixel_formats() -> &'static [PixelFormat] {
        DECODE_FORMATS
    }
    fn capabilities() -> &'static DecodeCapabilities {
        &DECODE_CAPS
    }
    fn job<'a>(self) -> Self::Job<'a> {
        CoolChicDecodeJob::default()
    }
}

fn check_decode_budget(
    limits: &ResourceLimits,
    h: &CoolChicHeader,
    inter: bool,
    n_frames: u64,
    format: &PixelFormat,
) -> Result<(), At<CodecError>> {
    if limits.max_memory_bytes.is_some() {
        let bpp = format.layout().bytes_per_pixel() as u64;
        let est = crate::decode::estimate_decode_bytes(h, inter, n_frames, bpp)?;
        limits.check_memory(est).map_err(limit)?;
    }
    Ok(())
}

impl CoolChicDecodeJob {
    fn headers(&self, data: &[u8]) -> Result<(FrameHeader, CoolChicHeader), At<CodecError>> {
        self.pulse.check().map_err(Error::from)?;
        self.limits
            .check_input_size(data.len() as u64)
            .map_err(limit)?;
        let (v, rest) = VideoHeader::parse(data)?;
        self.limits.check_frames(v.n_frames).map_err(limit)?;
        if v.n_frames != 1 {
            return Err(Error::Unsupported("video").into());
        }
        let (f, rest) = FrameHeader::parse(rest)?;
        if f.frame_type != FrameType::I || f.frame_data_type != FrameDataType::Rgb {
            return Err(Error::Unsupported("only RGB I-frames are supported by zencodec").into());
        }
        let (h, _) = CoolChicHeader::parse(rest)?;
        let [height, width] = h.img_size;
        if width == 0 || height == 0 {
            return Err(Error::Invalid("empty picture").into());
        }
        self.limits.check_dimensions(width, height).map_err(limit)?;
        self.limits
            .check_total_pixels(u64::from(width) * u64::from(height))
            .map_err(limit)?;
        // Keep the native decoder's default pixel ceiling too.
        if u64::from(width) * u64::from(height) > crate::Limits::default().max_pixels {
            return Err(Error::LimitExceeded("pixels").into());
        }
        Ok((f, h))
    }
}

fn info(f: &FrameHeader, h: &CoolChicHeader) -> ImageInfo {
    ImageInfo::new(h.img_size[1], h.img_size[0], coolchic_format())
        .with_bit_depth(f.bitdepth as u8)
        .with_channel_count(3)
}

fn rgb_layout(bitdepth: u32) -> Result<SampleLayout, Error> {
    match bitdepth {
        8 => Ok(SampleLayout::RGB8),
        16 => Ok(SampleLayout::RGB16),
        9..=15 => SampleLayout::RGB16
            .try_with_packing(
                BitPacking::lsb(bitdepth as u8).ok_or(Error::Invalid("RGB bitdepth"))?,
            )
            .map_err(|_| Error::Invalid("RGB sample packing")),
        _ => Err(Error::Invalid("RGB bitdepth")),
    }
}

impl CoolChicDecodeJob {
    /// Interpret RGB samples using a caller-owned packed frame declaration.
    ///
    /// The layout and dimensions must match the source codes. For animation
    /// this declaration applies to every frame. The probe continues to report
    /// the stream's embedded source facts, and output uses the supplied active
    /// color, mastering and light-level metadata, and separate provenance.
    #[must_use]
    pub fn with_frame_info(mut self, info: FrameInfo<'static>) -> Self {
        self.external = Some(info);
        self
    }

    fn output_format(
        &self,
        width: u32,
        height: u32,
        bitdepth: u32,
        preferred: &[PixelFormat],
    ) -> Result<PixelFormat, Error> {
        let layout = rgb_layout(bitdepth)?;
        if let Some(info) = &self.external {
            crate::pixel_info::check_frame_info(info, width, height)?;
            let format = info.packed_format().ok_or(Error::InvalidArgument(
                "expected an external packed RGB declaration",
            ))?;
            if format.layout() != layout {
                return Err(Error::InvalidArgument(
                    "external sample layout differs from the stream",
                ));
            }
            crate::pixel_info::check_color(format.color(), bitdepth)?;
            return Ok(format.clone());
        }
        if bitdepth == 8 {
            return Ok(
                zencodec::decode::negotiate_pixel_format(preferred, DECODE_FORMATS)
                    .unwrap_or(PixelFormat::RGB8_SRGB),
            );
        }
        PixelFormat::new(layout, ColorSpace::untagged(3, AlphaMode::None))
            .map_err(|_| Error::Invalid("native RGB pixel format"))
    }
}

impl<'a> DecodeJob<'a> for CoolChicDecodeJob {
    type Error = At<CodecError>;
    type Dec = CoolChicDecoder<'a>;
    type StreamDec = CoolChicStreamDecoder;
    type AnimationFrameDec = CoolChicAnimationDecoder;
    fn with_pulse(mut self, pulse: SharedPulse) -> Self {
        self.pulse = pulse;
        self
    }
    fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }
    fn probe(&self, data: &[u8]) -> Result<ImageInfo, Self::Error> {
        let (f, h) = self.headers(data)?;
        self.output_format(h.img_size[1], h.img_size[0], f.bitdepth, &[])?;
        Ok(info(&f, &h))
    }
    fn output_info(&self, data: &[u8]) -> Result<OutputInfo, Self::Error> {
        let (f, h) = self.headers(data)?;
        Ok(OutputInfo::full_decode(
            h.img_size[1],
            h.img_size[0],
            self.output_format(h.img_size[1], h.img_size[0], f.bitdepth, &[])?,
        ))
    }
    fn decoder(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<Self::Dec, Self::Error> {
        let (f, h) = self.headers(&data)?;
        let format = self.output_format(h.img_size[1], h.img_size[0], f.bitdepth, preferred)?;
        check_decode_budget(&self.limits, &h, false, 1, &format)?;
        let bytes = u64::from(h.img_size[0])
            * u64::from(h.img_size[1])
            * format.layout().bytes_per_pixel() as u64;
        self.limits.check_output_size(bytes).map_err(limit)?;
        Ok(CoolChicDecoder {
            job: self,
            data,
            format,
            info: info(&f, &h),
        })
    }
    fn wrap_sink_error(err: zencodec::decode::SinkError) -> Self::Error {
        sink_error(err)
    }
    fn streaming_decoder(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<Self::StreamDec, Self::Error> {
        // Cool-chic decodes whole pictures; the pull API is served by decoding
        // once at construction and yielding row batches of the result.
        let decoder = self.decoder(data, preferred)?;
        let output = decoder.decode()?;
        let info = output.info().clone();
        Ok(CoolChicStreamDecoder {
            buf: output.into_buffer(),
            info,
            next_row: 0,
        })
    }
    fn animation_frame_decoder(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<Self::AnimationFrameDec, Self::Error> {
        self.pulse.check().map_err(Error::from)?;
        self.limits
            .check_input_size(data.len() as u64)
            .map_err(limit)?;
        let (v, rest) = VideoHeader::parse(&data)?;
        self.limits.check_frames(v.n_frames).map_err(limit)?;
        if v.n_frames == 0 {
            return Err(Error::Invalid("no frames").into());
        }
        let (f, rest) = FrameHeader::parse(rest)?;
        if f.frame_data_type != FrameDataType::Rgb {
            return Err(Error::Unsupported("only RGB frames are supported by zencodec").into());
        }
        let (h, _) = CoolChicHeader::parse(rest)?;
        let [height, width] = h.img_size;
        if width == 0 || height == 0 {
            return Err(Error::Invalid("empty picture").into());
        }
        self.limits.check_dimensions(width, height).map_err(limit)?;
        self.limits
            .check_total_pixels(u64::from(width) * u64::from(height))
            .map_err(limit)?;
        if u64::from(width) * u64::from(height) > crate::Limits::default().max_pixels {
            return Err(Error::LimitExceeded("pixels").into());
        }
        let format = self.output_format(width, height, f.bitdepth, preferred)?;
        // Frames can differ in depth, so keep the caller's preference for any
        // eight-bit frame rather than the format chosen for the first one.
        let promote_rgb8 = zencodec::decode::negotiate_pixel_format(preferred, DECODE_FORMATS)
            == Some(PixelFormat::RGB16_SRGB);
        let inter = v
            .coding_structure()?
            .iter()
            .any(|sf| !sf.index_references.is_empty());
        // Later frames can have higher precision than the first frame.
        let budget_format = if v.n_frames > 1 {
            &PixelFormat::RGB16_SRGB
        } else {
            &format
        };
        check_decode_budget(
            &self.limits,
            &h,
            inter,
            u64::from(v.n_frames),
            budget_format,
        )?;
        let dec = crate::decode::VideoDecoder::new(
            data.into_owned(),
            &crate::Limits {
                max_pixels: self
                    .limits
                    .max_pixels
                    .unwrap_or(crate::Limits::default().max_pixels)
                    .min(crate::Limits::default().max_pixels),
                max_frames: v.n_frames,
            },
            false,
            false,
        )?;
        Ok(CoolChicAnimationDecoder {
            dec,
            job: self,
            canvas: None,
            yield_pos: 0,
            promote_rgb8,
            info: info(&f, &h),
        })
    }
}

/// One-shot RGB decoder bound to a validated header and selected output format.
pub struct CoolChicDecoder<'a> {
    job: CoolChicDecodeJob,
    data: Cow<'a, [u8]>,
    format: PixelFormat,
    info: ImageInfo,
}

impl Decode for CoolChicDecoder<'_> {
    type Error = At<CodecError>;
    fn decode(self) -> Result<DecodeOutput, Self::Error> {
        let stop = &self.job.pulse;
        // Sequential threading policy → wavefront evaluation on this thread
        // only (identical output; the range coder is serial regardless).
        #[cfg(feature = "std")]
        let _seq = if self.job.limits.threading.is_parallel() {
            None
        } else {
            Some(crate::latent::SequentialThreads::install())
        };
        let frame = crate::decode::decode_still(
            &self.data,
            &crate::Limits {
                max_pixels: self
                    .job
                    .limits
                    .max_pixels
                    .unwrap_or(crate::Limits::default().max_pixels)
                    .min(crate::Limits::default().max_pixels),
                max_frames: 1,
            },
            &mut || stop.check().map_err(Error::from),
        )?;
        let buf = rgb_buffer(&frame, self.format, self.job.external.as_ref())?;
        stop.check().map_err(Error::from)?;
        Ok(DecodeOutput::new(buf, self.info))
    }
}

fn rgb_buffer(
    frame: &crate::decode::DecodedFrame,
    format: PixelFormat,
    external: Option<&FrameInfo<'_>>,
) -> Result<PixelBuf, At<CodecError>> {
    let (width, height, bitdepth) = frame.rgb_geometry()?;
    let wide = format.layout().sample() == SampleType::U16;
    let promote_rgb8 = wide && bitdepth == 8;
    let max = ((1u32 << bitdepth) - 1) as f32;
    let mut buf = PixelBuf::new(width, height, format).map_err(pixel_buffer_error)?;
    let planes = frame.stored_planes();
    for y in 0..height {
        let start = (y * width) as usize;
        let codes = (start..start + width as usize).flat_map(|i| {
            planes
                .iter()
                .map(move |plane| crate::decode::sample_code(plane[i], max))
        });
        let row = buf.row_mut(y);
        if wide {
            for (word, code) in row.as_chunks_mut::<2>().0.iter_mut().zip(codes) {
                *word = (if promote_rgb8 { code * 257 } else { code }).to_ne_bytes();
            }
        } else {
            for (byte, code) in row.iter_mut().zip(codes) {
                *byte = code as u8;
            }
        }
    }
    if let Some(info) = external {
        buf = buf.with_hdr(info.hdr.clone());
        if let Some(origin) = info.origin.as_deref() {
            buf = buf.with_origin(origin.clone());
        }
    }
    Ok(buf)
}

fn pixel_buffer_error(e: At<zenpixels::BufferError>) -> At<CodecError> {
    let category = if *e.error() == zenpixels::BufferError::AllocationFailed {
        ResourceError::OutOfMemory.into()
    } else {
        ErrorCategory::Internal(InternalKind::Bug)
    };
    CodecError::from_parts(Some("zencoolchic"), category, alloc::boxed::Box::new(e)).start_at()
}

fn sink_error(e: zencodec::decode::SinkError) -> At<CodecError> {
    CodecError::from_parts(
        Some("zencoolchic"),
        ErrorCategory::Io(CodecIoKind::opaque()),
        e,
    )
    .start_at()
}

/// Pull-decoder yielding row batches of a one-shot decode: Cool-chic pictures
/// are only defined whole, so construction decodes fully and `next_batch`
/// hands out ≤64-row strips of the result.
pub struct CoolChicStreamDecoder {
    buf: PixelBuf,
    info: ImageInfo,
    next_row: u32,
}

impl zencodec::decode::StreamingDecode for CoolChicStreamDecoder {
    type Error = At<CodecError>;
    fn next_batch(&mut self) -> Result<Option<(u32, PixelView<'_>)>, Self::Error> {
        if self.next_row >= self.buf.height() {
            return Ok(None);
        }
        let y = self.next_row;
        let rows = (self.buf.height() - y).min(64);
        self.next_row = y + rows;
        Ok(Some((
            y,
            self.buf.sub_rows(y, rows).map_err(pixel_buffer_error)?,
        )))
    }
    fn info(&self) -> &ImageInfo {
        &self.info
    }
}

/// Animation decoder over a Cool-chic video stream. Frames are decoded lazily
/// in coding order and yielded in display order; decoded frames stay resident
/// as P/B references. RGB frames may differ in size or sample precision.
/// Use the native video decoder for YUV frames.
pub struct CoolChicAnimationDecoder {
    dec: crate::decode::VideoDecoder<Vec<u8>>,
    job: CoolChicDecodeJob,
    canvas: Option<PixelBuf>,
    yield_pos: usize,
    promote_rgb8: bool,
    info: ImageInfo,
}

impl CoolChicAnimationDecoder {
    /// Apply the caller's limits to the next frame in coding order before
    /// decoding its payload. Construction only sees the first frame.
    fn check_next_frame(&self) -> Result<(), At<CodecError>> {
        let limits = &self.job.limits;
        if limits.max_width.is_none()
            && limits.max_height.is_none()
            && limits.max_pixels.is_none()
            && limits.max_total_pixels.is_none()
            && limits.max_memory_bytes.is_none()
        {
            return Ok(());
        }
        let Some((residue, motion)) = self.dec.next_headers()? else {
            return Ok(());
        };
        let [height, width] = residue.img_size;
        let pixels = u64::from(width) * u64::from(height);
        limits.check_dimensions(width, height).map_err(limit)?;
        if limits.max_total_pixels.is_none() && limits.max_memory_bytes.is_none() {
            return Ok(());
        }
        let (decoded, largest) = self
            .dec
            .decoded_pixels()
            .fold((0, 0), |(total, largest), count| {
                (total + count, largest.max(count))
            });
        limits.check_total_pixels(decoded + pixels).map_err(limit)?;
        if limits.max_memory_bytes.is_some() {
            // The estimate doubles one payload for the residue and motion pair,
            // so use whichever network needs more.
            let bpp = PixelFormat::RGB16_SRGB.layout().bytes_per_pixel() as u64;
            let estimate = |h: &CoolChicHeader| {
                crate::decode::estimate_decode_bytes(h, motion.is_some(), 1, bpp)
            };
            let mut bytes = estimate(&residue)?;
            if let Some(motion) = &motion {
                bytes = bytes.max(estimate(motion)?);
            }
            // Decoded frames keep three f32 planes. Any of them may still need
            // an output canvas after this frame.
            limits
                .check_memory(bytes + 12 * decoded + bpp * largest)
                .map_err(limit)?;
        }
        Ok(())
    }
}

impl zencodec::decode::AnimationFrameDecoder for CoolChicAnimationDecoder {
    type Error = At<CodecError>;
    fn wrap_sink_error(err: zencodec::decode::SinkError) -> Self::Error {
        sink_error(err)
    }
    fn info(&self) -> &ImageInfo {
        &self.info
    }
    fn frame_count(&self) -> Option<u32> {
        Some(self.dec.n_frames() as u32)
    }
    fn render_next_frame(
        &mut self,
        stop: Option<&dyn zencodec::Pulse>,
    ) -> Result<Option<zencodec::decode::AnimationFrame<'_>>, Self::Error> {
        let i = self.yield_pos;
        if i >= self.dec.n_frames() {
            return Ok(None);
        }
        let mut check = || -> crate::Result<()> {
            self.job.pulse.check().map_err(Error::from)?;
            if let Some(s) = stop {
                s.check().map_err(Error::from)?;
            }
            Ok(())
        };
        #[cfg(feature = "std")]
        let _seq = if self.job.limits.threading.is_parallel() {
            None
        } else {
            Some(crate::latent::SequentialThreads::install())
        };
        // Release the previous output before allocating for this frame.
        self.canvas = None;
        while self.dec.frame(i).is_none() {
            // Construction already checked the limits of a single frame.
            if self.dec.n_frames() > 1 {
                self.check_next_frame()?;
            }
            if !self.dec.step(None, &mut check)? {
                break;
            }
        }
        let frame = self
            .dec
            .frame(i)
            .ok_or(Error::Invalid("uncoded display position"))?;
        let (width, height, bitdepth) = frame.rgb_geometry()?;
        let preferred = if self.promote_rgb8 {
            &DECODE_FORMATS[1..]
        } else {
            &[]
        };
        let format = self.job.output_format(width, height, bitdepth, preferred)?;
        let bytes = u64::from(width) * u64::from(height) * format.layout().bytes_per_pixel() as u64;
        self.job.limits.check_output_size(bytes).map_err(limit)?;
        let canvas = rgb_buffer(frame, format, self.job.external.as_ref())?;
        self.yield_pos += 1;
        let canvas = self.canvas.insert(canvas);
        Ok(Some(zencodec::decode::AnimationFrame::new(
            canvas.as_view(),
            0,
            i as u32,
        )))
    }
    fn render_next_frame_to_sink(
        &mut self,
        stop: Option<&dyn zencodec::Pulse>,
        sink: &mut dyn DecodeRowSink,
    ) -> Result<Option<OutputInfo>, Self::Error> {
        zencodec::helpers::copy_frame_to_sink(self, stop, sink)
    }
}

#[cfg(feature = "encoder")]
mod encode;
#[cfg(feature = "encoder")]
pub use encode::{Architecture, CoolChicEncodeJob, CoolChicEncoder, CoolChicEncoderConfig};

#[cfg(all(test, feature = "encoder"))]
mod tests;
