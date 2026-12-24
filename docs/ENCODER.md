# Encoder

Enable the `encoder` feature. `examples/encode.rs` reads a binary P6 RGB8 PPM, trains and
writes a `.cool` stream, decodes it back, and reports size and PSNR. Its positional arguments
are input, output, iteration budget, lambda, and architecture index:

```sh
cargo run --release --example encode --features encoder -- input.ppm output.cool 10000 0.001 1
```

The current direct entry points live in the doc-hidden `unstable` module and are experimental.
`encode_rgb8`/`train_rgb8` accept interleaved 8-bit RGB; the encoder does not convert
color, so use full-range sRGB input. `encode_frame`/`train_frame` take three planar
`u16` planes: RGB and YUV 4:4:4 at full resolution, or YUV 4:2:0 with
full-resolution luma and half-resolution chroma (even luma dimensions), at 8–16
bits per sample. The 4:2:0 loss reproduces upstream's downsample-then-clamp tail
and per-plane-sample MSE weighting; `Tune::Wasserstein` rejects 4:2:0 the way
upstream's VGG path requires a full-resolution three-channel tensor.
Use `encode_pixels` with a `zenpixels::PixelView` for packed sRGB8 and
`encode_planar` or `encode_planar_video` with `zenpixels::PlanarView` for
RGB, YUV 4:4:4 and even-sized YUV 4:2:0. These functions accept padded or banded
rows. Planar roles determine channel order. The planes must agree on storage,
packing and precision. Use full-width U8 for 8-bit input and right-aligned U16
for 8–16-bit input. LSB-packed input ignores unused high bits. The legacy
u16 slice APIs validate the whole sample value against the selected depth.
Cool-chic carries sample codes and subsampling. Color
metadata, signal range and chroma siting are unspecified in the stream.

`TrainOptions::latent_res = Some((lo, hi))` starts the latent grids below full
resolution (upstream `--latent_residue lo-hi`); synthesis then runs at the
finest grid size and the output is interpolated to the image with the
`final_upsampling` mode written into the stream. Common randomness
(`Tune::Wasserstein`) cannot run below full resolution — upstream cannot
concatenate its full-resolution noise planes there either — so that
combination is rejected.

Beyond the presets, `TrainOptions::custom: Option<ModuleArch>` applies
upstream's per-module architecture overrides (the `cfg/dec/*.cfg` fields /
`--layers_synthesis`, `--arm`, `--output_feature_ifce`, `--ifce_resolution`,
`--latent_resolution`, `--hyperlatent_resolution`, `--ups_k_size`,
`--ups_preconcat_k_size` CLI strings) on top of the selected `arch` preset.
The strings use upstream's syntax verbatim, so cfg-file values copy over
unchanged: `layers_synthesis` is comma-separated `out_ft-k_size-{linear|residual}-{none|relu}`
tokens (`X` in `out_ft` is replaced by the module's output feature count) with
an optional `/stabiliser` suffix; `arm` is `context,hidden` with the same
suffix; resolutions are `auto`, `no` or `lo-hi`. Overrides are validated
against the serialized header field widths and rejected with
`InvalidArgument` when unrepresentable (`ifce_resolution` is serialized only
when `output_feature_ifce > 0`, so a range with zero features is refused).
For video, `VideoOptions::custom_residue` / `custom_motion` apply the same
overrides to each P/B frame's residue and motion modules — upstream's
`--*_residue`/`--*_motion` knobs — while `TrainOptions::custom` covers the
I frames. The unreachable-by-preset `vlop` residue configuration is one use
of this surface.

`encode_video` encodes multi-frame streams: a `VideoHeader` plus per-frame
records in coding order. `VideoOptions` supplies `intra_pos`/`p_pos` display
positions, `warp_filter` (2/4/8/12, default 8), `itr_motion` motion-pretraining
iterations (default 1000), and an optional `FlowEstimator` callback — the
external flow field upstream gets from RAFT, used only to pretrain the motion
model (global translation needs no estimator). I frames use the intra preset;
P/B frames use the inter preset with joint residue+motion training, odd
warm-up candidates seeded by the pretrained motion, residue-then-motion
quantization/RDOQ (motion's partner raw is the decoded residue payload), and
immediate decode into the reference store. `examples/encvideo.rs` encodes a
sequence of P6 RGB8 PPMs:

```sh
cargo run --release --example encvideo --features encoder -- out.cool f0.ppm f1.ppm f2.ppm [n_itr]
```

The decoder supports more stream tools than the encoder creates; see
[the porting table](../PORTING.md#decoder).

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `lambda` | 0.001 | Objective `MSE + lambda × bits/pixel`; larger values favor smaller streams |
| `n_itr` | 10,000 | Total budget including warm-up and 500 hard-round iterations; minimum 2000 |
| `start_lr` | 0.01 | Initial learning rate, followed by the phase's cosine schedule |
| `arch` | 1 (`hop`) | 0 `vhop`, 1 `hop`, 2 `mop`, 3 `lop` |
| `seed` | 0 | Initialization and quantization-noise seed; the RNG differs from torch |
| `rdoq` | true | Greedy rate-distortion refinement after network quantization |
| `tune` | `Mse` | `unstable::Tune`: `Mse` (`{"mse": 1.0}`) or `Wasserstein` (upstream `--tune wasserstein`) |
| `vgg` | none | Flat VGG16 feature weights (`scripts/oracle/dump_vgg.py`), required by `Tune::Wasserstein` |

`Tune::Wasserstein` sets the distortion weights of the main and hard-round phases to
`{"mse": 0.2, "wasserstein": 0.004}` and turns on the decoder's common-randomness
synthesis channels (upstream: RGB only, warm-up stays MSE). The Wasserstein term runs
a frozen VGG16 feature extractor over the clamped decoded image and the target and
compares multiscale mean/std statistics; see `train::wasserstein`. The feature weights
are a 528 MB external input, not a checked-in fixture.

Architectures follow upstream's intra configurations. ARM spatial contexts are 20, 14, 10,
6 respectively; first synthesis widths are 64, 48, 16, 8. Latents start at full resolution;
the last grid is at resolution 6 below 1,000,000 pixels, 7 below 3,000,000, otherwise 8.
Architecture controls the coded decoder as well as encoding cost. No generic quality
calibration has been measured; lambda is the native rate-distortion control.

Upstream's encoder-gain rule is preserved exactly in `train::trainer::encoder_gain`:
lambda < 0.0002 uses gain 24; 0.0002 ≤ lambda < 0.0005 uses 20; lambda ≥ 0.0005 uses 16.
This rescales latents internally; it is not a calibrated output quality scale.

## Pipeline

1. Initialize five candidate models. Warm-up trains five, then the best two, retaining the
   best one. Each candidate phase uses 50/100/200/400 iterations for total budgets below
   4000/9000/12000/otherwise. These steps count against the total budget.
2. Train the main phase with Gaussian noise and softround, gradient clipping at 0.1, SOAP
   for model tensors and Adam-mode SOAP for latents, cosine learning rate, validation,
   patience, and restoration of the best validated parameters.
3. Run 500 hard-round straight-through iterations with no quantization noise. The training
   rate estimate covers latents, not the final serialized network overhead.
4. Search weight/bias quantization steps per module, choosing exp-Golomb orders and including
   estimated network rate in the objective.
5. Optionally run RDOQ with greedy ±1 through ±15 moves. Scores reuse invariant data cached
   per module and recompute affected stages over the full image; spatial incremental
   updates are not implemented.
6. Convert to stream integers and write network parameters, integer ARM/IFCE latents, range
   coding, and headers. The reported final PSNR comes from decoding the written stream.

For a fixed seed, input, settings and CPU SIMD tier, the training kernels preserve arithmetic
order across thread counts. `train::eval::tests::training_step_is_independent_of_thread_count`
checks bit-identical gradients and loss for a forward/backward pass with 1 and 4 threads.
This is a step-level contract, not a measured cross-platform complete-stream guarantee.
RNG noise is partitioned into fixed blocks of 4096 samples, independent of worker count.
Cross-platform bit-identical float training and torch-identical random initialization are
not promised.

## Evidence and limits

[PORTING.md](../PORTING.md#encoder) records float64 gradient checks, SOAP comparisons,
byte-identical re-encoding of 12 upstream oracle streams, and upstream decoding of this
encoder's small64 and CID22 output. It also records the rank-deficient SOAP null-space issue.
[The CID22 benchmark](../benchmarks/encode_cid22_1279330_2026-10-17.tsv) records commit,
settings, bytes, PSNR, loss and wall time for both encoders. It is one image and one seed per
encoder; no multi-image, multi-seed rate-distortion or quality calibration exists yet.

Run `just check` for the local gate and `just oracle-all` for decoder, writer, gradient and
optimizer parity. Frozen dumps are checked in and decompressed in Rust during the tests.
Only regeneration needs the pinned upstream environment described in
[PORTING.md](../PORTING.md#reference-environment).

## HDR and external frame declarations

Cool-chic v5 stores each frame's RGB or YUV layout and bit depth. It leaves
primaries, transfer, range, matrix, chroma siting, and mastering and light-level
metadata to the caller. The [upstream frame header](https://github.com/Orange-OpenSource/Cool-Chic/blob/a6fe38a414dd098b39c41636bd6e423626402f7e/coolchic/bitstream/header/header.py#L171)
defines the fields. This repository writes raw `.cool` files.

Pass a tagged planar RGB or YUV view to `unstable::encode_planar_with_info`.
It returns the encoded report and an owned zenpixels `FrameInfo` with the
color interpretation, HDR metadata and origin kept separate. PQ and HLG
require 10–16-bit samples. The encoder operates on code values and uses the
same lossy reconstruction as untagged inputs.

```rust,no_run
# fn round_trip(frame: zenpixels::PlanarView<'_>) -> zencoolchic::Result<()> {
use zencoolchic::{Limits, decode_planar, unstable::encode_planar_with_info};

let (encoded, external) = encode_planar_with_info(frame, &Default::default(), &mut |_| {})?;
let decoded = decode_planar(&encoded.bitstream, &Limits::default(), Some(&external))?;
let pixels = decoded.as_view();
# let _ = pixels;
# Ok(())
# }
```

Retain the `FrameInfo` fields with the bitstream and pass them back on decode.
`encode_planar_video_with_info` returns one declaration per frame in display
order. Pass the declarations to `decode_planar` or `decode_video_planar` to
attach them to owned zenpixels frames, or to `Picture::as_planar_view_with_info`
for compatibility. These APIs check dimensions, channel roles and sample
precision. Both U8 and right-aligned U16 can declare eight significant bits.
They ignore claims about sample content because the codec is lossy.
A native decode without a declaration leaves color unspecified. Odd 4:2:0
frames retain their individual floor-sized chroma planes through `Picture::plane`.

For packed RGB decoding through zencodec, provide an external packed `FrameInfo`
with `CoolChicDecodeJob::with_frame_info`. In video it must match every frame.
`probe` reports the depth stored in the bitstream and leaves embedded color
facts empty. `output_info` and the resulting pixels report the supplied active
format. HDR metadata and provenance travel with the resulting pixel views.

## zencodec API

With `zencodec,encoder`, use the public `codec::CoolChicEncoderConfig` rather than the
experimental raw-buffer entry point. It wraps the same trainer and writer, accepts strided
`zenpixels::PixelView` RGB8 sRGB input, and implements the usual config → job → encoder flow:

```rust,no_run
use zencodec::encode::{EncodeJob, Encoder, EncoderConfig};
use zencoolchic::codec::{Architecture, CoolChicEncoderConfig};
# fn encode(pixels: zenpixels::PixelView<'_>) -> Result<(), Box<dyn std::error::Error>> {
let output = CoolChicEncoderConfig::default()
    .with_lambda(0.001)
    .with_iterations(2000)
    .with_architecture(Architecture::High)
    .with_seed(0)
    .with_rdoq(true)
    .job()
    .encoder()?
    .encode(pixels)?;
# Ok(()) }
```

Jobs accept `with_pulse(SharedPulse)` and `with_limits(ResourceLimits)`. Cancellation is
cooperative per iteration, quantization/RDOQ candidate, and decode grid/stage. The final
stream is checked against `max_output_bytes` before returning it; encoding is not streaming.
The encoder checks finite working-memory caps against a preflight estimate. Encoding honors the
job threading policy: a sequential policy runs the whole encode — training pool, latent
and warp helper fan-out — single-threaded and produces identical bytes; parallel policies
use the ambient rayon pool. No calibrated memory/time estimates exist.

Generic quality is explicitly **uncalibrated**: for q clamped to 0–100,
`lambda = 10^(-1 - 4*q/100)`. Higher q lowers lambda monotonically; it does not promise any
SSIM2/zensim target. Nonfinite q is rejected. Generic effort clamps to 0–10 and sets
`2000 + 2000*effort` training iterations. Explicit lambda/iteration setters clear the
corresponding generic setting. Quantization and RDOQ run in addition to that budget.

The bridge encoder accepts sRGB8 and bakes the supplied orientation once
before training. Use the native planar encoder for HDR input. The bridge
decoder keeps the conventional sRGB output for RGB8. At 9–16 bits it defaults
to an untagged format with the original right-aligned sample codes. Use the
native decoder for YUV.

Animation input honors an explicit canvas size and accepts at most 4,095
frames. The stream leaves playback timing and loop count to the application.
The adapter rejects finite loop counts and exact-timing requests. It accepts
the trait's zero loop-count setting for compatibility. A best-effort frame
push reports a zero duration.

`just codec-encode input.rgb width height output.cool` demonstrates the public trait API
on packed raw RGB8 sRGB input at minimum effort. `just codec-test` exercises trait contracts,
including tiny full-stream identity with 1 and 4 threads. This is still not a cross-platform
training determinism guarantee. See the bridge's rustdoc for design mismatches.
