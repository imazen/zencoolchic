# zencoolchic

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zencoolchic/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zencoolchic/actions/workflows/ci.yml)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/zencoolchic/blob/main/Cargo.toml)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zencoolchic-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zencoolchic-light.svg">
    <img alt="Imazen Support zencoolchic spec plate" src="https://www.imazen.io/badges/zencoolchic.svg">
  </picture>
</a>

A safe-Rust port of [Cool-chic](https://github.com/Orange-OpenSource/Cool-Chic) 5, Orange's
overfitted neural image codec: each image carries its own tiny decoder (latent grids, an
auto-regressive entropy model, upsampling and a small synthesis CNN, about 2000 MAC per pixel).

**Status: still-image and video decoder (intra + inter), experimental encoder.** The decoder's
integer latents match upstream on 12 oracle streams; floating-point reconstruction differs
by at most one output step. `decode_video` returns every frame in display order,
including P/B inter frames with motion-compensated references. See [`PORTING.md`](PORTING.md) for
evidence. [Remaining work](docs/REMAINING-WORK.md) maps the unported features to source
and tests.

```rust
let data = std::fs::read("kodim14.cool")?;
let image = zencoolchic::decode(&data, &zencoolchic::Limits::default(), None)?;
let first_plane = image.plane(0).expect("decoded luma or red");
```

`decode`, `decode_video` and `decode_with_details` return a `DecodedImage` for
each frame. It owns zenpixels planes with eight-bit codes in U8 and higher
precisions in right-aligned U16. Use `as_planar()` to borrow a `PlanarBuf` and
pass its view directly to the planar encoder. For odd 4:2:0, use `planes()`
and `plane_dimensions(index)` to read the actual floor-sized chroma. Use
`into_planes()` to take those buffers without copying. Supply an external
zenpixels `FrameInfo` to attach color and HDR facts. Decoded frames expose
these facts through their color accessors, including when the plane grid
prevents a complete zenpixels frame declaration.

`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`.

## Encoder

Enable `encoder` to train a decoder for each RGB8 image, quantize its networks, run optional
RDOQ, and write a `.cool` stream. For a binary P6 RGB8 PPM:

```sh
cargo run --release --example encode --features encoder -- input.ppm output.cool 10000 0.001 1
```

The last arguments are iteration budget (minimum 2000), lambda, and architecture
(`0` vhop, `1` hop, `2` mop, `3` lop). On CID22 image 1279330 (512×512, lambda 0.001,
10,000 iterations, hop, one seed each), this port produced **10,692 bytes / 37.988 dB in
507 s**, versus upstream's **10,769 bytes / 38.157 dB in 1,065 s** on the same M4 Pro.
These are one-image observations, not a quality or speed calibration
([recorded benchmark](benchmarks/encode_cid22_1279330_2026-10-17.tsv)).

The experimental encoder accepts packed RGB8 through `unstable::encode_pixels`
and planar RGB or YUV through `unstable::encode_planar`. Planar input supports
8–16 bits per sample, including subsampled 4:2:0 at even dimensions.
`unstable::encode_planar_video` accepts display-order planar frames.
[Encoder details](docs/ENCODER.md) covers the input layouts and training settings.

For PQ or HLG, use `unstable::encode_planar_with_info` to return an external zenpixels `FrameInfo`.
Retain that declaration beside the stream to recover its color and HDR metadata.

The `zencodec` bridge provides RGB probing and decoding in every build. The `encoder` feature adds a public
trainer-backed encoder configuration. See [the trait API](docs/ENCODER.md#zencodec-api)
for cancellation, limits and the uncalibrated quality dial.

## Testing

`just check` runs lint, codec conformance and frozen upstream regression checks.
`just oracle-all` runs the upstream comparisons alone. The compressed references
are [in the repo](tests/fixtures/upstream/README.md) and decompress during Rust tests;
Python and external data are needed only to regenerate them.

## License & Support
**Imazen Support:** Tier 4 — Research / Internal · **Semver API:** Research

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Your support, through commercial licenses and support plans, enables this.

Dual-licensed under a [commercial permissive license](https://github.com/imazen/zencoolchic/blob/main/LICENSE-COMMERCIAL) or [AGPL-3.0](https://github.com/imazen/zencoolchic/blob/main/LICENSE-AGPL3):

- **Commercial permissive — All Products Pack ($1+):** For as little as $1 (startup/OSS tiers, sliding scale by org size, 40% off for charities), buy a permissive-style (Apache-ish) license to use **ALL** of our products — every `zen*` crate, [Imageflow](https://github.com/imazen/imageflow), and [ImageResizer](https://github.com/imazen/resizer) — in closed-source and SaaS projects with no source-sharing requirement. [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL-3.0:** Free for open use; requires sharing source if you distribute or serve over a network/SaaS.

BSD-3-Clause. Derived from Cool-chic (BSD-3-Clause, © Orange), whose notice is in
[`upstream-notices/`](upstream-notices/).

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] · **zencoolchic** |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
