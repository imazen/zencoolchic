# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### QUEUED BREAKING CHANGES

- None yet (the crate is unpublished).

### Changed

- **Breaking:** `decode`, `decode_video` and `decode_with_details` take an optional zenpixels
  `FrameInfo` and return `DecodedImage` with owned zenpixels planes. `Picture` and the byte
  helpers are removed. Encoding and training take zenpixels views.
- **Breaking:** the `zencodec` feature is removed. The zenpixels API and the zencodec decode
  bridge are in every build, and `encoder` adds encoding. The bridge now returns 9–16-bit RGB
  as untagged native codes instead of scaling them to 16-bit sRGB.
- Upgraded `archmage` and `magetypes` dependencies to `0.9.33` and migrated `mul_add` calls to `mul_add_relaxed`.
- Relicensed to BSD-3-Clause to match upstream; retained the Orange notice.

### Fixed

- The zencodec animation decoder applies dimension, pixel and memory limits to every frame
  before decoding it, and sums total pixels across frames. Previously only the first frame
  was checked.

### Added

- Portable zstd oracle fixtures with bounded Rust test-time loading, integrity
  checks, complete case inventory, and decoder reconstruction bounds enforced in CI (`e129ed9`).

- Source-based assessment of shared NN primitives in `docs/zennn-assessment.md`.

- Optional zencodec RGB still-image bridge and public encoder configuration; cooperative
  cancellation, header-only probe, strided buffers, and documented uncalibrated quality.

- Encoder usage and pipeline documentation in `docs/ENCODER.md`.

- Cool-chic 5 image decoder: headers, exp-Golomb network parameters, fixed-point ARM and
  IFCE, constriction-compatible range decoder, upsampling, synthesis, RGB / YUV 4:2:0 /
  YUV 4:4:4 output at 8–16 bits.
- Differential test against the upstream Python decoder (`--features oracle`).
