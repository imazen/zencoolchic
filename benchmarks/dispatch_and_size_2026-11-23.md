# zencoolchic Dispatch & Binary Size Measurements (2026-11-23)

## Summary of Leaf Changes

- `src/simd.rs` and `src/nn.rs`: added `conv2d_accum` and `conv_transpose_up2_rows` (via `Up2Params`) to hoist runtime SIMD dispatch from per-tap / per-row granularity up to plane / convolution granularity; removed an unnecessary full-resolution clone in `Synthesis::forward`; extended `dispatched_tier_matches_fused_scalar_bit_for_bit` to pin bit-exact parity. Preserved fused scalar evaluation on `wasm32` per the cross-architecture FMA parity contract.
- `Cargo.toml` and `benches/decode.rs`: added `zenbench` decode benchmark suite exercising non-Kodak codec fixtures (`odd37x23_debug`, `small64_vhop_2k`, `yuv420_8b_debug`, `mid_lat1_debug_130x97`, `mid_wasserstein_debug_130x97`).

## Verification Gates (`i265`, `rustc 1.99.1`)

- `cargo fmt --check -p zencoolchic`
- `cargo check --target wasm32-unknown-unknown --no-default-features`
- `cargo test --lib --features encoder`
- `cargo test --tests --features oracle,zencodec`
- `cargo test --doc --features zencodec,encoder`
- `cargo clippy --all-targets --features oracle,zencodec,encoder -- -D warnings`
- Bundled parity check (`r5600g`, `rustc 1.98.0`): `ZENCOOLCHIC PARITY OK across all 11 non-Kodak fixtures (0 diffs)`.

## Native ELF & Wasm Size (`i265`, `rustc 1.99.1`, no `-C target-cpu=native`)

| Target | Metric | BEFORE (`610f6a19`) | AFTER | Delta |
|---|---|---:|---:|---:|
| `oracle` ELF (`-C strip=none`) | `Upsampling::forward` | 8,870 B | 4,257 B | -4,613 B |
| `oracle` ELF (`-C strip=none`) | `Conv::forward` | 4,488 B | 2,952 B | -1,536 B |
| `oracle` ELF (`-C strip=none`) | `zencoolchic::` symbol sum | 145,091 B | 145,716 B | +625 B |
| `oracle` ELF (`-C strip=none`) | binary `.text` | 1,417,571 B | 1,453,105 B | +35,534 B (dev-dep `zenbench` / `serde_json::lexical`) |
| `oracle` ELF (`-C strip=none`) | `vmaskmov` / `simd_inner` | 0 / 0 | 0 / 0 | 0 / 0 |
| `zencoolchic-wasm-probe` (`+simd128`) | `wasm-tools strip --all` | 167,013 B | 163,853 B | -3,160 B (-1.89%) |
| `zencoolchic-wasm-probe` (`+simd128`) | `gzip -n -9` | 69,175 B | 68,567 B | -608 B (-0.88%) |

## `zenbench` Decode Timings (`r5600g`, Ryzen 5 5600G, pinned `taskset -c 4`, `rustc 1.98.0`, no `-C target-cpu=native`)

### Standalone `benches/decode.rs` (`25` rounds per group)

- BEFORE run: `18ea972b38944363-aa46-ec45a445ad9c1e2e`
- AFTER run: `18ea97944ca07878-1202f4-eebc174182bdf3a6`

| Fixture | BEFORE (mean ± MAD) | AFTER (mean ± MAD) | BEFORE MiB/s | AFTER MiB/s |
|---|---:|---:|---:|---:|
| `decode_odd37x23_debug` | 854.2 ± 60.4 µs | 836.2 ± 33.3 µs | 5.70 | 5.82 |
| `decode_small64_vhop_2k` | 4.9 ± 0.2 ms | 4.8 ± 0.5 ms | 4.77 | 4.92 |
| `decode_yuv420_8b_debug` | 1.4 ± 0.1 ms | 1.3 ± 0.1 ms | 3.21 | 3.38 |
| `decode_mid_lat1_debug_130x97` | 4.0 ± 0.3 ms | 3.6 ± 0.1 ms | 18.2 | 20.0 |
| `decode_mid_wasserstein_debug_130x97` | 13.3 ± 0.4 ms | 13.1 ± 0.2 ms | 5.44 | 5.53 |

### Interleaved Bundled A/B (`zencoolchic_before` vs `zencoolchic`, `25` rounds per group)

Run ID: `18ea97d9b00c1ae6-1cddc2-c05328041b518d4b`

| Fixture | BEFORE (mean ± MAD) | AFTER (mean ± MAD) | 95% CI vs BEFORE | Notes |
|---|---:|---:|---|---|
| `decode_odd37x23_debug` | 814.9 ± 54.8 µs | 854.2 ± 47.1 µs | `[-4.7%, +4.1%]` | CI crosses zero (CV 21%/40%) |
| `decode_small64_vhop_2k` | 4.4 ± 0.2 ms | 4.6 ± 0.2 ms | `[-6.5%, -1.0%]` | Zenbench flagged `[1] CI crosses zero` (CV 35%) |
| `decode_yuv420_8b_debug` | 1.3 ± 0.1 ms | 1.2 ± 0.1 ms | `[-4.7%, +0.4%]` | CI crosses zero (`3.36 -> 3.68 MiB/s`) |
| `decode_mid_lat1_debug_130x97` | 3.2 ± 0.1 ms | 3.1 ± 0.1 ms | `[-4.9%, +0.9%]` | CI crosses zero (`22.5 -> 22.9 MiB/s`) |
| `decode_mid_wasserstein_debug_130x97` | 13.2 ± 0.5 ms | 12.4 ± 0.3 ms | `[-1.3%, +1.6%]` | CI crosses zero (`5.46 -> 5.83 MiB/s`) |
