//! SIMD kernels for the float networks, dispatched with archmage.
//!
//! Every tier computes each output element with the same sequence of fused multiply-adds,
//! so all tiers give bit-identical results: v3 (AVX2 + FMA) and NEON use magetypes'
//! fused `mul_add`; the scalar tier (and the tails) use `libm::fmaf`, which is exact.

use archmage::prelude::*;

/// `acc[i] = fma(x[i], w, acc[i])`.
#[inline]
pub(crate) fn axpy(acc: &mut [f32], w: f32, x: &[f32]) {
    debug_assert_eq!(acc.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return axpy_impl_v3(t, acc, w, x);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        return axpy_impl_neon(t, acc, w, x);
    }
    axpy_fused_scalar(acc, w, x)
}

// The macro also emits an (unfused, unused) `axpy_impl_scalar`.
#[allow(dead_code)]
#[magetypes(define(f32x8), v3, neon)]
fn axpy_impl(token: Token, acc: &mut [f32], w: f32, x: &[f32]) {
    let n = acc.len().min(x.len());
    let (acc, x) = (&mut acc[..n], &x[..n]);
    let wv = f32x8::splat_t(token, w);
    let (ac, at) = acc.as_chunks_mut::<8>();
    let (xc, xt) = x.as_chunks::<8>();
    for (a, xv) in ac.iter_mut().zip(xc) {
        f32x8::load_t(token, xv)
            .mul_add_relaxed(wv, f32x8::load_t(token, a))
            .store(a);
    }
    for (a, &xv) in at.iter_mut().zip(xt) {
        *a = libm::fmaf(xv, w, *a);
    }
}

/// `Σ a[i] · b[i]` with a fixed reduction order on every tier: eight lane accumulators
/// (element `i` goes to lane `i % 8`, fused multiply-add), the tail into lanes `0..`, then
/// `((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))`.
#[cfg_attr(not(feature = "encoder"), allow(dead_code))]
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return dot_impl_v3(t, a, b);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        return dot_impl_neon(t, a, b);
    }
    dot_fused_scalar(a, b)
}

#[cfg_attr(not(feature = "encoder"), allow(dead_code))]
#[inline(always)]
fn reduce8(l: [f32; 8]) -> f32 {
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

// The macro also emits an (unfused, unused) `dot_impl_scalar`.
#[allow(dead_code)]
#[magetypes(define(f32x8), v3, neon)]
fn dot_impl(token: Token, a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = f32x8::zero_t(token);
    let (ac, at) = a.as_chunks::<8>();
    let (bc, bt) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc) {
        acc = f32x8::load_t(token, x).mul_add_relaxed(f32x8::load_t(token, y), acc);
    }
    let mut l = [0.0f32; 8];
    acc.store(&mut l);
    for (i, (&x, &y)) in at.iter().zip(bt).enumerate() {
        l[i] = libm::fmaf(x, y, l[i]);
    }
    reduce8(l)
}

#[cfg_attr(not(feature = "encoder"), allow(dead_code))]
fn dot_fused_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut l = [0.0f32; 8];
    let (ac, at) = a.as_chunks::<8>();
    let (bc, bt) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc) {
        for k in 0..8 {
            l[k] = libm::fmaf(x[k], y[k], l[k]);
        }
    }
    for (i, (&x, &y)) in at.iter().zip(bt).enumerate() {
        l[i] = libm::fmaf(x, y, l[i]);
    }
    reduce8(l)
}

/// Fused scalar `conv2d` accumulation into an `[oh × ow]` output buffer from a padded `[.. × pw]` source.
pub(crate) fn conv2d_accum(
    dst: &mut [f32],
    (ow, oh): (usize, usize),
    src: &[f32],
    pw: usize,
    wk: &[f32],
    k: usize,
) {
    debug_assert_eq!(dst.len(), oh * ow);
    debug_assert_eq!(wk.len(), k * k);
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return conv2d_accum_impl_v3(t, dst, (ow, oh), src, pw, wk, k);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        return conv2d_accum_impl_neon(t, dst, (ow, oh), src, pw, wk, k);
    }
    conv2d_accum_fused_scalar(dst, (ow, oh), src, pw, wk, k);
}

#[allow(dead_code)]
#[magetypes(define(f32x8), v3, neon)]
fn conv2d_accum_impl(
    token: Token,
    dst: &mut [f32],
    (ow, oh): (usize, usize),
    src: &[f32],
    pw: usize,
    wk: &[f32],
    k: usize,
) {
    let chunks = ow / 8;
    let tail_start = chunks * 8;
    for y in 0..oh {
        let drow = &mut dst[y * ow..(y + 1) * ow];
        let (dchunks, dtail) = drow.split_at_mut(tail_start);
        for (c, dchunk) in dchunks.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let xoff = c * 8;
            let mut acc = f32x8::load_t(token, dchunk);
            for ky in 0..k {
                let row = &src[(y + ky) * pw..];
                let wrow = &wk[ky * k..(ky + 1) * k];
                for kx in 0..k {
                    let s = &row[kx + xoff..kx + xoff + 8];
                    let xchunk: &[f32; 8] = s.try_into().unwrap();
                    acc = f32x8::load_t(token, xchunk)
                        .mul_add_relaxed(f32x8::splat_t(token, wrow[kx]), acc);
                }
            }
            acc.store(dchunk);
        }
        if !dtail.is_empty() {
            for (dx, d) in dtail.iter_mut().enumerate() {
                let x = tail_start + dx;
                let mut acc = *d;
                for ky in 0..k {
                    let row = &src[(y + ky) * pw..];
                    let wrow = &wk[ky * k..(ky + 1) * k];
                    for kx in 0..k {
                        acc = libm::fmaf(row[kx + x], wrow[kx], acc);
                    }
                }
                *d = acc;
            }
        }
    }
}

fn conv2d_accum_fused_scalar(
    dst: &mut [f32],
    (ow, oh): (usize, usize),
    src: &[f32],
    pw: usize,
    wk: &[f32],
    k: usize,
) {
    for y in 0..oh {
        let drow = &mut dst[y * ow..(y + 1) * ow];
        for (x, d) in drow.iter_mut().enumerate() {
            let mut acc = *d;
            for ky in 0..k {
                let row = &src[(y + ky) * pw..];
                let wrow = &wk[ky * k..(ky + 1) * k];
                for kx in 0..k {
                    acc = libm::fmaf(row[kx + x], wrow[kx], acc);
                }
            }
            *d = acc;
        }
    }
}

pub(crate) struct Up2Params<'a> {
    pub(crate) xp: &'a [f32],
    pub(crate) pw: usize,
    pub(crate) oh: usize,
    pub(crate) ow: usize,
    pub(crate) crop: usize,
    pub(crate) k2: &'a [f32],
    pub(crate) k: usize,
    pub(crate) half: usize,
    pub(crate) m0: usize,
    pub(crate) nm: usize,
}

/// Dispatches `conv_transpose_up2` row synthesis once per plane instead of per tap/row.
pub(crate) fn conv_transpose_up2_rows(p: &Up2Params<'_>, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = X64V3Token::summon() {
        return conv_transpose_up2_rows_impl_v3(t, p, out);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        return conv_transpose_up2_rows_impl_neon(t, p, out);
    }
    conv_transpose_up2_rows_fused_scalar(p, out);
}

#[allow(dead_code)]
#[magetypes(define(f32x8), v3, neon)]
fn conv_transpose_up2_rows_impl(token: Token, p: &Up2Params<'_>, out: &mut [f32]) {
    let mut tmp = [alloc::vec![0.0f32; p.nm], alloc::vec![0.0f32; p.nm]];
    let chunks = p.nm / 8;
    let tail_start = chunks * 8;
    for oy in 0..p.oh {
        let f = oy + p.crop;
        let (my, py) = (f >> 1, f & 1);
        for (px, t) in tmp.iter_mut().enumerate() {
            let (tchunks, ttail) = t.split_at_mut(tail_start);
            for (c, tchunk) in tchunks.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let xoff = c * 8;
                let mut acc = f32x8::zero_t(token);
                for a in (0..p.half).rev() {
                    let row = &p.xp[(my - a) * p.pw..(my - a + 1) * p.pw];
                    let ky = py + 2 * a;
                    for b in (0..p.half).rev() {
                        let kx = px + 2 * b;
                        let s = &row[p.m0 - b + xoff..p.m0 - b + xoff + 8];
                        let xchunk: &[f32; 8] = s.try_into().unwrap();
                        acc = f32x8::load_t(token, xchunk)
                            .mul_add_relaxed(f32x8::splat_t(token, p.k2[ky * p.k + kx]), acc);
                    }
                }
                acc.store(tchunk);
            }
            for (dx, tv) in ttail.iter_mut().enumerate() {
                let x = tail_start + dx;
                let mut acc = 0.0f32;
                for a in (0..p.half).rev() {
                    let row = &p.xp[(my - a) * p.pw..(my - a + 1) * p.pw];
                    let ky = py + 2 * a;
                    for b in (0..p.half).rev() {
                        let kx = px + 2 * b;
                        acc = libm::fmaf(row[p.m0 - b + x], p.k2[ky * p.k + kx], acc);
                    }
                }
                *tv = acc;
            }
        }
        let orow = &mut out[oy * p.ow..(oy + 1) * p.ow];
        for (ox, o) in orow.iter_mut().enumerate() {
            let f = ox + p.crop;
            *o = tmp[f & 1][(f >> 1) - p.m0];
        }
    }
}

fn conv_transpose_up2_rows_fused_scalar(p: &Up2Params<'_>, out: &mut [f32]) {
    let mut tmp = [alloc::vec![0.0f32; p.nm], alloc::vec![0.0f32; p.nm]];
    for oy in 0..p.oh {
        let f = oy + p.crop;
        let (my, py) = (f >> 1, f & 1);
        for (px, t) in tmp.iter_mut().enumerate() {
            for (x, tv) in t.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for a in (0..p.half).rev() {
                    let row = &p.xp[(my - a) * p.pw..(my - a + 1) * p.pw];
                    let ky = py + 2 * a;
                    for b in (0..p.half).rev() {
                        let kx = px + 2 * b;
                        acc = libm::fmaf(row[p.m0 - b + x], p.k2[ky * p.k + kx], acc);
                    }
                }
                *tv = acc;
            }
        }
        let orow = &mut out[oy * p.ow..(oy + 1) * p.ow];
        for (ox, o) in orow.iter_mut().enumerate() {
            let f = ox + p.crop;
            *o = tmp[f & 1][(f >> 1) - p.m0];
        }
    }
}

/// Scalar tier, fused like the SIMD tiers (magetypes' own scalar backend is unfused).
fn axpy_fused_scalar(acc: &mut [f32], w: f32, x: &[f32]) {
    for (a, &xv) in acc.iter_mut().zip(x) {
        *a = libm::fmaf(xv, w, *a);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn dispatched_tier_matches_fused_scalar_bit_for_bit() {
        let mut seed = 0x2545_f491u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        for n in [0usize, 1, 7, 8, 9, 31, 64, 1000] {
            let x: Vec<f32> = (0..n).map(|_| rnd()).collect();
            let a0: Vec<f32> = (0..n).map(|_| rnd()).collect();
            let w = rnd();
            let (mut a, mut b) = (a0.clone(), a0.clone());
            axpy(&mut a, w, &x);
            axpy_fused_scalar(&mut b, w, &x);
            let (a, b): (Vec<u32>, Vec<u32>) = (
                a.iter().map(|v| v.to_bits()).collect(),
                b.iter().map(|v| v.to_bits()).collect(),
            );
            assert_eq!(a, b, "n = {n}");
            let y: Vec<f32> = (0..n).map(|_| rnd()).collect();
            assert_eq!(
                dot(&x, &y).to_bits(),
                dot_fused_scalar(&x, &y).to_bits(),
                "dot n = {n}"
            );
        }

        for &(ow, oh, k) in &[(7usize, 5usize, 3usize), (23, 7, 5), (37, 9, 7), (64, 4, 3)] {
            let p = (k - 1) / 2;
            let pw = ow + 2 * p + (k - 1) % 2;
            let ph = oh + k - 1 + 2;
            let src: Vec<f32> = (0..ph * pw).map(|_| rnd()).collect();
            let wk: Vec<f32> = (0..k * k).map(|_| rnd()).collect();
            let init: Vec<f32> = (0..oh * ow).map(|_| rnd()).collect();
            let (mut d_simd, mut d_scalar) = (init.clone(), init);
            conv2d_accum(&mut d_simd, (ow, oh), &src, pw, &wk, k);
            conv2d_accum_fused_scalar(&mut d_scalar, (ow, oh), &src, pw, &wk, k);
            for (i, (a, b)) in d_simd.iter().zip(&d_scalar).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "conv2d ({ow}x{oh}, k={k}) at {i}");
            }
        }

        for &(w, h, k) in &[(7usize, 5usize, 8usize), (17, 6, 8), (37, 4, 8)] {
            let half = k / 2;
            let p0 = k / 2;
            let crop = 2 * p0 - 1 + k / 2;
            let pw = w + 2 * p0;
            let ph = h + 2 * p0 + 4;
            let xp: Vec<f32> = (0..ph * pw).map(|_| rnd()).collect();
            let k2: Vec<f32> = (0..k * k).map(|_| rnd()).collect();
            let (oh, ow) = (2 * h, 2 * w);
            let m0 = crop >> 1;
            let nm = ((ow - 1 + crop) >> 1) - m0 + 1;
            let mut out_simd = alloc::vec![0.0f32; oh * ow];
            let mut out_scalar = alloc::vec![0.0f32; oh * ow];
            let params = Up2Params {
                xp: &xp,
                pw,
                oh,
                ow,
                crop,
                k2: &k2,
                k,
                half,
                m0,
                nm,
            };
            conv_transpose_up2_rows(&params, &mut out_simd);
            conv_transpose_up2_rows_fused_scalar(&params, &mut out_scalar);
            for (i, (a, b)) in out_simd.iter().zip(&out_scalar).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "conv_transpose_up2 ({w}x{h}, k={k}) at {i}"
                );
            }
        }
    }
}
