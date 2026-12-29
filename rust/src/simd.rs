//! AVX2 + FMA versions of the K == 1 hot loops (the crate is built for x86-64-v3; scalar fallbacks live in kernels.rs).
#![allow(clippy::missing_safety_doc)]
use crate::kernels::{LN2, TINY};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
pub const HAVE_AVX2: bool = true;
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
pub const HAVE_AVX2: bool = false;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
mod imp {
    use super::*;

    /// [a0 b0 a1 b1], [a2 b2 a3 b3] -> ([a0 a1 a2 a3], [b0 b1 b2 b3])
    #[inline(always)]
    unsafe fn deinterleave(x: __m256d, y: __m256d) -> (__m256d, __m256d) {
        let t0 = _mm256_permute2f128_pd(x, y, 0x20); let t1 = _mm256_permute2f128_pd(x, y, 0x31);
        (_mm256_unpacklo_pd(t0, t1), _mm256_unpackhi_pd(t0, t1))
    }
    #[inline(always)]
    unsafe fn interleave(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        let x = _mm256_unpacklo_pd(a, b); let y = _mm256_unpackhi_pd(a, b);
        (_mm256_permute2f128_pd(x, y, 0x20), _mm256_permute2f128_pd(x, y, 0x31))
    }
    #[inline(always)]
    unsafe fn hsum(v: __m256d) -> f64 { let lo = _mm256_castpd256_pd128(v); let hi = _mm256_extractf128_pd(v, 1); let s = _mm_add_pd(lo, hi); _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s))) }
    /// Exact power-of-two scale of a vector of maxima: (multiplier 2^-e, e * ln2).
    #[inline(always)]
    unsafe fn pow2_scale_v(sc: __m256d) -> (__m256d, __m256d) {
        let sc = _mm256_max_pd(sc, _mm256_set1_pd(TINY));
        let bits = _mm256_castpd_si256(sc); let ex = _mm256_and_si256(_mm256_srli_epi64::<52>(bits), _mm256_set1_epi64x(0x7ff));
        let mult = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_sub_epi64(_mm256_set1_epi64x(2046), ex)));
        let exf = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(ex, _mm256_set1_epi64x(0x4330000000000000))), _mm256_set1_pd(4503599627370496.0));   // exact int -> double for 0 <= ex < 2^52
        (mult, _mm256_mul_pd(_mm256_sub_pd(exf, _mm256_set1_pd(1023.0)), _mm256_set1_pd(LN2)))
    }

    /// near = (Tp . prev) * (Ts . sib), rescaled per site; lout = lprev + lsib + log scale. Interleaved (m, 2) arrays.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn near_step(prev: &[f64], lprev: &[f64], tp: [f64; 4], sib: &[f64], lsib: &[f64], ts: [f64; 4], out: &mut [f64], lout: &mut [f64], m: usize) {
        let (p00, p01, p10, p11) = (_mm256_set1_pd(tp[0]), _mm256_set1_pd(tp[1]), _mm256_set1_pd(tp[2]), _mm256_set1_pd(tp[3]));
        let (s00, s01, s10, s11) = (_mm256_set1_pd(ts[0]), _mm256_set1_pd(ts[1]), _mm256_set1_pd(ts[2]), _mm256_set1_pd(ts[3]));
        let mut s = 0;
        while s + 4 <= m {
            let (q0, q1) = deinterleave(_mm256_loadu_pd(prev.as_ptr().add(s * 2)), _mm256_loadu_pd(prev.as_ptr().add(s * 2 + 4)));
            let (b0, b1) = deinterleave(_mm256_loadu_pd(sib.as_ptr().add(s * 2)), _mm256_loadu_pd(sib.as_ptr().add(s * 2 + 4)));
            let a0 = _mm256_fmadd_pd(p00, q0, _mm256_mul_pd(p01, q1)); let a1 = _mm256_fmadd_pd(p10, q0, _mm256_mul_pd(p11, q1));
            let c0 = _mm256_fmadd_pd(s00, b0, _mm256_mul_pd(s01, b1)); let c1 = _mm256_fmadd_pd(s10, b0, _mm256_mul_pd(s11, b1));
            let o0 = _mm256_mul_pd(a0, c0); let o1 = _mm256_mul_pd(a1, c1); let (mult, lsc) = pow2_scale_v(_mm256_max_pd(o0, o1));
            let (x, y) = interleave(_mm256_mul_pd(o0, mult), _mm256_mul_pd(o1, mult));
            _mm256_storeu_pd(out.as_mut_ptr().add(s * 2), x); _mm256_storeu_pd(out.as_mut_ptr().add(s * 2 + 4), y);
            _mm256_storeu_pd(lout.as_mut_ptr().add(s), _mm256_add_pd(_mm256_add_pd(_mm256_loadu_pd(lprev.as_ptr().add(s)), _mm256_loadu_pd(lsib.as_ptr().add(s))), lsc));
            s += 4;
        }
        while s < m {
            let q0 = prev[s * 2]; let q1 = prev[s * 2 + 1]; let b0 = sib[s * 2]; let b1 = sib[s * 2 + 1];
            let a0 = tp[0] * q0 + tp[1] * q1; let a1 = tp[2] * q0 + tp[3] * q1; let c0 = ts[0] * b0 + ts[1] * b1; let c1 = ts[2] * b0 + ts[3] * b1;
            let o0 = a0 * c0; let o1 = a1 * c1; let (mult, lsc) = crate::kernels::pow2_scale(if o0 > o1 { o0 } else { o1 });
            out[s * 2] = o0 * mult; out[s * 2 + 1] = o1 * mult; lout[s] = lprev[s] + lsib[s] + lsc; s += 1;
        }
    }

    /// Newton gradient for K == 1 on de-interleaved arrays (p0/p1 the moving side, o0/o1 the fixed product).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn newton_grad_flat(p0: &[f64], p1: &[f64], o0: &[f64], o1: &[f64], t: f64, a: f64, pi: [f64; 2]) -> (f64, f64) {
        let m = p0.len(); let ex = (-a * t).exp(); let exv = _mm256_set1_pd(ex); let pi0 = _mm256_set1_pd(pi[0]); let pi1 = _mm256_set1_pd(pi[1]); let av = _mm256_set1_pd(a); let a2 = _mm256_set1_pd(a * a); let tiny = _mm256_set1_pd(TINY);
        let mut g1 = _mm256_setzero_pd(); let mut g2 = _mm256_setzero_pd(); let mut s = 0;
        while s + 4 <= m {
            let q0 = _mm256_loadu_pd(p0.as_ptr().add(s)); let q1 = _mm256_loadu_pd(p1.as_ptr().add(s)); let w0 = _mm256_mul_pd(pi0, _mm256_loadu_pd(o0.as_ptr().add(s))); let w1 = _mm256_mul_pd(pi1, _mm256_loadu_pd(o1.as_ptr().add(s)));
            let pb = _mm256_fmadd_pd(pi0, q0, _mm256_mul_pd(pi1, q1)); let d0 = _mm256_sub_pd(q0, pb); let d1 = _mm256_sub_pd(q1, pb);
            let l = _mm256_fmadd_pd(w0, _mm256_fmadd_pd(d0, exv, pb), _mm256_mul_pd(w1, _mm256_fmadd_pd(d1, exv, pb)));
            let dl = _mm256_mul_pd(_mm256_fmadd_pd(w0, d0, _mm256_mul_pd(w1, d1)), exv);
            let inv = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_add_pd(l, tiny)); let dli = _mm256_mul_pd(dl, inv); let r1 = _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), av), dli);
            g1 = _mm256_add_pd(g1, r1); g2 = _mm256_add_pd(g2, _mm256_fnmadd_pd(r1, r1, _mm256_mul_pd(a2, dli)));
            s += 4;
        }
        let (mut h1, mut h2) = (hsum(g1), hsum(g2));
        while s < m {
            let pb = pi[0] * p0[s] + pi[1] * p1[s]; let d0 = p0[s] - pb; let d1 = p1[s] - pb; let w0 = pi[0] * o0[s]; let w1 = pi[1] * o1[s];
            let l = w0 * (pb + d0 * ex) + w1 * (pb + d1 * ex); let dl = (w0 * d0 + w1 * d1) * ex; let inv = 1.0 / (l + TINY); let r1 = -a * dl * inv;
            h1 += r1; h2 += a * a * dl * inv - r1 * r1; s += 1;
        }
        (h1, h2)
    }

    /// Newton gradient for K == 1 on interleaved (m, 2) side partials ps / us.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn newton_grad_inter(ps: &[f64], us: &[f64], t: f64, a: f64, pi: [f64; 2]) -> (f64, f64) {
        let m = ps.len() / 2; let ex = (-a * t).exp(); let exv = _mm256_set1_pd(ex); let pi0 = _mm256_set1_pd(pi[0]); let pi1 = _mm256_set1_pd(pi[1]); let av = _mm256_set1_pd(a); let a2 = _mm256_set1_pd(a * a); let tiny = _mm256_set1_pd(TINY);
        let mut g1 = _mm256_setzero_pd(); let mut g2 = _mm256_setzero_pd(); let mut s = 0;
        while s + 4 <= m {
            let (q0, q1) = deinterleave(_mm256_loadu_pd(ps.as_ptr().add(s * 2)), _mm256_loadu_pd(ps.as_ptr().add(s * 2 + 4)));
            let (u0, u1) = deinterleave(_mm256_loadu_pd(us.as_ptr().add(s * 2)), _mm256_loadu_pd(us.as_ptr().add(s * 2 + 4)));
            let w0 = _mm256_mul_pd(pi0, u0); let w1 = _mm256_mul_pd(pi1, u1);
            let pb = _mm256_fmadd_pd(pi0, q0, _mm256_mul_pd(pi1, q1)); let d0 = _mm256_sub_pd(q0, pb); let d1 = _mm256_sub_pd(q1, pb);
            let l = _mm256_fmadd_pd(w0, _mm256_fmadd_pd(d0, exv, pb), _mm256_mul_pd(w1, _mm256_fmadd_pd(d1, exv, pb)));
            let dl = _mm256_mul_pd(_mm256_fmadd_pd(w0, d0, _mm256_mul_pd(w1, d1)), exv);
            let inv = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_add_pd(l, tiny)); let dli = _mm256_mul_pd(dl, inv); let r1 = _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), av), dli);
            g1 = _mm256_add_pd(g1, r1); g2 = _mm256_add_pd(g2, _mm256_fnmadd_pd(r1, r1, _mm256_mul_pd(a2, dli)));
            s += 4;
        }
        let (mut h1, mut h2) = (hsum(g1), hsum(g2));
        while s < m {
            let o = s * 2; let pb = pi[0] * ps[o] + pi[1] * ps[o + 1]; let d0 = ps[o] - pb; let d1 = ps[o + 1] - pb; let w0 = pi[0] * us[o]; let w1 = pi[1] * us[o + 1];
            let l = w0 * (pb + d0 * ex) + w1 * (pb + d1 * ex); let dl = (w0 * d0 + w1 * d1) * ex; let inv = 1.0 / (l + TINY); let r1 = -a * dl * inv;
            h1 += r1; h2 += a * a * dl * inv - r1 * r1; s += 1;
        }
        (h1, h2)
    }

    /// Edge score for every pendant length: out[g] = sum_s log(pi0 n0 f0 bu0 + pi1 n1 f1 bu1) + cst. near / far / bu interleaved.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn eval_edge(near: &[f64], far: &[f64], tn: [f64; 4], tf: [f64; 4], bu: &[f64], pi: [f64; 2], m: usize, gg: usize, cst: f64, out: &mut [f64]) {
        const B: usize = 256;
        let (n00, n01, n10, n11) = (_mm256_set1_pd(tn[0]), _mm256_set1_pd(tn[1]), _mm256_set1_pd(tn[2]), _mm256_set1_pd(tn[3]));
        let (f00, f01, f10, f11) = (_mm256_set1_pd(tf[0]), _mm256_set1_pd(tf[1]), _mm256_set1_pd(tf[2]), _mm256_set1_pd(tf[3]));
        let pi0 = _mm256_set1_pd(pi[0]); let pi1 = _mm256_set1_pd(pi[1]); let tiny = _mm256_set1_pd(TINY);
        let mut a0 = [0.0f64; B]; let mut a1 = [0.0f64; B];
        let mut tots = vec![0.0f64; gg]; let mut prods: Vec<__m256d> = vec![_mm256_set1_pd(1.0); gg]; let lo = _mm256_set1_pd(1e-60); let hi = _mm256_set1_pd(1e60);
        let mut b = 0;
        while b < m {
            let nb = (m - b).min(B); let nb4 = nb & !3;
            let mut i = 0;
            while i < nb4 {
                let s = b + i;
                let (q0, q1) = deinterleave(_mm256_loadu_pd(near.as_ptr().add(s * 2)), _mm256_loadu_pd(near.as_ptr().add(s * 2 + 4)));
                let (r0, r1) = deinterleave(_mm256_loadu_pd(far.as_ptr().add(s * 2)), _mm256_loadu_pd(far.as_ptr().add(s * 2 + 4)));
                let x0 = _mm256_fmadd_pd(n00, q0, _mm256_mul_pd(n01, q1)); let x1 = _mm256_fmadd_pd(n10, q0, _mm256_mul_pd(n11, q1));
                let y0 = _mm256_fmadd_pd(f00, r0, _mm256_mul_pd(f01, r1)); let y1 = _mm256_fmadd_pd(f10, r0, _mm256_mul_pd(f11, r1));
                _mm256_storeu_pd(a0.as_mut_ptr().add(i), _mm256_mul_pd(pi0, _mm256_mul_pd(x0, y0))); _mm256_storeu_pd(a1.as_mut_ptr().add(i), _mm256_mul_pd(pi1, _mm256_mul_pd(x1, y1)));
                i += 4;
            }
            while i < nb {
                let s = b + i; let q0 = near[s * 2]; let q1 = near[s * 2 + 1]; let r0 = far[s * 2]; let r1 = far[s * 2 + 1];
                a0[i] = pi[0] * (tn[0] * q0 + tn[1] * q1) * (tf[0] * r0 + tf[1] * r1); a1[i] = pi[1] * (tn[2] * q0 + tn[3] * q1) * (tf[2] * r0 + tf[3] * r1); i += 1;
            }
            for g in 0..gg {
                let bg = bu.as_ptr().add((g * m + b) * 2); let mut pr = prods[g]; let mut i = 0;
                while i + 8 <= nb4 {
                    let (c0, c1) = deinterleave(_mm256_loadu_pd(bg.add(i * 2)), _mm256_loadu_pd(bg.add(i * 2 + 4)));
                    let l0 = _mm256_add_pd(_mm256_fmadd_pd(_mm256_loadu_pd(a0.as_ptr().add(i)), c0, _mm256_mul_pd(_mm256_loadu_pd(a1.as_ptr().add(i)), c1)), tiny);
                    let (d0, d1) = deinterleave(_mm256_loadu_pd(bg.add(i * 2 + 8)), _mm256_loadu_pd(bg.add(i * 2 + 12)));
                    let l1 = _mm256_add_pd(_mm256_fmadd_pd(_mm256_loadu_pd(a0.as_ptr().add(i + 4)), d0, _mm256_mul_pd(_mm256_loadu_pd(a1.as_ptr().add(i + 4)), d1)), tiny);
                    pr = _mm256_mul_pd(pr, _mm256_mul_pd(l0, l1));
                    // rescale when any lane leaves [1e-60, 1e60]
                    let bad = _mm256_or_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(pr, lo), _mm256_cmp_pd::<_CMP_GT_OQ>(pr, hi));
                    if _mm256_movemask_pd(bad) != 0 { let mut tmp = [0.0f64; 4]; _mm256_storeu_pd(tmp.as_mut_ptr(), pr); for q in 0..4 { tots[g] += tmp[q].ln(); } pr = _mm256_set1_pd(1.0); }
                    i += 8;
                }
                let mut tmp = [0.0f64; 4]; _mm256_storeu_pd(tmp.as_mut_ptr(), pr);
                while i < nb { tmp[0] *= a0[i] * bu[(g * m + b + i) * 2] + a1[i] * bu[(g * m + b + i) * 2 + 1] + TINY; if !(1e-60..1e60).contains(&tmp[0]) { tots[g] += tmp[0].ln(); tmp[0] = 1.0; } i += 1; }
                prods[g] = _mm256_loadu_pd(tmp.as_ptr());
            }
            b += nb;
        }
        for g in 0..gg { let mut tmp = [0.0f64; 4]; _mm256_storeu_pd(tmp.as_mut_ptr(), prods[g]); out[g] = tots[g] + tmp[0].ln() + tmp[1].ln() + tmp[2].ln() + tmp[3].ln() + cst; }
    }
    /// near_step with the near side in split layout: prev0/prev1 (m each) -> out0/out1; the sibling partial stays interleaved.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn near_step_split(prev0: &[f64], prev1: &[f64], lprev: &[f64], tp: [f64; 4], sib: &[f64], lsib: &[f64], ts: [f64; 4], out0: &mut [f64], out1: &mut [f64], lout: &mut [f64], m: usize) {
        let (p00, p01, p10, p11) = (_mm256_set1_pd(tp[0]), _mm256_set1_pd(tp[1]), _mm256_set1_pd(tp[2]), _mm256_set1_pd(tp[3]));
        let (s00, s01, s10, s11) = (_mm256_set1_pd(ts[0]), _mm256_set1_pd(ts[1]), _mm256_set1_pd(ts[2]), _mm256_set1_pd(ts[3]));
        let mut s = 0;
        while s + 4 <= m {
            let q0 = _mm256_loadu_pd(prev0.as_ptr().add(s)); let q1 = _mm256_loadu_pd(prev1.as_ptr().add(s));
            let (b0, b1) = deinterleave(_mm256_loadu_pd(sib.as_ptr().add(s * 2)), _mm256_loadu_pd(sib.as_ptr().add(s * 2 + 4)));
            let a0 = _mm256_fmadd_pd(p00, q0, _mm256_mul_pd(p01, q1)); let a1 = _mm256_fmadd_pd(p10, q0, _mm256_mul_pd(p11, q1));
            let c0 = _mm256_fmadd_pd(s00, b0, _mm256_mul_pd(s01, b1)); let c1 = _mm256_fmadd_pd(s10, b0, _mm256_mul_pd(s11, b1));
            let o0 = _mm256_mul_pd(a0, c0); let o1 = _mm256_mul_pd(a1, c1); let (mult, lsc) = pow2_scale_v(_mm256_max_pd(o0, o1));
            _mm256_storeu_pd(out0.as_mut_ptr().add(s), _mm256_mul_pd(o0, mult)); _mm256_storeu_pd(out1.as_mut_ptr().add(s), _mm256_mul_pd(o1, mult));
            _mm256_storeu_pd(lout.as_mut_ptr().add(s), _mm256_add_pd(_mm256_add_pd(_mm256_loadu_pd(lprev.as_ptr().add(s)), _mm256_loadu_pd(lsib.as_ptr().add(s))), lsc));
            s += 4;
        }
        while s < m {
            let q0 = prev0[s]; let q1 = prev1[s]; let b0 = sib[s * 2]; let b1 = sib[s * 2 + 1];
            let a0 = tp[0] * q0 + tp[1] * q1; let a1 = tp[2] * q0 + tp[3] * q1; let c0 = ts[0] * b0 + ts[1] * b1; let c1 = ts[2] * b0 + ts[3] * b1;
            let o0 = a0 * c0; let o1 = a1 * c1; let (mult, lsc) = crate::kernels::pow2_scale(if o0 > o1 { o0 } else { o1 });
            out0[s] = o0 * mult; out1[s] = o1 * mult; lout[s] = lprev[s] + lsib[s] + lsc; s += 1;
        }
    }

    /// eval_edge with the near side and the unit grid in split layout (near0/near1; bu0[g]/bu1[g] of m each); far interleaved.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn eval_edge_split(near0: &[f64], near1: &[f64], far: &[f64], tn: [f64; 4], tf: [f64; 4], bu: &[f64], pi: [f64; 2], m: usize, gg: usize, cst: f64, out: &mut [f64]) {
        const B: usize = 256;
        let (n00, n01, n10, n11) = (_mm256_set1_pd(tn[0]), _mm256_set1_pd(tn[1]), _mm256_set1_pd(tn[2]), _mm256_set1_pd(tn[3]));
        let (f00, f01, f10, f11) = (_mm256_set1_pd(tf[0]), _mm256_set1_pd(tf[1]), _mm256_set1_pd(tf[2]), _mm256_set1_pd(tf[3]));
        let pi0 = _mm256_set1_pd(pi[0]); let pi1 = _mm256_set1_pd(pi[1]); let tiny = _mm256_set1_pd(TINY);
        let mut a0 = [0.0f64; B]; let mut a1 = [0.0f64; B];
        let mut tots = vec![0.0f64; gg]; let mut prods: Vec<__m256d> = vec![_mm256_set1_pd(1.0); gg]; let lo = _mm256_set1_pd(1e-60); let hi = _mm256_set1_pd(1e60);
        let mut b = 0;
        while b < m {
            let nb = (m - b).min(B); let nb4 = nb & !3; let mut i = 0;
            while i < nb4 {
                let s = b + i; let q0 = _mm256_loadu_pd(near0.as_ptr().add(s)); let q1 = _mm256_loadu_pd(near1.as_ptr().add(s));
                let (r0, r1) = deinterleave(_mm256_loadu_pd(far.as_ptr().add(s * 2)), _mm256_loadu_pd(far.as_ptr().add(s * 2 + 4)));
                let x0 = _mm256_fmadd_pd(n00, q0, _mm256_mul_pd(n01, q1)); let x1 = _mm256_fmadd_pd(n10, q0, _mm256_mul_pd(n11, q1));
                let y0 = _mm256_fmadd_pd(f00, r0, _mm256_mul_pd(f01, r1)); let y1 = _mm256_fmadd_pd(f10, r0, _mm256_mul_pd(f11, r1));
                _mm256_storeu_pd(a0.as_mut_ptr().add(i), _mm256_mul_pd(pi0, _mm256_mul_pd(x0, y0))); _mm256_storeu_pd(a1.as_mut_ptr().add(i), _mm256_mul_pd(pi1, _mm256_mul_pd(x1, y1)));
                i += 4;
            }
            while i < nb {
                let s = b + i; let q0 = near0[s]; let q1 = near1[s]; let r0 = far[s * 2]; let r1 = far[s * 2 + 1];
                a0[i] = pi[0] * (tn[0] * q0 + tn[1] * q1) * (tf[0] * r0 + tf[1] * r1); a1[i] = pi[1] * (tn[2] * q0 + tn[3] * q1) * (tf[2] * r0 + tf[3] * r1); i += 1;
            }
            for g in 0..gg {
                let b0 = bu.as_ptr().add((g * 2) * m + b); let b1 = bu.as_ptr().add((g * 2 + 1) * m + b); let mut pr = prods[g]; let mut i = 0;
                while i + 8 <= nb4 {
                    let l0 = _mm256_add_pd(_mm256_fmadd_pd(_mm256_loadu_pd(a0.as_ptr().add(i)), _mm256_loadu_pd(b0.add(i)), _mm256_mul_pd(_mm256_loadu_pd(a1.as_ptr().add(i)), _mm256_loadu_pd(b1.add(i)))), tiny);
                    let l1 = _mm256_add_pd(_mm256_fmadd_pd(_mm256_loadu_pd(a0.as_ptr().add(i + 4)), _mm256_loadu_pd(b0.add(i + 4)), _mm256_mul_pd(_mm256_loadu_pd(a1.as_ptr().add(i + 4)), _mm256_loadu_pd(b1.add(i + 4)))), tiny);
                    pr = _mm256_mul_pd(pr, _mm256_mul_pd(l0, l1));
                    let bad = _mm256_or_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(pr, lo), _mm256_cmp_pd::<_CMP_GT_OQ>(pr, hi));
                    if _mm256_movemask_pd(bad) != 0 { let mut tmp = [0.0f64; 4]; _mm256_storeu_pd(tmp.as_mut_ptr(), pr); for q in 0..4 { tots[g] += tmp[q].ln(); } pr = _mm256_set1_pd(1.0); }
                    i += 8;
                }
                let mut tmp = [0.0f64; 4]; _mm256_storeu_pd(tmp.as_mut_ptr(), pr);
                while i < nb { tmp[0] *= a0[i] * *b0.add(i) + a1[i] * *b1.add(i) + TINY; if !(1e-60..1e60).contains(&tmp[0]) { tots[g] += tmp[0].ln(); tmp[0] = 1.0; } i += 1; }
                prods[g] = _mm256_loadu_pd(tmp.as_ptr());
            }
            b += nb;
        }
        for g in 0..gg { let mut tmp = [0.0f64; 4]; _mm256_storeu_pd(tmp.as_mut_ptr(), prods[g]); out[g] = tots[g] + tmp[0].ln() + tmp[1].ln() + tmp[2].ln() + tmp[3].ln() + cst; }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
pub use imp::*;
