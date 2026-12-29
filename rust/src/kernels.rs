//! Likelihood kernels: the numba kernels of phylograft/lik.py, same array layouts (C-contiguous float64), same maths.
//! Partials P[v, s, k, i] carry one log scale ls[v, s] per (node, site). Where numba divides every site by its maximum and
//! takes a log, these kernels scale by an exact power of two (no rounding, no transcendental): the partials then sit in
//! [1, 2) instead of at 1, which every consumer tolerates (they only need the magnitudes bounded), and the log scales
//! accumulate e * ln 2 exactly.
use rayon::prelude::*;

pub const LN2: f64 = std::f64::consts::LN_2;
pub const TINY: f64 = 1e-300;

/// Scale factor 2^-e and log scale e*ln2 for the maximum `sc` of a site (clamped to 1e-300, as numba does).
#[inline(always)]
pub fn pow2_scale(sc: f64) -> (f64, f64) {
    let sc = if sc > TINY { sc } else { TINY };                     // branchless clamp (NaN falls to TINY as well)
    let e = ((sc.to_bits() >> 52) & 0x7ff) as i64 - 1023;
    let mult = f64::from_bits(((1023 - e) as u64) << 52);
    (mult, e as f64 * LN2)
}

/// 2x2 transition matrix for length t: P_ij = pi_j + (delta_ij - pi_j) e^{-mu rate t}; row-major [t00, t01, t10, t11].
#[inline(always)]
pub fn trans(t: f64, rate: f64, mu: f64, pi: [f64; 2]) -> [f64; 4] {
    let e = (-mu * rate * t).exp();
    [pi[0] + (1.0 - pi[0]) * e, pi[1] - pi[1] * e, pi[0] - pi[0] * e, pi[1] + (1.0 - pi[1]) * e]
}

pub fn all_trans(t: &[f64], rates: &[f64], mu: f64, pi: [f64; 2], out: &mut [f64]) {
    let k_n = rates.len();
    for (v, &tv) in t.iter().enumerate() {
        for (k, &r) in rates.iter().enumerate() {
            let m = trans(tv, r, mu, pi);
            out[(v * k_n + k) * 4..(v * k_n + k) * 4 + 4].copy_from_slice(&m);
        }
    }
}

/// A raw pointer that may be shared between threads (each thread writes disjoint site ranges).
#[derive(Clone, Copy)]
pub struct SPtr<T>(pub *mut T);
unsafe impl<T> Send for SPtr<T> {}
unsafe impl<T> Sync for SPtr<T> {}
impl<T> SPtr<T> { #[inline(always)] pub fn get(&self) -> *mut T { self.0 } }

// ---------------------------------------------------------------------------------------------------- full passes
/// Down partials for a site block [s0, s1): leaves and the dummy are initialised, then post-order nodes.
#[allow(clippy::too_many_arguments)]
unsafe fn post_block(post: &[i64], children: &[i64], t: &[f64], leaf_p: &[f64], p: *mut f64, ls: *mut f64, n_leaf: usize, np1: usize, m: usize, kk: usize, s0: usize, s1: usize) {
    let nn = np1 - 1;
    for s in s0..s1 {
        for k in 0..kk { let o = ((nn * m + s) * kk + k) * 2; *p.add(o) = 1.0; *p.add(o + 1) = 1.0; }
        *ls.add(nn * m + s) = 0.0;
    }
    for x in 0..n_leaf {
        for s in s0..s1 {
            let l0 = leaf_p[(x * m + s) * 2]; let l1 = leaf_p[(x * m + s) * 2 + 1];
            for k in 0..kk { let o = ((x * m + s) * kk + k) * 2; *p.add(o) = l0; *p.add(o + 1) = l1; }
            *ls.add(x * m + s) = 0.0;
        }
    }
    for &v in post {
        let v = v as usize; let c = [children[v * 3] as usize, children[v * 3 + 1] as usize, children[v * 3 + 2] as usize];
        if kk == 1 {
            let tc: Vec<[f64; 4]> = c.iter().map(|&ci| [t[ci * 4], t[ci * 4 + 1], t[ci * 4 + 2], t[ci * 4 + 3]]).collect();
            for s in s0..s1 {
                let mut p0 = 1.0; let mut p1 = 1.0;
                for (j, &ci) in c.iter().enumerate() {
                    let q0 = *p.add((ci * m + s) * 2); let q1 = *p.add((ci * m + s) * 2 + 1); let tt = &tc[j];
                    p0 *= tt[0] * q0 + tt[1] * q1; p1 *= tt[2] * q0 + tt[3] * q1;
                }
                let (mult, lsc) = pow2_scale(if p0 > p1 { p0 } else { p1 });
                *p.add((v * m + s) * 2) = p0 * mult; *p.add((v * m + s) * 2 + 1) = p1 * mult;
                *ls.add(v * m + s) = *ls.add(c[0] * m + s) + *ls.add(c[1] * m + s) + *ls.add(c[2] * m + s) + lsc;
            }
        } else {
            for s in s0..s1 {
                let mut sc = 0.0;
                for k in 0..kk {
                    let mut p0 = 1.0; let mut p1 = 1.0;
                    for &ci in &c {
                        let o = ((ci * m + s) * kk + k) * 2; let q0 = *p.add(o); let q1 = *p.add(o + 1); let to = (ci * kk + k) * 4;
                        p0 *= t[to] * q0 + t[to + 1] * q1; p1 *= t[to + 2] * q0 + t[to + 3] * q1;
                    }
                    let o = ((v * m + s) * kk + k) * 2; *p.add(o) = p0; *p.add(o + 1) = p1;
                    if p0 > sc { sc = p0 } if p1 > sc { sc = p1 }
                }
                let (mult, lsc) = pow2_scale(sc);
                for k in 0..kk { let o = ((v * m + s) * kk + k) * 2; *p.add(o) *= mult; *p.add(o + 1) *= mult; }
                *ls.add(v * m + s) = *ls.add(c[0] * m + s) + *ls.add(c[1] * m + s) + *ls.add(c[2] * m + s) + lsc;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn k_post(post: &[i64], children: &[i64], t: &[f64], leaf_p: &[f64], p: &mut [f64], ls: &mut [f64], n_leaf: usize, np1: usize, m: usize, kk: usize, c_block: usize, threads: usize) {
    let pp = SPtr(p.as_mut_ptr()); let lp = SPtr(ls.as_mut_ptr());
    let nb = (m + c_block - 1) / c_block;
    let run = |b: usize| { let s0 = b * c_block; let s1 = (s0 + c_block).min(m); unsafe { post_block(post, children, t, leaf_p, pp.get(), lp.get(), n_leaf, np1, m, kk, s0, s1) } };
    if threads > 1 && nb > 1 { (0..nb).into_par_iter().for_each(run) } else { for b in 0..nb { run(b) } }
}

#[allow(clippy::too_many_arguments)]
unsafe fn pre_block(pre: &[i64], par: &[i64], sib: &[i64], t: &[f64], p: *const f64, ls: *const f64, u: *mut f64, lu: *mut f64, root: usize, np1: usize, m: usize, kk: usize, s0: usize, s1: usize) {
    let nn = np1 - 1;
    for s in s0..s1 {
        for k in 0..kk {
            let o = ((root * m + s) * kk + k) * 2; *u.add(o) = 1.0; *u.add(o + 1) = 1.0;
            let o = ((nn * m + s) * kk + k) * 2; *u.add(o) = 1.0; *u.add(o + 1) = 1.0;
        }
        *lu.add(root * m + s) = 0.0; *lu.add(nn * m + s) = 0.0;
    }
    for &v in pre {
        let v = v as usize; let pv = par[v] as usize; let a = sib[v * 2] as usize; let c = sib[v * 2 + 1] as usize;
        if kk == 1 {
            let tp = [t[pv * 4], t[pv * 4 + 1], t[pv * 4 + 2], t[pv * 4 + 3]]; let ta = [t[a * 4], t[a * 4 + 1], t[a * 4 + 2], t[a * 4 + 3]]; let tc = [t[c * 4], t[c * 4 + 1], t[c * 4 + 2], t[c * 4 + 3]];
            for s in s0..s1 {
                let up0 = *u.add((pv * m + s) * 2); let up1 = *u.add((pv * m + s) * 2 + 1);
                let mut u0 = tp[0] * up0 + tp[1] * up1; let mut u1 = tp[2] * up0 + tp[3] * up1;
                let a0 = *p.add((a * m + s) * 2); let a1 = *p.add((a * m + s) * 2 + 1); u0 *= ta[0] * a0 + ta[1] * a1; u1 *= ta[2] * a0 + ta[3] * a1;
                let c0 = *p.add((c * m + s) * 2); let c1 = *p.add((c * m + s) * 2 + 1); u0 *= tc[0] * c0 + tc[1] * c1; u1 *= tc[2] * c0 + tc[3] * c1;
                let (mult, lsc) = pow2_scale(if u0 > u1 { u0 } else { u1 });
                *u.add((v * m + s) * 2) = u0 * mult; *u.add((v * m + s) * 2 + 1) = u1 * mult;
                *lu.add(v * m + s) = *lu.add(pv * m + s) + *ls.add(a * m + s) + *ls.add(c * m + s) + lsc;
            }
        } else {
            for s in s0..s1 {
                let mut sc = 0.0;
                for k in 0..kk {
                    let op = ((pv * m + s) * kk + k) * 2; let tpo = (pv * kk + k) * 4;
                    let mut u0 = t[tpo] * *u.add(op) + t[tpo + 1] * *u.add(op + 1); let mut u1 = t[tpo + 2] * *u.add(op) + t[tpo + 3] * *u.add(op + 1);
                    for &w in &[a, c] {
                        let o = ((w * m + s) * kk + k) * 2; let to = (w * kk + k) * 4; let q0 = *p.add(o); let q1 = *p.add(o + 1);
                        u0 *= t[to] * q0 + t[to + 1] * q1; u1 *= t[to + 2] * q0 + t[to + 3] * q1;
                    }
                    let o = ((v * m + s) * kk + k) * 2; *u.add(o) = u0; *u.add(o + 1) = u1;
                    if u0 > sc { sc = u0 } if u1 > sc { sc = u1 }
                }
                let (mult, lsc) = pow2_scale(sc);
                for k in 0..kk { let o = ((v * m + s) * kk + k) * 2; *u.add(o) *= mult; *u.add(o + 1) *= mult; }
                *lu.add(v * m + s) = *lu.add(pv * m + s) + *ls.add(a * m + s) + *ls.add(c * m + s) + lsc;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn k_pre(pre: &[i64], par: &[i64], sib: &[i64], t: &[f64], p: &[f64], ls: &[f64], u: &mut [f64], lu: &mut [f64], root: usize, np1: usize, m: usize, kk: usize, c_block: usize, threads: usize) {
    let up = SPtr(u.as_mut_ptr()); let lp = SPtr(lu.as_mut_ptr());
    let nb = (m + c_block - 1) / c_block;
    let run = |b: usize| { let s0 = b * c_block; let s1 = (s0 + c_block).min(m); unsafe { pre_block(pre, par, sib, t, p.as_ptr(), ls.as_ptr(), up.get(), lp.get(), root, np1, m, kk, s0, s1) } };
    if threads > 1 && nb > 1 { (0..nb).into_par_iter().for_each(run) } else { for b in 0..nb { run(b) } }
}

/// Down partial of ONE node from its three child slots (a missing child is the dummy slot: ones / zero scale).
#[allow(clippy::too_many_arguments)]
pub fn k_node_post(v: usize, c: [usize; 3], t: &[f64], p: &mut [f64], ls: &mut [f64], m: usize, kk: usize) {
    if kk == 1 {
        let tc: Vec<[f64; 4]> = c.iter().map(|&ci| [t[ci * 4], t[ci * 4 + 1], t[ci * 4 + 2], t[ci * 4 + 3]]).collect();
        for s in 0..m {
            let mut p0 = 1.0; let mut p1 = 1.0;
            for (j, &ci) in c.iter().enumerate() { let q0 = p[(ci * m + s) * 2]; let q1 = p[(ci * m + s) * 2 + 1]; let tt = &tc[j]; p0 *= tt[0] * q0 + tt[1] * q1; p1 *= tt[2] * q0 + tt[3] * q1; }
            let (mult, lsc) = pow2_scale(if p0 > p1 { p0 } else { p1 });
            p[(v * m + s) * 2] = p0 * mult; p[(v * m + s) * 2 + 1] = p1 * mult;
            ls[v * m + s] = ls[c[0] * m + s] + ls[c[1] * m + s] + ls[c[2] * m + s] + lsc;
        }
    } else {
        for s in 0..m {
            let mut sc = 0.0;
            for k in 0..kk {
                let mut p0 = 1.0; let mut p1 = 1.0;
                for &ci in &c { let o = ((ci * m + s) * kk + k) * 2; let q0 = p[o]; let q1 = p[o + 1]; let to = (ci * kk + k) * 4; p0 *= t[to] * q0 + t[to + 1] * q1; p1 *= t[to + 2] * q0 + t[to + 3] * q1; }
                let o = ((v * m + s) * kk + k) * 2; p[o] = p0; p[o + 1] = p1; if p0 > sc { sc = p0 } if p1 > sc { sc = p1 }
            }
            let (mult, lsc) = pow2_scale(sc);
            for k in 0..kk { let o = ((v * m + s) * kk + k) * 2; p[o] *= mult; p[o + 1] *= mult; }
            ls[v * m + s] = ls[c[0] * m + s] + ls[c[1] * m + s] + ls[c[2] * m + s] + lsc;
        }
    }
}

/// Up partial of ONE node from its parent's up partial and its two siblings' down partials.
#[allow(clippy::too_many_arguments)]
pub fn k_node_pre(v: usize, pv: usize, a: usize, c: usize, t: &[f64], p: &[f64], ls: &[f64], u: &mut [f64], lu: &mut [f64], m: usize, kk: usize) {
    if kk == 1 {
        let tp = [t[pv * 4], t[pv * 4 + 1], t[pv * 4 + 2], t[pv * 4 + 3]]; let ta = [t[a * 4], t[a * 4 + 1], t[a * 4 + 2], t[a * 4 + 3]]; let tc = [t[c * 4], t[c * 4 + 1], t[c * 4 + 2], t[c * 4 + 3]];
        for s in 0..m {
            let up0 = u[(pv * m + s) * 2]; let up1 = u[(pv * m + s) * 2 + 1];
            let mut u0 = tp[0] * up0 + tp[1] * up1; let mut u1 = tp[2] * up0 + tp[3] * up1;
            let a0 = p[(a * m + s) * 2]; let a1 = p[(a * m + s) * 2 + 1]; u0 *= ta[0] * a0 + ta[1] * a1; u1 *= ta[2] * a0 + ta[3] * a1;
            let c0 = p[(c * m + s) * 2]; let c1 = p[(c * m + s) * 2 + 1]; u0 *= tc[0] * c0 + tc[1] * c1; u1 *= tc[2] * c0 + tc[3] * c1;
            let (mult, lsc) = pow2_scale(if u0 > u1 { u0 } else { u1 });
            u[(v * m + s) * 2] = u0 * mult; u[(v * m + s) * 2 + 1] = u1 * mult;
            lu[v * m + s] = lu[pv * m + s] + ls[a * m + s] + ls[c * m + s] + lsc;
        }
    } else {
        for s in 0..m {
            let mut sc = 0.0;
            for k in 0..kk {
                let op = ((pv * m + s) * kk + k) * 2; let tpo = (pv * kk + k) * 4;
                let mut u0 = t[tpo] * u[op] + t[tpo + 1] * u[op + 1]; let mut u1 = t[tpo + 2] * u[op] + t[tpo + 3] * u[op + 1];
                for &w in &[a, c] {
                    let o = ((w * m + s) * kk + k) * 2; let to = (w * kk + k) * 4; let q0 = p[o]; let q1 = p[o + 1];
                    u0 *= t[to] * q0 + t[to + 1] * q1; u1 *= t[to + 2] * q0 + t[to + 3] * q1;
                }
                let o = ((v * m + s) * kk + k) * 2; u[o] = u0; u[o + 1] = u1;
                if u0 > sc { sc = u0 } if u1 > sc { sc = u1 }
            }
            let (mult, lsc) = pow2_scale(sc);
            for k in 0..kk { let o = ((v * m + s) * kk + k) * 2; u[o] *= mult; u[o + 1] *= mult; }
            lu[v * m + s] = lu[pv * m + s] + ls[a * m + s] + ls[c * m + s] + lsc;
        }
    }
}

// ---------------------------------------------------------------------------------------------------- likelihoods
pub fn k_root_ll(p: &[f64], ls: &[f64], root: usize, pi: [f64; 2], m: usize, kk: usize, out: &mut [f64]) {
    let lk = (kk as f64).ln();
    for s in 0..m {
        let mut l = 0.0;
        for k in 0..kk { let o = ((root * m + s) * kk + k) * 2; l += pi[0] * p[o] + pi[1] * p[o + 1]; }
        out[s] = (l + TINY).ln() + ls[root * m + s] - lk;
    }
}

/// Per-site log-likelihood with leaf x's emissions replaced by E (m, 2).
#[allow(clippy::too_many_arguments)]
pub fn k_leaf_ll(u: &[f64], lu: &[f64], x: usize, t: &[f64], pi: [f64; 2], e: &[f64], m: usize, kk: usize, out: &mut [f64]) {
    let lk = (kk as f64).ln();
    for s in 0..m {
        let mut l = 0.0; let e0 = e[s * 2]; let e1 = e[s * 2 + 1];
        for k in 0..kk {
            let to = (x * kk + k) * 4; let o = ((x * m + s) * kk + k) * 2;
            let f0 = t[to] * e0 + t[to + 1] * e1; let f1 = t[to + 2] * e0 + t[to + 3] * e1;
            l += pi[0] * u[o] * f0 + pi[1] * u[o + 1] * f1;
        }
        out[s] = (l + TINY).ln() + lu[x * m + s] - lk;
    }
}

/// out[c, g] = log-likelihood with leaf xs[c]'s emissions replaced by E[c, g] (m, 2); parallel over cells x grid.
#[allow(clippy::too_many_arguments)]
pub fn k_leaf_ll_grid(u: &[f64], lu: &[f64], xs: &[i64], t: &[f64], pi: [f64; 2], e: &[f64], n: usize, gg: usize, m: usize, kk: usize, out: &mut [f64], threads: usize, wl: f64) {
    let lk = (kk as f64).ln();
    let one = |cg: usize| -> f64 {
        let c = cg / gg; let g = cg % gg; let x = xs[c] as usize; let mut tot = 0.0; let mut prod = 1.0; let mut last = 0.0;
        for s in 0..m {
            let eo = ((c * gg + g) * m + s) * 2; let e0 = e[eo]; let e1 = e[eo + 1]; let mut l = 0.0;
            for k in 0..kk {
                let to = (x * kk + k) * 4; let o = ((x * m + s) * kk + k) * 2;
                let f0 = t[to] * e0 + t[to + 1] * e1; let f1 = t[to + 2] * e0 + t[to + 3] * e1;
                l += pi[0] * u[o] * f0 + pi[1] * u[o + 1] * f1;
            }
            prod *= l + TINY; tot += lu[x * m + s] - lk; last = l;
            if !(1e-100..1e100).contains(&prod) { tot += prod.ln(); prod = 1.0; }
        }
        if wl != 1.0 { tot += (wl - 1.0) * ((last + TINY).ln() + lu[x * m + m - 1] - lk); }
        tot + prod.ln()
    };
    if threads > 1 { out.par_iter_mut().enumerate().for_each(|(cg, o)| *o = one(cg)) } else { for (cg, o) in out.iter_mut().enumerate() { *o = one(cg) } }
}

// ---------------------------------------------------------------------------------------------------- weighted last site (K == 1)
// `wl` is the weight of the last site in every sum over sites: 1 for an ordinary matrix, the number of unobserved genome sites when
// the last site stands for "no cell called here" (Lik's `genome` option). The sums below run unchanged and the helpers add the
// remaining (wl - 1) copies of the last site, so wl == 1 gives the same doubles as before.

/// Log-likelihood of one site on an edge: near side n through tn, far side f through tf, unit b already transported.
#[inline]
pub fn edge_site(n: [f64; 2], f: [f64; 2], tn: [f64; 4], tf: [f64; 4], b: [f64; 2], pi: [f64; 2]) -> f64 {
    (pi[0] * (tn[0] * n[0] + tn[1] * n[1]) * (tf[0] * f[0] + tf[1] * f[1]) * b[0] + pi[1] * (tn[2] * n[0] + tn[3] * n[1]) * (tf[2] * f[0] + tf[3] * f[1]) * b[1] + TINY).ln()
}

/// First and second derivative in t of one site's log-likelihood (p the moving side, o the fixed product, ex = exp(-a t)).
#[inline]
fn grad_site(p: [f64; 2], o: [f64; 2], ex: f64, a: f64, pi: [f64; 2]) -> (f64, f64) {
    let pb = pi[0] * p[0] + pi[1] * p[1]; let q0 = p[0] - pb; let q1 = p[1] - pb; let w0 = pi[0] * o[0]; let w1 = pi[1] * o[1];
    let l = w0 * (pb + q0 * ex) + w1 * (pb + q1 * ex); let dl = (w0 * q0 + w1 * q1) * ex; let inv = 1.0 / (l + TINY); let r1 = -a * dl * inv;
    (r1, a * a * dl * inv - r1 * r1)
}

// ---------------------------------------------------------------------------------------------------- placement scans
/// Product over a run of per-site likelihoods with periodic rescaling into a log total; four accumulators.
#[inline(always)]
fn log_prod(ls: &[f64]) -> f64 {
    let mut tot = 0.0; let (mut p0, mut p1, mut p2, mut p3) = (1.0f64, 1.0f64, 1.0f64, 1.0f64);
    let mut ch = ls.chunks_exact(4);
    for c in &mut ch {
        p0 *= c[0]; p1 *= c[1]; p2 *= c[2]; p3 *= c[3];
        if !(1e-60..1e60).contains(&p0) { tot += p0.ln(); p0 = 1.0 } if !(1e-60..1e60).contains(&p1) { tot += p1.ln(); p1 = 1.0 } if !(1e-60..1e60).contains(&p2) { tot += p2.ln(); p2 = 1.0 } if !(1e-60..1e60).contains(&p3) { tot += p3.ln(); p3 = 1.0 }
    }
    for &x in ch.remainder() { p0 *= x; if !(1e-60..1e60).contains(&p0) { tot += p0.ln(); p0 = 1.0 } }
    tot + p0.ln() + p1.ln() + p2.ln() + p3.ln()
}

/// Score a unit (pre-transported grid bu (G, m, 2), K == 1) between a near side (transported by tn) and a far side (by tf):
/// out[g] = sum_s log(pi0 n0 f0 bu0 + pi1 n1 f1 bu1) + const.
#[allow(clippy::too_many_arguments)]
pub fn eval_edge_k1(near: &[f64], far: &[f64], tn: [f64; 4], tf: [f64; 4], bu: &[f64], pi: [f64; 2], m: usize, gg: usize, cst: f64, out: &mut [f64]) {
    if crate::simd::HAVE_AVX2 { unsafe { crate::simd::eval_edge(near, far, tn, tf, bu, pi, m, gg, cst, out) }; return }
    const B: usize = 256;
    let mut a0 = [0.0f64; B]; let mut a1 = [0.0f64; B]; let mut l = [0.0f64; B];
    let mut tots = vec![0.0f64; gg]; let mut prods = vec![[1.0f64; 4]; gg];
    let mut b = 0;
    while b < m {
        let nb = (m - b).min(B);
        for i in 0..nb {
            let s = b + i; let n0 = near[s * 2]; let n1 = near[s * 2 + 1]; let f0 = far[s * 2]; let f1 = far[s * 2 + 1];
            let x0 = tn[0] * n0 + tn[1] * n1; let x1 = tn[2] * n0 + tn[3] * n1; let y0 = tf[0] * f0 + tf[1] * f1; let y1 = tf[2] * f0 + tf[3] * f1;
            a0[i] = pi[0] * x0 * y0; a1[i] = pi[1] * x1 * y1;
        }
        for g in 0..gg {
            let bg = &bu[(g * m + b) * 2..(g * m + b + nb) * 2];
            for i in 0..nb { l[i] = a0[i] * bg[i * 2] + a1[i] * bg[i * 2 + 1] + TINY; }
            let pr = &mut prods[g]; let mut i = 0;
            while i + 8 <= nb {
                pr[0] *= l[i] * l[i + 4]; pr[1] *= l[i + 1] * l[i + 5]; pr[2] *= l[i + 2] * l[i + 6]; pr[3] *= l[i + 3] * l[i + 7]; i += 8;
                for q in 0..4 { if !(1e-60..1e60).contains(&pr[q]) { tots[g] += pr[q].ln(); pr[q] = 1.0; } }
            }
            while i < nb { pr[0] *= l[i]; i += 1; }
            for q in 0..4 { if !(1e-60..1e60).contains(&pr[q]) { tots[g] += pr[q].ln(); pr[q] = 1.0; } }
        }
        b += nb;
    }
    for g in 0..gg { out[g] = tots[g] + prods[g][0].ln() + prods[g][1].ln() + prods[g][2].ln() + prods[g][3].ln() + cst; }
}

/// Generic-K eval of one edge (the numba k_eval_edge K > 1 path).
#[allow(clippy::too_many_arguments)]
pub fn eval_edge_gen(near: &[f64], far: &[f64], tn: &[f64], tf: &[f64], bu: &[f64], pi: [f64; 2], m: usize, kk: usize, gg: usize, cst: f64, out: &mut [f64]) {
    let mut a0 = vec![0.0f64; m * kk]; let mut a1 = vec![0.0f64; m * kk];
    for s in 0..m {
        for k in 0..kk {
            let o = (s * kk + k) * 2; let to = k * 4;
            let n0 = tn[to] * near[o] + tn[to + 1] * near[o + 1]; let n1 = tn[to + 2] * near[o] + tn[to + 3] * near[o + 1];
            let f0 = tf[to] * far[o] + tf[to + 1] * far[o + 1]; let f1 = tf[to + 2] * far[o] + tf[to + 3] * far[o + 1];
            a0[s * kk + k] = pi[0] * n0 * f0; a1[s * kk + k] = pi[1] * n1 * f1;
        }
    }
    let mut l = vec![0.0f64; m];
    for g in 0..gg {
        for s in 0..m {
            let mut x = 0.0;
            for k in 0..kk { let o = ((g * m + s) * kk + k) * 2; x += a0[s * kk + k] * bu[o] + a1[s * kk + k] * bu[o + 1]; }
            l[s] = x + TINY;
        }
        out[g] = log_prod(&l) + cst;
    }
}

/// out[e, g] = log-lik of attaching a unit with pendant g in the middle of edge e (kids[e] = child end).
#[allow(clippy::too_many_arguments)]
pub fn k_place(kids: &[i64], td: &[f64], tu: &[f64], bu: &[f64], p: &[f64], ls: &[f64], u: &[f64], lu: &[f64], lpart: &[f64], pi: [f64; 2], m: usize, kk: usize, gg: usize, out: &mut [f64], threads: usize, wl: f64) {
    assert!(kk == 1 || wl == 1.0);
    let lk = (kk as f64).ln();
    let one = |e: usize, o: &mut [f64]| {
        let v = kids[e] as usize; let mut cst = 0.0;
        for s in 0..m { cst += ls[v * m + s] + lu[v * m + s] + lpart[s] - lk; }
        if kk == 1 {
            let tn = [td[e * 4], td[e * 4 + 1], td[e * 4 + 2], td[e * 4 + 3]]; let tf = [tu[e * 4], tu[e * 4 + 1], tu[e * 4 + 2], tu[e * 4 + 3]];
            eval_edge_k1(&p[v * m * 2..(v + 1) * m * 2], &u[v * m * 2..(v + 1) * m * 2], tn, tf, bu, pi, m, gg, cst, o);
            if wl != 1.0 { let s = m - 1; let q = (v * m + s) * 2; let c = ls[v * m + s] + lu[v * m + s] + lpart[s]; for g in 0..gg { let b = (g * m + s) * 2; o[g] += (wl - 1.0) * (edge_site([p[q], p[q + 1]], [u[q], u[q + 1]], tn, tf, [bu[b], bu[b + 1]], pi) + c); } }
        } else {
            eval_edge_gen(&p[v * m * kk * 2..(v + 1) * m * kk * 2], &u[v * m * kk * 2..(v + 1) * m * kk * 2], &td[e * kk * 4..(e + 1) * kk * 4], &tu[e * kk * 4..(e + 1) * kk * 4], bu, pi, m, kk, gg, cst, o);
        }
    };
    if threads > 1 && kids.len() > 1 { out.par_chunks_mut(gg).enumerate().for_each(|(e, o)| one(e, o)) } else { for (e, o) in out.chunks_mut(gg).enumerate() { one(e, o) } }
}

/// out[e, g] = log-lik of the tree when edge e has transition Tm[e, g] (its length rescaled), everything else fixed.
#[allow(clippy::too_many_arguments)]
pub fn k_edge_scan(kids: &[i64], tm: &[f64], p: &[f64], ls: &[f64], u: &[f64], lu: &[f64], pi: [f64; 2], m: usize, kk: usize, gg: usize, out: &mut [f64], threads: usize) {
    let lk = (kk as f64).ln();
    let one = |e: usize, o: &mut [f64]| {
        let v = kids[e] as usize; let mut cst = 0.0;
        for s in 0..m { cst += ls[v * m + s] + lu[v * m + s] - lk; }
        let mut l = vec![0.0f64; m];
        for g in 0..gg {
            for s in 0..m {
                let mut x = 0.0;
                for k in 0..kk {
                    let to = ((e * gg + g) * kk + k) * 4; let po = ((v * m + s) * kk + k) * 2;
                    let d0 = tm[to] * p[po] + tm[to + 1] * p[po + 1]; let d1 = tm[to + 2] * p[po] + tm[to + 3] * p[po + 1];
                    x += pi[0] * d0 * u[po] + pi[1] * d1 * u[po + 1];
                }
                l[s] = x + TINY;
            }
            o[g] = log_prod(&l) + cst;
        }
    };
    if threads > 1 && kids.len() > 1 { out.par_chunks_mut(gg).enumerate().for_each(|(e, o)| one(e, o)) } else { for (e, o) in out.chunks_mut(gg).enumerate() { one(e, o) } }
}

// ---------------------------------------------------------------------------------------------------- Newton
/// (dLL/dt, d2LL/dt2) of one length t joining side partials ps (m, K, 2) and us (m, K, 2).
/// K == 1 gradient on interleaved (m, 2) side partials with four independent accumulators (vectorisable).
#[inline(always)]
fn newton_grad_k1(ps: &[f64], us: &[f64], t: f64, a: f64, pi: [f64; 2]) -> (f64, f64) {
    let ex = (-a * t).exp(); let mut g1 = [0.0f64; 4]; let mut g2 = [0.0f64; 4]; let m = ps.len() / 2;
    let mut s = 0;
    while s + 4 <= m {
        for q in 0..4 {
            let o = (s + q) * 2; let p0 = ps[o]; let p1 = ps[o + 1]; let u0 = us[o]; let u1 = us[o + 1];
            let pbar = pi[0] * p0 + pi[1] * p1; let q0 = p0 - pbar; let q1 = p1 - pbar; let w0 = pi[0] * u0; let w1 = pi[1] * u1;
            let l = w0 * (pbar + q0 * ex) + w1 * (pbar + q1 * ex); let dl = (w0 * q0 + w1 * q1) * ex;
            let inv = 1.0 / (l + TINY); let r1 = -a * dl * inv; g1[q] += r1; g2[q] += a * a * dl * inv - r1 * r1;
        }
        s += 4;
    }
    while s < m {
        let o = s * 2; let p0 = ps[o]; let p1 = ps[o + 1]; let u0 = us[o]; let u1 = us[o + 1];
        let pbar = pi[0] * p0 + pi[1] * p1; let q0 = p0 - pbar; let q1 = p1 - pbar; let w0 = pi[0] * u0; let w1 = pi[1] * u1;
        let l = w0 * (pbar + q0 * ex) + w1 * (pbar + q1 * ex); let dl = (w0 * q0 + w1 * q1) * ex;
        let inv = 1.0 / (l + TINY); let r1 = -a * dl * inv; g1[0] += r1; g2[0] += a * a * dl * inv - r1 * r1; s += 1;
    }
    (g1[0] + g1[1] + g1[2] + g1[3], g2[0] + g2[1] + g2[2] + g2[3])
}

fn newton_grad(ps: &[f64], us: &[f64], t: f64, rates: &[f64], mu: f64, pi: [f64; 2], m: usize, kk: usize) -> (f64, f64) {
    if kk == 1 { if crate::simd::HAVE_AVX2 { return unsafe { crate::simd::newton_grad_inter(&ps[..m * 2], &us[..m * 2], t, mu * rates[0], pi) } } return newton_grad_k1(&ps[..m * 2], &us[..m * 2], t, mu * rates[0], pi) }
    let mut g1 = 0.0; let mut g2 = 0.0;
    let av: Vec<f64> = rates.iter().map(|r| mu * r).collect(); let exv: Vec<f64> = av.iter().map(|a| (-a * t).exp()).collect();
    for s in 0..m {
        let mut l = 0.0; let mut l1 = 0.0; let mut l2 = 0.0;
        for k in 0..kk {
            let a = av[k]; let ex = exv[k]; let o = (s * kk + k) * 2; let p0 = ps[o]; let p1 = ps[o + 1]; let u0 = us[o]; let u1 = us[o + 1];
            let pbar = pi[0] * p0 + pi[1] * p1; let q0 = p0 - pbar; let q1 = p1 - pbar;
            let l0 = pi[0] * u0 * (pbar + q0 * ex) + pi[1] * u1 * (pbar + q1 * ex); let dl = (pi[0] * u0 * q0 + pi[1] * u1 * q1) * ex;
            l += l0; l1 += -a * dl; l2 += a * a * dl;
        }
        let inv = 1.0 / (l + TINY); let r1 = l1 * inv; g1 += r1; g2 += l2 * inv - r1 * r1;
    }
    (g1, g2)
}

#[inline(always)]
fn newton_update(t: f64, g1: f64, g2: f64, min_len: f64, max_len: f64) -> (f64, bool) {
    let step = if g2 < 0.0 { -g1 / g2 } else if g1 > 0.0 { t } else { -0.5 * t };
    let mut nt = t + step;
    if nt < t / 4.0 { nt = t / 4.0 } if nt > t * 4.0 { nt = t * 4.0 } if nt < min_len { nt = min_len } if nt > max_len { nt = max_len }
    ((nt), (nt - t).abs() < 1e-7)
}

pub fn newton_1d(ps: &[f64], us: &[f64], mut t: f64, rates: &[f64], mu: f64, pi: [f64; 2], m: usize, kk: usize, iters: usize, min_len: f64, max_len: f64) -> f64 {
    for _ in 0..iters {
        let (g1, g2) = newton_grad(ps, us, t, rates, mu, pi, m, kk);
        let (nt, stop) = newton_update(t, g1, g2, min_len, max_len); t = nt;
        if stop { break }
    }
    t
}

/// For every edge: out[e] = (dLL/dt, d2LL/dt2) at its current length t[e].
#[allow(clippy::too_many_arguments)]
pub fn k_edge_newton(kids: &[i64], t: &[f64], rates: &[f64], mu: f64, pi: [f64; 2], p: &[f64], u: &[f64], m: usize, kk: usize, out: &mut [f64], threads: usize, wl: f64) {
    assert!(kk == 1 || wl == 1.0);
    let one = |e: usize, o: &mut [f64]| {
        let v = kids[e] as usize; let (g1, g2) = newton_grad(&p[v * m * kk * 2..(v + 1) * m * kk * 2], &u[v * m * kk * 2..(v + 1) * m * kk * 2], t[e], rates, mu, pi, m, kk); o[0] = g1; o[1] = g2;
        if wl != 1.0 { let a = mu * rates[0]; let q = (v * m + m - 1) * 2; let (h1, h2) = grad_site([p[q], p[q + 1]], [u[q], u[q + 1]], (-a * t[e]).exp(), a, pi); o[0] += (wl - 1.0) * h1; o[1] += (wl - 1.0) * h2; }
    };
    if threads > 1 && kids.len() > 1 { out.par_chunks_mut(2).enumerate().for_each(|(e, o)| one(e, o)) } else { for (e, o) in out.chunks_mut(2).enumerate() { one(e, o) } }
}

fn transport(tm: &[f64], src: &[f64], dst: &mut [f64], m: usize, kk: usize) {
    for s in 0..m {
        for k in 0..kk { let o = (s * kk + k) * 2; let to = k * 4; dst[o] = tm[to] * src[o] + tm[to + 1] * src[o + 1]; dst[o + 1] = tm[to + 2] * src[o] + tm[to + 3] * src[o + 1]; }
    }
}

fn trans_k(t: f64, rates: &[f64], mu: f64, pi: [f64; 2], out: &mut [f64]) {
    for (k, &r) in rates.iter().enumerate() { out[k * 4..k * 4 + 4].copy_from_slice(&trans(t, r, mu, pi)); }
}

/// Newton on one length for K == 1 with de-interleaved side arrays (p0/p1 the moving side, o0/o1 the fixed product).
fn newton_k1_flat(p0: &[f64], p1: &[f64], o0: &[f64], o1: &[f64], mut t: f64, a: f64, pi: [f64; 2], iters: usize, min_len: f64, max_len: f64, wl: f64) -> f64 {
    let m = p0.len(); let z = m - 1;
    let more = |t: f64, g: (f64, f64)| -> (f64, f64) { if wl == 1.0 { return g } let h = grad_site([p0[z], p1[z]], [o0[z], o1[z]], (-a * t).exp(), a, pi); (g.0 + (wl - 1.0) * h.0, g.1 + (wl - 1.0) * h.1) };
    for _ in 0..iters {
        if crate::simd::HAVE_AVX2 { let (g1, g2) = more(t, unsafe { crate::simd::newton_grad_flat(p0, p1, o0, o1, t, a, pi) }); let (nt, stop) = newton_update(t, g1, g2, min_len, max_len); t = nt; if stop { break } continue }
        let ex = (-a * t).exp(); let mut g1 = [0.0f64; 4]; let mut g2 = [0.0f64; 4]; let mut s = 0;
        while s + 4 <= m {
            for q in 0..4 {
                let i = s + q; let pb = pi[0] * p0[i] + pi[1] * p1[i]; let q0 = p0[i] - pb; let q1 = p1[i] - pb; let w0 = pi[0] * o0[i]; let w1 = pi[1] * o1[i];
                let l = w0 * (pb + q0 * ex) + w1 * (pb + q1 * ex); let dl = (w0 * q0 + w1 * q1) * ex; let inv = 1.0 / (l + TINY); let r1 = -a * dl * inv;
                g1[q] += r1; g2[q] += a * a * dl * inv - r1 * r1;
            }
            s += 4;
        }
        while s < m {
            let i = s; let pb = pi[0] * p0[i] + pi[1] * p1[i]; let q0 = p0[i] - pb; let q1 = p1[i] - pb; let w0 = pi[0] * o0[i]; let w1 = pi[1] * o1[i];
            let l = w0 * (pb + q0 * ex) + w1 * (pb + q1 * ex); let dl = (w0 * q0 + w1 * q1) * ex; let inv = 1.0 / (l + TINY); let r1 = -a * dl * inv;
            g1[0] += r1; g2[0] += a * a * dl * inv - r1 * r1; s += 1;
        }
        let (g1, g2) = more(t, (g1[0] + g1[1] + g1[2] + g1[3], g2[0] + g2[1] + g2[2] + g2[3])); let (nt, stop) = newton_update(t, g1, g2, min_len, max_len); t = nt;
        if stop { break }
    }
    t
}

#[inline(always)]
fn tr_flat(t: f64, a: f64, pi: [f64; 2], s0: &[f64], s1: &[f64], d0: &mut [f64], d1: &mut [f64]) {
    let e = (-a * t).exp(); let t00 = pi[0] + pi[1] * e; let t01 = pi[1] - pi[1] * e; let t10 = pi[0] - pi[0] * e; let t11 = pi[1] + pi[0] * e;
    for i in 0..s0.len() { d0[i] = t00 * s0[i] + t01 * s1[i]; d1[i] = t10 * s0[i] + t11 * s1[i]; }
}

#[allow(clippy::too_many_arguments)]
fn local_opt_k1(pa: &[f64], pb: &[f64], x: &[f64], cst: f64, mut ta: f64, mut tb: f64, mut tx: f64, a: f64, pi: [f64; 2], m: usize, sweeps: usize, iters: usize, min_len: f64, max_len: f64, wl: f64) -> (f64, f64, f64, f64) {
    let de = |src: &[f64]| -> (Vec<f64>, Vec<f64>) { let mut v0 = vec![0.0; m]; let mut v1 = vec![0.0; m]; for i in 0..m { v0[i] = src[i * 2]; v1[i] = src[i * 2 + 1]; } (v0, v1) };
    let (pa0, pa1) = de(pa); let (pb0, pb1) = de(pb); let (x0, x1) = de(x);
    let (mut a0, mut a1, mut b0, mut b1, mut c0, mut c1, mut o0, mut o1) = (vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    for _ in 0..sweeps {
        tr_flat(tb, a, pi, &pb0, &pb1, &mut b0, &mut b1); tr_flat(tx, a, pi, &x0, &x1, &mut c0, &mut c1);
        for i in 0..m { o0[i] = b0[i] * c0[i]; o1[i] = b1[i] * c1[i]; }
        ta = newton_k1_flat(&pa0, &pa1, &o0, &o1, ta, a, pi, iters, min_len, max_len, wl);
        tr_flat(ta, a, pi, &pa0, &pa1, &mut a0, &mut a1);
        for i in 0..m { o0[i] = a0[i] * c0[i]; o1[i] = a1[i] * c1[i]; }
        tb = newton_k1_flat(&pb0, &pb1, &o0, &o1, tb, a, pi, iters, min_len, max_len, wl);
        tr_flat(tb, a, pi, &pb0, &pb1, &mut b0, &mut b1);
        for i in 0..m { o0[i] = a0[i] * b0[i]; o1[i] = a1[i] * b1[i]; }
        tx = newton_k1_flat(&x0, &x1, &o0, &o1, tx, a, pi, iters, min_len, max_len, wl);
    }
    tr_flat(ta, a, pi, &pa0, &pa1, &mut a0, &mut a1); tr_flat(tb, a, pi, &pb0, &pb1, &mut b0, &mut b1); tr_flat(tx, a, pi, &x0, &x1, &mut c0, &mut c1);
    let mut l = vec![0.0f64; m];
    for i in 0..m { l[i] = pi[0] * a0[i] * b0[i] * c0[i] + pi[1] * a1[i] * b1[i] * c1[i] + TINY; }
    let extra = if wl != 1.0 { (wl - 1.0) * l[m - 1].ln() } else { 0.0 };
    (ta, tb, tx, log_prod(&l) + cst + extra)
}

/// Optimise the three lengths around an attachment point: side a (pa at ta), side b (pb, tb), unit x (tx). Returns (ta, tb, tx, ll).
/// cst already holds the last site's log scales wl times.
#[allow(clippy::too_many_arguments)]
pub fn k_local_opt(pa: &[f64], pb: &[f64], x: &[f64], cst: f64, mut ta: f64, mut tb: f64, mut tx: f64, rates: &[f64], mu: f64, pi: [f64; 2], m: usize, kk: usize, sweeps: usize, iters: usize, min_len: f64, max_len: f64, wl: f64) -> (f64, f64, f64, f64) {
    if kk == 1 { return local_opt_k1(&pa[..m * 2], &pb[..m * 2], &x[..m * 2], cst, ta, tb, tx, mu * rates[0], pi, m, sweeps, iters, min_len, max_len, wl) }
    assert!(wl == 1.0);
    let sz = m * kk * 2; let mut a = vec![0.0f64; sz]; let mut b = vec![0.0f64; sz]; let mut c = vec![0.0f64; sz]; let mut o = vec![0.0f64; sz]; let mut tm = vec![0.0f64; kk * 4];
    for _ in 0..sweeps {
        trans_k(tb, rates, mu, pi, &mut tm); transport(&tm, pb, &mut b, m, kk); trans_k(tx, rates, mu, pi, &mut tm); transport(&tm, x, &mut c, m, kk);
        for i in 0..sz { o[i] = b[i] * c[i]; }
        ta = newton_1d(pa, &o, ta, rates, mu, pi, m, kk, iters, min_len, max_len);
        trans_k(ta, rates, mu, pi, &mut tm); transport(&tm, pa, &mut a, m, kk);
        for i in 0..sz { o[i] = a[i] * c[i]; }
        tb = newton_1d(pb, &o, tb, rates, mu, pi, m, kk, iters, min_len, max_len);
        trans_k(tb, rates, mu, pi, &mut tm); transport(&tm, pb, &mut b, m, kk);
        for i in 0..sz { o[i] = a[i] * b[i]; }
        tx = newton_1d(x, &o, tx, rates, mu, pi, m, kk, iters, min_len, max_len);
    }
    trans_k(ta, rates, mu, pi, &mut tm); transport(&tm, pa, &mut a, m, kk); trans_k(tb, rates, mu, pi, &mut tm); transport(&tm, pb, &mut b, m, kk); trans_k(tx, rates, mu, pi, &mut tm); transport(&tm, x, &mut c, m, kk);
    let mut tot = 0.0;
    for s in 0..m {
        let mut l = 0.0;
        for k in 0..kk { let q = (s * kk + k) * 2; l += pi[0] * a[q] * b[q] * c[q] + pi[1] * a[q + 1] * b[q + 1] * c[q + 1]; }
        tot += (l + TINY).ln();
    }
    (ta, tb, tx, tot + cst)
}

// ---------------------------------------------------------------------------------------------------- walk primitives
/// Near-side partial one step further out: out = (Tprev . prev) * (Tsib . sib), rescaled per site by a power of two.
#[allow(clippy::too_many_arguments)]
pub fn k_near_step(prev: &[f64], lprev: &[f64], tprev: &[f64], sib: &[f64], lsib: &[f64], tsib: &[f64], out: &mut [f64], lout: &mut [f64], m: usize, kk: usize) {
    if kk == 1 {
        let tp = [tprev[0], tprev[1], tprev[2], tprev[3]]; let ts = [tsib[0], tsib[1], tsib[2], tsib[3]];
        if crate::simd::HAVE_AVX2 { unsafe { crate::simd::near_step(prev, lprev, tp, sib, lsib, ts, out, lout, m) }; return }
        for s in 0..m {
            let p0 = prev[s * 2]; let p1 = prev[s * 2 + 1]; let b0 = sib[s * 2]; let b1 = sib[s * 2 + 1];
            let a0 = tp[0] * p0 + tp[1] * p1; let a1 = tp[2] * p0 + tp[3] * p1; let c0 = ts[0] * b0 + ts[1] * b1; let c1 = ts[2] * b0 + ts[3] * b1;
            let o0 = a0 * c0; let o1 = a1 * c1; let (mult, lsc) = pow2_scale(if o0 > o1 { o0 } else { o1 });
            out[s * 2] = o0 * mult; out[s * 2 + 1] = o1 * mult; lout[s] = lprev[s] + lsib[s] + lsc;
        }
    } else {
        for s in 0..m {
            let mut sc = 0.0;
            for k in 0..kk {
                let o = (s * kk + k) * 2; let to = k * 4;
                let a0 = tprev[to] * prev[o] + tprev[to + 1] * prev[o + 1]; let a1 = tprev[to + 2] * prev[o] + tprev[to + 3] * prev[o + 1];
                let b0 = tsib[to] * sib[o] + tsib[to + 1] * sib[o + 1]; let b1 = tsib[to + 2] * sib[o] + tsib[to + 3] * sib[o + 1];
                out[o] = a0 * b0; out[o + 1] = a1 * b1; if out[o] > sc { sc = out[o] } if out[o + 1] > sc { sc = out[o + 1] }
            }
            let (mult, lsc) = pow2_scale(sc);
            for k in 0..kk { let o = (s * kk + k) * 2; out[o] *= mult; out[o + 1] *= mult; }
            lout[s] = lprev[s] + lsib[s] + lsc;
        }
    }
}

/// Bu[g] = Tg[g] . unit for every pendant length g; (G, m, K, 2).
pub fn k_unit_grid(tg: &[f64], unit: &[f64], bu: &mut [f64], m: usize, kk: usize, gg: usize) {
    for g in 0..gg { transport(&tg[g * kk * 4..(g + 1) * kk * 4], unit, &mut bu[g * m * kk * 2..(g + 1) * m * kk * 2], m, kk); }
}

/// out[g] = log-lik of attaching the unit (grid bu) between near (transported by tn) and far (by tf).
#[allow(clippy::too_many_arguments)]
pub fn k_eval_edge(near: &[f64], lnear: &[f64], far: &[f64], lfar: &[f64], tn: &[f64], tf: &[f64], bu: &[f64], lunit: &[f64], pi: [f64; 2], m: usize, kk: usize, gg: usize, out: &mut [f64], wl: f64) {
    assert!(kk == 1 || wl == 1.0);
    let lk = (kk as f64).ln(); let mut cst = 0.0;
    for s in 0..m { cst += lnear[s] + lfar[s] + lunit[s] - lk; }
    if kk == 1 {
        let tn = [tn[0], tn[1], tn[2], tn[3]]; let tf = [tf[0], tf[1], tf[2], tf[3]]; eval_edge_k1(near, far, tn, tf, bu, pi, m, gg, cst, out);
        if wl != 1.0 { let s = m - 1; let c = lnear[s] + lfar[s] + lunit[s]; for g in 0..gg { let b = (g * m + s) * 2; out[g] += (wl - 1.0) * (edge_site([near[s * 2], near[s * 2 + 1]], [far[s * 2], far[s * 2 + 1]], tn, tf, [bu[b], bu[b + 1]], pi) + c); } }
    } else { eval_edge_gen(near, far, tn, tf, bu, pi, m, kk, gg, cst, out) }
}

// ---------------------------------------------------------------------------------------------------- emissions
#[inline(always)]
fn lae(x: f64, y: f64) -> f64 {
    let (x, y) = if x < y { (y, x) } else { (x, y) };
    if x == f64::NEG_INFINITY { return f64::NEG_INFINITY }
    x + (y - x).exp().ln_1p()
}

/// Leaf emissions: LE (n, G, m, 2) log P(reads | genotype) scaled to max 0 per cell-site, lc (n, G) the dropped scale.
#[allow(clippy::too_many_arguments)]
pub fn k_emission(a: &[f64], r: &[f64], junk: &[f64], eps: f64, d: &[f64], rho: f64, amp: f64, amp_f: f64, n: usize, gg: usize, m: usize, le: &mut [f64], lc: &mut [f64], threads: usize) {
    let lee = eps.ln(); let l1e = (-eps).ln_1p(); let lh = 0.5f64.ln(); let la = if amp > 0.0 { amp.ln() } else { f64::NEG_INFINITY }; let l1a = (-amp).ln_1p(); let lf = amp_f.ln(); let l1f = (-amp_f).ln_1p();
    let lr = if rho > 0.0 { rho.ln() } else { f64::NEG_INFINITY }; let l1r = (-rho).ln_1p();
    let one = |ig: usize, le_row: &mut [f64]| -> f64 {
        let i = ig / gg; let g = ig % gg; let dd = d[i * gg + g];
        let lw0 = ((1.0 - dd) * (1.0 - dd) / (1.0 - dd * dd)).ln(); let lw1 = if dd > 0.0 { (dd * (1.0 - dd) / (1.0 - dd * dd)).ln() } else { f64::NEG_INFINITY }; let mut tot = 0.0;
        for s in 0..m {
            let aa = a[i * m + s]; let rr = r[i * m + s]; let cov = aa + rr;
            if cov <= 0.0 { le_row[s * 2] = 0.0; le_row[s * 2 + 1] = 0.0; continue }
            let mut l0 = aa * lee + rr * l1e;
            let mut l1 = lae(lae(lw0 + cov * lh, lw1 + l0), lw1 + aa * l1e + rr * lee);
            if amp > 0.0 { l0 = lae(l1a + l0, la + aa * lf + rr * l1f) }
            if rho > 0.0 { let j = junk[i * m + s]; l0 = lae(l1r + l0, lr + j); l1 = lae(l1r + l1, lr + j) }
            let mx = if l0 > l1 { l0 } else { l1 }; le_row[s * 2] = l0 - mx; le_row[s * 2 + 1] = l1 - mx; tot += mx;
        }
        tot
    };
    if threads > 1 && n * gg > 1 {
        let lcv: Vec<f64> = le.par_chunks_mut(m * 2).enumerate().map(|(ig, row)| one(ig, row)).collect(); lc.copy_from_slice(&lcv);
    } else { for (ig, row) in le.chunks_mut(m * 2).enumerate() { lc[ig] = one(ig, row) } }
}

/// Leaf emissions in LINEAR space, scaled to max 1 per cell-site: out (n, G, m, 2) = P(reads | genotype) / max, lc (n, G) =
/// sum over sites of log max (the dropped scale). Same model as k_emission; small counts (<= 60 of each allele) go through
/// rho0: the outlier fraction of reference cells (= rho for an ordinary matrix, rho per genome site for variant-only input).
/// Power tables, so a typical site costs a handful of multiplications and no transcendental; larger counts take the log path.
#[allow(clippy::too_many_arguments)]
pub fn k_emission_lin(a: &[f64], r: &[f64], junk: &[f64], eps: f64, d: &[f64], rho0: f64, rho: f64, amp: f64, amp_f: f64, n: usize, gg: usize, m: usize, out: &mut [f64], lc: &mut [f64], threads: usize) {
    const KT: usize = 61;
    let mut pe = [0.0f64; KT]; let mut p1e = [0.0f64; KT]; let mut pf = [0.0f64; KT]; let mut p1f = [0.0f64; KT]; let mut ph = [0.0f64; 2 * KT];
    pe[0] = 1.0; p1e[0] = 1.0; pf[0] = 1.0; p1f[0] = 1.0; ph[0] = 1.0;
    for k in 1..KT { pe[k] = pe[k - 1] * eps; p1e[k] = p1e[k - 1] * (1.0 - eps); pf[k] = pf[k - 1] * amp_f; p1f[k] = p1f[k - 1] * (1.0 - amp_f); }
    for k in 1..2 * KT { ph[k] = ph[k - 1] * 0.5; }
    let lee = eps.ln(); let l1e = (-eps).ln_1p(); let lh = 0.5f64.ln(); let la = if amp > 0.0 { amp.ln() } else { f64::NEG_INFINITY }; let l1a = (-amp).ln_1p(); let lf = amp_f.ln(); let l1f = (-amp_f).ln_1p();
    let lr = if rho > 0.0 { rho.ln() } else { f64::NEG_INFINITY }; let l1r = (-rho).ln_1p(); let lr0 = if rho0 > 0.0 { rho0.ln() } else { f64::NEG_INFINITY }; let l1r0 = (-rho0).ln_1p();
    let one = |ig: usize, row: &mut [f64]| -> f64 {
        let i = ig / gg; let g = ig % gg; let dd = d[i * gg + g];
        let w0 = (1.0 - dd) * (1.0 - dd) / (1.0 - dd * dd); let w1 = dd * (1.0 - dd) / (1.0 - dd * dd); let lw0 = w0.ln(); let lw1 = if dd > 0.0 { w1.ln() } else { f64::NEG_INFINITY };
        let mut tot = 0.0; let mut prod = 1.0;
        for s in 0..m {
            let aa = a[i * m + s]; let rr = r[i * m + s]; let cov = aa + rr;
            if cov <= 0.0 { row[s * 2] = 1.0; row[s * 2 + 1] = 1.0; continue }
            let (l0, l1);
            if aa < KT as f64 && rr < KT as f64 && aa >= 0.0 && rr >= 0.0 && aa.fract() == 0.0 && rr.fract() == 0.0 {
                let ia = aa as usize; let ir = rr as usize; let e0 = pe[ia] * p1e[ir]; let e0r = p1e[ia] * pe[ir];
                let mut x0 = e0; let mut x1 = w0 * ph[ia + ir] + w1 * (e0 + e0r);
                if amp > 0.0 { x0 = (1.0 - amp) * x0 + amp * pf[ia] * p1f[ir] }
                if rho > 0.0 { let j = junk[i * m + s].exp(); x0 = (1.0 - rho0) * x0 + rho0 * j; x1 = (1.0 - rho) * x1 + rho * j }
                l0 = x0; l1 = x1;
            } else {                                                                       // large counts: the log path (as k_emission), then back to linear
                let mut y0 = aa * lee + rr * l1e; let mut y1 = lae(lae(lw0 + cov * lh, lw1 + y0), lw1 + aa * l1e + rr * lee);
                if amp > 0.0 { y0 = lae(l1a + y0, la + aa * lf + rr * l1f) }
                if rho > 0.0 { let j = junk[i * m + s]; y0 = lae(l1r0 + y0, lr0 + j); y1 = lae(l1r + y1, lr + j) }
                let mx = if y0 > y1 { y0 } else { y1 }; row[s * 2] = (y0 - mx).exp(); row[s * 2 + 1] = (y1 - mx).exp(); tot += mx; continue;
            }
            let mx = if l0 > l1 { l0 } else { l1 }; let inv = 1.0 / mx; row[s * 2] = l0 * inv; row[s * 2 + 1] = l1 * inv;
            prod *= mx; if prod < 1e-100 { tot += prod.ln(); prod = 1.0; }
        }
        tot + prod.ln()
    };
    if m == 0 { for v in lc.iter_mut() { *v = 0.0 } return }                                  // empty site set (a degenerate subset): nothing to do
    if threads > 1 && n * gg > 1 {
        let lcv: Vec<f64> = out.par_chunks_mut(m * 2).enumerate().map(|(ig, row)| one(ig, row)).collect(); lc.copy_from_slice(&lcv);
    } else { for (ig, row) in out.chunks_mut(m * 2).enumerate() { lc[ig] = one(ig, row) } }
}


// ---------------------------------------------------------------------------------------------------- sparse-walk (weighted) variants, K == 1
/// newton_k1_flat with per-site weights (sparse walk: 1 for active sites, the inflation weight for sampled inactive sites).
fn newton_k1_flat_w(p0: &[f64], p1: &[f64], o0: &[f64], o1: &[f64], wt: &[f64], mut t: f64, a: f64, pi: [f64; 2], iters: usize, min_len: f64, max_len: f64) -> f64 {
    let m = p0.len();
    for _ in 0..iters {
        let ex = (-a * t).exp(); let mut g1 = 0.0f64; let mut g2 = 0.0f64;
        for i in 0..m {
            let pb = pi[0] * p0[i] + pi[1] * p1[i]; let q0 = p0[i] - pb; let q1 = p1[i] - pb; let w0 = pi[0] * o0[i]; let w1 = pi[1] * o1[i];
            let l = w0 * (pb + q0 * ex) + w1 * (pb + q1 * ex); let dl = (w0 * q0 + w1 * q1) * ex; let inv = 1.0 / (l + TINY); let r1 = -a * dl * inv;
            g1 += wt[i] * r1; g2 += wt[i] * (a * a * dl * inv - r1 * r1);
        }
        let (nt, stop) = newton_update(t, g1, g2, min_len, max_len); t = nt;
        if stop { break }
    }
    t
}

/// local_opt_k1 with per-site weights; returns (ta, tb, tx, weighted log-lik + cst).
#[allow(clippy::too_many_arguments)]
pub fn local_opt_k1_w(pa: &[f64], pb: &[f64], x: &[f64], cst: f64, mut ta: f64, mut tb: f64, mut tx: f64, a: f64, pi: [f64; 2], m: usize, wt: &[f64], sweeps: usize, iters: usize, min_len: f64, max_len: f64) -> (f64, f64, f64, f64) {
    let de = |src: &[f64]| -> (Vec<f64>, Vec<f64>) { let mut v0 = vec![0.0; m]; let mut v1 = vec![0.0; m]; for i in 0..m { v0[i] = src[i * 2]; v1[i] = src[i * 2 + 1]; } (v0, v1) };
    let (pa0, pa1) = de(pa); let (pb0, pb1) = de(pb); let (x0, x1) = de(x);
    let (mut a0, mut a1, mut b0, mut b1, mut c0, mut c1, mut o0, mut o1) = (vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    for _ in 0..sweeps {
        tr_flat(tb, a, pi, &pb0, &pb1, &mut b0, &mut b1); tr_flat(tx, a, pi, &x0, &x1, &mut c0, &mut c1);
        for i in 0..m { o0[i] = b0[i] * c0[i]; o1[i] = b1[i] * c1[i]; }
        ta = newton_k1_flat_w(&pa0, &pa1, &o0, &o1, wt, ta, a, pi, iters, min_len, max_len);
        tr_flat(ta, a, pi, &pa0, &pa1, &mut a0, &mut a1);
        for i in 0..m { o0[i] = a0[i] * c0[i]; o1[i] = a1[i] * c1[i]; }
        tb = newton_k1_flat_w(&pb0, &pb1, &o0, &o1, wt, tb, a, pi, iters, min_len, max_len);
        tr_flat(tb, a, pi, &pb0, &pb1, &mut b0, &mut b1);
        for i in 0..m { o0[i] = a0[i] * b0[i]; o1[i] = a1[i] * b1[i]; }
        tx = newton_k1_flat_w(&x0, &x1, &o0, &o1, wt, tx, a, pi, iters, min_len, max_len);
    }
    tr_flat(ta, a, pi, &pa0, &pa1, &mut a0, &mut a1); tr_flat(tb, a, pi, &pb0, &pb1, &mut b0, &mut b1); tr_flat(tx, a, pi, &x0, &x1, &mut c0, &mut c1);
    let mut tot = 0.0;
    for i in 0..m { tot += wt[i] * (pi[0] * a0[i] * b0[i] * c0[i] + pi[1] * a1[i] * b1[i] * c1[i] + TINY).ln(); }
    (ta, tb, tx, tot + cst)
}
