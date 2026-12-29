//! phylograft._core: the likelihood kernels and the SPR walk of phylograft/lik.py in Rust (same array layouts as the numba
//! kernels, so lik.py can switch between the two engines call by call).
mod kernels;
mod simd;
mod walk;
use kernels as K;
use numpy::{PyArray1, PyArray2, PyArray4, PyArrayMethods, PyUntypedArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4, PyReadonlyArray5, PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

static THREADS: AtomicUsize = AtomicUsize::new(1);
fn threads() -> usize { THREADS.load(Ordering::Relaxed) }

/// Number of threads the parallel scans use (rayon's global pool is built once, on the first call with n > 1).
#[pyfunction]
fn set_threads(n: usize) -> usize {
    let n = n.max(1); THREADS.store(n, Ordering::Relaxed);
    if n > 1 { let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global(); }
    n
}

#[pyfunction]
fn get_threads() -> usize { threads() }

fn pi2(pi: PyReadonlyArray1<f64>) -> PyResult<[f64; 2]> { let s = pi.as_slice()?; if s.len() != 2 { return Err(PyValueError::new_err("pi must have 2 entries")) } Ok([s[0], s[1]]) }

/// T[v, k] = 2x2 transition matrix for length t[v] and rate k: (N, K, 2, 2).
#[pyfunction]
fn all_trans<'py>(py: Python<'py>, t: PyReadonlyArray1<f64>, rates: PyReadonlyArray1<f64>, mu: f64, pi: PyReadonlyArray1<f64>) -> PyResult<Bound<'py, PyArray4<f64>>> {
    let t = t.as_slice()?; let rates = rates.as_slice()?; let pi = pi2(pi)?;
    let mut out = vec![0.0f64; t.len() * rates.len() * 4]; K::all_trans(t, rates, mu, pi, &mut out);
    Ok(PyArray1::from_vec(py, out).reshape([t.len(), rates.len(), 2, 2])?)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_post(post: PyReadonlyArray1<i64>, children: PyReadonlyArray2<i64>, t: PyReadonlyArray4<f64>, leaf_p: PyReadonlyArray3<f64>, mut p: PyReadwriteArray4<f64>, mut ls: PyReadwriteArray2<f64>, c_block: usize) -> PyResult<()> {
    let sh = p.shape().to_vec(); let (np1, m, kk) = (sh[0], sh[1], sh[2]); let n_leaf = leaf_p.shape()[0];
    K::k_post(post.as_slice()?, children.as_slice()?, t.as_slice()?, leaf_p.as_slice()?, p.as_slice_mut()?, ls.as_slice_mut()?, n_leaf, np1, m, kk, c_block.max(1), threads()); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_pre(pre: PyReadonlyArray1<i64>, par: PyReadonlyArray1<i64>, sib: PyReadonlyArray2<i64>, t: PyReadonlyArray4<f64>, p: PyReadonlyArray4<f64>, ls: PyReadonlyArray2<f64>, mut u: PyReadwriteArray4<f64>, mut lu: PyReadwriteArray2<f64>, root: usize, c_block: usize) -> PyResult<()> {
    let sh = p.shape().to_vec(); let (np1, m, kk) = (sh[0], sh[1], sh[2]);
    K::k_pre(pre.as_slice()?, par.as_slice()?, sib.as_slice()?, t.as_slice()?, p.as_slice()?, ls.as_slice()?, u.as_slice_mut()?, lu.as_slice_mut()?, root, np1, m, kk, c_block.max(1), threads()); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_node_post(v: usize, c0: usize, c1: usize, c2: usize, t: PyReadonlyArray4<f64>, mut p: PyReadwriteArray4<f64>, mut ls: PyReadwriteArray2<f64>) -> PyResult<()> {
    let sh = p.shape().to_vec(); let (m, kk) = (sh[1], sh[2]);
    K::k_node_post(v, [c0, c1, c2], t.as_slice()?, p.as_slice_mut()?, ls.as_slice_mut()?, m, kk); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_node_pre(v: usize, pv: usize, a: usize, c: usize, t: PyReadonlyArray4<f64>, p: PyReadonlyArray4<f64>, ls: PyReadonlyArray2<f64>, mut u: PyReadwriteArray4<f64>, mut lu: PyReadwriteArray2<f64>) -> PyResult<()> {
    let sh = p.shape().to_vec(); let (m, kk) = (sh[1], sh[2]);
    K::k_node_pre(v, pv, a, c, t.as_slice()?, p.as_slice()?, ls.as_slice()?, u.as_slice_mut()?, lu.as_slice_mut()?, m, kk); Ok(())
}

#[pyfunction]
fn k_root_ll(p: PyReadonlyArray4<f64>, ls: PyReadonlyArray2<f64>, root: usize, pi: PyReadonlyArray1<f64>, mut out: PyReadwriteArray1<f64>) -> PyResult<()> {
    let sh = p.shape().to_vec(); let (m, kk) = (sh[1], sh[2]); let pi = pi2(pi)?;
    K::k_root_ll(p.as_slice()?, ls.as_slice()?, root, pi, m, kk, out.as_slice_mut()?); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_leaf_ll(u: PyReadonlyArray4<f64>, lu: PyReadonlyArray2<f64>, x: usize, t: PyReadonlyArray4<f64>, pi: PyReadonlyArray1<f64>, e: PyReadonlyArray2<f64>, mut out: PyReadwriteArray1<f64>) -> PyResult<()> {
    let sh = u.shape().to_vec(); let (m, kk) = (sh[1], sh[2]); let pi = pi2(pi)?;
    K::k_leaf_ll(u.as_slice()?, lu.as_slice()?, x, t.as_slice()?, pi, e.as_slice()?, m, kk, out.as_slice_mut()?); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_leaf_ll_grid(u: PyReadonlyArray4<f64>, lu: PyReadonlyArray2<f64>, xs: PyReadonlyArray1<i64>, t: PyReadonlyArray4<f64>, pi: PyReadonlyArray1<f64>, e: PyReadonlyArray4<f64>, mut out: PyReadwriteArray2<f64>, wl: f64) -> PyResult<()> {
    let sh = u.shape().to_vec(); let (m, kk) = (sh[1], sh[2]); let es = e.shape().to_vec(); let (n, gg) = (es[0], es[1]); let pi = pi2(pi)?;
    K::k_leaf_ll_grid(u.as_slice()?, lu.as_slice()?, xs.as_slice()?, t.as_slice()?, pi, e.as_slice()?, n, gg, m, kk, out.as_slice_mut()?, threads(), wl); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_place(kids: PyReadonlyArray1<i64>, td: PyReadonlyArray4<f64>, tu: PyReadonlyArray4<f64>, bu: PyReadonlyArray4<f64>, p: PyReadonlyArray4<f64>, ls: PyReadonlyArray2<f64>, u: PyReadonlyArray4<f64>, lu: PyReadonlyArray2<f64>, lpart: PyReadonlyArray1<f64>, pi: PyReadonlyArray1<f64>, mut out: PyReadwriteArray2<f64>, wl: f64) -> PyResult<()> {
    let sh = p.shape().to_vec(); let (m, kk) = (sh[1], sh[2]); let gg = bu.shape()[0]; let pi = pi2(pi)?;
    K::k_place(kids.as_slice()?, td.as_slice()?, tu.as_slice()?, bu.as_slice()?, p.as_slice()?, ls.as_slice()?, u.as_slice()?, lu.as_slice()?, lpart.as_slice()?, pi, m, kk, gg, out.as_slice_mut()?, threads(), wl); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_edge_scan(kids: PyReadonlyArray1<i64>, tm: PyReadonlyArray5<f64>, p: PyReadonlyArray4<f64>, ls: PyReadonlyArray2<f64>, u: PyReadonlyArray4<f64>, lu: PyReadonlyArray2<f64>, pi: PyReadonlyArray1<f64>, mut out: PyReadwriteArray2<f64>) -> PyResult<()> {
    let sh = p.shape().to_vec(); let (m, kk) = (sh[1], sh[2]); let gg = tm.shape()[1]; let pi = pi2(pi)?;
    K::k_edge_scan(kids.as_slice()?, tm.as_slice()?, p.as_slice()?, ls.as_slice()?, u.as_slice()?, lu.as_slice()?, pi, m, kk, gg, out.as_slice_mut()?, threads()); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_edge_newton(kids: PyReadonlyArray1<i64>, t: PyReadonlyArray1<f64>, rates: PyReadonlyArray1<f64>, mu: f64, pi: PyReadonlyArray1<f64>, p: PyReadonlyArray4<f64>, u: PyReadonlyArray4<f64>, mut out: PyReadwriteArray2<f64>, wl: f64) -> PyResult<()> {
    let sh = p.shape().to_vec(); let (m, kk) = (sh[1], sh[2]); let pi = pi2(pi)?;
    K::k_edge_newton(kids.as_slice()?, t.as_slice()?, rates.as_slice()?, mu, pi, p.as_slice()?, u.as_slice()?, m, kk, out.as_slice_mut()?, threads(), wl); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_local_opt(pa: PyReadonlyArray3<f64>, pb: PyReadonlyArray3<f64>, x: PyReadonlyArray3<f64>, cst: f64, ta: f64, tb: f64, tx: f64, rates: PyReadonlyArray1<f64>, mu: f64, pi: PyReadonlyArray1<f64>, sweeps: usize, iters: usize, min_len: f64, max_len: f64, wl: f64) -> PyResult<(f64, f64, f64, f64)> {
    let sh = pa.shape().to_vec(); let (m, kk) = (sh[0], sh[1]); let pi = pi2(pi)?;
    Ok(K::k_local_opt(pa.as_slice()?, pb.as_slice()?, x.as_slice()?, cst, ta, tb, tx, rates.as_slice()?, mu, pi, m, kk, sweeps, iters, min_len, max_len, wl))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_near_step(prev: PyReadonlyArray3<f64>, lprev: PyReadonlyArray1<f64>, tprev: PyReadonlyArray3<f64>, sib: PyReadonlyArray3<f64>, lsib: PyReadonlyArray1<f64>, tsib: PyReadonlyArray3<f64>, mut out: PyReadwriteArray3<f64>, mut lout: PyReadwriteArray1<f64>) -> PyResult<()> {
    let sh = prev.shape().to_vec(); let (m, kk) = (sh[0], sh[1]);
    K::k_near_step(prev.as_slice()?, lprev.as_slice()?, tprev.as_slice()?, sib.as_slice()?, lsib.as_slice()?, tsib.as_slice()?, out.as_slice_mut()?, lout.as_slice_mut()?, m, kk); Ok(())
}
use numpy::PyReadwriteArray3;

#[pyfunction]
fn k_unit_grid(tg: PyReadonlyArray4<f64>, unit: PyReadonlyArray3<f64>, mut bu: PyReadwriteArray4<f64>) -> PyResult<()> {
    let sh = unit.shape().to_vec(); let (m, kk) = (sh[0], sh[1]); let gg = tg.shape()[0];
    K::k_unit_grid(tg.as_slice()?, unit.as_slice()?, bu.as_slice_mut()?, m, kk, gg); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_eval_edge(near: PyReadonlyArray3<f64>, lnear: PyReadonlyArray1<f64>, far: PyReadonlyArray3<f64>, lfar: PyReadonlyArray1<f64>, tn: PyReadonlyArray3<f64>, tf: PyReadonlyArray3<f64>, bu: PyReadonlyArray4<f64>, lunit: PyReadonlyArray1<f64>, pi: PyReadonlyArray1<f64>, mut out: PyReadwriteArray1<f64>, wl: f64) -> PyResult<()> {
    let sh = near.shape().to_vec(); let (m, kk) = (sh[0], sh[1]); let gg = bu.shape()[0]; let pi = pi2(pi)?;
    K::k_eval_edge(near.as_slice()?, lnear.as_slice()?, far.as_slice()?, lfar.as_slice()?, tn.as_slice()?, tf.as_slice()?, bu.as_slice()?, lunit.as_slice()?, pi, m, kk, gg, out.as_slice_mut()?, wl); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_emission(a: PyReadonlyArray2<f64>, r: PyReadonlyArray2<f64>, junk: PyReadonlyArray2<f64>, eps: f64, d: PyReadonlyArray2<f64>, rho: f64, amp: f64, amp_f: f64, mut le: PyReadwriteArray4<f64>, mut lc: PyReadwriteArray2<f64>) -> PyResult<()> {
    let sh = le.shape().to_vec(); let (n, gg, m) = (sh[0], sh[1], sh[2]);
    K::k_emission(a.as_slice()?, r.as_slice()?, junk.as_slice()?, eps, d.as_slice()?, rho, amp, amp_f, n, gg, m, le.as_slice_mut()?, lc.as_slice_mut()?, threads()); Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn k_emission_lin(a: PyReadonlyArray2<f64>, r: PyReadonlyArray2<f64>, junk: PyReadonlyArray2<f64>, eps: f64, d: PyReadonlyArray2<f64>, rho0: f64, rho: f64, amp: f64, amp_f: f64, mut out: PyReadwriteArray4<f64>, mut lc: PyReadwriteArray2<f64>) -> PyResult<()> {
    let sh = out.shape().to_vec(); let (n, gg, m) = (sh[0], sh[1], sh[2]);
    K::k_emission_lin(a.as_slice()?, r.as_slice()?, junk.as_slice()?, eps, d.as_slice()?, rho0, rho, amp, amp_f, n, gg, m, out.as_slice_mut()?, lc.as_slice_mut()?, threads()); Ok(())
}

/// Fill the stale down partials of the given slots (and their descendants); returns the work charged (nodes / n_live).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ensure(slots: PyReadonlyArray1<i64>, up: bool, par: PyReadonlyArray1<i64>, children: PyReadonlyArray2<i64>, sib: PyReadonlyArray2<i64>, t: PyReadonlyArray1<f64>, tm: PyReadonlyArray4<f64>, mut p: PyReadwriteArray4<f64>, mut ls: PyReadwriteArray2<f64>, mut u: PyReadwriteArray4<f64>, mut lu: PyReadwriteArray2<f64>, mut valid_down: PyReadwriteArray1<bool>, mut up_epoch: PyReadwriteArray1<i64>, epoch: i64, n: usize, n_live: usize) -> PyResult<f64> {
    let sh = p.shape().to_vec(); let (np1, m, kk) = (sh[0], sh[1], sh[2]);
    let mut st = walk::State { par: par.as_slice()?, children: children.as_slice()?, sib: sib.as_slice()?, t: t.as_slice()?, tm: tm.as_slice()?, p: p.as_slice_mut()?, ls: ls.as_slice_mut()?, u: u.as_slice_mut()?, lu: lu.as_slice_mut()?, valid_down: valid_down.as_slice_mut()?, up_epoch: up_epoch.as_slice_mut()?, epoch, n, nn: np1 - 1, m, kk, n_live, work: 0.0, wl: 1.0 };
    for &i in slots.as_slice()? { let i = i as usize; if up { st.ensure_up(i) } else { st.ensure_down(i) } }
    Ok(st.work)
}

/// spr_local on the lazy state: returns (edges_u, edges_v [slots], ll (E, G), best_ll, best_pend, frac, elen, work, work_ensure, n_visited, n_scored).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn spr_walk<'py>(py: Python<'py>, s: usize, p: usize, a: usize, b: usize, radius: usize, targets: PyReadonlyArray1<i64>, pend: PyReadonlyArray1<f64>, rates: PyReadonlyArray1<f64>, mu: f64, pi: PyReadonlyArray1<f64>, frac: f64, refine_top: usize, refine_margin: f64, gate: Option<f64>, sites: PyReadonlyArray1<i64>, n_act: usize, wsamp: f64, wl: f64,
    par: PyReadonlyArray1<i64>, children: PyReadonlyArray2<i64>, sib: PyReadonlyArray2<i64>, t: PyReadonlyArray1<f64>, tm: PyReadonlyArray4<f64>, mut pp: PyReadwriteArray4<f64>, mut ls: PyReadwriteArray2<f64>, mut u: PyReadwriteArray4<f64>, mut lu: PyReadwriteArray2<f64>, mut valid_down: PyReadwriteArray1<bool>, mut up_epoch: PyReadwriteArray1<i64>, epoch: i64, n: usize, n_live: usize)
    -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, f64, f64, i64, i64)> {
    let sh = pp.shape().to_vec(); let (np1, m, kk) = (sh[0], sh[1], sh[2]); let pi = pi2(pi)?; let gg = pend.len();
    let mut st = walk::State { par: par.as_slice()?, children: children.as_slice()?, sib: sib.as_slice()?, t: t.as_slice()?, tm: tm.as_slice()?, p: pp.as_slice_mut()?, ls: ls.as_slice_mut()?, u: u.as_slice_mut()?, lu: lu.as_slice_mut()?, valid_down: valid_down.as_slice_mut()?, up_epoch: up_epoch.as_slice_mut()?, epoch, n, nn: np1 - 1, m, kk, n_live, work: 0.0, wl };
    let sites = sites.as_slice()?;
    let o = if sites.is_empty() { walk::spr_walk(&mut st, s, p, a, b, radius, targets.as_slice()?, pend.as_slice()?, rates.as_slice()?, mu, pi, frac, refine_top, refine_margin, gate, threads()) } else { walk::spr_walk_sparse(&mut st, s, p, a, b, radius, targets.as_slice()?, pend.as_slice()?, rates.as_slice()?, mu, pi, frac, refine_top, refine_margin, gate, threads(), sites, n_act, wsamp) };
    let ne = o.eu.len();
    Ok((PyArray1::from_vec(py, o.eu), PyArray1::from_vec(py, o.ev), PyArray1::from_vec(py, o.ll).reshape([ne, gg])?, PyArray1::from_vec(py, o.best_ll), PyArray1::from_vec(py, o.best_pend), PyArray1::from_vec(py, o.frac), PyArray1::from_vec(py, o.elen), o.work, o.work_ensure, o.nv, o.n_sc))
}

/// K SPR candidates scored at once (walk::spr_walk_batch): cands (K, 4) = (s, p, a, b) slots; targets flat + offsets (K + 1).
/// Returns ([per candidate: (edges_u, edges_v, ll (E, G), best_ll, best_pend, frac, elen, work, n_visited, n_scored)], ensure_work).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn spr_walk_batch<'py>(py: Python<'py>, cands: PyReadonlyArray2<i64>, targets: PyReadonlyArray1<i64>, offsets: PyReadonlyArray1<i64>, radius: usize, pend: PyReadonlyArray1<f64>, pend_off: PyReadonlyArray1<i64>, rates: PyReadonlyArray1<f64>, mu: f64, pi: PyReadonlyArray1<f64>, frac: f64, refine_top: usize, refine_margin: f64, gate: Option<f64>, wl: f64,
    par: PyReadonlyArray1<i64>, children: PyReadonlyArray2<i64>, sib: PyReadonlyArray2<i64>, t: PyReadonlyArray1<f64>, tm: PyReadonlyArray4<f64>, mut pp: PyReadwriteArray4<f64>, mut ls: PyReadwriteArray2<f64>, mut u: PyReadwriteArray4<f64>, mut lu: PyReadwriteArray2<f64>, mut valid_down: PyReadwriteArray1<bool>, mut up_epoch: PyReadwriteArray1<i64>, epoch: i64, n: usize, n_live: usize)
    -> PyResult<(Vec<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, f64, i64, i64)>, f64)> {
    let sh = pp.shape().to_vec(); let (np1, m, kk) = (sh[0], sh[1], sh[2]); let pi = pi2(pi)?;
    let mut st = walk::State { par: par.as_slice()?, children: children.as_slice()?, sib: sib.as_slice()?, t: t.as_slice()?, tm: tm.as_slice()?, p: pp.as_slice_mut()?, ls: ls.as_slice_mut()?, u: u.as_slice_mut()?, lu: lu.as_slice_mut()?, valid_down: valid_down.as_slice_mut()?, up_epoch: up_epoch.as_slice_mut()?, epoch, n, nn: np1 - 1, m, kk, n_live, work: 0.0, wl };
    let c = cands.as_slice()?; let pf = pend.as_slice()?; let po = pend_off.as_slice()?; let k = c.len() / 4; let tg = targets.as_slice()?; let off = offsets.as_slice()?;
    let cv: Vec<(usize, usize, usize, usize)> = (0..k).map(|i| (c[4 * i] as usize, c[4 * i + 1] as usize, c[4 * i + 2] as usize, c[4 * i + 3] as usize)).collect();
    let tv: Vec<Vec<i64>> = (0..k).map(|i| tg[off[i] as usize..off[i + 1] as usize].to_vec()).collect();
    let pv: Vec<Vec<f64>> = (0..k).map(|i| pf[po[i] as usize..po[i + 1] as usize].to_vec()).collect();
    let (outs, we) = walk::spr_walk_batch(&mut st, &cv, &tv, radius, &pv, rates.as_slice()?, mu, pi, frac, refine_top, refine_margin, gate, threads());
    let mut res = Vec::with_capacity(k);
    for o in outs { let ne = o.eu.len(); let gg = if ne > 0 { o.ll.len() / ne } else { 0 }; res.push((PyArray1::from_vec(py, o.eu), PyArray1::from_vec(py, o.ev), PyArray1::from_vec(py, o.ll).reshape([ne, gg])?, PyArray1::from_vec(py, o.best_ll), PyArray1::from_vec(py, o.best_pend), PyArray1::from_vec(py, o.frac), PyArray1::from_vec(py, o.elen), o.work, o.nv, o.n_sc)); }
    Ok((res, we))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for f in [wrap_pyfunction!(set_threads, m)?, wrap_pyfunction!(get_threads, m)?, wrap_pyfunction!(all_trans, m)?, wrap_pyfunction!(k_post, m)?, wrap_pyfunction!(k_pre, m)?, wrap_pyfunction!(k_node_post, m)?, wrap_pyfunction!(k_node_pre, m)?,
              wrap_pyfunction!(k_root_ll, m)?, wrap_pyfunction!(k_leaf_ll, m)?, wrap_pyfunction!(k_leaf_ll_grid, m)?, wrap_pyfunction!(k_place, m)?, wrap_pyfunction!(k_edge_scan, m)?, wrap_pyfunction!(k_edge_newton, m)?, wrap_pyfunction!(k_local_opt, m)?,
              wrap_pyfunction!(k_near_step, m)?, wrap_pyfunction!(k_unit_grid, m)?, wrap_pyfunction!(k_eval_edge, m)?, wrap_pyfunction!(k_emission, m)?, wrap_pyfunction!(k_emission_lin, m)?, wrap_pyfunction!(ensure, m)?, wrap_pyfunction!(spr_walk, m)?, wrap_pyfunction!(spr_walk_batch, m)?] { m.add_function(f)?; }
    Ok(())
}
