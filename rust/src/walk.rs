//! The lazy state's ensure paths and the radius walk of Lik.spr_local, over the slot arrays of a LikState.
use crate::kernels::*;
use rayon::prelude::*;
use std::cell::RefCell;

thread_local! { static SCRATCH: RefCell<(Vec<f64>, Vec<f64>, Vec<f64>)> = RefCell::new((Vec::new(), Vec::new(), Vec::new())); }
fn grow(v: &mut Vec<f64>, n: usize) { if v.len() < n { v.resize(n, 0.0) } }

/// Views on a LikState's slot arrays (all C-contiguous). Mutable partials: the ensure paths fill stale slots in place.
pub struct State<'a> {
    pub par: &'a [i64], pub children: &'a [i64], pub sib: &'a [i64], pub t: &'a [f64], pub tm: &'a [f64],
    pub p: &'a mut [f64], pub ls: &'a mut [f64], pub u: &'a mut [f64], pub lu: &'a mut [f64],
    pub valid_down: &'a mut [bool], pub up_epoch: &'a mut [i64], pub epoch: i64,
    pub n: usize, pub nn: usize, pub m: usize, pub kk: usize, pub n_live: usize, pub work: f64,
    pub wl: f64,                                                                         // weight of the last site (kernels.rs)
}

impl<'a> State<'a> {
    #[inline] fn row(&self, v: usize) -> std::ops::Range<usize> { v * self.m * self.kk * 2..(v + 1) * self.m * self.kk * 2 }

    /// Recompute the down partials of slot i (and of its stale descendants) in post-order.
    pub fn ensure_down(&mut self, i: usize) {
        if self.valid_down[i] { return }
        let mut stack = vec![i]; let mut order = Vec::new();
        while let Some(v) = stack.pop() {
            if self.valid_down[v] { continue }
            order.push(v);
            for j in 0..3 { let c = self.children[v * 3 + j] as usize; if c != self.nn && !self.valid_down[c] { stack.push(c) } }
        }
        for &v in order.iter().rev() {
            if self.valid_down[v] { continue }
            let c = [self.children[v * 3] as usize, self.children[v * 3 + 1] as usize, self.children[v * 3 + 2] as usize];
            k_node_post(v, c, self.tm, self.p, self.ls, self.m, self.kk); self.valid_down[v] = true; self.work += 1.0 / (self.n_live.max(1) as f64);
        }
    }

    /// Recompute the up partial of slot i: walk up to the nearest slot whose up partial is current, then come back down.
    pub fn ensure_up(&mut self, i: usize) {
        let mut path = Vec::new(); let mut v = i;
        while v != self.nn && self.up_epoch[v] != self.epoch { path.push(v); v = self.par[v] as usize; }
        for &v in path.iter().rev() {
            let pv = self.par[v] as usize;
            if pv == self.nn { let r = self.row(v); let m = self.m; for x in self.u[r].iter_mut() { *x = 1.0 } for x in self.lu[v * m..(v + 1) * m].iter_mut() { *x = 0.0 } }
            else {
                let a = self.sib[v * 2] as usize; let c = self.sib[v * 2 + 1] as usize; self.ensure_down(a); self.ensure_down(c);
                k_node_pre(v, pv, a, c, self.tm, self.p, self.ls, self.u, self.lu, self.m, self.kk); self.work += 1.0 / (self.n_live.max(1) as f64);
            }
            self.up_epoch[v] = self.epoch;
        }
    }

    /// Directional partial: the component containing y when edge (x, y) is cut, evaluated at y: (is_up, slot).
    #[inline] pub fn dspec(&self, x: usize, y: usize) -> (bool, usize) { if self.par[y] as usize == x { (false, y) } else { (true, x) } }
    pub fn ensure_spec(&mut self, sp: (bool, usize)) { if sp.0 { self.ensure_up(sp.1) } else { self.ensure_down(sp.1) } }
    #[inline] pub fn elen(&self, i: usize, j: usize) -> f64 { if self.par[i] as usize == j { self.t[i] } else { self.t[j] } }
    #[inline] pub fn is_leaf(&self, i: usize) -> bool { i < self.n }
    /// Neighbours of slot i in slot order: parent (if any), then children (skipping the dummy).
    pub fn nbrs(&self, i: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(3); let pv = self.par[i] as usize; if pv != self.nn { out.push(pv) }
        for j in 0..3 { let c = self.children[i * 3 + j] as usize; if c != self.nn { out.push(c) } }
        out
    }
    fn ancestors(&self, mut x: usize) -> Vec<usize> { let mut out = vec![x]; while self.par[x] as usize != self.nn { x = self.par[x] as usize; out.push(x) } out }
    /// Nodes on the rooted path between x and y (inclusive).
    pub fn path(&self, x: usize, y: usize) -> Vec<usize> {
        let ax = self.ancestors(x); let ay = self.ancestors(y);
        let mut out = Vec::new();
        for &v in &ax { out.push(v); if ay.contains(&v) { break } }
        let lca = *out.last().unwrap();
        for &v in &ay { if v == lca { break } out.push(v) }
        out
    }
}

/// One visit of the walk: compute near[i] from its predecessor (prev >= 0: near[prev]; -1 / -2: the initial sides D0 / D1)
/// transported over tw times the sibling's partial over tsib; if `score`, edge (u, v) is scored into out[e].
#[derive(Clone)]
pub struct Visit { u: usize, prev: i64, tw: f64, sib: (bool, usize), tsib: f64, score: bool, v: usize, tuv: f64, far: (bool, usize), e: usize, level: usize }

pub struct WalkOut { pub eu: Vec<i64>, pub ev: Vec<i64>, pub ll: Vec<f64>, pub best_ll: Vec<f64>, pub best_pend: Vec<f64>, pub frac: Vec<f64>, pub elen: Vec<f64>, pub work: f64, pub work_ensure: f64, pub nv: i64, pub n_sc: i64 }

/// The planned walk of one candidate: visits, scored-edge count, and the directional partials it reads.
pub struct Plan { pub s: usize, pub p: usize, pub a: usize, pub b: usize, pub vis: Vec<Visit>, pub n_scored: usize, pub unit_sp: (bool, usize), pub da_sp: (bool, usize), pub db_sp: (bool, usize) }

/// Plan the walk (read-only on the state): BFS from a then from b, FIFO as the generic path.
pub fn plan_walk(st: &State, s: usize, p: usize, a: usize, b: usize, radius: usize, targets: &[i64]) -> Plan {
    // target edges as child-end slots; nodes on the p-free paths from a / b to them
    let tgt: Vec<usize> = targets.iter().map(|&c| c as usize).collect();
    let mut allowed: Vec<bool> = vec![false; st.nn + 1];
    for &c in &tgt {
        let pc = st.par[c] as usize;
        for &start in &[a, b] { for &x in &[c, pc] { if x == st.nn { continue } let pth = st.path(start, x); if !pth.contains(&p) { for &v in &pth { allowed[v] = true } } } }
    }
    let in_tgt = |st: &State, u: usize, v: usize| -> bool { (st.par[v] as usize == u && tgt.contains(&v)) || (st.par[u] as usize == v && tgt.contains(&u)) };
    // plan the walk (BFS from a then from b, FIFO as the generic path)
    let mut vis: Vec<Visit> = Vec::new(); let mut n_scored = 0usize;
    for (start, other, prev0) in [(a, b, -1i64), (b, a, -2i64)] {
        let mut frontier: std::collections::VecDeque<(usize, usize, i64, f64, usize)> = std::collections::VecDeque::new();
        frontier.push_back((start, other, prev0, st.elen(other, p) + st.elen(start, p), 1));
        while let Some((u, w, prev, tw, depth)) = frontier.pop_front() {
            if st.is_leaf(u) { continue }
            if depth > radius && !allowed[u] { continue }
            let nb: Vec<usize> = st.nbrs(u).into_iter().filter(|&x| x != w && x != p).collect();
            for &v in &nb {
                if depth > radius && !allowed[v] { continue }
                let sib = *nb.iter().find(|&&x| x != v).unwrap();
                let score = depth <= radius || in_tgt(st, u, v);
                let e = if score { n_scored += 1; n_scored } else { 0 };
                vis.push(Visit { u, prev, tw, sib: st.dspec(u, sib), tsib: st.elen(u, sib), score, v, tuv: st.elen(u, v), far: st.dspec(u, v), e, level: depth });
                frontier.push_back((v, u, vis.len() as i64 - 1, st.elen(u, v), depth + 1));
            }
        }
    }
    let unit_sp = st.dspec(p, s); let da_sp = st.dspec(p, a); let db_sp = st.dspec(p, b);
    Plan { s, p, a, b, vis, n_scored, unit_sp, da_sp, db_sp }
}

/// Fill every partial the planned walk reads (serial, mutates the state).
pub fn ensure_plan(st: &mut State, pl: &Plan) {
    let specs: Vec<(bool, usize)> = pl.vis.iter().map(|x| x.sib).chain(pl.vis.iter().filter(|x| x.score).map(|x| x.far)).collect();
    for sp in specs { st.ensure_spec(sp) }
    st.ensure_spec(pl.unit_sp); st.ensure_spec(pl.da_sp); st.ensure_spec(pl.db_sp);
}

/// Run a planned walk read-only (every partial it reads must be current): scores, best per edge, refinement. `work` is the
/// walk's own work; the caller adds it to the state.
#[allow(clippy::too_many_arguments)]
pub fn run_walk(st_ro: &State, pl: &Plan, pend: &[f64], rates: &[f64], mu: f64, pi: [f64; 2], frac: f64, refine_top: usize, refine_margin: f64, gate: Option<f64>, threads: usize) -> WalkOut {
    let m = st_ro.m; let kk = st_ro.kk; let gg = pend.len();
    let (s, p, a, b) = (pl.s, pl.p, pl.a, pl.b); let vis = &pl.vis; let n_scored = pl.n_scored; let unit_sp = pl.unit_sp; let da_sp = pl.da_sp; let db_sp = pl.db_sp; let _ = s;
    let part = |sp: (bool, usize)| -> (&[f64], &[f64]) { let r = st_ro.row(sp.1); if sp.0 { (&st_ro.u[r], &st_ro.lu[sp.1 * m..(sp.1 + 1) * m]) } else { (&st_ro.p[r], &st_ro.ls[sp.1 * m..(sp.1 + 1) * m]) } };
    let (unit, lunit) = part(unit_sp); let (da, la) = part(da_sp); let (db, lb) = part(db_sp);
    let (mut near, mut lnear, mut bu) = SCRATCH.with(|c| { let mut c = c.borrow_mut(); (std::mem::take(&mut c.0), std::mem::take(&mut c.1), std::mem::take(&mut c.2)) });
    grow(&mut bu, gg * m * kk * 2); let mut tg = vec![0.0f64; gg * kk * 4];
    for (g, &pl) in pend.iter().enumerate() { for (k, &r) in rates.iter().enumerate() { tg[(g * kk + k) * 4..(g * kk + k) * 4 + 4].copy_from_slice(&trans(pl, r, mu, pi)) } }
    k_unit_grid(&tg, unit, &mut bu, m, kk, gg);
    // K == 1 on AVX2: the near side and the unit grid in split layout ([state][site]) so the inner loops need no shuffles
    let split = kk == 1 && crate::simd::HAVE_AVX2;
    let de = |x: &[f64]| -> (Vec<f64>, Vec<f64>) { let mut v0 = vec![0.0; m]; let mut v1 = vec![0.0; m]; for s in 0..m { v0[s] = x[s * 2]; v1[s] = x[s * 2 + 1]; } (v0, v1) };
    let (bus, da0, da1, db0, db1) = if split {
        let mut bus = vec![0.0f64; gg * 2 * m];
        for g in 0..gg { for s in 0..m { bus[(g * 2) * m + s] = bu[(g * m + s) * 2]; bus[(g * 2 + 1) * m + s] = bu[(g * m + s) * 2 + 1]; } }
        let (a0, a1) = de(da); let (b0, b1) = de(db); (bus, a0, a1, b0, b1)
    } else { (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()) };
    let nv = vis.len(); let ne = n_scored + 1;
    grow(&mut near, nv.max(1) * m * kk * 2); grow(&mut lnear, nv.max(1) * m);
    let mut ll = vec![0.0f64; ne * gg]; let mut elen = vec![0.0f64; ne]; let mut eu = vec![0i64; ne]; let mut evv = vec![0i64; ne];
    // edge 0: the merged edge (a, b) from the two unchanged sides
    let tab = st_ro.elen(a, p) + st_ro.elen(b, p); elen[0] = tab; eu[0] = a as i64; evv[0] = b as i64;
    { let mut tn = vec![0.0; kk * 4]; let mut tf = vec![0.0; kk * 4]; for (k, &r) in rates.iter().enumerate() { tn[k * 4..k * 4 + 4].copy_from_slice(&trans(tab * frac, r, mu, pi)); tf[k * 4..k * 4 + 4].copy_from_slice(&trans(tab * (1.0 - frac), r, mu, pi)); }
      k_eval_edge(da, la, db, lb, &tn, &tf, &bu, lunit, pi, m, kk, gg, &mut ll[0..gg], st_ro.wl); }
    for x in vis.iter() { if x.score { elen[x.e] = x.tuv; eu[x.e] = x.u as i64; evv[x.e] = x.v as i64; } }
    // the walk, level by level: visits of one level are independent given the previous level's near partials
    let max_level = vis.iter().map(|x| x.level).max().unwrap_or(0);
    let sz = m * kk * 2;
    let near_p = SPtr(near.as_mut_ptr()); let lnear_p = SPtr(lnear.as_mut_ptr()); let ll_p = SPtr(ll.as_mut_ptr());
    let lk = (kk as f64).ln();
    let do_visit = |i: usize| {
        let x = &vis[i];
        if split {
            let (prev0, prev1, lprev): (&[f64], &[f64], &[f64]) = match x.prev { -1 => (&db0, &db1, lb), -2 => (&da0, &da1, la), q => { let q = q as usize; unsafe { (std::slice::from_raw_parts(near_p.get().add(q * sz), m), std::slice::from_raw_parts(near_p.get().add(q * sz + m), m), std::slice::from_raw_parts(lnear_p.get().add(q * m), m)) } } };
            let (dsib, lsib) = part(x.sib); let r0 = rates[0];
            let (out0, out1, lout) = unsafe { (std::slice::from_raw_parts_mut(near_p.get().add(i * sz), m), std::slice::from_raw_parts_mut(near_p.get().add(i * sz + m), m), std::slice::from_raw_parts_mut(lnear_p.get().add(i * m), m)) };
            unsafe { crate::simd::near_step_split(prev0, prev1, lprev, trans(x.tw, r0, mu, pi), dsib, lsib, trans(x.tsib, r0, mu, pi), out0, out1, lout, m) };
            if x.score {
                let (far, lfar) = part(x.far); let mut cst = 0.0; for s in 0..m { cst += lout[s] + lfar[s] + lunit[s] - lk; }
                let o = unsafe { std::slice::from_raw_parts_mut(ll_p.get().add(x.e * gg), gg) };
                let (tn, tf) = (trans(x.tuv * frac, r0, mu, pi), trans(x.tuv * (1.0 - frac), r0, mu, pi));
                unsafe { crate::simd::eval_edge_split(out0, out1, far, tn, tf, &bus, pi, m, gg, cst, o) };
                if st_ro.wl != 1.0 { let s = m - 1; let c = lout[s] + lfar[s] + lunit[s]; for g in 0..gg { o[g] += (st_ro.wl - 1.0) * (edge_site([out0[s], out1[s]], [far[s * 2], far[s * 2 + 1]], tn, tf, [bus[(g * 2) * m + s], bus[(g * 2 + 1) * m + s]], pi) + c); } }
            }
            return;
        }
        let (prev, lprev): (&[f64], &[f64]) = match x.prev { -1 => (db, lb), -2 => (da, la), q => { let q = q as usize; unsafe { (std::slice::from_raw_parts(near_p.get().add(q * sz), sz), std::slice::from_raw_parts(lnear_p.get().add(q * m), m)) } } };
        let (dsib, lsib) = part(x.sib);
        let mut tp = vec![0.0; kk * 4]; let mut ts = vec![0.0; kk * 4];
        for (k, &r) in rates.iter().enumerate() { tp[k * 4..k * 4 + 4].copy_from_slice(&trans(x.tw, r, mu, pi)); ts[k * 4..k * 4 + 4].copy_from_slice(&trans(x.tsib, r, mu, pi)); }
        let (out, lout) = unsafe { (std::slice::from_raw_parts_mut(near_p.get().add(i * sz), sz), std::slice::from_raw_parts_mut(lnear_p.get().add(i * m), m)) };
        k_near_step(prev, lprev, &tp, dsib, lsib, &ts, out, lout, m, kk);
        if x.score {
            let (far, lfar) = part(x.far); let mut tn = vec![0.0; kk * 4]; let mut tf = vec![0.0; kk * 4];
            for (k, &r) in rates.iter().enumerate() { tn[k * 4..k * 4 + 4].copy_from_slice(&trans(x.tuv * frac, r, mu, pi)); tf[k * 4..k * 4 + 4].copy_from_slice(&trans(x.tuv * (1.0 - frac), r, mu, pi)); }
            let o = unsafe { std::slice::from_raw_parts_mut(ll_p.get().add(x.e * gg), gg) };
            k_eval_edge(out, lout, far, lfar, &tn, &tf, &bu, lunit, pi, m, kk, gg, o, st_ro.wl);
        }
    };
    for level in 1..=max_level {
        let ids: Vec<usize> = (0..nv).filter(|&i| vis[i].level == level).collect();
        if threads > 1 && ids.len() > 1 { ids.par_iter().for_each(|&i| do_visit(i)) } else { for &i in &ids { do_visit(i) } }
    }
    let n_sc = ne as f64; let nl = st_ro.n_live.max(1) as f64;
    let mut work = (nv as f64) * 2.0 / (3.0 * nl) + n_sc * (gg as f64 + 1.0) / (3.0 * nl);
    // best per edge, then Newton refinement of the top edges
    let mut best_ll = vec![0.0f64; ne]; let mut best_pend = vec![0.0f64; ne]; let mut fr = vec![frac; ne];
    for e in 0..ne { let row = &ll[e * gg..(e + 1) * gg]; let (mut bi, mut bv) = (0usize, f64::NEG_INFINITY); for (g, &x) in row.iter().enumerate() { if x > bv { bv = x; bi = g } } best_ll[e] = bv; best_pend[e] = pend[bi]; }
    if refine_top > 0 {
        let mut order: Vec<usize> = (0..ne).collect(); order.sort_by(|&i, &j| best_ll[j].partial_cmp(&best_ll[i]).unwrap_or(std::cmp::Ordering::Equal));
        if gate.is_some() { order.retain(|&i| i != 0) }
        let top: Vec<usize> = order.iter().cloned().take(refine_top).collect();
        let top: Vec<usize> = if top.is_empty() { top } else { let t0 = best_ll[top[0]]; top.into_iter().filter(|&i| best_ll[i] >= t0 - refine_margin && gate.map_or(true, |gt| best_ll[i] >= best_ll[0] - gt)).collect() };
        let sides_of = |e: usize| -> (&[f64], &[f64], &[f64], &[f64]) {
            if e == 0 { (da, la, db, lb) } else { let i = vis.iter().position(|x| x.score && x.e == e).unwrap(); let (far, lfar) = part(vis[i].far); (&near[i * sz..(i + 1) * sz], &lnear[i * m..(i + 1) * m], far, lfar) }
        };
        let mut nr_il = vec![0.0f64; 2 * m];                                            // split near side -> interleaved for the local optimisation
        for &i in &top {
            let (nr, lnr, fr_, lfr) = sides_of(i); let mut c = 0.0; for s in 0..m { c += lnr[s] + lfr[s] + lunit[s] - lk; } if st_ro.wl != 1.0 { c += (st_ro.wl - 1.0) * (lnr[m - 1] + lfr[m - 1] + lunit[m - 1]); }
            let nr: &[f64] = if split && i != 0 { for s in 0..m { nr_il[s * 2] = nr[s]; nr_il[s * 2 + 1] = nr[m + s]; } &nr_il } else { nr };
            let el = elen[i]; let (ta, tb, tx, l2) = k_local_opt(nr, fr_, unit, c, el * frac, el * (1.0 - frac), best_pend[i], rates, mu, pi, m, kk, 2, 4, 1e-6, 3.0, st_ro.wl); work += 40.0 / (3.0 * nl);
            if l2 > best_ll[i] { best_ll[i] = l2; best_pend[i] = tx; fr[i] = ta / (ta + tb); elen[i] = ta + tb; }
        }
    }
    let work_ensure = 0.0;                                                               // ensure work is accounted by the caller (serial ensure before the read-only walk)
    SCRATCH.with(|c| { let mut c = c.borrow_mut(); c.0 = near; c.1 = lnear; c.2 = bu; });
    WalkOut { eu, ev: evv, ll, best_ll, best_pend, frac: fr, elen, work, work_ensure, nv: nv as i64, n_sc: ne as i64 }
}

/// Regraft scores for the subtree on s's side of (s, p) on every edge within `radius` of the prune point (plus the target edges
/// and the paths to them), with the pruned tree's partials carried along the walk. a, b: p's other two neighbours (slots).
#[allow(clippy::too_many_arguments)]
pub fn spr_walk(st: &mut State, s: usize, p: usize, a: usize, b: usize, radius: usize, targets: &[i64], pend: &[f64], rates: &[f64], mu: f64, pi: [f64; 2], frac: f64, refine_top: usize, refine_margin: f64, gate: Option<f64>, threads: usize) -> WalkOut {
    let w0 = st.work; let pl = plan_walk(st, s, p, a, b, radius, targets); ensure_plan(st, &pl); let we = st.work - w0;
    let mut o = run_walk(st, &pl, pend, rates, mu, pi, frac, refine_top, refine_margin, gate, threads); st.work += o.work; o.work = st.work - w0; o.work_ensure = we; o
}

/// K candidates at once: plan all, ensure all (serial), then run the walks in parallel over the candidates (each walk serial
/// inside), read-only on the state. Returns the per-candidate results (work = walk work) and the ensure work.
#[allow(clippy::too_many_arguments)]
pub fn spr_walk_batch(st: &mut State, cands: &[(usize, usize, usize, usize)], targets: &[Vec<i64>], radius: usize, pends: &[Vec<f64>], rates: &[f64], mu: f64, pi: [f64; 2], frac: f64, refine_top: usize, refine_margin: f64, gate: Option<f64>, threads: usize) -> (Vec<WalkOut>, f64) {
    let w0 = st.work;
    let plans: Vec<Plan> = cands.iter().zip(targets.iter()).map(|(&(s, p, a, b), tg)| plan_walk(st, s, p, a, b, radius, tg)).collect();
    for pl in &plans { ensure_plan(st, pl) }
    let we = st.work - w0; let st_ro: &State = st;
    let jobs: Vec<(&Plan, &Vec<f64>)> = plans.iter().zip(pends.iter()).collect();
    let outs: Vec<WalkOut> = if threads > 1 && jobs.len() > 1 { jobs.par_iter().map(|(pl, pd)| run_walk(st_ro, pl, pd, rates, mu, pi, frac, refine_top, refine_margin, gate, 1)).collect() } else { jobs.iter().map(|(pl, pd)| run_walk(st_ro, pl, pd, rates, mu, pi, frac, refine_top, refine_margin, gate, 1)).collect() };
    for o in &outs { st.work += o.work }
    (outs, we)
}


/// SPARSE walk (K == 1): the same candidate set as spr_walk, scored over `sites` only = `n_act` ACTIVE sites (weight 1) followed
/// by sampled INACTIVE sites (weight `w` = inactive count / sample size, an unbiased estimate of the rest). The partials the walk
/// reads are gathered into compact arrays; near partials, edge scores and the branch-length refinement all run in compact
/// space, so the kernel cost is O(|sites|) instead of O(m). Work is charged in proportion to |sites| / m.
#[allow(clippy::too_many_arguments)]
pub fn spr_walk_sparse(st: &mut State, s: usize, p: usize, a: usize, b: usize, radius: usize, targets: &[i64], pend: &[f64], rates: &[f64], mu: f64, pi: [f64; 2], frac: f64, refine_top: usize, refine_margin: f64, gate: Option<f64>, threads: usize, sites: &[i64], n_act: usize, w: f64) -> WalkOut {
    assert!(st.kk == 1 && st.wl == 1.0, "sparse walk: K == 1 and an unweighted last site only");
    let m = st.m; let gg = pend.len(); let w0 = st.work; let ms = sites.len(); let na = n_act.min(ms); let nsmp = ms - na; let r0 = rates[0];
    // ---- planning: identical to spr_walk
    let tgt: Vec<usize> = targets.iter().map(|&c| c as usize).collect();
    let mut allowed: Vec<bool> = vec![false; st.nn + 1];
    for &c in &tgt {
        let pc = st.par[c] as usize;
        for &start in &[a, b] { for &x in &[c, pc] { if x == st.nn { continue } let pth = st.path(start, x); if !pth.contains(&p) { for &v in &pth { allowed[v] = true } } } }
    }
    let in_tgt = |st: &State, u: usize, v: usize| -> bool { (st.par[v] as usize == u && tgt.contains(&v)) || (st.par[u] as usize == v && tgt.contains(&u)) };
    let mut vis: Vec<Visit> = Vec::new(); let mut n_scored = 0usize;
    for (start, other, prev0) in [(a, b, -1i64), (b, a, -2i64)] {
        let mut frontier: std::collections::VecDeque<(usize, usize, i64, f64, usize)> = std::collections::VecDeque::new();
        frontier.push_back((start, other, prev0, st.elen(other, p) + st.elen(start, p), 1));
        while let Some((u, wv, prev, tw, depth)) = frontier.pop_front() {
            if st.is_leaf(u) { continue }
            if depth > radius && !allowed[u] { continue }
            let nb: Vec<usize> = st.nbrs(u).into_iter().filter(|&x| x != wv && x != p).collect();
            for &v in &nb {
                if depth > radius && !allowed[v] { continue }
                let sib = *nb.iter().find(|&&x| x != v).unwrap();
                let score = depth <= radius || in_tgt(st, u, v);
                let e = if score { n_scored += 1; n_scored } else { 0 };
                vis.push(Visit { u, prev, tw, sib: st.dspec(u, sib), tsib: st.elen(u, sib), score, v, tuv: st.elen(u, v), far: st.dspec(u, v), e, level: depth });
                frontier.push_back((v, u, vis.len() as i64 - 1, st.elen(u, v), depth + 1));
            }
        }
    }
    let specs: Vec<(bool, usize)> = vis.iter().map(|x| x.sib).chain(vis.iter().filter(|x| x.score).map(|x| x.far)).collect();
    for sp in specs { st.ensure_spec(sp) }
    let unit_sp = st.dspec(p, s); let da_sp = st.dspec(p, a); let db_sp = st.dspec(p, b);
    st.ensure_spec(unit_sp); st.ensure_spec(da_sp); st.ensure_spec(db_sp);
    let st_ro: &State = st;
    // ---- gathers into compact site space
    let gath = |sp: (bool, usize)| -> (Vec<f64>, Vec<f64>) {
        let r = st_ro.row(sp.1); let (src, lsrc): (&[f64], &[f64]) = if sp.0 { (&st_ro.u[r], &st_ro.lu[sp.1 * m..(sp.1 + 1) * m]) } else { (&st_ro.p[r], &st_ro.ls[sp.1 * m..(sp.1 + 1) * m]) };
        let mut o = vec![0.0f64; ms * 2]; let mut lo = vec![0.0f64; ms];
        for (j, &si) in sites.iter().enumerate() { let si = si as usize; o[2 * j] = src[2 * si]; o[2 * j + 1] = src[2 * si + 1]; lo[j] = lsrc[si]; }
        (o, lo)
    };
    let (unit, lunit) = gath(unit_sp); let (da, la) = gath(da_sp); let (db, lb) = gath(db_sp);
    let mut tg = vec![0.0f64; gg * 4]; for (g, &pl) in pend.iter().enumerate() { tg[g * 4..g * 4 + 4].copy_from_slice(&trans(pl, r0, mu, pi)); }
    let mut bu_a = vec![0.0f64; gg * na.max(1) * 2]; let mut bu_s = vec![0.0f64; gg * nsmp.max(1) * 2];
    if na > 0 { k_unit_grid(&tg, &unit[..na * 2], &mut bu_a, na, 1, gg); } if nsmp > 0 { k_unit_grid(&tg, &unit[na * 2..], &mut bu_s, nsmp, 1, gg); }
    let eval2 = |near: &[f64], lnear: &[f64], far: &[f64], lfar: &[f64], tn: &[f64], tf: &[f64], o: &mut [f64]| {
        for g in 0..gg { o[g] = 0.0 }
        if na > 0 { let mut oa = vec![0.0f64; gg]; k_eval_edge(&near[..na * 2], &lnear[..na], &far[..na * 2], &lfar[..na], tn, tf, &bu_a, &lunit[..na], pi, na, 1, gg, &mut oa, 1.0); for g in 0..gg { o[g] += oa[g] } }
        if nsmp > 0 { let mut os = vec![0.0f64; gg]; k_eval_edge(&near[na * 2..], &lnear[na..], &far[na * 2..], &lfar[na..], tn, tf, &bu_s, &lunit[na..], pi, nsmp, 1, gg, &mut os, 1.0); for g in 0..gg { o[g] += w * os[g] } }
    };
    let nv = vis.len(); let ne = n_scored + 1; let sz = ms * 2;
    let mut near = vec![0.0f64; nv.max(1) * sz]; let mut lnear = vec![0.0f64; nv.max(1) * ms];
    let mut ll = vec![0.0f64; ne * gg]; let mut elen = vec![0.0f64; ne]; let mut eu = vec![0i64; ne]; let mut evv = vec![0i64; ne];
    let tab = st_ro.elen(a, p) + st_ro.elen(b, p); elen[0] = tab; eu[0] = a as i64; evv[0] = b as i64;
    { let tn = trans(tab * frac, r0, mu, pi); let tf = trans(tab * (1.0 - frac), r0, mu, pi); eval2(&da, &la, &db, &lb, &tn, &tf, &mut ll[0..gg]); }
    for x in vis.iter() { if x.score { elen[x.e] = x.tuv; eu[x.e] = x.u as i64; evv[x.e] = x.v as i64; } }
    let max_level = vis.iter().map(|x| x.level).max().unwrap_or(0);
    let near_p = SPtr(near.as_mut_ptr()); let lnear_p = SPtr(lnear.as_mut_ptr()); let ll_p = SPtr(ll.as_mut_ptr());
    let do_visit = |i: usize| {
        let x = &vis[i];
        let (prev, lprev): (&[f64], &[f64]) = match x.prev { -1 => (&db, &lb), -2 => (&da, &la), q => { let q = q as usize; unsafe { (std::slice::from_raw_parts(near_p.get().add(q * sz), sz), std::slice::from_raw_parts(lnear_p.get().add(q * ms), ms)) } } };
        let (dsib, lsib) = gath(x.sib); let tp = trans(x.tw, r0, mu, pi); let ts = trans(x.tsib, r0, mu, pi);
        let (out, lout) = unsafe { (std::slice::from_raw_parts_mut(near_p.get().add(i * sz), sz), std::slice::from_raw_parts_mut(lnear_p.get().add(i * ms), ms)) };
        k_near_step(prev, lprev, &tp, &dsib, &lsib, &ts, out, lout, ms, 1);
        if x.score {
            let (far, lfar) = gath(x.far); let tn = trans(x.tuv * frac, r0, mu, pi); let tf = trans(x.tuv * (1.0 - frac), r0, mu, pi);
            let o = unsafe { std::slice::from_raw_parts_mut(ll_p.get().add(x.e * gg), gg) }; eval2(out, lout, &far, &lfar, &tn, &tf, o);
        }
    };
    for level in 1..=max_level {
        let ids: Vec<usize> = (0..nv).filter(|&i| vis[i].level == level).collect();
        if threads > 1 && ids.len() > 1 { ids.par_iter().for_each(|&i| do_visit(i)) } else { for &i in &ids { do_visit(i) } }
    }
    let n_sc = ne as f64; let nl = st_ro.n_live.max(1) as f64; let scale = ms as f64 / m.max(1) as f64;
    let mut work = ((nv as f64) * 2.0 / (3.0 * nl) + n_sc * (gg as f64 + 1.0) / (3.0 * nl)) * scale;
    let mut best_ll = vec![0.0f64; ne]; let mut best_pend = vec![0.0f64; ne]; let mut fr = vec![frac; ne];
    for e in 0..ne { let row = &ll[e * gg..(e + 1) * gg]; let (mut bi, mut bv) = (0usize, f64::NEG_INFINITY); for (g, &x) in row.iter().enumerate() { if x > bv { bv = x; bi = g } } best_ll[e] = bv; best_pend[e] = pend[bi]; }
    if refine_top > 0 {
        let mut order: Vec<usize> = (0..ne).collect(); order.sort_by(|&i, &j| best_ll[j].partial_cmp(&best_ll[i]).unwrap_or(std::cmp::Ordering::Equal));
        if gate.is_some() { order.retain(|&i| i != 0) }
        let top: Vec<usize> = order.iter().cloned().take(refine_top).collect();
        let top: Vec<usize> = if top.is_empty() { top } else { let t0 = best_ll[top[0]]; top.into_iter().filter(|&i| best_ll[i] >= t0 - refine_margin && gate.map_or(true, |gt| best_ll[i] >= best_ll[0] - gt)).collect() };
        let wt: Vec<f64> = (0..ms).map(|j| if j < na { 1.0 } else { w }).collect();
        for &i in &top {
            let (nr, lnr, fr_, lfr): (&[f64], &[f64], Vec<f64>, Vec<f64>) = if i == 0 { (&da, &la, db.clone(), lb.clone()) } else { let k = vis.iter().position(|x| x.score && x.e == i).unwrap(); let (far, lfar) = gath(vis[k].far); (&near[k * sz..(k + 1) * sz], &lnear[k * ms..(k + 1) * ms], far, lfar) };
            let mut c = 0.0; for j in 0..ms { c += wt[j] * (lnr[j] + lfr[j] + lunit[j]); }
            let el = elen[i]; let (ta, tb, tx, l2) = local_opt_k1_w(nr, &fr_, &unit, c, el * frac, el * (1.0 - frac), best_pend[i], mu * r0, pi, ms, &wt, 2, 4, 1e-6, 3.0); work += 40.0 / (3.0 * nl) * scale;
            if l2 > best_ll[i] { best_ll[i] = l2; best_pend[i] = tx; fr[i] = ta / (ta + tb); elen[i] = ta + tb; }
        }
    }
    let work_ensure = st.work - w0;
    st.work += work;
    WalkOut { eu, ev: evv, ll, best_ll, best_pend, frac: fr, elen, work: st.work - w0, work_ensure, nv: nv as i64, n_sc: ne as i64 }
}
