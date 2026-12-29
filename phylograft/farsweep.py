"""Far sweep (docs/design/parallel_track.md, idea 39): a whole-tree placement screen for every cell, from the mutations mapped
on the current tree, followed by exact scoring of the few screened edges.

The radius-limited SPR rounds and the jump targets look near a cell's current place and near its nearest neighbours in the
distance metric. A cell whose right place is far from both is never tested. The screen tests every cell against every edge at
the cost of two likelihood passes:

  1. one full partials pass gives, per site and edge, the posterior share of the site's state change on that edge;
  2. every site is mapped to edges ('hard': its one edge when the share is over 0.5; 'soft': every edge with share over 0.05);
  3. a cell's screen score on an edge is the sum, over the sites mapped on the path from the root to that edge, of the cell's
     own log-odds for carrying the changed state (a running sum down the tree, one sparse product per block of cells);
  4. per cell, the best `nc` edges per map become SPR targets, and one exact spr_local call decides.

Opt-in (LikGame(far_sweeps=1)); off in every pinned method. Measured on finished v4.2 / v4.3 trees it gains likelihood and
supported clades on 12 of 12 replicates at 5k and 10k cells and on the 50k tree, at about 90 to 130 passes; on a tree started
from the true topology it loses a little, as every stage of the search does."""
import time, numpy as np, scipy.sparse as sp
from .lik import Lik, edge_key


_SCR = {}


def _screen_block(c0):
    """One block of cells of the screen: (cells, their candidate node pairs, their hard-screen values). Reads _SCR (set before the fork)."""
    G = _SCR; M = G["M"]; levels = G["levels"]; par = G["par"]; kids = G["kids"]; pk = G["pk"]; inv = G["inv"]; root = G["root"]; nc = G["nc"]; maps = G["maps"]
    cs = np.arange(c0, min(G["n"], c0 + G["block"])); own = G["ksl"][cs]; pown = par[own]; ar = np.arange(len(cs)); lp = G["lp"]; out = [[] for _ in cs]; val = np.zeros(len(cs))
    W = (np.log(np.asarray(lp[cs][:, :, 1], np.float64) + 1e-300) - np.log(np.asarray(lp[cs][:, :, 0], np.float64) + 1e-300)).astype(np.float32)
    for nm in maps:
        Dl = np.asarray(M[nm].dot(W.T)); cum = np.zeros_like(Dl)                                      # (slots, cells)
        for lv in levels: cum[lv] = cum[par[lv]] + Dl[lv]
        S = np.full(Dl.shape, -np.inf, np.float32); S[kids] = cum[pk] + 0.5 * Dl[kids]; S[own, ar] = -np.inf; orig = cum[pown, ar]
        for q_ in range(len(cs)):
            p = int(pown[q_]); col = S[:, q_]; col[kids[pk == p]] = -np.inf                           # not its own edge, its sibling's or its parent's
            if p != root: col[p] = -np.inf
            top = np.argpartition(-col, nc)[:nc]; top = top[np.argsort(-col[top])]
            out[q_].extend((int(inv[c]), int(inv[par[c]])) for c in top.tolist() if np.isfinite(col[c]))
            if nm == maps[0]: val[q_] = float(col[top[0]] - orig[q_])
    return cs.tolist(), out, val


def _map_chunk(i):
    """One chunk of edges of the mapping: per site its best share on these edges (share, edge, sign) and the (site, edge, signed share) triples over 0.05. Reads _SCR."""
    G = _SCR; P = G["P"]; U = G["U"]; pi = G["pi"]; m = G["m"]; v = G["kids"][i:i + 512]; ex = np.exp(-G["a"] * G["t"][v])[:, None]
    p0 = P[v, :, 0, 0].astype(np.float64); p1 = P[v, :, 0, 1].astype(np.float64); u0 = U[v, :, 0, 0].astype(np.float64); u1 = U[v, :, 0, 1].astype(np.float64)
    pb = pi[0] * p0 + pi[1] * p1
    Lt = pi[0] * u0 * (pb + (p0 - pb) * ex) + pi[1] * u1 * (pb + (p1 - pb) * ex) + 1e-300
    q01 = pi[0] * u0 * pi[1] * (1 - ex) * p1 / Lt; q10 = pi[1] * u1 * pi[0] * (1 - ex) * p0 / Lt
    q = np.maximum(q01, q10); sg = np.where(q01 >= q10, 1.0, -1.0); j = q.argmax(0); ar = np.arange(m); ii, jj = np.nonzero(q > 0.05)
    return q[j, ar], v[j], sg[j, ar], jj, v[ii], (q * sg)[ii, jj]


def far_candidates(lik, bt, nc=4, maps=("hard", "soft"), block=256, workers=1):
    """({cell: [(u, v) node pairs]}, hard-screen value per cell, info) from one full partials pass on bt.
    workers > 1: the blocks of cells are screened in forked workers; the result is the same."""
    t0 = time.time(); A, P, ls, U, lu = lik.partials(bt); del ls, lu
    kids = np.asarray(A.kids); par = np.asarray(A.par); root = int(A.root); NS = len(par); n, m = lik.n, lik.m
    a = lik.mu * lik.rates[0]; pi = lik.pi
    bq = np.zeros(m); be = np.full(m, -1, np.int64); bsg = np.zeros(m); sr, sc, sv = [], [], []; tp = time.time(); idx = list(range(0, len(kids), 512)); Wm = max(1, min(int(workers), len(idx)))
    _SCR.update(kids=kids, P=P, U=U, pi=pi, m=m, a=a, t=A.t)                                           # posterior share of each site's change on each edge, per chunk of edges
    try:
        if Wm > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(Wm) as pool: mres = pool.map(_map_chunk, idx, chunksize=1)
        else: mres = [_map_chunk(i) for i in idx]
    finally: _SCR.clear()
    for qm, e, sg_, jj, vv, sx in mres:                                                               # reduced in chunk order: the first edge keeps a tie, as in the serial loop
        up = qm > bq; bq[up] = qm[up]; be[up] = e[up]; bsg[up] = sg_[up]; sr.append(jj); sc.append(vv); sv.append(sx)
    del mres
    del P, U; hard = bq > 0.5
    M = dict(hard=sp.csr_matrix((bsg[hard], (be[hard], np.nonzero(hard)[0])), shape=(NS, m)).astype(np.float32),
             soft=sp.csr_matrix((np.concatenate(sv), (np.concatenate(sc), np.concatenate(sr))), shape=(NS, m)).astype(np.float32))
    inv = A.inv; slot = {int(inv[k]): int(k) for k in ([root] + kids.tolist())}; depth = np.zeros(NS, np.int64)
    for v in A.pre: depth[v] = depth[par[v]] + 1
    levels = [kids[depth[kids] == d] for d in range(1, int(depth[kids].max()) + 1)]
    val = np.zeros(n); ksl = np.array([slot[x] for x in range(n)]); t1 = time.time(); starts = list(range(0, n, block)); W = max(1, min(int(workers), len(starts)))
    _SCR.update(M=M, levels=levels, par=par, kids=kids, pk=par[kids], ksl=ksl, inv=inv, root=root, lp=lik.leafP, nc=nc, maps=maps, n=n, block=block)
    try:
        if W > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(W) as pool: res = pool.map(_screen_block, starts, chunksize=1)
        else: res = [_screen_block(c0) for c0 in starts]
    finally: _SCR.clear()
    cand = {}
    for cs, cl, v in res:
        val[cs] = v
        for x, c in zip(cs, cl): cand[x] = c
    return cand, val, dict(mapped=int(hard.sum()), soft=int(M["soft"].nnz), depth=len(levels), sec=round(time.time() - t0, 1), sec_map=round(t1 - t0, 1), sec_part=round(tp - t0, 1), workers=W)


def _targets(adj, cand, x):
    """(parent of cell x, the edges around x's screened edges that still exist, minus the edges at its own place)."""
    p = next(iter(adj[x])); targets = set()
    for (u, v) in cand.get(x, ()):
        if u in adj and v in adj[u]:
            for a_ in (u, v): targets |= {edge_key(a_, w) for w in adj[a_]}
    return p, targets - ({edge_key(x, p)} | {edge_key(p, w) for w in adj[p]})


def _far_eval_chunk(chunk):
    """Forked worker: exact gain of each (cell, parent, targets) against the frozen tree in likenv._BATCH; returns ([(cell, gain)], work)."""
    from . import likenv as _le
    B = _le._BATCH; L = B["lik"]; w0 = L.work; out = []
    for x, p, targets in chunk:
        try: r = L.spr_local(B["bt"], x, p, B["radius"], B["state"], targets=targets); out.append((x, float(r["best_ll"].max() - B["cur_ll"])))
        except Exception: continue
    return out, L.work - w0


def far_sweep(game, nc=4, tol=0.5, radius=1, maps=("hard", "soft"), log=None, par=0):
    """One sweep on the game's tree: every cell, in decreasing order of screen value, gets one exact spr_local call on the edges
    within `radius` of its place plus the edges around its screened edges; a move is taken when it gains more than `tol`.
    Returns a record; the caller owns the bookkeeping that follows a stage (length rounds, cleared caches)."""
    lik = game.lik; bt = game.bt; t0 = time.time(); w0 = lik.work; ll0 = game.ll
    with game._scratch(): cand, val, info = far_candidates(lik, bt, nc, maps, workers=game.region_workers if par else 1)                         # PHYLO_LEAN=1: the full pass is computed in the lazy state's arrays
    lik.work += 2                                                                                     # the screen: about two passes of arithmetic beyond the partials pass
    game.need_full = True; state = game._state(); adj = bt.t.adj; mv = []; tried = 0; order0 = [x for x in np.argsort(-val).tolist() if x in adj]; pre = None
    passes = int(par) if (par and game.region_workers > 1) else 0                                     # 0: the serial sweep. k >= 1: k passes of { every cell scored against the frozen tree in the forked workers; the cells over tol scored again on the live tree, in the serial order }
    for ps in range(max(1, passes)):
        order = order0
        if passes:
            tp = time.time(); jobs = [(x, p, tg) for x, (p, tg) in ((x, _targets(adj, cand, x)) for x in order0 if x in adj) if tg]; _wk = game.workers; game.workers = game.region_workers
            try: res = game._batch_map(_far_eval_chunk, jobs, state, radius=radius) if jobs else []
            finally: game.workers = _wk
            keep = {x for x, g in res if g > tol}; order = [x for x in order0 if x in keep]; pre = (pre or []) + [dict(scored=len(res), over_tol=len(order), sec=round(time.time() - tp, 1), moved_before=len(mv))]; state = game._state()
            if not order: break
        for x in order:
            if x not in adj: continue
            p, targets = _targets(adj, cand, x)
            if not targets: continue
            r = lik.spr_local(bt, x, p, radius, state, targets=targets); i = int(r["best_ll"].argmax()); g = float(r["best_ll"][i] - game.ll); tried += 1
            if g > tol:
                ab_ = [y for y in adj[p] if y != x]; uv_ = list(r["edges"][i]); far = edge_key(*uv_) in targets
                Lik.apply_spr(bt, x, p, r, i); game.pending_moves.append(("spr", x, p, ab_[0], ab_[1], uv_[0], uv_[1]))
                game.ll = game._ll_after(r, i, g); state = game._state(); mv.append((int(x), round(g, 3), bool(far), round(float(val[x]), 2)))
            if log is not None and tried % 1000 == 0: print(f"  far sweep: {tried} cells tried, {len(mv)} moved, gain {game.ll - ll0:+.1f}, sec {time.time() - t0:.0f}", file=log, flush=True)
    game.need_full = True; ll1 = game._ll_now(); game.ll = ll1
    return dict(tried=tried, moves=mv, ll0=float(ll0), ll1=float(ll1), work=float(lik.work - w0), sec=round(time.time() - t0, 1), screen=info, par=pre)
