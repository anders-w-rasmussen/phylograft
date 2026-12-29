"""Big-subtree stage: long-range moves of large subtrees (idea 49, docs/design/parallel_track.md).

The rounds look spr_radius edges from the prune point, and their far targets are the edges next to the nearest cells of a few sampled cells, which are leaf
edges. Nothing else offers a subtree of hundreds or thousands of cells an internal edge far away, so a block that sits in the wrong place, or a clade that
is attached by the wrong one of its edges, stays: every step on the way costs likelihood and only the last one pays.

The stage. A candidate is a directed edge (s, p) with at least T cells on both sides; the subtree on s's side is pruned at p. Its targets are the edges of
the rest of the tree within D edges of p whose far side (seen from p) holds at least T cells: the walk from p stops at an edge with a small far side, so
the targets are one connected piece of the tree's skeleton. Each candidate gets one exact spr_local call with these targets. A round scores every candidate,
then takes the improving ones best gain first, each scored again on the current tree before it is applied. Rounds repeat while one moves, up to `rounds`.

Opt-in (LikGame(big_at="end") or "build,end"); off in every pinned method. Truth-free. Cost on finished trees: about 55 to 110 full passes at 5k and 10k cells.
big_par=1: the scoring pass of each round runs in the forked region workers against the frozen tree; the moves and the order they are taken in are the same."""
import time
from collections import deque
from .lik import Lik, edge_key


def sizes(adj):
    """(root, par, below): cell counts below every node from one traversal rooted at an internal node."""
    root = next(v for v in sorted(adj) if len(adj[v]) > 1); par = {root: None}; order = [root]; h = 0
    while h < len(order):
        v = order[h]; h += 1
        for w in adj[v]:
            if w not in par: par[w] = v; order.append(w)
    below = {}
    for v in reversed(order): below[v] = 1 if len(adj[v]) == 1 else sum(below[w] for w in adj[v] if par[w] == v)
    return root, par, below


def side(par, below, n, u, v):
    """Cells on u's side of the edge (u, v)."""
    return below[u] if par[u] == v else n - below[v]


def candidates(adj, T):
    """([(s, p, cells on s's side)], (root, par, below, n)): both directions of every edge with at least T cells on both sides, largest smaller side first."""
    root, par, below = sizes(adj); n = below[root]; out = []
    for v in adj:
        p = par[v]
        if p is None or below[v] < T or n - below[v] < T: continue
        if len(adj[p]) > 1: out.append((v, p, below[v]))
        if len(adj[v]) > 1: out.append((p, v, n - below[v]))
    out.sort(key=lambda c: (-min(c[2], n - c[2]), c[0], c[1])); return out, (root, par, below, n)


def targets(adj, info, s, p, T, D):
    """[((x, w), distance)]: edges within D of p, w the far end, with at least T cells behind w. Distance 1, the two edges that merge when p goes, is left out."""
    root, par, below, n = info; out = []; dq = deque((x, p, 1) for x in adj[p] if x != s)
    while dq:
        w, x, d = dq.popleft()
        if side(par, below, n, w, x) < T: continue
        if d > 1: out.append(((x, w), d))
        if d < D: dq.extend((y, w, d + 1) for y in adj[w] if y != x)
    return out


def _big_eval_chunk(chunk):
    """Forked worker: the scoring pass for a chunk of candidates (index, s, p, cells) against the frozen tree in likenv._BATCH; returns ([(index, gain, s, p, cells, distance, targets)], work)."""
    from . import likenv as _le
    B = _le._BATCH; L = B["lik"]; bt = B["bt"]; adj = bt.t.adj; w0 = L.work; out = []
    for j, s, p, ns in chunk:
        tg = targets(adj, B["big_info"], s, p, B["big_T"], B["big_D"])
        if not tg: continue
        dist = {edge_key(x, w): d for (x, w), d in tg}; r = L.spr_local(bt, s, p, 1, B["state"], targets=set(dist)); i = int(r["best_ll"].argmax())
        out.append((j, float(r["best_ll"][i] - B["cur_ll"]), s, p, int(ns), int(dist.get(edge_key(*r["edges"][i]), 1)), len(tg)))
    return out, L.work - w0


def big_stage(game, T=50, D=30, tol=0.5, rounds=3, log=None, par=0):
    """Run the stage on game.bt in place. Returns dict(moves=[(cells pruned, edges moved, gain, round)], top=[best gains scored], tried, targets, ll0, ll1, work, sec, rounds)."""
    lik = game.lik; bt = game.bt; adj = bt.t.adj; t0 = time.time(); w0 = lik.work; ll0 = game.ll; game.need_full = True; state = game._state(); mv = []; top = []; tried = 0; nt = 0; rd = 0

    def score(s, p, info, state):
        tg = targets(adj, info, s, p, T, D)
        if not tg: return None
        dist = {edge_key(x, w): d for (x, w), d in tg}; r = lik.spr_local(bt, s, p, 1, state, targets=set(dist)); i = int(r["best_ll"].argmax()); uv = list(r["edges"][i])
        return float(r["best_ll"][i] - game.ll), dist.get(edge_key(*uv), 1), r, i, uv, len(tg)

    for rd in range(int(rounds)):
        cands, info = candidates(adj, T); m0 = len(mv); sc = []
        if par and game.region_workers > 1 and len(cands) > 64:                                          # the scoring pass in the forked workers: every candidate against the same frozen tree, as below
            jobs = [(j, s, p, ns) for j, (s, p, ns) in enumerate(cands) if len(adj[p]) >= 3]; _wk = game.workers; game.workers = game.region_workers
            try: res = game._batch_map(_big_eval_chunk, jobs, state, big_info=info, big_T=T, big_D=D)
            finally: game.workers = _wk
            res.sort(); tried += len(res); nt += sum(o[6] for o in res); sc = [(o[1], o[2], o[3], o[4], o[5]) for o in res if o[1] > tol]; state = game._state()
        else:
            for s, p, ns in cands:
                if len(adj[p]) < 3: continue
                o = score(s, p, info, state)
                if o is None: continue
                tried += 1; nt += o[5]
                if o[0] > tol: sc.append((o[0], s, p, int(ns), int(o[1])))
        sc.sort(key=lambda x: -x[0]); top.extend((rd, n_, d_, round(g_, 2)) for g_, _, _, n_, d_ in sc[:10])
        if log: print(f"  big stage round {rd}: {len(cands)} candidates scored, {len(sc)} above the tolerance, best {[round(x[0], 1) for x in sc[:5]]}, sec {time.time() - t0:.0f}", file=log, flush=True)
        for g0, s, p, _, _ in sc:
            if s not in adj or p not in adj[s] or len(adj[p]) < 3: continue
            if len(mv) > m0: info = sizes(adj) + (info[3],)
            ns = side(info[1], info[2], info[3], s, p)
            if min(ns, info[3] - ns) < T: continue
            o = score(s, p, info, state)
            if o is None: continue
            g, d, r, i, uv, k = o; tried += 1; nt += k
            if g > tol:
                ab = [y for y in adj[p] if y != s]; Lik.apply_spr(bt, s, p, r, i); game.pending_moves.append(("spr", s, p, ab[0], ab[1], uv[0], uv[1])); game.ll = game._ll_after(r, i, g); state = game._state()
                mv.append((int(ns), int(d), round(g, 2), rd))
                if log: print(f"  big move: round {rd}, {ns} cells pruned, {d} edges away, gain {g:+.2f} (scored {g0:+.2f}), total {game.ll - ll0:+.1f}, sec {time.time() - t0:.0f}", file=log, flush=True)
        if len(mv) == m0: break
    game.need_full = True; ll1 = game._ll_now(); game.ll = ll1
    return dict(moves=mv, top=top, tried=tried, targets=nt, ll0=float(ll0), ll1=float(ll1), work=float(lik.work - w0), sec=round(time.time() - t0, 1), rounds=rd + 1, T=int(T), D=int(D), par=int(bool(par and game.region_workers > 1)))
