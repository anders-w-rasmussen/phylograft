"""Parallel tree BUILDERS (prototype, branch rpar). The cells are clustered on the cell embedding; every cluster's subtree is
built by an independent LikGame in a forked worker (placement build, fit, re-placement, SPR to convergence on its own cells);
the subtrees are then JOINED on the parent: clusters in size order, each attached as a unit (its partial at the midpoint
region of its own tree) by maximum-likelihood placement on every edge of the growing tree; the full-tree schedule
(REPLACE / REFIT / SPR / BACKBONE ...) continues from the joined tree. Work is charged in parent full-pass units."""
import numpy as np, time, os
from .tree import UTree
from .lik import BLTree, edge_key

_BUILD = {}   # the parent game for the forked builders (copy-on-write)


_SPLIT = {}   # diagnostics of the last cluster_cells call(s): how often the balance step fell back to a median split


def cluster_cells(Z, k, min_size=16, seed=0, iters=25):
    """Spherical k-means (k-means++ start) on the L2-normalised embedding rows; clusters below min_size are dissolved into the
    nearest other centroids. Returns a list of index arrays."""
    rng = np.random.default_rng(seed); n = Z.shape[0]; Z = np.asarray(Z, np.float64); Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    k = int(max(1, min(k, n // max(min_size, 1))))
    c = [int(rng.integers(n))]
    for _ in range(1, k):
        d = np.maximum(np.min(1.0 - Z @ Z[c].T, axis=1), 0.0); s = d.sum(); c.append(int(rng.choice(n, p=d / s)) if s > 0 else int(rng.integers(n)))
    C = Z[c].copy(); lab = np.argmax(Z @ C.T, axis=1)
    for _ in range(iters):
        for j in range(k):
            if (lab == j).any(): v = Z[lab == j].mean(0); C[j] = v / (np.linalg.norm(v) + 1e-9)
        new = np.argmax(Z @ C.T, axis=1)
        if (new == lab).all(): break
        lab = new
    while True:
        sizes = np.bincount(lab, minlength=k); small = [j for j in range(k) if 0 < sizes[j] < min_size]
        if not small or (sizes > 0).sum() <= 1: break
        j = small[0]; others = [o for o in range(k) if o != j and sizes[o] > 0]
        for i in np.where(lab == j)[0]: lab[i] = others[int(np.argmax(Z[i] @ C[others].T))]
    groups = [np.where(lab == j)[0] for j in range(k) if (lab == j).any()]
    # balance: a cluster above max_size (default 1.5 x the target n/k) is split by spherical 2-means, recursively, so no single
    # builder sets the wall of the whole build (10k: one 1,481-cell cluster took 651 s while the mean builder took 291 s)
    target = n / max(1, k); max_size = int(max(2 * min_size, 1.5 * target)); out = []; todo = list(groups)
    while todo:
        g = todo.pop()
        if len(g) <= max_size or len(g) < 2 * min_size: out.append(g); continue
        Zg = Z[g]; c0, c1 = Zg[0], Zg[int(np.argmin(Zg @ Zg[0]))]
        for _ in range(15):
            lab2 = (Zg @ c1 > Zg @ c0); 
            if lab2.all() or (~lab2).all(): break
            c0 = Zg[~lab2].mean(0); c0 /= np.linalg.norm(c0) + 1e-9; c1 = Zg[lab2].mean(0); c1 /= np.linalg.norm(c1) + 1e-9
        if lab2.all() or (~lab2).all() or lab2.sum() < min_size or (~lab2).sum() < min_size:
            # 2-means peeled off a handful of outliers (or nothing): without a fallback the cluster stays above the cap and its
            # builder sets the wall of the build (100k dry run: 6,937 cells against a cap of 4,687). Halve it along the last
            # centroid axis instead; PHYLO_SPLIT_FALLBACK=0 restores the old behaviour.
            if os.environ.get("PHYLO_SPLIT_FALLBACK", "1") == "0": out.append(g); continue
            o = np.argsort(Zg @ (c1 - c0), kind="stable"); lab2 = np.zeros(len(g), bool); lab2[o[len(g) // 2:]] = True; _SPLIT["fallback"] = _SPLIT.get("fallback", 0) + 1
        todo.append(g[~lab2]); todo.append(g[lab2])
    return sorted(out, key=len, reverse=True)


def _builder_init():
    try:
        import numba; numba.set_num_threads(1)
    except Exception: pass
    try:
        from .lik import _CORE
        if _CORE is not None: _CORE.set_threads(1)
    except Exception: pass


def _builder_run(job):
    """One builder: a LikGame on the cluster's cells (its own fit), run through `kind` to convergence. Returns the subtree with
    leaves as GLOBAL cell ids and internal nodes as negative placeholders, the fitted model, and the work in its own pass units."""
    cells, seed, kind = job; g0 = _BUILD["game"]; ds = g0.ds; t0 = time.time()
    from .likenv import LikGame, schedule_policy
    sub = dict(ref=ds["ref"][cells], alt=ds["alt"][cells], cell_names=[ds["cell_names"][i] for i in cells] if "cell_names" in ds else [str(i) for i in cells])
    if "gl" in ds: sub["gl"] = ds["gl"][cells]
    kw = dict(g0._init_kwargs, n=len(cells), seed=int(seed), pool=None, pool_dir=None, insertion="fps", split=g0.split, builders=0, region_workers=0, backbone_max=0, merge_max=0, sketch_frac=0.0, engine_threads=0, spr_batch_k=0, far_sweeps=0, big_at="")   # a forked builder must never build a rayon pool (engine_threads) -> deadlock
    g = LikGame(**kw); obs = g.reset(ds=sub, beta=g0.beta); pol = schedule_policy(kind); done = False
    while not done: obs, r, done, info = g.step(pol(obs, g.legal(), g))
    t = g.bt.t; k = len(cells)
    def gid(x): return int(cells[x]) if x < k else -(int(x) + 1)
    adj = {gid(v): tuple(gid(w) for w in nb) for v, nb in t.adj.items()}
    bl = {(gid(a), gid(b)): float(g.bt.bl[edge_key(a, b)]) for a, b in t.edges()}
    return dict(cells=[int(x) for x in cells], adj=adj, bl=bl, eps=float(g.lik.eps), ado=[float(x) for x in np.asarray(g.lik.ado).ravel()], rho=float(getattr(g.lik, "rho", 0.0)), amp=float(getattr(g.lik, "amp", 0.0)),
                work=float(g.lik.work), ll=float(g.ll), steps=int(g.steps), sec=round(time.time() - t0, 1), hist=[h[0] for h in g.hist])


def _materialise(res, counter):
    """BLTree of a builder result with fresh internal node ids drawn from counter[0]."""
    mp = {}
    def nid(x):
        if x >= 0: return x
        if x not in mp: mp[x] = counter[0]; counter[0] += 1
        return mp[x]
    tu = UTree(); tu.adj = {nid(v): set(nid(w) for w in nb) for v, nb in res["adj"].items()}; tu._next = counter[0]
    return BLTree(tu, {edge_key(nid(a), nid(b)): L for (a, b), L in res["bl"].items()})


def midpoint_edges(bt, radius=2):
    """Edges within `radius` nodes of the midpoint edge of the tree's branch-length diameter (candidate root edges of a unit)."""
    t = bt.t; leaves = t.leaves()
    if len(t.adj) <= 2: return t.edges()
    def far(src):
        dist = {src: 0.0}; st = [src]
        while st:
            v = st.pop()
            for w in t.adj[v]:
                if w not in dist: dist[w] = dist[v] + bt.length(v, w); st.append(w)
        return dist
    d0 = far(leaves[0]); a = max(d0, key=d0.get); da = far(a); b = max(da, key=da.get)
    par = {a: None}; st = [a]
    while st:
        v = st.pop()
        for w in t.adj[v]:
            if w not in par: par[w] = v; st.append(w)
    path = [b]
    while path[-1] != a: path.append(par[path[-1]])
    half = da[b] / 2.0; acc = 0.0; mid = (path[-2], path[-1])
    for i in range(len(path) - 1):
        L = bt.length(path[i], path[i + 1])
        if acc + L >= half: mid = (path[i], path[i + 1]); break
        acc += L
    nodes = set(mid); frontier = set(mid)
    for _ in range(radius): frontier = {w for v in frontier for w in t.adj[v]} - nodes; nodes |= frontier
    return [(u, v) for u in nodes for v in t.adj[u] if u < v and v in nodes] or [mid]


def unit_partial(lik, bt, state, u, v):
    """Partial of the whole tree bt seen from a new node at the midpoint of its edge (u, v): (part (m,K,2), logscale (m,))."""
    from .lik import k_near_step
    Du, lu = lik.dpart(state, v, u); Dv, lv = lik.dpart(state, u, v); L = bt.length(u, v); T = lik._T(np.array([L * 0.5]))[0]
    Du = np.ascontiguousarray(Du); Dv = np.ascontiguousarray(Dv); out = np.empty_like(Du); lout = np.empty(Du.shape[0])
    k_near_step(Du, np.ascontiguousarray(lu), T, Dv, np.ascontiguousarray(lv), T, out, lout); return out, lout


def join_unit(bt, bt_c, e_c, r, i):
    """Graft tree bt_c (disjoint node ids) into bt: a new node w splits bt_c's edge e_c, a new node w2 splits bt's edge
    r['edges'][i] (lengths from the placement result), and (w, w2) is the new connecting edge."""
    t = bt.t; (u, v) = e_c; a, b = r["edges"][i]; pend = float(r["best_pend"][i]); fr = float(r["frac"][i]); el = float(r["elen"][i])
    for x, nb in bt_c.t.adj.items(): t.adj[x] = set(nb)
    bt.bl.update(bt_c.bl); t._next = max(t._next, bt_c.t._next)
    w = t._next; t._next += 1; L = bt.bl.pop(edge_key(u, v)); t.adj[u].discard(v); t.adj[v].discard(u); t._add_edge(u, w); t._add_edge(v, w); bt.bl[edge_key(u, w)] = L / 2; bt.bl[edge_key(v, w)] = L / 2
    w2 = t._next; t._next += 1; bt.bl.pop(edge_key(a, b)); t.adj[a].discard(b); t.adj[b].discard(a); t._add_edge(a, w2); t._add_edge(b, w2); bt.bl[edge_key(a, w2)] = el * fr; bt.bl[edge_key(b, w2)] = el * (1 - fr)
    t._add_edge(w, w2); bt.bl[edge_key(w, w2)] = max(pend, 1e-4)
    return w, w2


def block_edges(bt, lab, n, K):
    """Edges of bt that cut no cluster and have at least one whole cluster on each side (lab: cluster index per cell, K
    clusters). Returns [(s, p, cells on s's side)] with s the side holding fewer cells, largest blocks first."""
    t = bt.t; adj = t.adj; start = next(v for v in adj if len(adj[v]) > 1); par = {start: None}; order = []; st = [start]
    while st:
        v = st.pop(); order.append(v)
        for w in adj[v]:
            if w not in par: par[w] = v; st.append(w)
    sz = np.bincount(lab[lab >= 0], minlength=K); tot = int(sz.sum()); cnt = {}; out = []
    for v in reversed(order):
        if len(adj[v]) == 1: c = np.zeros(K, np.int64); c[lab[v]] = 1
        else:
            c = np.zeros(K, np.int64)
            for w in adj[v]:
                if w != par[v]: c += cnt.pop(w)
        cnt[v] = c
        if par[v] is None: continue
        b = int(c.sum())
        if 0 < b < tot and bool(((c == 0) | (c == sz)).all()): out.append((v, par[v], b) if 2 * b <= tot else (par[v], v, tot - b))
    out.sort(key=lambda x: (-x[2], x[0], x[1])); return out


_JOIN = {}   # lik + trees for the forked pair-join workers


def _join_pair_run(job):
    """Join trees i and j (indices into _JOIN['trees']): the smaller is placed as a unit on the larger by maximum likelihood
    over its midpoint-region root edges; returns the merged tree as (adj tuples, bl, next id) plus the best placement score."""
    i, j, radius = job; lik = _JOIN["lik"]; a = _JOIN["trees"][i]; b = _JOIN["trees"][j]
    if len(a.t.leaves()) < len(b.t.leaves()): a, b = b, a
    bt = BLTree(a.t.copy(), dict(a.bl)); bt_c = b; st = lik.state(bt, leaves=bt.t.leaves()); st_c = lik.state(bt_c, leaves=bt_c.t.leaves()); best = None   # own leaf rows only: a full-width state per pair and worker would touch 24 bytes per cell-site each
    for e in midpoint_edges(bt_c, radius=radius):
        part, lpart = unit_partial(lik, bt_c, st_c, *e); pr = lik.place_all(bt, part, lpart, state=st, refine_top=3); k = int(pr["best_ll"].argmax())
        if best is None or pr["best_ll"][k] > best[0]: best = (float(pr["best_ll"][k]), e, pr, k)
    join_unit(bt, bt_c, best[1], best[2], best[3])
    return ({v: tuple(nb) for v, nb in bt.t.adj.items()}, dict(bt.bl), bt.t._next, best[0], float(lik.work))


def join_all_parallel(lik, trees, cells, Z, workers, radius=2, log=None):
    """Hierarchical join: clusters are paired by embedding-centroid similarity (nearest first), every pair is joined in a
    forked worker, and the merged trees are paired again until one tree remains: log2(k) rounds instead of k - 1
    sequential placements on the ever-growing tree. Returns (tree, join log)."""
    import multiprocessing as mp
    trees = list(trees); cells = [np.asarray(c, int) for c in cells]; rounds = []
    def centroid(c): v = Z[c].mean(0); return v / (np.linalg.norm(v) + 1e-9)
    while len(trees) > 1:
        order = sorted(range(len(trees)), key=lambda i: -len(cells[i])); free = set(order); pairs = []; C = [centroid(c) for c in cells]
        for i in order:
            if i not in free: continue
            free.discard(i); cand = [j for j in free]
            if not cand: pairs.append((i, None)); break
            j = max(cand, key=lambda j: float(C[i] @ C[j])); free.discard(j); pairs.append((i, j))
        jobs = [(i, j, radius) for i, j in pairs if j is not None]
        base = max(max(t_.t.adj) for t_ in trees) + 1
        for i_, t_ in enumerate(trees): t_.t._next = base + 1000 * i_                     # disjoint id blocks: joins running in parallel must not allocate the same new node ids
        _JOIN.update(lik=lik, trees=trees); t0 = time.time()
        try:
            W = max(1, min(int(workers), len(jobs)))
            if W > 1 and len(jobs) > 1:
                with mp.get_context("fork").Pool(W, initializer=_builder_init) as pool: res = pool.map(_join_pair_run, jobs, chunksize=1)
            else: res = [_join_pair_run(jb) for jb in jobs]
        finally: _JOIN.clear()
        new_trees = []; new_cells = []
        for (i, j, _), (adj, bl, nxt, score, w) in zip(jobs, res):
            tu = UTree(); tu.adj = {v: set(nb) for v, nb in adj.items()}; tu._next = nxt; new_trees.append(BLTree(tu, bl)); new_cells.append(np.concatenate([cells[i], cells[j]]))
            lik.work += w * (len(cells[i]) + len(cells[j])) / max(1, lik.n) * 0.0   # the workers' own work is charged below as a flat estimate per join
        for i, j in pairs:
            if j is None: new_trees.append(trees[i]); new_cells.append(cells[i])
        rounds.append(dict(pairs=len(jobs), sec=round(time.time() - t0, 1), sizes=sorted((len(c) for c in new_cells), reverse=True)[:6]))
        trees, cells = new_trees, new_cells
    return trees[0], rounds


def guide_merges(Z, cells):
    """Join order for the cluster trees from a neighbour-joining tree of the clusters (distance = 1 - cosine of the embedding
    centroids): [(a, b, u)], unit a and unit b merge into unit u, units 0..K-1 the clusters, in agglomeration order.
    The pairwise scheme pairs every tree in every round (a perfect matching), which forces pairs that are not sisters whenever
    the cluster tree is unbalanced; this joins only what the guide tree joins."""
    K = len(cells); C = np.stack([np.asarray(Z[np.asarray(c, int)], np.float64).mean(0) for c in cells]); C /= (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    D = np.zeros((2 * K, 2 * K)); D[:K, :K] = 1.0 - C @ C.T; D[np.arange(K), np.arange(K)] = 0.0; act = list(range(K)); merges = []; nxt = K   # exact zero diagonal: a residue there breaks the structural ties unevenly
    while len(act) > 1:
        m = len(act); A = np.asarray(act); Dm = D[np.ix_(A, A)]
        if m > 2:                                                                           # exact ties are structural (with 4 units the two cherries tie, with 3 every pair does): among the tied, the closest pair, then the lowest index
            r = Dm.sum(1); Q = (m - 2) * Dm - r[:, None] - r[None, :]; iu = np.triu_indices(m, 1); q = Q[iu]; tie = np.flatnonzero(q <= q.min() + 1e-9 * max(1.0, abs(float(q.min()))))
            t_ = tie[np.argmin(Dm[iu][tie])]; a, b = int(iu[0][t_]), int(iu[1][t_])
        else: a, b = 0, 1
        i, j = act[a], act[b]; u = nxt; nxt += 1; merges.append((i, j, u))
        for k in act:
            if k != i and k != j: D[u, k] = D[k, u] = 0.5 * (D[i, k] + D[j, k] - D[i, j])
        act = [k for k in act if k != i and k != j] + [u]
    return merges


def _join_guided_run(job):
    """As _join_pair_run, with an optional extra root candidate for the smaller tree: the connecting edge of its own last join
    (where its two parts meet, the natural root of a merged unit when its parts are sisters). Also returns the new connecting edge."""
    i, j, radius, ri, rj = job; lik = _JOIN["lik"]; a = _JOIN["trees"][i]; b = _JOIN["trees"][j]; rb = rj
    if len(a.t.leaves()) < len(b.t.leaves()): a, b = b, a; rb = ri
    bt = BLTree(a.t.copy(), dict(a.bl)); bt_c = b; st = lik.state(bt, leaves=bt.t.leaves()); st_c = lik.state(bt_c, leaves=bt_c.t.leaves()); best = None
    cand = list(midpoint_edges(bt_c, radius=radius))
    if rb is not None and edge_key(*rb) not in {edge_key(*e) for e in cand}: cand.append((int(rb[0]), int(rb[1])))
    for e in cand:
        part, lpart = unit_partial(lik, bt_c, st_c, *e); pr = lik.place_all(bt, part, lpart, state=st, refine_top=3); k = int(pr["best_ll"].argmax())
        if best is None or pr["best_ll"][k] > best[0]: best = (float(pr["best_ll"][k]), e, pr, k)
    w, w2 = join_unit(bt, bt_c, best[1], best[2], best[3])
    return ({v: tuple(nb) for v, nb in bt.t.adj.items()}, dict(bt.bl), bt.t._next, best[0], float(lik.work), (int(w), int(w2)), bool(rb is not None and edge_key(*best[1]) == edge_key(*rb)))


def join_all_guided(lik, trees, cells, Z, workers, radius=2, root_cand=False):
    """Join the cluster trees in the order of guide_merges: every merge whose two units exist runs in a forked worker, rounds
    until one tree remains (as many rounds as the guide tree is deep). Each join is the same likelihood placement of the smaller
    tree as a unit on any edge of the larger as in the pairwise scheme. Returns (tree, join log)."""
    import multiprocessing as mp
    K = len(trees); unit = {i: (trees[i], np.asarray(cells[i], int), None) for i in range(K)}; pend = guide_merges(Z, cells); rounds = []
    while pend:
        ready = [x for x in pend if x[0] in unit and x[1] in unit]; pend = [x for x in pend if not (x[0] in unit and x[1] in unit)]
        tl = []; jobs = []; base = max(max(u_[0].t.adj) for u_ in unit.values()) + 1
        for q, (a, b, u) in enumerate(ready):
            ta, ca, ra = unit[a]; tb, cb, rb = unit[b]; ta.t._next = tb.t._next = base + 4 * q    # disjoint id blocks: a join allocates two node ids
            tl += [ta, tb]; jobs.append((2 * q, 2 * q + 1, radius, ra if root_cand else None, rb if root_cand else None))
        _JOIN.update(lik=lik, trees=tl); t0 = time.time()
        try:
            W = max(1, min(int(workers), len(jobs)))
            if W > 1:
                with mp.get_context("fork").Pool(W, initializer=_builder_init) as pool: res = pool.map(_join_guided_run, jobs, chunksize=1)
            else: res = [_join_guided_run(jb) for jb in jobs]
        finally: _JOIN.clear()
        used = 0
        for (a, b, u), (adj, bl, nxt, score, w, conn, at_root) in zip(ready, res):
            tu = UTree(); tu.adj = {v: set(nb) for v, nb in adj.items()}; tu._next = nxt; ca = unit.pop(a)[1]; cb = unit.pop(b)[1]; unit[u] = (BLTree(tu, bl), np.concatenate([ca, cb]), conn); used += int(at_root)
        rounds.append(dict(pairs=len(jobs), sec=round(time.time() - t0, 1), sizes=sorted((len(u_[1]) for u_ in unit.values()), reverse=True)[:6], root_used=used))
    (bt, _, _), = unit.values(); return bt, rounds


def build_parallel(game, workers, n_clusters=0, kind="add4_rep_refit_sprc", min_size=16, radius=2, log=None):
    """The parallel build on `game` (just reset, nothing placed): clusters -> forked builders -> ML joining. Sets game.bt,
    empties the queue, initialises the emission model from the builders' fits, charges the work; returns the log dict."""
    import multiprocessing as mp
    t0 = time.time(); lik = game.lik; n = game.n; ds = game.ds; W = int(workers); n_clusters = int(n_clusters) or 2 * W
    Z = game.ham.Z if hasattr(game.ham, "Z") else __import__("phylograft.quartet", fromlist=["emb_from_reads"]).emb_from_reads(ds["ref"], ds["alt"]).Z
    seed = int(game._init_kwargs.get("seed", 0)); _SPLIT.clear(); groups = cluster_cells(Z, n_clusters, min_size=min_size, seed=seed + 4242); n_fb = int(_SPLIT.get("fallback", 0))
    jobs = [(np.asarray(g, int), seed * 7919 + 1000 + i, kind) for i, g in enumerate(sorted(groups, key=len, reverse=True))]
    _BUILD["game"] = game; t1 = time.time(); _load = os.environ.get("PHYLO_BUILD_LOAD", ""); _dump = os.environ.get("PHYLO_BUILD_DUMP", "")
    try:
        if _load:                                                                           # experiments: the builders' results of an earlier run on the same data, seed and clustering (join variants without the build)
            import pickle
            with open(_load, "rb") as f: res = pickle.load(f)
            if sorted(tuple(sorted(r["cells"])) for r in res) != sorted(tuple(sorted(int(x) for x in j[0])) for j in jobs): raise RuntimeError("PHYLO_BUILD_LOAD: the saved builders' clusters are not this run's clusters")
        elif W > 1:
            with mp.get_context("fork").Pool(min(W, len(jobs)), initializer=_builder_init) as pool: res = pool.map(_builder_run, jobs, chunksize=1)
        else: res = [_builder_run(j) for j in jobs]
        if _dump and not _load:
            import pickle
            with open(_dump + ".tmp", "wb") as f: pickle.dump(res, f, protocol=4)
            os.replace(_dump + ".tmp", _dump)
    finally: _BUILD.clear()
    sec_build = time.time() - t1; res.sort(key=lambda r: -len(r["cells"]))
    counter = [max(2 * n + 2, game.bt.t._next if game.bt is not None else 0)]; trees = [_materialise(r, counter) for r in res]
    work = sum(r["work"] * len(r["cells"]) / n for r in res)                                # builder passes over k cells = k/n of a parent pass
    # join: largest first; each next cluster placed as a unit (candidate root edges near its midpoint) on every edge of the tree
    bt = trees[0]; bt.t._next = counter[0]; joins = []; t2 = time.time(); w0 = lik.work      # new join nodes take ids above every cluster tree's
    for t_ in trees: t_.t._next = counter[0]
    if W > 1 and len(trees) > 2 and getattr(game, "builder_join", "pairs") == "pairs":
        bt, joins = join_all_parallel(lik, trees, [r["cells"] for r in res], Z, W, radius=radius); lik.work += 10.0 * len(trees)   # ~10 placement scans per join, charged flat
        trees = [bt]
    elif W > 1 and len(trees) > 2 and getattr(game, "builder_join", "pairs") in ("guide", "guide_root"):   # opt-in: join order from a neighbour-joining tree of the cluster centroids
        bt, joins = join_all_guided(lik, trees, [r["cells"] for r in res], Z, W, radius=radius, root_cand=game.builder_join == "guide_root"); lik.work += 10.0 * len(trees)   # same flat charge as the pairwise scheme, so work totals stay comparable; wall is the measure
        trees = [bt]
    for bt_c, r in zip(trees[1:], res[1:]):
        if len(bt.t.leaves()) < 3 or len(bt_c.t.leaves()) < 2: continue
        st = lik.state(bt, leaves=bt.t.leaves()); st_c = lik.state(bt_c, leaves=bt_c.t.leaves()); best = None
        for e in midpoint_edges(bt_c, radius=radius):
            part, lpart = unit_partial(lik, bt_c, st_c, *e); pr = lik.place_all(bt, part, lpart, state=st, refine_top=3)
            i = int(pr["best_ll"].argmax())
            if best is None or pr["best_ll"][i] > best[0]: best = (float(pr["best_ll"][i]), e, pr, i)
        join_unit(bt, bt_c, best[1], best[2], best[3]); joins.append(dict(cells=len(r["cells"]), ll=round(best[0], 2), cands=len(midpoint_edges(bt_c, radius=radius))))
    sec_join = time.time() - t2; work += lik.work - w0
    got = set(bt.t.leaves()); miss = sorted(set(range(n)) - got); extra = sorted(got - set(range(n)))
    if miss or extra or len(got) != n: raise RuntimeError(f"builders: joined tree has {len(got)} leaves of {n}; missing {miss[:10]}... extra {extra[:10]}; clusters {[len(r['cells']) for r in res]}; builder leaves {[len([x for x in r['adj'] if x >= 0]) for r in res]}; joins {len(joins)}")
    # the joined tree becomes the game's tree; emission model initialised from the builders' fits (the game refits globally next)
    game.bt = bt; game.queue = []; game.graft_rest = None; game.conf.update({x: 1.0 for x in range(n)})
    game._build_groups = [np.asarray(r["cells"], np.int64) for r in res]                     # cluster membership, for the block re-join and for diagnostics
    wts = np.array([len(r["cells"]) for r in res], float); eps = float(np.average([r["eps"] for r in res], weights=wts)); ado = np.full(n, float(np.mean(np.asarray(lik.ado))))
    for r in res: ado[np.asarray(r["cells"])] = r["ado"]
    if hasattr(lik, "rho"): lik.rho = float(np.average([r["rho"] for r in res], weights=wts))
    if hasattr(lik, "amp"): lik.amp = float(np.average([r["amp"] for r in res], weights=wts))
    lik.set_emissions(eps, ado); lik.work += work
    if game.lazy: game.state = game._new_state()
    game.need_full = True; game.pending_moves = []; game.ll = game._ll_now()
    return dict(workers=W, split_fallback=n_fb, clusters=[len(r["cells"]) for r in res], builder_sec=[r["sec"] for r in res], builder_steps=[r["steps"] for r in res], builder_ll=[round(r["ll"], 1) for r in res], eps=round(eps, 5),
                sec_build=round(sec_build, 1), sec_join=round(sec_join, 1), sec=round(time.time() - t0, 1), work=round(work, 1), joins=joins, ll=round(float(game.ll), 2))
