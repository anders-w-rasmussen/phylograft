"""Hierarchical search: clades collapsed into pseudo-leaves whose emissions are their partials, so the backbone (skeleton) can
be searched exhaustively at a cost set by the number of clades, not cells. The likelihood of the skeleton equals the full
tree's exactly (a subtree's conditional likelihood at its root is precisely what a leaf emission is), so skeleton moves are
exact full-tree moves. collapse(): full tree -> (skeleton Lik, skeleton BLTree, units); expand(): searched skeleton -> full tree."""
import numpy as np
from .tree import UTree
from .lik import Lik, BLTree, edge_key
from .merge import clade_map, rooted


def shared_clades(trees, root_leaf=0, cap=40, min_size=3):
    """Maximal clades (as leaf sets, rooted at root_leaf) present in every tree, of size min_size..cap: stable units of the search."""
    maps = [clade_map(t, root_leaf)[4] for t in trees]
    shared = set(maps[0]).intersection(*[set(m) for m in maps[1:]]) if len(maps) > 1 else set(maps[0])
    cap = min(cap, len(trees[0].leaves()) - 2)                                  # the clade of everything but root_leaf (size n-1) is rooted at the traversal root (no parent edge) and is no unit: it is the whole tree
    out = []; covered = set()
    for s in sorted([s for s in shared if min_size <= len(s) <= cap], key=len, reverse=True):
        if s & covered: continue
        out.append(s); covered |= s
    return out


def collapse(lik: Lik, bt: BLTree, clades, root_leaf=0):
    """Skeleton of bt with each clade (leaf set) replaced by one pseudo-leaf. Returns (lik_s, bt_s, units) where units[i] is
    ("cell", x) or ("clade", frozenset); lik_s has fixed emissions (the cells' own, the clades' partials) and K=1."""
    assert lik.K == 1, "pseudo-leaf emissions need a single rate class"
    t = bt.t
    if root_leaf not in t.adj: root_leaf = min(t.leaves())
    root, children, parent, below, inv = clade_map(t, root_leaf)
    A, P, ls, U, lu = lik.partials(bt); st = (A, P, ls, U, lu)
    in_clade = set().union(*clades) if clades else set()
    units = [("cell", x) for x in sorted(set(t.leaves()) - in_clade)] + [("clade", s) for s in clades]
    unit_of_cell = {u[1]: i for i, u in enumerate(units) if u[0] == "cell"}; unit_of_clade = {u[1]: i for i, u in enumerate(units) if u[0] == "clade"}
    m = lik.m; LE = np.empty((len(units), m, 2))
    for i, (kind, u) in enumerate(units):
        if kind == "cell": LE[i] = lik.LE_rows(u)
        else:
            v = inv[u]; part, lsc = lik.subtree_partial(bt, v, parent[v], state=st)        # clade partial evaluated at its root v
            LE[i] = np.log(np.maximum(part[:, 0, :], 1e-300)) + lsc[:, None]
    ns = len(units); lik_s = lik.over(LE)
    # skeleton topology with the full tree's branch lengths: leaves = unit ids, internal nodes from ns upwards
    ts = UTree(); ts._next = ns; bl = {}
    def rec(v, p):
        """Returns the skeleton node standing for full-tree node v (child of p)."""
        if not children[v]: return unit_of_cell[v]
        if below[v] in unit_of_clade: return unit_of_clade[below[v]]
        node = ts._next; ts._next += 1; ts.adj.setdefault(node, set())
        for w in children[v]:
            c = rec(w, v); ts._add_edge(node, c); bl[edge_key(node, c)] = bt.length(w, v)
        return node
    top = rec(root, root_leaf); r0 = unit_of_cell[root_leaf]; ts._add_edge(r0, top); bl[edge_key(r0, top)] = bt.length(root_leaf, root)
    return lik_s, BLTree(ts, bl), units


def expand(bt_s: BLTree, units, bt_full: BLTree, root_leaf=0):
    """Full tree with the skeleton's backbone: clade units get their subtrees from bt_full (internal structure and lengths),
    cell units are the cells; skeleton edges keep the skeleton's lengths."""
    t = bt_full.t; root, children, parent, below, inv = clade_map(t, root_leaf)
    out = UTree(); out._next = max(t.adj) + 1; bl = {}
    def copy_sub(v):                                                         # copy the subtree below v (full tree ids) into out
        out.adj.setdefault(v, set())
        for w in children[v]: copy_sub(w); out._add_edge(v, w); bl[edge_key(v, w)] = bt_full.length(v, w)
    def node_of(u):                                                          # full-tree node standing for skeleton leaf u
        kind, x = units[u]
        if kind == "cell": out.adj.setdefault(x, set()); return x
        v = inv[x]; copy_sub(v); return v
    ts = bt_s.t; sk_leaves = set(ts.leaves()); mapped = {}
    for v in ts.adj:
        if v not in sk_leaves: mapped[v] = out._next; out._next += 1; out.adj.setdefault(mapped[v], set())
    for v in ts.adj:
        if v in sk_leaves: mapped[v] = node_of(v)
    for a in ts.adj:
        for b in ts.adj[a]:
            if a < b: out._add_edge(mapped[a], mapped[b]); bl[edge_key(mapped[a], mapped[b])] = bt_s.length(a, b)
    return BLTree(out, bl)


# ---------------------------------------------------------------- v4.1: units from the start's own tree + within-unit polish
def own_clades(t: UTree, root_leaf=0, cap=40, min_size=3, max_units=None):
    if root_leaf not in t.adj: root_leaf = min(t.leaves())                      # GRAFT: cell 0 may not be placed yet
    """Maximal clades of min_size..cap cells of t itself (rooted at root_leaf), greedily disjoint. With max_units the cap doubles
    until the skeleton (uncollapsed cells + units) has at most max_units leaves, so the skeleton search stays a bounded cost
    whatever n is. Returns (clades, cap_used)."""
    root, children, parent, below, inv = clade_map(t, root_leaf); n = len(t.leaves())
    sizes = sorted(((len(s), s) for s in inv), key=lambda x: -x[0])
    while True:
        c = min(cap, n - 2); out = []; covered = set()
        for k, s in sizes:
            if k > c or k < min_size or (s & covered): continue
            out.append(s); covered |= s
        units = n - len(covered) + len(out)
        if max_units is None or units <= max_units or c >= n // 2: return out, c
        cap *= 2


def tree_distance(t: UTree, a, b):
    """Edges between nodes a and b."""
    if a == b: return 0
    seen = {a: 0}; dq = [a]
    while dq:
        v = dq.pop(0)
        for w in t.adj[v]:
            if w not in seen:
                seen[w] = seen[v] + 1
                if w == b: return seen[w]
                dq.append(w)
    return -1


def unit_problem(lik: Lik, bt: BLTree, v, p, state):
    """The clade below v (child of p) as a standalone problem: leaves 0..k-1 are its cells (own emissions), leaf k is the rest of
    the tree (the up partial at the (v,p) edge), internal nodes k+1... Its likelihood equals the full tree's, so moves inside it
    are exact full-tree moves. Returns (lik_u, bt_u, cells, nodes_old) with nodes_old the clade's internal node ids in bt."""
    t = bt.t; order = [(v, p)]; cells = []; internal = []; h = 0
    while h < len(order):
        x, q = order[h]; h += 1
        if t.is_leaf(x): cells.append(x)
        else:
            internal.append(x)
            for w in t.adj[x]:
                if w != q: order.append((w, x))
    k = len(cells); idx = {c: i for i, c in enumerate(cells)}; nid = {x: k + 1 + i for i, x in enumerate(internal)}; nid[p] = k
    m = lik.m; LE = np.empty((k + 1, m, 2)); LE[:k] = lik.LE_rows(cells)
    part, lsc = lik.subtree_partial(bt, p, v, state=state)                   # p's side of (v,p), evaluated at p
    LE[k] = np.log(np.maximum(np.asarray(part)[:, 0, :], 1e-300)) + np.asarray(lsc)[:, None]
    lik_u = lik.over(LE)
    tu = UTree(); tu._next = k + 1 + len(internal); bl = {}
    for x, q in order:
        a = idx[x] if x in idx else nid[x]; b = nid[q]; tu._add_edge(a, b); bl[edge_key(a, b)] = bt.length(x, q)
    return lik_u, BLTree(tu, bl), cells, internal


def splice_unit(bt: BLTree, v, p, internal, bt_u: BLTree, cells):
    """Replace the clade below v (child of p) in bt by the searched unit tree bt_u (leaf k = the rest of the tree)."""
    t = bt.t; k = len(cells)
    for x in internal:                                                      # drop the old internal nodes and every edge at them
        for w in list(t.adj[x]): t.adj[w].discard(x); bt.bl.pop(edge_key(x, w), None)
        del t.adj[x]
    tu = bt_u.t; new = {}
    for x in tu.adj:
        if x < k: new[x] = cells[x]
        elif x == k: new[x] = p
        else: new[x] = t._next; t._next += 1; t.adj.setdefault(new[x], set())
    for a, b in tu.edges(): t._add_edge(new[a], new[b]); bt.bl[edge_key(new[a], new[b])] = bt_u.length(a, b)


def polish_units(lik: Lik, bt: BLTree, clades, root_leaf=0, max_rounds=4, tol=0.5, min_cells=4, log=None):
    """Exhaustive SPR inside every clade unit (all regrafts inside the unit, the rest of the tree fixed as one pseudo-leaf).
    Returns dict(units, moves, gain, work) with work in full-pass units of the full tree; bt is edited in place."""
    from .likagent import climb
    root, children, parent, below, inv = clade_map(bt.t, root_leaf); n = len(bt.t.leaves()); state = lik.state(bt)
    moves = 0; gain = 0.0; work = 0.0; done = 0
    for s in clades:
        if len(s) < min_cells or s not in inv: continue
        v = inv[s]; p = parent[v]
        if p is None: continue
        lik_u, bt_u, cells, internal = unit_problem(lik, bt, v, p, state); ll0 = lik_u.loglik(bt_u)
        bt_u2, traj = climb(lik_u, bt_u, max_rounds=max_rounds, tol=tol, opt_rounds=2, kind="spr", radius=None); mv = int(sum(x["moves"] for x in traj))
        work += lik_u.work * (len(cells) + 1) / n; done += 1
        if mv:
            moves += mv; gain += float(traj[-1]["ll"] - ll0); splice_unit(bt, v, p, internal, bt_u2, cells); state = lik.state(bt)   # the full state is re-derived only after a change
            if log: print(f"  unit {done} ({len(cells)} cells): {mv} moves, gain {traj[-1]['ll'] - ll0:.2f}", flush=True)
    return dict(units=done, moves=moves, gain=round(gain, 2), work=round(work, 1))


def polish_regions(lik: Lik, bt: BLTree, caps=(40,), radius=None, max_rounds=4, tol=0.5, min_cells=4, root_leaf=0, log=None, clades=None, bufs=None):
    """Multi-level local polish: for each cap, partition the tree into its maximal clades of min_cells..cap cells and search
    every clade as a standalone problem (rest of the tree = one pseudo-leaf, likelihood exact): radius None = exhaustive SPR
    with full passes over the small problem, an integer = the lazy incremental SPR walk of that radius (cheaper). Levels run in
    order (small clades first). Returns a list of per-level dicts; bt is edited in place."""
    from .likagent import climb
    n = len(bt.t.leaves()); out = []
    if root_leaf not in bt.t.adj: root_leaf = min(bt.t.leaves())
    for cap in caps:
        cl = clades if clades is not None else own_clades(bt.t, root_leaf=root_leaf, cap=cap, min_size=min_cells)[0]
        root, children, parent, below, inv = clade_map(bt.t, root_leaf); state = lik.state(bt, bufs=bufs)                  # bufs: partial arrays to live in (the caller's retired state) instead of a new allocation
        moves = 0; gain = 0.0; work = 0.0; done = 0; stats = []
        for s_ in cl:
            if s_ not in inv: continue
            v = inv[s_]; p = parent[v]
            if p is None: continue
            lik_u, bt_u, cells, internal = unit_problem(lik, bt, v, p, state); ll0 = lik_u.loglik(bt_u)
            bt_u2, traj = climb(lik_u, bt_u, max_rounds=max_rounds, tol=tol, opt_rounds=2, kind="spr", radius=radius, stats=stats); mv = int(sum(x["moves"] for x in traj))
            work += lik_u.work * (len(cells) + 1) / n; done += 1
            if mv:
                moves += mv; gain += float(traj[-1]["ll"] - ll0); splice_unit(bt, v, p, internal, bt_u2, cells); state = lik.state(bt, bufs=bufs)
                if log: print(f"  cap {cap} region {done} ({len(cells)} cells): {mv} moves, gain {traj[-1]['ll'] - ll0:.2f}", flush=True)
        out.append(dict(cap=cap, regions=done, cells=int(sum(len(s_) for s_ in cl)), moves=moves, gain=round(gain, 2), work=round(work, 1), move_dist=_move_hist(stats)))
    return out


def _move_hist(stats):
    """Accepted moves by (distance travelled, pruned size class)."""
    out = {}
    for d, k in stats:
        if d < 0: continue
        c = "1" if k <= 1 else "2-5" if k <= 5 else "6-20" if k <= 20 else "21+"; key = f"d{d}_s{c}"; out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda x: (int(x[0][1:x[0].index("_")]), x[0])))


# ---------------------------------------------------------------- region-parallel polish (prototype, branch rpar)
_RP = {}   # frozen likelihood / tree / state for the forked region workers (copy-on-write; set just before the pool forks)


_WARM = __import__("os").environ.get("PHYLO_WARM", "1") not in ("", "0")   # 0: the pre-warm-up behaviour (for the equivalence check)


def _rp_init():
    try:
        import numba; numba.set_num_threads(1)
    except Exception: pass
    try:
        from .lik import _CORE
        if _CORE is not None: _CORE.set_threads(1)                                   # the parent may run the engine's rayon pool during its sequential phases; a forked child has no pool threads -> serial kernels
    except Exception: pass


def _rp_chunk(jobs):
    """Polish a chunk of regions (v, p) as standalone unit problems against the frozen tree in _RP; returns the changed units
    (serialisable: adjacency, lengths, next id, cells, old internal nodes, moves, gain, move stats) and the work spent."""
    from .likagent import climb
    lik = _RP["lik"]; bt = _RP["bt"]; st = _RP["state"]; n = _RP["n"]; kind = _RP.get("kind", "spr"); out = []; work = 0.0; boundary = []; conv = []
    for v, p in jobs:
        lik_u, bt_u, cells, internal = unit_problem(lik, bt, v, p, st); ll0 = lik_u.loglik(bt_u); stats = []; k = len(cells)
        if kind == "replace":                                                     # every cell of the unit re-placed on every edge of the unit (exact); cells that prefer (or nearly prefer) the pseudo-leaf edge are BOUNDARY cells for the sequential pass
            cur = ll0; mv = 0; tol = _RP["tol"]
            for x in range(k):
                r = lik_u.replace_leaf(bt_u, x, cur_ll=cur, refine_top=3); i = int(r["best_ll"].argmax()); g = float(r["gain"])
                edges = r["edges"]; kb = [j for j, e in enumerate(edges) if k in e]; near_k = bool(kb) and float(r["best_ll"][kb].max()) >= float(r["best_ll"][i]) - 3.0
                if k in edges[i] or near_k: boundary.append(int(cells[x]))
                if g > tol and k not in edges[i]:
                    q = next(iter(bt_u.t.adj[x])); lik_u.apply_spr(bt_u, x, q, r, i); mv += 1; cur = float(r["best_ll"][i])
            bt_u2 = bt_u; gain = cur - ll0
        else:                                                                     # dirty-aware unit climb: round 1 sweeps every candidate of the unit, later rounds only the candidates within radius+1 of the previous round's moves (what the game's clean set does), so converged parts of a unit are not re-walked every round
            from .likagent import spr_pass, spr_candidates
            rad = _RP["radius"]; R = (rad or 5) + 1; mv = 0; cands_u = None; last_mv = -1; opt = _RP.get("opt_rounds", 1)
            for rnd in range(_RP["max_rounds"]):
                tch = []; m1, g1 = spr_pass(lik_u, bt_u, _RP["tol"], radius=rad, stats=stats, cands=cands_u, touched=tch)[:2]; mv += m1; last_mv = m1
                if m1 == 0: break
                if opt: lik_u.optimize(bt_u, rounds=opt)
                adj = bt_u.t.adj; seen = {x for x in tch if x in adj}; fr = list(seen)
                for _ in range(R):
                    nxt = []
                    for x in fr:
                        for y in adj[x]:
                            if y not in seen: seen.add(y); nxt.append(y)
                    fr = nxt
                cands_u = [c for c in spr_candidates(bt_u) if c[0] in seen or c[1] in seen]
                if not cands_u: last_mv = 0; break
            bt_u2 = bt_u; gain = float(lik_u.loglik(bt_u) - ll0) if mv else 0.0; conv.append((int(v), int(p), bool(last_mv == 0)))
        work += lik_u.work * (k + 1) / n
        if mv: out.append((v, p, {kk: tuple(x) for kk, x in bt_u2.t.adj.items()}, dict(bt_u2.bl), bt_u2.t._next, cells, internal, mv, gain, stats))
    return out, work, boundary, conv


def polish_regions_parallel(lik: Lik, bt: BLTree, clades, radius=None, max_rounds=4, tol=0.5, workers=4, root_leaf=0, log=None, kind="spr", opt_rounds=2, bufs=None):
    """polish_regions over a given set of disjoint clades with the regions searched CONCURRENTLY in forked workers: every region is
    a standalone problem (rest of the tree = one pseudo-leaf) on the tree as it was when the pool forked, so each region's moves
    are exact given the others' OLD structure (the coupling between disjoint regions is only through the outer partials); the
    changed units are spliced in afterwards and the full state is re-derived ONCE (the sequential polish re-derives it after
    every changed region, which is its ~1.6 s per-region overhead at 20k). Returns one dict like a polish_regions level."""
    import multiprocessing as mp, time
    t0 = time.time(); n = len(bt.t.leaves())
    if root_leaf not in bt.t.adj: root_leaf = min(bt.t.leaves())
    root, children, parent, below, inv = clade_map(bt.t, root_leaf); state = lik.state(bt, bufs=bufs)
    jobs = [(inv[s], parent[inv[s]]) for s in clades if s in inv and parent[inv[s]] is not None]
    jobs.sort(key=lambda vp: -len(below[vp[0]]))                                   # big regions first, dealt round-robin over the chunks
    W = max(1, min(int(workers), len(jobs))); nchunk = W * 4; chunks = [c for c in (jobs[i::nchunk] for i in range(nchunk)) if c]
    moves = 0; gain = 0.0; work = 0.0; changed = 0; stats = []; boundary = []; converged = []
    if jobs:
        if W > 1 and _WARM:                                                         # the outer partial of every region computed once here; cold, every worker would fill its own copy of nearly all the down partials
            A_ = state.A; state.warm(up=[A_.idx[v] for v, p in jobs if A_.par[A_.idx[v]] == A_.idx[p]])
        _RP.update(lik=lik, bt=bt, state=state, n=n, radius=radius, max_rounds=max_rounds, tol=tol, kind=kind, opt_rounds=opt_rounds)
        try:
            if W > 1:
                with mp.get_context("fork").Pool(W, initializer=_rp_init) as pool: res = pool.map(_rp_chunk, chunks)
            else: res = [_rp_chunk(c) for c in chunks]
        finally: _RP.clear()
        for out, w, bd, cv in res:
            work += w; boundary += bd; converged += [(v_, p_) for v_, p_, ok in cv if ok]
            for v, p, adj, bl, nxt, cells, internal, mv, g, stt in out:
                tu = UTree(); tu.adj = {k: set(x) for k, x in adj.items()}; tu._next = nxt
                splice_unit(bt, v, p, internal, BLTree(tu, bl), cells); moves += mv; gain += g; changed += 1; stats += stt
                if log: print(f"  region {v} ({len(cells)} cells): {mv} moves, gain {g:.2f}", flush=True)
    return dict(kind=kind, regions=len(jobs), changed=changed, cells=int(sum(len(s) for s in clades)), moves=moves, gain=round(gain, 2), work=round(work, 1), workers=W, sec=round(time.time() - t0, 1), move_dist=_move_hist(stats), boundary=sorted(set(boundary)), covered=sorted(set().union(*clades)) if clades else [], converged=converged)
