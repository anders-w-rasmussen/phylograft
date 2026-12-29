"""Heuristic tree building on the explicit likelihood (lik.py): the moves and queries an agent will choose among, run with fixed
rules. Stepwise addition (place every new cell on its best edge given the cells so far), leaf re-placement passes (remove a cell,
re-place it where the likelihood says), subtree SPR passes, and periodic branch-length optimisation. Every function reports its
work in pruning passes (lik.n_pass) so the environment can price it."""
import numpy as np, time
from .lik import Lik, BLTree, edge_key
from .tree import UTree, rf_distance
from .baselines import call_genotypes, hamming_distances, ham_matrix


def insertion_order(ds, kind="fps", rng=None):
    """Which cell next. random; coverage (descending); fps = farthest-point traversal on hard-call Hamming distance (spans the
    tree early, close cells late)."""
    n = ds["ref"].shape[0]; rng = rng or np.random.default_rng(0)
    if kind == "random": return rng.permutation(n).tolist()
    if kind == "coverage": return np.argsort(-(ds["ref"] + ds["alt"]).sum(1)).tolist()
    D = ham_matrix(call_genotypes(ds["ref"], ds["alt"]))
    if isinstance(D, np.ndarray): a, b = np.unravel_index(np.argmax(D), D.shape)
    else: a = int(np.argmax(D.nc)); b = int(np.argmax(D[a]))                                   # no n x n matrix above the dense cap: start from the cell with most calls and its farthest cell
    order = [int(a), int(b)]; dmin = np.minimum(D[a], D[b])
    while len(order) < n:
        dmin[order] = -1; c = int(np.argmax(dmin)); order.append(c); dmin = np.minimum(dmin, D[c])
    return order


def build_stepwise(lik: Lik, order, opt_every=8, opt_rounds=1, pend=Lik.PEND, init_len=0.03, final_opt=3, refine_top=3):
    """Place cells in `order`: first three form the star, each next cell goes on its max-likelihood edge (all edges scored).
    Returns bt and a log of per-insertion placement probability (confidence) for the environment's use."""
    n = lik.n; a, b, c = order[:3]; t = UTree(); t._next = 2 * n; w = t._next; t._next += 1
    for x in (a, b, c): t._add_edge(x, w)
    bt = BLTree(t, {edge_key(x, w): init_len for x in (a, b, c)}); conf = {}
    for k, x in enumerate(order[3:], 3):
        r = lik.place_leaf(bt, x, pend=pend, refine_top=refine_top); i = int(r["best_ll"].argmax()); Lik.apply_insert(bt, x, r, i); conf[x] = float(r["probs"][i])
        if opt_every and k % opt_every == 0: lik.optimize(bt, rounds=opt_rounds)
    if final_opt: lik.optimize(bt, rounds=final_opt)
    return bt, conf


def replace_pass(lik: Lik, bt: BLTree, tol=0.5, cells=None, pend=Lik.PEND, cur_ll=None, refine_top=3):
    """Re-place each leaf where the likelihood prefers (if the exact gain exceeds tol). Returns (n_moves, total_gain, gains)."""
    moves = 0; gain = 0.0; gains = {}; cur_ll = lik.loglik(bt) if cur_ll is None else cur_ll
    for x in (cells if cells is not None else bt.t.leaves()):
        r = lik.replace_leaf(bt, x, pend=pend, cur_ll=cur_ll, refine_top=refine_top); g = float(r["gain"]); gains[x] = g
        if g > tol:
            i = int(r["best_ll"].argmax()); p = next(iter(bt.t.adj[x])); Lik.apply_spr(bt, x, p, r, i); moves += 1; gain += g; cur_ll = float(r["best_ll"][i])
    return moves, gain, gains


def spr_candidates(bt: BLTree):
    """Directed edges (s, p) whose s-side can be pruned and regrafted elsewhere: p internal, remaining tree has >= 3 leaves.
    Leaf counts below every node come from ONE rooted traversal (was an O(n) walk per edge, i.e. O(n^2) per sweep)."""
    t = bt.t; nodes = sorted(t.adj); root = next((v for v in nodes if not t.is_leaf(v)), nodes[0]); par = {root: None}; order = [root]; h = 0
    while h < len(order):
        v = order[h]; h += 1
        for w in t.adj[v]:
            if w not in par: par[w] = v; order.append(w)
    below = {}
    for v in reversed(order): below[v] = 1 if t.is_leaf(v) else sum(below[w] for w in t.adj[v] if par.get(w) == v)
    n_leaves = below[root]; out = []
    for a, b in t.edges():
        for s, p in ((a, b), (b, a)):
            if t.is_leaf(p): continue
            n_p_side = n_leaves - below[s] if par[s] == p else below[p]                       # leaves on p's side of (s, p)
            if n_p_side < 3: continue
            out.append((s, p))
    return out


def best_spr(lik: Lik, bt: BLTree, s, p, pend=None, cur_ll=None, state=None, refine_top=3, radius=None, targets=None, sites=None):
    """Best regraft of the subtree on s's side of (s,p). state: cached partials of bt (must be current). radius=None scores
    every edge of the pruned tree (two fresh passes); an integer radius walks outwards from the prune point with incremental
    partials (O(radius) node updates). Returns (exact gain over the current tree, result r, best index, prob of current edge)."""
    state = lik.partials(bt) if state is None else state
    if cur_ll is None: cur_ll = lik.root_ll(state)
    if radius is None:
        part, lp = lik.subtree_partial(bt, s, p, state=state); rem = bt.detach(s, p); L0 = bt.length(s, p)
        pend = pend or tuple(sorted({L0, 0.002, 0.01, 0.03, 0.1, 0.3})); r = lik.place_all(rem, part, lp, pend=pend, refine_top=refine_top)
        a, b = [v for v in bt.t.adj[p] if v != s]; cur = {edge_key(*x): i for i, x in enumerate(r["edges"])}[edge_key(a, b)]
    else: r = lik.spr_local(bt, s, p, radius, state, pend=pend, refine_top=refine_top, targets=targets, sites=sites); cur = 0
    if r.get("sparse"): cur_ll = float(r["best_ll"][cur])                                  # sparse walk: gains are relative to the current edge scored on the same site sample (the level is an estimate, the differences are not)
    i = int(r["best_ll"].argmax()); return float(r["best_ll"][i] - cur_ll), r, i, float(r["probs"][cur])


def spr_pass(lik: Lik, bt: BLTree, tol=0.5, max_moves=None, cur_ll=None, radius=None, lazy=True, stats=None, cands=None, touched=None):
    """First-improvement SPR over all prunable subtrees (random order). Returns (n_moves, total_gain). With a radius the partials
    are a lazy LikState updated in place after each accepted move (what the game does) instead of two full passes per move;
    radius None (every edge, place_all) keeps the full partials."""
    moves = 0; gain = 0.0; cands = spr_candidates(bt) if cands is None else list(cands); np.random.default_rng(len(cands)).shuffle(cands); lazy = lazy and radius is not None   # cands: a restricted candidate list (dirty set of a unit climb); touched: list that receives the nodes of every accepted move
    state = lik.state(bt) if lazy else lik.partials(bt); cur_ll = lik.root_ll(state) if cur_ll is None else cur_ll
    for s, p in cands:
        if p not in bt.t.adj or s not in bt.t.adj[p] or bt.t.is_leaf(p): continue
        if (len(bt.t.leaves()) - int(state.side_mask(s, p, lik.n).sum()) if lazy else len(bt.t.leaves_side(s, p))) < 3: continue   # leaves kept on p's side
        g, r, i, _ = best_spr(lik, bt, s, p, cur_ll=cur_ll, state=state, radius=radius)
        if g > tol:
            ab = [v for v in bt.t.adj[p] if v != s]; uv = list(r["edges"][i])
            if stats is not None: from .skeleton import tree_distance; stats.append((min(tree_distance(bt.t, p, uv[0]), tree_distance(bt.t, p, uv[1])), int(state.side_mask(s, p, lik.n).sum()) if lazy else len(bt.t.leaves_side(s, p))))   # (edges travelled from the old attachment, leaves in the pruned subtree)
            Lik.apply_spr(bt, s, p, r, i); moves += 1; gain += g; cur_ll = float(r["best_ll"][i])
            if touched is not None: touched += [p, s] + ab + uv
            if lazy: state.rebuild(bt, moves=[("spr", s, p, ab[0], ab[1], uv[0], uv[1])])
            else: state = lik.partials(bt)
        if max_moves and moves >= max_moves: break
    return moves, gain


def climb(lik: Lik, bt: BLTree, truth=None, max_rounds=6, tol=0.5, opt_rounds=2, kind="spr", log=None, radius=None, stats=None):
    """Repeat (re-placement or SPR pass + branch-length optimisation) until no move. Returns bt, final ll, trajectory."""
    traj = []
    for r in range(max_rounds):
        t0 = time.time(); p0 = lik.n_pass
        mv, g = (spr_pass(lik, bt, tol, radius=radius, stats=stats) if kind == "spr" else replace_pass(lik, bt, tol))[:2]; ll = lik.optimize(bt, rounds=opt_rounds)
        traj.append(dict(round=r, moves=mv, gain=g, ll=ll, rf=rf_distance(truth, bt.t) if truth else None, sec=time.time() - t0, passes=lik.n_pass - p0))
        if log: print(traj[-1], flush=True)
        if mv == 0: break
    return bt, traj
