"""Learned proposal prior for SPR candidates (the AlphaGo 'policy net' role): predict from cheap features whether pruning the
subtree on s's side of edge (s,p) and regrafting it (radius-3 + Hamming jumps) improves the likelihood by more than tol. The
exact evaluations the search performs anyway are the labels. Used by the game's SPR_K to rank candidates instead of the
shortest-edge rule, so that at large n only a fraction of the ~2n candidates is evaluated."""
import numpy as np
try:
    import torch, torch.nn as nn; HAVE_TORCH = True
except ImportError:                                     # torch is optional: the pinned method needs no learned proposer
    class _TorchStub:                                     # torch is optional: no-op decorators so the modules import; learned parts raise a clear error when used
        @staticmethod
        def no_grad(): return lambda f: f
    torch = _TorchStub(); HAVE_TORCH = False
    class _NN:
        Module = object
    nn = _NN()
from .lik import edge_key

N_FEAT = 14


def spr_features(bt, s, p, conf, ham, placed_arr, tree_radius=3, rnd=0):
    """Features of candidate (s, p). conf: cell -> placement confidence; ham: (n, n) Hamming matrix; placed_arr: array of placed cells."""
    t = bt.t; L = t.leaves_side(p, s); nL = len(L); a, b = [v for v in t.adj[p] if v != s]
    # tree neighbourhood of the subtree (cells within tree_radius of p on the other side)
    seen = {p: 0, s: 0}; dq = [p]; near_cells = []
    while dq:
        v = dq.pop(0)
        if seen[v] >= tree_radius: continue
        for w in t.adj[v]:
            if w not in seen: seen[w] = seen[v] + 1; dq.append(w); (near_cells.append(w) if t.is_leaf(w) else None)
    Ls = np.array(L); near = np.array([c for c in near_cells if c not in set(L)]) if near_cells else np.array([], int)
    far = np.array([c for c in placed_arr if c not in set(L) and c not in set(near.tolist())])
    h_near = ham[np.ix_(Ls, near)].min(1).mean() if len(near) else 1.0; h_far = ham[np.ix_(Ls, far)].min(1).mean() if len(far) else 1.0
    confs = np.array([conf.get(x, 1.0) for x in L])
    f = np.array([
        np.log(bt.length(s, p) + 1e-6), np.log(bt.length(a, p) + 1e-6), np.log(bt.length(b, p) + 1e-6), np.log(nL), float(nL == 1),
        confs.min(), confs.mean(), np.log(h_near + 1e-4), np.log(h_far + 1e-4), np.log((h_far + 1e-4) / (h_near + 1e-4)),
        len(near) / max(1, len(placed_arr)), 0.0,                                            # (absolute size: dropped, does not transfer across n)
        np.log1p(rnd), np.log(nL / max(1, len(placed_arr)))], np.float32)                   # SPR round index, relative subtree size (scale-free)
    return f


class SubtreeIndex:
    """Leaf-set masks of every directed edge of a tree from one rooted traversal, so that the features of all SPR candidates
    of a round cost O(candidates x (near-BFS + |subtree| x n) numpy) instead of a Python BFS over the subtree per candidate."""
    def __init__(self, bt, n):
        t = bt.t; nodes = sorted(t.adj); root = next((v for v in nodes if not t.is_leaf(v)), nodes[0]); par = {root: None}; order = [root]; h = 0
        while h < len(order):
            v = order[h]; h += 1
            for w in t.adj[v]:
                if w not in par: par[w] = v; order.append(w)
        self.par = par; below = {}
        for v in reversed(order):
            m = np.zeros(n, bool)
            if t.is_leaf(v): m[v] = True
            for w in t.adj[v]:
                if par.get(w) == v: m |= below[w]
            below[v] = m
        self.below = below; self.bt = bt

    def side_mask(self, s, p):
        """Mask over cells of the leaves on s's side of edge (s, p)."""
        return self.below[s] if self.par[s] == p else ~self.below[p]


def spr_features_batch(bt, cands, conf, ham, placed_arr, tree_radius=3, rnd=0, index=None):
    """spr_features for every (s, p) in cands at once: (C, N_FEAT). Same values as the per-candidate function."""
    if not cands: return np.zeros((0, N_FEAT), np.float32)
    t = bt.t; n = ham.shape[0]; ix = SubtreeIndex(bt, n) if index is None else index; placed_mask = np.zeros(n, bool); placed_mask[placed_arr] = True; n_pl = max(1, len(placed_arr))
    conf_arr = np.ones(n); [conf_arr.__setitem__(x, c) for x, c in conf.items() if x < n]; out = np.empty((len(cands), N_FEAT), np.float32); lr = np.log1p(rnd)
    for ci, (s, p) in enumerate(cands):
        Lm = ix.side_mask(s, p) & placed_mask; nL = int(Lm.sum()); a, b = [v for v in t.adj[p] if v != s]
        seen = {p: 0, s: 0}; dq = [p]; near = []
        while dq:
            v = dq.pop(0)
            if seen[v] >= tree_radius: continue
            for w in t.adj[v]:
                if w not in seen: seen[w] = seen[v] + 1; dq.append(w); (near.append(w) if t.is_leaf(w) else None)
        near_m = np.zeros(n, bool); near_m[near] = True; near_m &= ~Lm; far_m = placed_mask & ~Lm & ~near_m; Ls = np.flatnonzero(Lm)
        h_near = ham[np.ix_(Ls, np.flatnonzero(near_m))].min(1).mean() if near_m.any() else 1.0; h_far = ham[np.ix_(Ls, np.flatnonzero(far_m))].min(1).mean() if far_m.any() else 1.0
        confs = conf_arr[Ls]
        out[ci] = (np.log(bt.length(s, p) + 1e-6), np.log(bt.length(a, p) + 1e-6), np.log(bt.length(b, p) + 1e-6), np.log(nL), float(nL == 1),
                   confs.min(), confs.mean(), np.log(h_near + 1e-4), np.log(h_far + 1e-4), np.log((h_far + 1e-4) / (h_near + 1e-4)),
                   near_m.sum() / n_pl, 0.0, lr, np.log(nL / n_pl))
    return out


N_REP_FEAT = 10


def rep_features_batch(bt, cells, conf, ham, placed_arr, cov_frac, gain_prev, rnd=0, tree_radius=3):
    """Per-cell features for the re-placement policy (will pruning cell x and re-scoring it near its position + around its
    Hamming-nearest cells improve the likelihood?): pendant / sibling edge lengths, placement confidence, Hamming distance to the
    cells near it in the tree vs to its nearest cell anywhere (the tree-vs-data disagreement signal), round, coverage, last gain."""
    t = bt.t; n = ham.shape[0]; out = np.empty((len(cells), N_REP_FEAT), np.float32); placed_mask = np.zeros(n, bool); placed_mask[placed_arr] = True; lr = np.log1p(rnd)
    for ci, x in enumerate(cells):
        p = next(iter(t.adj[x])); a, b = [v for v in t.adj[p] if v != x]
        seen = {p: 0, x: 0}; dq = [p]; near = []
        while dq:
            v = dq.pop(0)
            if seen[v] >= tree_radius: continue
            for w in t.adj[v]:
                if w not in seen: seen[w] = seen[v] + 1; dq.append(w); (near.append(w) if t.is_leaf(w) else None)
        near = np.array(near, int); h_near = ham[x, near].min() if len(near) else 1.0
        others = placed_mask.copy(); others[x] = False; h_far = ham[x, others].min() if others.any() else 1.0
        g = gain_prev.get(x, 0.0)
        out[ci] = (np.log(bt.length(x, p) + 1e-6), np.log(bt.length(a, p) + 1e-6), np.log(bt.length(b, p) + 1e-6), conf.get(x, 1.0),
                   np.log(h_near + 1e-4), np.log(h_far + 1e-4), np.log((h_near + 1e-4) / (h_far + 1e-4)), lr, cov_frac[x], np.log1p(max(g, 0.0)) * (1 if x in gain_prev else -1))
    return out


N_ADD_FEAT = 12


def add_features(x, ham, placed, cov_frac, n, r_loc, boundary):
    """Features for the build cascade (is the local placement of cell x trustworthy, or is the global scan needed?): Hamming
    distance to its nearest / second-nearest placed cell and their ratio, coverage, fill fraction; and from the LOCAL placement
    result r_loc: confidence, margin between its best two edges, whether the best edge lies on the boundary of the searched region
    (the optimum may continue outside), and the spread of its scores."""
    d = np.sort(ham[x, placed]); d1 = d[0]; d2 = d[1] if len(d) > 1 else d1; bl = r_loc["best_ll"]; o = np.argsort(-bl); pr = r_loc["probs"]
    marg = (bl[o[0]] - bl[o[1]]) if len(bl) > 1 else 10.0
    return np.array([np.log(d1 + 1e-4), np.log(d2 + 1e-4), np.log((d2 + 1e-4) / (d1 + 1e-4)), cov_frac[x], len(placed) / n, 0.0,   # (absolute size dropped: does not transfer across n)
                     pr.max(), np.log1p(marg), float(boundary[o[0]]), np.log(len(bl)), np.log1p(bl[o[0]] - np.median(bl)), float((pr > 0.05).sum())], np.float32)


class Proposer(nn.Module):
    def __init__(self, h=32, n_feat=N_FEAT):
        super().__init__(); self.net = nn.Sequential(nn.Linear(n_feat, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2))   # logit P(gain > tol), predicted log1p(gain)
        self.register_buffer("mu", torch.zeros(n_feat)); self.register_buffer("sd", torch.ones(n_feat))

    def forward(self, f): return self.net((f - self.mu) / self.sd)

    @torch.no_grad()
    def score(self, F):
        """F: (C, N_FEAT) numpy -> P(improvement) (C,)."""
        return torch.sigmoid(self(torch.as_tensor(np.asarray(F, np.float32)))[:, 0]).numpy()

    @torch.no_grad()
    def expected_gain(self, F):
        """P(improvement) x E[gain | improvement] (LL units), from the two heads; the budget rule evaluates candidates in this
        order while it exceeds a threshold, so the number evaluated adapts to the state instead of a fixed k."""
        o = self(torch.as_tensor(np.asarray(F, np.float32))); return (torch.sigmoid(o[:, 0]) * torch.expm1(o[:, 1].clamp(max=12.0))).numpy()


def load_proposer(path):
    if not HAVE_TORCH: raise ImportError("the learned proposer needs torch: pip install 'phylograft[learned]'")
    sd = torch.load(path, map_location="cpu"); m = Proposer(n_feat=sd["mu"].shape[0]); m.load_state_dict(sd); m.eval(); return m
