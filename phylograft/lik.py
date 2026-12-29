"""Explicit likelihood of the read counts given a tree: the simulator's own model (sim.py). Two genotype states (0/0, 0/1), a
reversible toggling CTMC with stationary frequencies pi, discrete-gamma site rates, and a per-cell per-site emission
P(ref, alt | genotype) with allelic dropout and read error (uncovered sites are uninformative, as in CellPhy).

Felsenstein pruning in numba (site-parallel). Besides the plain log-likelihood we keep the DIRECTIONAL partials of every edge
(what each side says about the state at its end), so that after one O(nodes x sites) pass:
  * placing a new cell on EVERY edge (EPA-style) costs O(edges x sites)  -> a placement distribution, not a point estimate;
  * the same for a pruned subtree (SPR regraft scores for every target edge);
  * removing a placed cell and re-placing it gives its misfit and its best alternative position;
  * every branch length can be re-optimised on a grid in one batched op (no autograd needed).
These are the "queries" an agent can buy; this module prices them in pruning passes (lik.n_pass), the environment in time.
The torch version (GPU path for large n) is kept in lik_torch_ref.py; the maths is identical."""
import math, os
import numpy as np
from numba import njit, prange
from scipy.stats import gamma as _gamma
from .tree import UTree

DTYPE = np.float32 if os.environ.get("PHYLO_F32", "") not in ("", "0") else np.float64   # storage dtype of the partial arrays (P, U, leaf emissions, unit grids); log scalers, transition matrices and all accumulations stay float64. PHYLO_F32=1 halves the bytes the memory-bound scans stream.
_CORE = None; ENGINE = "numba"
_NO_REROOT = os.environ.get("PHYLO_NO_REROOT", "") not in ("", "0")   # debug: fall back to the O(n) array rebuild when an SPR move carries the root (the pre-4.1.1 behaviour)
if DTYPE == np.float64 and os.environ.get("PHYLO_ENGINE", "rust") != "numba":
    try:
        from . import _core as _CORE; ENGINE = "rust"; _CORE.set_threads(int(os.environ.get("PHYLO_THREADS", os.environ.get("NUMBA_NUM_THREADS", "1"))))   # the compiled engine (rust/): same kernels, same array layouts
    except ImportError: _CORE = None


def gamma_rates(alpha, K):
    """Mean rate of each of K equiprobable Gamma(alpha, 1/alpha) bins (Yang 1994)."""
    if K == 1: return np.ones(1)
    edges = _gamma.ppf(np.linspace(0, 1, K + 1), alpha, scale=1 / alpha); edges[-1] = np.inf
    return np.diff(_gamma.cdf(edges, alpha + 1, scale=1 / alpha)) * K


def edge_key(a, b): return (a, b) if a < b else (b, a)


class BLTree:
    """Unrooted topology (UTree) plus branch lengths keyed by edge_key. All edits keep both consistent."""
    def __init__(self, t: UTree, bl: dict): self.t = t; self.bl = bl

    @classmethod
    def from_sim(cls, tree, scale=None):
        """True tree with true lengths (time units); scale defaults to 0.25 expected events per site over the tree."""
        t = UTree.from_rooted(tree); s = (0.25 / tree.blen.sum()) if scale is None else scale; bl = {}
        for v, p in enumerate(tree.parent):
            if p >= 0 and p != tree.root: bl[edge_key(v, p)] = float(tree.blen[v]) * s
        a, b = [v for v, p in enumerate(tree.parent) if p == tree.root]; bl[edge_key(a, b)] = float(tree.blen[a] + tree.blen[b]) * s
        return cls(t, bl)

    @classmethod
    def from_topology(cls, t: UTree, length=0.03): return cls(t, {edge_key(a, b): length for a, b in t.edges()})

    def copy(self): return BLTree(self.t.copy(), dict(self.bl))
    def length(self, a, b): return self.bl[edge_key(a, b)]

    def insert_leaf(self, leaf, a, b, pendant, frac=0.5, elen=None):
        """Attach leaf to edge (a,b); the edge's length (or elen if given) is split a:frac, b:1-frac."""
        L = self.bl.pop(edge_key(a, b)); L = L if elen is None else elen; w = self.t.insert_leaf(leaf, a, b)
        self.bl[edge_key(a, w)] = L * frac; self.bl[edge_key(b, w)] = L * (1 - frac); self.bl[edge_key(leaf, w)] = pendant; return w

    def prune(self, s, p):
        """Detach the subtree on s's side of edge (s,p): p's other two neighbours are joined (lengths summed); p stays attached
        to s as a dangling node, ready for regraft(). Returns the merged edge (a, b)."""
        a, b = [x for x in self.t.adj[p] if x != s]
        L = self.bl.pop(edge_key(a, p)) + self.bl.pop(edge_key(b, p))
        self.t.adj[p] -= {a, b}; self.t.adj[a].discard(p); self.t.adj[b].discard(p); self.t._add_edge(a, b); self.bl[edge_key(a, b)] = L
        return a, b

    def regraft(self, p, a, b, pendant=None, frac=0.5, elen=None):
        """Re-attach dangling node p (from prune) into edge (a,b); pendant sets the length of p's remaining edge."""
        L = self.bl.pop(edge_key(a, b)); L = L if elen is None else elen; self.t.adj[a].discard(b); self.t.adj[b].discard(a)
        self.t._add_edge(a, p); self.t._add_edge(b, p); self.bl[edge_key(a, p)] = L * frac; self.bl[edge_key(b, p)] = L * (1 - frac)
        if pendant is not None:
            s = next(iter(self.t.adj[p] - {a, b})); self.bl[edge_key(s, p)] = pendant

    def spr(self, s, p, a, b, pendant=None, frac=0.5, elen=None): self.prune(s, p); self.regraft(p, a, b, pendant, frac, elen)

    def remove_leaf(self, leaf):
        p = next(iter(self.t.adj[leaf])); a, b = self.prune(leaf, p); self.bl.pop(edge_key(leaf, p)); del self.t.adj[leaf]; del self.t.adj[p]; return a, b

    def detach(self, s, p):
        """Copy of the tree without s's side of edge (s,p) and without p (p's other neighbours joined)."""
        bt2 = self.copy(); bt2.prune(s, p); keep = set(bt2.t.adj) - bt2.t.side(p, s) - {p}
        rem = BLTree(UTree(), {k: v for k, v in bt2.bl.items() if k[0] in keep and k[1] in keep})
        rem.t.adj = {v: {w for w in bt2.t.adj[v] if w in keep} for v in keep}; rem.t._next = bt2.t._next; return rem

    def nni(self, u, v, x, y):
        lx, ly = self.bl.pop(edge_key(u, x)), self.bl.pop(edge_key(v, y)); self.t.nni(u, v, x, y)
        self.bl[edge_key(u, y)] = ly; self.bl[edge_key(v, x)] = lx


# ---------------------------------------------------------------------------------------------------------------- kernels
# Partials P[v, s, k, i] (node, site, rate category, state) carry ONE log scale per (node, site) shared by the categories, so
# combining sides never needs per-category re-weighting (no exp), only one log per site per evaluation.
@njit(cache=True)
def _side_mask_core(children, root, n, N, stack, mask):
    """mask[c] = True for every cell slot c (< n) in the subtree of slot `root` (children rows padded with N). The same set as
    the Python DFS it replaces, which was 290 s of the 795 s the parent spent inside the batched SPR sweep at 50k cells."""
    stack[0] = root; top = 1
    while top > 0:
        top -= 1; v = stack[top]
        if v < n: mask[v] = True
        else:
            for j in range(3):
                c = children[v, j]
                if c != N: stack[top] = c; top += 1


@njit(cache=True)
def _trans(t, rate, mu, pi, T):
    """2x2 transition matrix for length t: P_ij = pi_j + (delta_ij - pi_j) e^{-mu rate t}."""
    e = np.exp(-mu * rate * t)
    T[0, 0] = pi[0] + (1 - pi[0]) * e; T[0, 1] = pi[1] - pi[1] * e
    T[1, 0] = pi[0] - pi[0] * e; T[1, 1] = pi[1] + (1 - pi[1]) * e


@njit(cache=True)
def _all_trans(t, rates, mu, pi):
    N = t.shape[0]; K = rates.shape[0]; T = np.empty((N, K, 2, 2))
    for v in range(N):
        for k in range(K): _trans(t[v], rates[k], mu, pi, T[v, k])
    return T


@njit(cache=True)
def _lae(x, y):
    """log(exp(x) + exp(y)) with -inf handled."""
    if x < y: x, y = y, x
    if x == -np.inf: return -np.inf
    return x + np.log1p(np.exp(y - x))


@njit(parallel=True, cache=True)
def k_emission(a, r, junk, eps, d, rho, amp, amp_f, LE, lc):
    """Leaf emissions in one pass (the model of `Lik._emission_np`): a, r (n, m) alt/ref counts, d (n, G) per-cell ADO grid ->
    LE (n, G, m, 2) log P(reads | genotype) scaled to max 0 per cell-site (uncovered: 0, 0), lc (n, G) the dropped scale.
    junk (n, m): log-density of the reads under a uniform allele fraction minus the dropped binomial coefficient (counts only)."""
    n, G, m, _ = LE.shape; le = np.log(eps); l1e = np.log1p(-eps); lh = np.log(0.5); la = np.log(amp) if amp > 0 else -np.inf; l1a = np.log1p(-amp); lf = np.log(amp_f); l1f = np.log1p(-amp_f)
    lr = np.log(rho) if rho > 0 else -np.inf; l1r = np.log1p(-rho)
    for ig in prange(n * G):
        i = ig // G; g = ig % G; dd = d[i, g]; lw0 = np.log((1 - dd) ** 2 / (1 - dd * dd)); lw1 = np.log(dd * (1 - dd) / (1 - dd * dd)) if dd > 0 else -np.inf; tot = 0.0
        for s in range(m):
            aa = a[i, s]; rr = r[i, s]; cov = aa + rr
            if cov <= 0: LE[i, g, s, 0] = 0.0; LE[i, g, s, 1] = 0.0; continue
            L0 = aa * le + rr * l1e
            L1 = _lae(_lae(lw0 + cov * lh, lw1 + L0), lw1 + aa * l1e + rr * le)
            if amp > 0: L0 = _lae(l1a + L0, la + aa * lf + rr * l1f)
            if rho > 0: L0 = _lae(l1r + L0, lr + junk[i, s]); L1 = _lae(l1r + L1, lr + junk[i, s])
            mx = L0 if L0 > L1 else L1; LE[i, g, s, 0] = L0 - mx; LE[i, g, s, 1] = L1 - mx; tot += mx
        lc[i, g] = tot


@njit(parallel=True, fastmath=True, cache=True)
def k_post(post, children, T, leafP, P, ls, C):
    """Down partials. P: (N+1, m, K, 2), ls: (N+1, m); leaves and the dummy (index N) are initialised here. Parallel over
    blocks of C contiguous sites, nodes inside, sites innermost (contiguous: the passes are memory-bound, not compute-bound)."""
    Np1, m, K, _ = P.shape; N = Np1 - 1; n = leafP.shape[0]; nb = (m + C - 1) // C
    for b in prange(nb):
        s0 = b * C; s1 = min(m, s0 + C)
        for s in range(s0, s1):
            for k in range(K): P[N, s, k, 0] = 1.0; P[N, s, k, 1] = 1.0
            ls[N, s] = 0.0
        for x in range(n):
            for s in range(s0, s1):
                for k in range(K): P[x, s, k, 0] = leafP[x, s, 0]; P[x, s, k, 1] = leafP[x, s, 1]
                ls[x, s] = 0.0
        for q in range(post.shape[0]):
            v = post[q]; c0 = children[v, 0]; c1 = children[v, 1]; c2 = children[v, 2]
            for s in range(s0, s1):
                sc = 0.0
                for k in range(K):
                    p0 = 1.0; p1 = 1.0
                    for c in (c0, c1, c2):
                        p0 *= T[c, k, 0, 0] * P[c, s, k, 0] + T[c, k, 0, 1] * P[c, s, k, 1]
                        p1 *= T[c, k, 1, 0] * P[c, s, k, 0] + T[c, k, 1, 1] * P[c, s, k, 1]
                    P[v, s, k, 0] = p0; P[v, s, k, 1] = p1
                    if p0 > sc: sc = p0
                    if p1 > sc: sc = p1
                if sc < 1e-300: sc = 1e-300
                for k in range(K): P[v, s, k, 0] /= sc; P[v, s, k, 1] /= sc
                ls[v, s] = ls[c0, s] + ls[c1, s] + ls[c2, s] + np.log(sc)


@njit(parallel=True, fastmath=True, cache=True)
def k_pre(pre, par, sib, T, P, ls, U, lu, root, C):
    """Up partials U[v]: everything not below v, evaluated at v's parent (not transported). Root's up = ones. Same blocking as k_post."""
    Np1, m, K, _ = P.shape; N = Np1 - 1; nb = (m + C - 1) // C
    for b in prange(nb):
        s0 = b * C; s1 = min(m, s0 + C)
        for s in range(s0, s1):
            for k in range(K): U[root, s, k, 0] = 1.0; U[root, s, k, 1] = 1.0; U[N, s, k, 0] = 1.0; U[N, s, k, 1] = 1.0
            lu[root, s] = 0.0; lu[N, s] = 0.0
        for q in range(pre.shape[0]):
            v = pre[q]; p = par[v]; a = sib[v, 0]; c = sib[v, 1]
            for s in range(s0, s1):
                sc = 0.0
                for k in range(K):
                    u0 = T[p, k, 0, 0] * U[p, s, k, 0] + T[p, k, 0, 1] * U[p, s, k, 1]
                    u1 = T[p, k, 1, 0] * U[p, s, k, 0] + T[p, k, 1, 1] * U[p, s, k, 1]
                    for w in (a, c):
                        u0 *= T[w, k, 0, 0] * P[w, s, k, 0] + T[w, k, 0, 1] * P[w, s, k, 1]
                        u1 *= T[w, k, 1, 0] * P[w, s, k, 0] + T[w, k, 1, 1] * P[w, s, k, 1]
                    U[v, s, k, 0] = u0; U[v, s, k, 1] = u1
                    if u0 > sc: sc = u0
                    if u1 > sc: sc = u1
                if sc < 1e-300: sc = 1e-300
                for k in range(K): U[v, s, k, 0] /= sc; U[v, s, k, 1] /= sc
                lu[v, s] = lu[p, s] + ls[a, s] + ls[c, s] + np.log(sc)


@njit(parallel=True, fastmath=True, cache=True)
def k_node_post(v, c0, c1, c2, T, P, ls, C):
    """Down partial of ONE node from its three child slots (a missing child is the dummy slot: ones / zero scale)."""
    Np1, m, K, _ = P.shape; nb = (m + C - 1) // C
    for b in prange(nb):
        for s in range(b * C, min(m, (b + 1) * C)):
            sc = 0.0
            for k in range(K):
                p0 = 1.0; p1 = 1.0
                for c in (c0, c1, c2):
                    p0 *= T[c, k, 0, 0] * P[c, s, k, 0] + T[c, k, 0, 1] * P[c, s, k, 1]
                    p1 *= T[c, k, 1, 0] * P[c, s, k, 0] + T[c, k, 1, 1] * P[c, s, k, 1]
                P[v, s, k, 0] = p0; P[v, s, k, 1] = p1
                if p0 > sc: sc = p0
                if p1 > sc: sc = p1
            if sc < 1e-300: sc = 1e-300
            for k in range(K): P[v, s, k, 0] /= sc; P[v, s, k, 1] /= sc
            ls[v, s] = ls[c0, s] + ls[c1, s] + ls[c2, s] + np.log(sc)


@njit(parallel=True, fastmath=True, cache=True)
def k_node_pre(v, p, a, c, T, P, ls, U, lu, C):
    """Up partial of ONE node from its parent's up partial and its two siblings' down partials."""
    Np1, m, K, _ = P.shape; nb = (m + C - 1) // C
    for b in prange(nb):
        for s in range(b * C, min(m, (b + 1) * C)):
            sc = 0.0
            for k in range(K):
                u0 = T[p, k, 0, 0] * U[p, s, k, 0] + T[p, k, 0, 1] * U[p, s, k, 1]
                u1 = T[p, k, 1, 0] * U[p, s, k, 0] + T[p, k, 1, 1] * U[p, s, k, 1]
                for w in (a, c):
                    u0 *= T[w, k, 0, 0] * P[w, s, k, 0] + T[w, k, 0, 1] * P[w, s, k, 1]
                    u1 *= T[w, k, 1, 0] * P[w, s, k, 0] + T[w, k, 1, 1] * P[w, s, k, 1]
                U[v, s, k, 0] = u0; U[v, s, k, 1] = u1
                if u0 > sc: sc = u0
                if u1 > sc: sc = u1
            if sc < 1e-300: sc = 1e-300
            for k in range(K): U[v, s, k, 0] /= sc; U[v, s, k, 1] /= sc
            lu[v, s] = lu[p, s] + ls[a, s] + ls[c, s] + np.log(sc)


@njit(parallel=True, fastmath=True, cache=True)
def k_root_ll(P, ls, root, pi, out):
    """Per-site log-likelihood at the root into out (m,)."""
    Np1, m, K, _ = P.shape; lK = np.log(K)
    for s in prange(m):
        L = 0.0
        for k in range(K): L += pi[0] * P[root, s, k, 0] + pi[1] * P[root, s, k, 1]
        out[s] = np.log(L + 1e-300) + ls[root, s] - lK


@njit(parallel=True, fastmath=True, cache=True)
def k_leaf_ll(U, lu, x, T, pi, E, out):
    """Per-site log-likelihood with leaf x's emissions replaced by E (m, 2): combine x's up partial (at its parent) with the
    transport over x's branch and E. Valid under reversibility (the tree can be rooted at x's parent)."""
    Np1, m, K, _ = U.shape; lK = np.log(K)
    for s in prange(m):
        L = 0.0
        for k in range(K):
            e0 = T[x, k, 0, 0] * E[s, 0] + T[x, k, 0, 1] * E[s, 1]; e1 = T[x, k, 1, 0] * E[s, 0] + T[x, k, 1, 1] * E[s, 1]
            L += pi[0] * U[x, s, k, 0] * e0 + pi[1] * U[x, s, k, 1] * e1
        out[s] = np.log(L + 1e-300) + lu[x, s] - lK


@njit(parallel=True, fastmath=True, cache=True)
def k_leaf_ll_grid(U, lu, xs, T, pi, E, out):
    """out[c, g] = log-likelihood with leaf xs[c]'s emissions replaced by E[c, g] (m, 2); parallel over cells x grid."""
    n, G, m, _ = E.shape; K = U.shape[2]; lK = np.log(K)
    for cg in prange(n * G):
        c = cg // G; g = cg % G; x = xs[c]; tot = 0.0; prod = 1.0
        for s in range(m):
            L = 0.0
            for k in range(K):
                e0 = T[x, k, 0, 0] * E[c, g, s, 0] + T[x, k, 0, 1] * E[c, g, s, 1]; e1 = T[x, k, 1, 0] * E[c, g, s, 0] + T[x, k, 1, 1] * E[c, g, s, 1]
                L += pi[0] * U[x, s, k, 0] * e0 + pi[1] * U[x, s, k, 1] * e1
            prod *= L + 1e-300; tot += lu[x, s] - lK
            if prod < 1e-100: tot += np.log(prod); prod = 1.0
        out[c, g] = tot + np.log(prod)


@njit(parallel=True, fastmath=True, cache=True)
def k_place(kids, Td, Tu, Bu, P, ls, U, lu, lpart, pi, out):
    """out[e, g] = log-lik of attaching a unit with pendant g in the middle of edge e (kids[e] = child end). Bu (G, m, K, 2) is the
    unit already transported over every pendant length (k_unit_grid), computed once per scan rather than per edge x site; the
    per-site likelihoods are multiplied into four independent running products (no serial dependency), rescaled when small."""
    E = kids.shape[0]; G = Bu.shape[0]; Np1, m, K, _ = P.shape; lK = np.log(K); B = 64
    for e in prange(E):
        v = kids[e]; const = 0.0
        if K == 1:                                                                          # one blocked pass: per block of 64 sites the two side products into small arrays, then every pendant length (vectorisable reductions)
            a0 = np.empty(B); a1 = np.empty(B); Ls = np.empty(B); tots = np.zeros(G); prods = np.ones(G)
            for s in range(m): const += ls[v, s] + lu[v, s] + lpart[s] - lK
            for b in range(0, m, B):
                nb = min(m, b + B) - b
                for i in range(nb):
                    s = b + i
                    d0 = Td[e, 0, 0, 0] * P[v, s, 0, 0] + Td[e, 0, 0, 1] * P[v, s, 0, 1]; d1 = Td[e, 0, 1, 0] * P[v, s, 0, 0] + Td[e, 0, 1, 1] * P[v, s, 0, 1]
                    u0 = Tu[e, 0, 0, 0] * U[v, s, 0, 0] + Tu[e, 0, 0, 1] * U[v, s, 0, 1]; u1 = Tu[e, 0, 1, 0] * U[v, s, 0, 0] + Tu[e, 0, 1, 1] * U[v, s, 0, 1]
                    a0[i] = pi[0] * d0 * u0; a1[i] = pi[1] * d1 * u1
                for g in range(G):
                    for i in range(nb): Ls[i] = a0[i] * Bu[g, b + i, 0, 0] + a1[i] * Bu[g, b + i, 0, 1] + 1e-300
                    blk = 1.0
                    for i in range(nb): blk *= Ls[i]
                    prods[g] *= blk
                    if prods[g] < 1e-60: tots[g] += np.log(prods[g]); prods[g] = 1.0
            for g in range(G): out[e, g] = tots[g] + np.log(prods[g]) + const
            continue
        A0 = np.empty((m, K)); A1 = np.empty((m, K))
        for s in range(m):
            for k in range(K):
                d0 = Td[e, k, 0, 0] * P[v, s, k, 0] + Td[e, k, 0, 1] * P[v, s, k, 1]
                d1 = Td[e, k, 1, 0] * P[v, s, k, 0] + Td[e, k, 1, 1] * P[v, s, k, 1]
                u0 = Tu[e, k, 0, 0] * U[v, s, k, 0] + Tu[e, k, 0, 1] * U[v, s, k, 1]
                u1 = Tu[e, k, 1, 0] * U[v, s, k, 0] + Tu[e, k, 1, 1] * U[v, s, k, 1]
                A0[s, k] = pi[0] * d0 * u0; A1[s, k] = pi[1] * d1 * u1
            const += ls[v, s] + lu[v, s] + lpart[s] - lK
        for g in range(G):
            tot = 0.0; p0 = 1.0; p1 = 1.0; p2 = 1.0; p3 = 1.0; s = 0
            while s + 4 <= m:
                L0 = 0.0; L1 = 0.0; L2 = 0.0; L3 = 0.0
                for k in range(K):
                    L0 += A0[s, k] * Bu[g, s, k, 0] + A1[s, k] * Bu[g, s, k, 1]; L1 += A0[s + 1, k] * Bu[g, s + 1, k, 0] + A1[s + 1, k] * Bu[g, s + 1, k, 1]
                    L2 += A0[s + 2, k] * Bu[g, s + 2, k, 0] + A1[s + 2, k] * Bu[g, s + 2, k, 1]; L3 += A0[s + 3, k] * Bu[g, s + 3, k, 0] + A1[s + 3, k] * Bu[g, s + 3, k, 1]
                p0 *= L0 + 1e-300; p1 *= L1 + 1e-300; p2 *= L2 + 1e-300; p3 *= L3 + 1e-300; s += 4
                if p0 < 1e-60: tot += np.log(p0); p0 = 1.0
                if p1 < 1e-60: tot += np.log(p1); p1 = 1.0
                if p2 < 1e-60: tot += np.log(p2); p2 = 1.0
                if p3 < 1e-60: tot += np.log(p3); p3 = 1.0
            while s < m:
                Ls = 0.0
                for k in range(K): Ls += A0[s, k] * Bu[g, s, k, 0] + A1[s, k] * Bu[g, s, k, 1]
                p0 *= Ls + 1e-300; s += 1
                if p0 < 1e-60: tot += np.log(p0); p0 = 1.0
            out[e, g] = tot + np.log(p0) + np.log(p1) + np.log(p2) + np.log(p3) + const


@njit(parallel=True, fastmath=True, cache=True)
def k_edge_scan(kids, Tm, P, ls, U, lu, pi, out):
    """out[e, g] = log-lik of the tree when edge e has transition Tm[e, g] (its length rescaled), everything else fixed."""
    E = kids.shape[0]; G = Tm.shape[1]; Np1, m, K, _ = P.shape; lK = np.log(K)
    for e in prange(E):
        v = kids[e]; const = 0.0
        for s in range(m): const += ls[v, s] + lu[v, s] - lK
        for g in range(G):
            tot = 0.0; prod = 1.0
            for s in range(m):
                L = 0.0
                for k in range(K):
                    d0 = Tm[e, g, k, 0, 0] * P[v, s, k, 0] + Tm[e, g, k, 0, 1] * P[v, s, k, 1]
                    d1 = Tm[e, g, k, 1, 0] * P[v, s, k, 0] + Tm[e, g, k, 1, 1] * P[v, s, k, 1]
                    L += pi[0] * d0 * U[v, s, k, 0] + pi[1] * d1 * U[v, s, k, 1]
                prod *= L + 1e-300
                if prod < 1e-100: tot += np.log(prod); prod = 1.0
            tot += np.log(prod)
            out[e, g] = tot + const


@njit(parallel=True, fastmath=True, cache=True)
def k_edge_newton(kids, t, rates, mu, pi, P, ls, U, lu, out):
    """For every edge: out[e] = (dLL/dt, d2LL/dt2) at its current length t[e], everything else fixed."""
    E = kids.shape[0]; Np1, m, K, _ = P.shape
    for e in prange(E):
        v = kids[e]; g1 = 0.0; g2 = 0.0; av = np.empty(K); exv = np.empty(K)
        for k in range(K): av[k] = mu * rates[k]; exv[k] = np.exp(-av[k] * t[e])
        for s in range(m):
            L = 0.0; L1 = 0.0; L2 = 0.0
            for k in range(K):
                a = av[k]; ex = exv[k]
                p0 = P[v, s, k, 0]; p1 = P[v, s, k, 1]; u0 = U[v, s, k, 0]; u1 = U[v, s, k, 1]
                pbar = pi[0] * p0 + pi[1] * p1; q0 = p0 - pbar; q1 = p1 - pbar
                l0 = pi[0] * u0 * (pbar + q0 * ex) + pi[1] * u1 * (pbar + q1 * ex); dl = (pi[0] * u0 * q0 + pi[1] * u1 * q1) * ex
                L += l0; L1 += (-a) * dl; L2 += (a * a) * dl
            inv = 1.0 / (L + 1e-300); r1 = L1 * inv; g1 += r1; g2 += L2 * inv - r1 * r1
        out[e, 0] = g1; out[e, 1] = g2


@njit(fastmath=True, cache=True)
def _newton_1d(Ps, Us, t, rates, mu, pi, iters, min_len, max_len):
    """Newton on one length t joining side partials Ps (m,K,2) and Us (m,K,2) (shared per-site scales cancel). Returns t."""
    m, K, _ = Ps.shape; av = np.empty(K); exv = np.empty(K)
    for it in range(iters):
        g1 = 0.0; g2 = 0.0
        for k in range(K): av[k] = mu * rates[k]; exv[k] = np.exp(-av[k] * t)                 # loop-invariant over sites (was an exp per site per iteration)
        for s in range(m):
            L = 0.0; L1 = 0.0; L2 = 0.0
            for k in range(K):
                a = av[k]; ex = exv[k]; p0 = Ps[s, k, 0]; p1 = Ps[s, k, 1]; u0 = Us[s, k, 0]; u1 = Us[s, k, 1]
                pbar = pi[0] * p0 + pi[1] * p1; q0 = p0 - pbar; q1 = p1 - pbar
                l0 = pi[0] * u0 * (pbar + q0 * ex) + pi[1] * u1 * (pbar + q1 * ex); dl = (pi[0] * u0 * q0 + pi[1] * u1 * q1) * ex
                L += l0; L1 += (-a) * dl; L2 += (a * a) * dl
            inv = 1.0 / (L + 1e-300); r1 = L1 * inv; g1 += r1; g2 += L2 * inv - r1 * r1
        if g2 < 0: step = -g1 / g2
        else: step = t if g1 > 0 else -0.5 * t
        nt = t + step
        if nt < t / 4: nt = t / 4
        if nt > t * 4: nt = t * 4
        if nt < min_len: nt = min_len
        if nt > max_len: nt = max_len
        if abs(nt - t) < 1e-7: t = nt; break
        t = nt
    return t


@njit(fastmath=True, cache=True)
def _transport(T, Ps, out):
    m, K, _ = Ps.shape
    for s in range(m):
        for k in range(K):
            out[s, k, 0] = T[k, 0, 0] * Ps[s, k, 0] + T[k, 0, 1] * Ps[s, k, 1]; out[s, k, 1] = T[k, 1, 0] * Ps[s, k, 0] + T[k, 1, 1] * Ps[s, k, 1]


@njit(fastmath=True, cache=True)
def _three_ll(Da, Db, X, const, pi):
    m, K, _ = Da.shape; tot = 0.0
    for s in range(m):
        L = 0.0
        for k in range(K): L += pi[0] * Da[s, k, 0] * Db[s, k, 0] * X[s, k, 0] + pi[1] * Da[s, k, 1] * Db[s, k, 1] * X[s, k, 1]
        tot += np.log(L + 1e-300)
    return tot + const


@njit(fastmath=True, cache=True)
def _newton_k1(P0, P1, O0, O1, t, a, pi0, pi1, iters, min_len, max_len):
    """_newton_1d for K == 1 on flat per-state arrays (the fixed-side product O0 / O1 pre-multiplied by the caller)."""
    m = P0.shape[0]
    for it in range(iters):
        ex = np.exp(-a * t); g1 = 0.0; g2 = 0.0
        for s in range(m):
            p0 = P0[s]; p1 = P1[s]; pbar = pi0 * p0 + pi1 * p1; q0 = p0 - pbar; q1 = p1 - pbar; w0 = pi0 * O0[s]; w1 = pi1 * O1[s]
            L = w0 * (pbar + q0 * ex) + w1 * (pbar + q1 * ex); dl = (w0 * q0 + w1 * q1) * ex
            inv = 1.0 / (L + 1e-300); r1 = -a * dl * inv; g1 += r1; g2 += a * a * dl * inv - r1 * r1
        if g2 < 0: step = -g1 / g2
        else: step = t if g1 > 0 else -0.5 * t
        nt = t + step
        if nt < t / 4: nt = t / 4
        if nt > t * 4: nt = t * 4
        if nt < min_len: nt = min_len
        if nt > max_len: nt = max_len
        if abs(nt - t) < 1e-7: t = nt; break
        t = nt
    return t


@njit(fastmath=True, cache=True)
def _local_opt_k1(Pa, Pb, X, const, ta, tb, tx, a, pi0, pi1, sweeps, iters, min_len, max_len):
    """k_local_opt for K == 1: flat per-state arrays, transports as four scalars, no (m, K, 2) temporaries (1.6x)."""
    m = Pa.shape[0]
    A0 = np.empty(m); A1 = np.empty(m); B0 = np.empty(m); B1 = np.empty(m); C0 = np.empty(m); C1 = np.empty(m); O0 = np.empty(m); O1 = np.empty(m)
    Pa0 = np.ascontiguousarray(Pa[:, 0, 0]); Pa1 = np.ascontiguousarray(Pa[:, 0, 1]); Pb0 = np.ascontiguousarray(Pb[:, 0, 0]); Pb1 = np.ascontiguousarray(Pb[:, 0, 1]); X0 = np.ascontiguousarray(X[:, 0, 0]); X1 = np.ascontiguousarray(X[:, 0, 1])
    def tr(t, S0, S1, D0, D1):
        e = np.exp(-a * t); t00 = pi0 + pi1 * e; t01 = pi1 - pi1 * e; t10 = pi0 - pi0 * e; t11 = pi1 + pi0 * e
        for s in range(m): D0[s] = t00 * S0[s] + t01 * S1[s]; D1[s] = t10 * S0[s] + t11 * S1[s]
    for sw in range(sweeps):
        tr(tb, Pb0, Pb1, B0, B1); tr(tx, X0, X1, C0, C1)
        for s in range(m): O0[s] = B0[s] * C0[s]; O1[s] = B1[s] * C1[s]
        ta = _newton_k1(Pa0, Pa1, O0, O1, ta, a, pi0, pi1, iters, min_len, max_len)
        tr(ta, Pa0, Pa1, A0, A1)
        for s in range(m): O0[s] = A0[s] * C0[s]; O1[s] = A1[s] * C1[s]
        tb = _newton_k1(Pb0, Pb1, O0, O1, tb, a, pi0, pi1, iters, min_len, max_len)
        tr(tb, Pb0, Pb1, B0, B1)
        for s in range(m): O0[s] = A0[s] * B0[s]; O1[s] = A1[s] * B1[s]
        tx = _newton_k1(X0, X1, O0, O1, tx, a, pi0, pi1, iters, min_len, max_len)
    tr(ta, Pa0, Pa1, A0, A1); tr(tb, Pb0, Pb1, B0, B1); tr(tx, X0, X1, C0, C1); tot = 0.0
    for s in range(m): tot += np.log(pi0 * A0[s] * B0[s] * C0[s] + pi1 * A1[s] * B1[s] * C1[s] + 1e-300)
    return ta, tb, tx, tot + const


@njit(fastmath=True, cache=True)
def k_local_opt(Pa, Pb, X, const, ta, tb, tx, rates, mu, pi, sweeps, iters, min_len, max_len):
    """Optimise the three lengths around an attachment point: side a (partial Pa at distance ta), side b (Pb, tb), unit X (tx).
    const: sum over sites of the three log scales minus log K. Returns (ta, tb, tx, loglik)."""
    m, K, _ = Pa.shape
    if K == 1: return _local_opt_k1(Pa, Pb, X, const, ta, tb, tx, mu * rates[0], pi[0], pi[1], sweeps, iters, min_len, max_len)
    T = np.empty((K, 2, 2)); A = np.empty_like(Pa); B = np.empty_like(Pa); C = np.empty_like(Pa); O = np.empty_like(Pa)
    for sw in range(sweeps):
        for coord in range(3):
            if coord == 0:
                for k in range(K): _trans(tb, rates[k], mu, pi, T[k])
                _transport(T, Pb, B)
                for k in range(K): _trans(tx, rates[k], mu, pi, T[k])
                _transport(T, X, C)
                for s in range(m):
                    for k in range(K): O[s, k, 0] = B[s, k, 0] * C[s, k, 0]; O[s, k, 1] = B[s, k, 1] * C[s, k, 1]
                ta = _newton_1d(Pa, O, ta, rates, mu, pi, iters, min_len, max_len)
            elif coord == 1:
                for k in range(K): _trans(ta, rates[k], mu, pi, T[k])
                _transport(T, Pa, A)
                for s in range(m):
                    for k in range(K): O[s, k, 0] = A[s, k, 0] * C[s, k, 0]; O[s, k, 1] = A[s, k, 1] * C[s, k, 1]
                tb = _newton_1d(Pb, O, tb, rates, mu, pi, iters, min_len, max_len)
            else:
                for k in range(K): _trans(tb, rates[k], mu, pi, T[k])
                _transport(T, Pb, B)
                for s in range(m):
                    for k in range(K): O[s, k, 0] = A[s, k, 0] * B[s, k, 0]; O[s, k, 1] = A[s, k, 1] * B[s, k, 1]
                tx = _newton_1d(X, O, tx, rates, mu, pi, iters, min_len, max_len)
    for k in range(K): _trans(ta, rates[k], mu, pi, T[k])
    _transport(T, Pa, A)
    for k in range(K): _trans(tb, rates[k], mu, pi, T[k])
    _transport(T, Pb, B)
    for k in range(K): _trans(tx, rates[k], mu, pi, T[k])
    _transport(T, X, C)
    return ta, tb, tx, _three_ll(A, B, C, const, pi)


@njit(fastmath=True, cache=True)
def k_near_step(prev, lprev, Tprev, sib, lsib, Tsib, out, lout):
    """Near-side partial one step further out: out = (Tprev . prev) * (Tsib . sib), rescaled per site; lout (m,)."""
    m, K, _ = prev.shape
    for s in range(m):
        sc = 0.0
        for k in range(K):
            a0 = Tprev[k, 0, 0] * prev[s, k, 0] + Tprev[k, 0, 1] * prev[s, k, 1]; a1 = Tprev[k, 1, 0] * prev[s, k, 0] + Tprev[k, 1, 1] * prev[s, k, 1]
            b0 = Tsib[k, 0, 0] * sib[s, k, 0] + Tsib[k, 0, 1] * sib[s, k, 1]; b1 = Tsib[k, 1, 0] * sib[s, k, 0] + Tsib[k, 1, 1] * sib[s, k, 1]
            out[s, k, 0] = a0 * b0; out[s, k, 1] = a1 * b1
            if out[s, k, 0] > sc: sc = out[s, k, 0]
            if out[s, k, 1] > sc: sc = out[s, k, 1]
        if sc < 1e-300: sc = 1e-300
        for k in range(K): out[s, k, 0] /= sc; out[s, k, 1] /= sc
        lout[s] = lprev[s] + lsib[s] + np.log(sc)


@njit(fastmath=True, cache=True)
def k_unit_grid(Tg, unit, Bu):
    """Bu[g] = Tg[g] . unit for every pendant length g; (G, m, K, 2)."""
    G = Tg.shape[0]; m, K, _ = unit.shape
    for g in range(G):
        for s in range(m):
            for k in range(K):
                Bu[g, s, k, 0] = Tg[g, k, 0, 0] * unit[s, k, 0] + Tg[g, k, 0, 1] * unit[s, k, 1]; Bu[g, s, k, 1] = Tg[g, k, 1, 0] * unit[s, k, 0] + Tg[g, k, 1, 1] * unit[s, k, 1]


@njit(fastmath=True, cache=True)
def k_eval_edge(near, lnear, far, lfar, Tn, Tf, Bu, lunit, pi, out):
    """out[g] = log-lik of attaching the unit (pre-transported grid Bu) between near (transported by Tn) and far (by Tf).
    Four independent running products per pendant length (same arithmetic as k_place)."""
    m, K, _ = near.shape; G = Bu.shape[0]; lK = np.log(K); const = 0.0; B = 64
    if K == 1:                                                                              # blocked K == 1 path (2x: small cache-resident block arrays, vectorisable reductions)
        a0 = np.empty(B); a1 = np.empty(B); Ls = np.empty(B); tots = np.zeros(G); prods = np.ones(G)
        for s in range(m): const += lnear[s] + lfar[s] + lunit[s]
        for b in range(0, m, B):
            nb = min(m, b + B) - b
            for i in range(nb):
                s = b + i
                n0 = Tn[0, 0, 0] * near[s, 0, 0] + Tn[0, 0, 1] * near[s, 0, 1]; n1 = Tn[0, 1, 0] * near[s, 0, 0] + Tn[0, 1, 1] * near[s, 0, 1]
                f0 = Tf[0, 0, 0] * far[s, 0, 0] + Tf[0, 0, 1] * far[s, 0, 1]; f1 = Tf[0, 1, 0] * far[s, 0, 0] + Tf[0, 1, 1] * far[s, 0, 1]
                a0[i] = pi[0] * n0 * f0; a1[i] = pi[1] * n1 * f1
            for g in range(G):
                for i in range(nb): Ls[i] = a0[i] * Bu[g, b + i, 0, 0] + a1[i] * Bu[g, b + i, 0, 1] + 1e-300
                blk = 1.0
                for i in range(nb): blk *= Ls[i]
                prods[g] *= blk
                if prods[g] < 1e-60: tots[g] += np.log(prods[g]); prods[g] = 1.0
        for g in range(G): out[g] = tots[g] + np.log(prods[g]) + const
        return
    A0 = np.empty((m, K)); A1 = np.empty((m, K))
    for s in range(m):
        for k in range(K):
            n0 = Tn[k, 0, 0] * near[s, k, 0] + Tn[k, 0, 1] * near[s, k, 1]; n1 = Tn[k, 1, 0] * near[s, k, 0] + Tn[k, 1, 1] * near[s, k, 1]
            f0 = Tf[k, 0, 0] * far[s, k, 0] + Tf[k, 0, 1] * far[s, k, 1]; f1 = Tf[k, 1, 0] * far[s, k, 0] + Tf[k, 1, 1] * far[s, k, 1]
            A0[s, k] = pi[0] * n0 * f0; A1[s, k] = pi[1] * n1 * f1
        const += lnear[s] + lfar[s] + lunit[s] - lK
    for g in range(G):
        tot = 0.0; p0 = 1.0; p1 = 1.0; p2 = 1.0; p3 = 1.0; s = 0
        while s + 4 <= m:
            L0 = 0.0; L1 = 0.0; L2 = 0.0; L3 = 0.0
            for k in range(K):
                L0 += A0[s, k] * Bu[g, s, k, 0] + A1[s, k] * Bu[g, s, k, 1]; L1 += A0[s + 1, k] * Bu[g, s + 1, k, 0] + A1[s + 1, k] * Bu[g, s + 1, k, 1]
                L2 += A0[s + 2, k] * Bu[g, s + 2, k, 0] + A1[s + 2, k] * Bu[g, s + 2, k, 1]; L3 += A0[s + 3, k] * Bu[g, s + 3, k, 0] + A1[s + 3, k] * Bu[g, s + 3, k, 1]
            p0 *= L0 + 1e-300; p1 *= L1 + 1e-300; p2 *= L2 + 1e-300; p3 *= L3 + 1e-300; s += 4
            if p0 < 1e-60: tot += np.log(p0); p0 = 1.0
            if p1 < 1e-60: tot += np.log(p1); p1 = 1.0
            if p2 < 1e-60: tot += np.log(p2); p2 = 1.0
            if p3 < 1e-60: tot += np.log(p3); p3 = 1.0
        while s < m:
            Ls = 0.0
            for k in range(K): Ls += A0[s, k] * Bu[g, s, k, 0] + A1[s, k] * Bu[g, s, k, 1]
            p0 *= Ls + 1e-300; s += 1
            if p0 < 1e-60: tot += np.log(p0); p0 = 1.0
        out[g] = tot + np.log(p0) + np.log(p1) + np.log(p2) + np.log(p3) + const


@njit(parallel=True, fastmath=True, cache=True)
def k_spr_walk(nv, v_prev, v_tw, v_sib_up, v_sib, v_tsib, v_score, v_far_up, v_far, v_tuv, e_of_v, P, U, ls, lu, D0, l0, D1, l1, Bu, lunit, rates, mu, pi, frac, near, lnear, out):
    """The radius walk of spr_local in one kernel. Visit i computes the near-side partial near[i] (everything on the far side of
    the walked edge, carried along) from its predecessor's partial (v_prev[i] >= 0: near[v_prev[i]]; -1 / -2: the initial sides
    D0 / D1) transported over v_tw[i] times the sibling's partial (slot v_sib[i], up or down) over v_tsib[i]; if v_score[i] the
    edge (u, v) is scored for every pendant length in Bu against the far partial (slot v_far[i]) into out[e_of_v[i]]."""
    m, K, _ = D0.shape; G = Bu.shape[0]; Tn = np.empty((K, 2, 2)); Tf = np.empty((K, 2, 2)); Tp = np.empty((K, 2, 2)); Ts = np.empty((K, 2, 2)); lK = np.log(K)
    for i in range(nv):
        for k in range(K): _trans(v_tw[i], rates[k], mu, pi, Tp[k]); _trans(v_tsib[i], rates[k], mu, pi, Ts[k])
        for s in prange(m):
            sc = 0.0
            for k in range(K):
                if v_prev[i] >= 0: d0 = near[v_prev[i], s, k, 0]; d1 = near[v_prev[i], s, k, 1]
                elif v_prev[i] == -1: d0 = D0[s, k, 0]; d1 = D0[s, k, 1]
                else: d0 = D1[s, k, 0]; d1 = D1[s, k, 1]
                if v_sib_up[i]: b0 = U[v_sib[i], s, k, 0]; b1 = U[v_sib[i], s, k, 1]
                else: b0 = P[v_sib[i], s, k, 0]; b1 = P[v_sib[i], s, k, 1]
                a0 = Tp[k, 0, 0] * d0 + Tp[k, 0, 1] * d1; a1 = Tp[k, 1, 0] * d0 + Tp[k, 1, 1] * d1
                c0 = Ts[k, 0, 0] * b0 + Ts[k, 0, 1] * b1; c1 = Ts[k, 1, 0] * b0 + Ts[k, 1, 1] * b1
                near[i, s, k, 0] = a0 * c0; near[i, s, k, 1] = a1 * c1
                if near[i, s, k, 0] > sc: sc = near[i, s, k, 0]
                if near[i, s, k, 1] > sc: sc = near[i, s, k, 1]
            if sc < 1e-300: sc = 1e-300
            for k in range(K): near[i, s, k, 0] /= sc; near[i, s, k, 1] /= sc
            lp = l0[s] if v_prev[i] == -1 else (l1[s] if v_prev[i] == -2 else lnear[v_prev[i], s]); lsb = lu[v_sib[i], s] if v_sib_up[i] else ls[v_sib[i], s]
            lnear[i, s] = lp + lsb + np.log(sc)
        if v_score[i]:
            e = e_of_v[i]
            for k in range(K): _trans(v_tuv[i] * frac, rates[k], mu, pi, Tn[k]); _trans(v_tuv[i] * (1 - frac), rates[k], mu, pi, Tf[k])
            for g in range(G):
                tot = 0.0; prod = 1.0
                for s in range(m):
                    L = 0.0
                    for k in range(K):
                        n0 = Tn[k, 0, 0] * near[i, s, k, 0] + Tn[k, 0, 1] * near[i, s, k, 1]; n1 = Tn[k, 1, 0] * near[i, s, k, 0] + Tn[k, 1, 1] * near[i, s, k, 1]
                        if v_far_up[i]: f0 = U[v_far[i], s, k, 0]; f1 = U[v_far[i], s, k, 1]
                        else: f0 = P[v_far[i], s, k, 0]; f1 = P[v_far[i], s, k, 1]
                        g0 = Tf[k, 0, 0] * f0 + Tf[k, 0, 1] * f1; g1 = Tf[k, 1, 0] * f0 + Tf[k, 1, 1] * f1
                        L += pi[0] * n0 * g0 * Bu[g, s, k, 0] + pi[1] * n1 * g1 * Bu[g, s, k, 1]
                    prod *= L + 1e-300
                    if prod < 1e-100: tot += np.log(prod); prod = 1.0
                c = 0.0
                for s in range(m): c += lnear[i, s] + (lu[v_far[i], s] if v_far_up[i] else ls[v_far[i], s]) + lunit[s] - lK
                out[e, g] = tot + np.log(prod) + c


# ---------------------------------------------------------------------------------------------------------------- engine switch
NUMBA_KERNELS = dict(k_post=k_post, k_pre=k_pre, k_node_post=k_node_post, k_node_pre=k_node_pre, k_root_ll=k_root_ll, k_leaf_ll=k_leaf_ll, k_leaf_ll_grid=k_leaf_ll_grid, k_place=k_place, k_edge_scan=k_edge_scan, k_edge_newton=k_edge_newton, k_local_opt=k_local_opt, k_near_step=k_near_step, k_unit_grid=k_unit_grid, k_eval_edge=k_eval_edge, k_emission=k_emission, _all_trans=_all_trans)
if _CORE is not None:                                                            # the compiled kernels take the place of the numba ones (same positional signatures; the two node kernels drop the site-block argument)
    k_post = _CORE.k_post; k_pre = _CORE.k_pre; k_root_ll = _CORE.k_root_ll; k_leaf_ll = _CORE.k_leaf_ll; k_leaf_ll_grid = _CORE.k_leaf_ll_grid; k_place = _CORE.k_place; k_edge_scan = _CORE.k_edge_scan
    k_local_opt = _CORE.k_local_opt; k_near_step = _CORE.k_near_step; k_unit_grid = _CORE.k_unit_grid; k_eval_edge = _CORE.k_eval_edge; k_emission = _CORE.k_emission; _all_trans = _CORE.all_trans
    def k_node_post(v, c0, c1, c2, T, P, ls, C): _CORE.k_node_post(int(v), int(c0), int(c1), int(c2), T, P, ls)
    def k_node_pre(v, p, a, c, T, P, ls, U, lu, C): _CORE.k_node_pre(int(v), int(p), int(a), int(c), T, P, ls, U, lu)
    def k_edge_newton(kids, t, rates, mu, pi, P, ls, U, lu, out, wl): _CORE.k_edge_newton(kids, t, rates, mu, pi, P, U, out, wl)
else:                                                                            # the compiled kernels take one more argument, the weight of the last site (`Lik.wl`); without them it is always 1
    def _unweighted(f): return lambda *a: f(*a[:-1])
    k_place = _unweighted(k_place); k_edge_newton = _unweighted(k_edge_newton); k_local_opt = _unweighted(k_local_opt); k_leaf_ll_grid = _unweighted(k_leaf_ll_grid); k_eval_edge = _unweighted(k_eval_edge)


# ---------------------------------------------------------------------------------------------------------------- engine
FAST_WALK = False


COLONY_ERROR = 0.01                         # read error of colonies (`--samples colonies`). Fixed: a fitted one falls to 0.001, and then a few stray reads in one colony outweigh a branch


class Arrays:
    pass


class Lik:
    """Likelihood engine for one dataset. ref, alt: (n, m) counts. eps: read error; ado: per-allele dropout (scalar or per cell);
    pi1: stationary frequency of the mutant state. Default 0.5 = the symmetric two-state (CFN) model, which is the simulator's
    toggling process (gain and loss at the same rate); a fitted pi1 (~0.08) prices losses ~12x cheaper than gains and moves the
    likelihood's maximum away from the truth (README, 2026-10-11). alpha, K: discrete gamma site rates.
    unseen: an ascertain.Unseen for variant-only input (default None: the sites given are all there is). The arrays then hold one
    extra, last site standing for every genome site that was not written to the file; `wl` is its weight and `m` counts it.
    If unseen.colonies, the samples are colonies and not single cells: no dropout, no amplification error, read error COLONY_ERROR, nothing fitted."""
    PEND = (0.002, 0.01, 0.03, 0.1, 0.3)
    PEND_GRID = (0.01, 0.1)                 # default pendant grid for every scan (speed gate 2026-10-22: recall unchanged on 7 tiers, work x0.61-0.78); None = the full PEND grid

    def __init__(self, ref, alt, eps=0.01, ado=0.2, pi1=0.5, alpha=1.0, K=4, rho=0.0, amp=0.0, amp_f=0.25, unseen=None):
        self.n, self.m = ref.shape; self.unseen = unseen; self.wl = 1.0; self.share = 1.0
        if unseen is not None:
            if _CORE is None or K != 1: raise RuntimeError("variant-only input needs the compiled engine and K = 1")
            self.share = unseen.share(self.m); self.wl = unseen.genome - self.m; self.m += 1        # share: written sites per genome site
        self.rho = rho; self.amp = amp; self.amp_f = amp_f; self.K = K; self.rates = gamma_rates(alpha, K).astype(np.float64)
        self.ref = np.ascontiguousarray(ref, np.int32); self.alt = np.ascontiguousarray(alt, np.int32); self.eps = eps; self._LE = None   # int32 (float64 copies were 2 x 40 GB at 100k x 50k); the kernels get float64 row chunks   # C order once (a Fortran-ordered input made every emission call copy both matrices)
        self.colonies = unseen is not None and unseen.colonies
        if self.colonies: eps, ado, self.rho, self.amp = COLONY_ERROR, 0.0, 0.0, 0.0
        self.set_emissions(eps, ado)
        if pi1 is None: pi1 = float(np.clip((alt >= 2).sum() / max(1, (ref + alt > 0).sum()), 0.02, 0.5))       # crude 'fitted' option
        self.set_pi(pi1); self.n_pass = 0; self.work = 0.0                       # work: pruning-pass equivalents

    def set_pi(self, pi1): self.pi = np.array([1 - pi1, pi1]); self.mu = self.share / (2 * self.pi[0] * self.pi[1])           # lengths are mutations per site of the matrix

    def _total(self, x):
        """Sum over sites of a per-site array, the last site counted `wl` times."""
        return float(x.sum()) if self.wl == 1.0 else float(x.sum()) + (self.wl - 1.0) * float(x[-1])

    def _emission(self, a, r, eps, d, rho=None, amp=None):
        """Single-pass numba version of `_emission_np` (same model, same outputs to rounding). a, r: (n, m) or (n, 1, m);
        d: scalar, (n, 1) or (1, G, 1) -> LE (n, m, 2) / (n, G, m, 2)."""
        rho = self.rho if rho is None else rho; amp = self.amp if amp is None else amp; a = np.asarray(a, np.float64); r = np.asarray(r, np.float64)
        if a.ndim == 3:                                                     # grid: (n, 1, m) counts x (1, G, 1) ADO
            n, m = a.shape[0], a.shape[2]; D = np.broadcast_to(np.asarray(d, np.float64), (n, np.asarray(d).shape[1], 1))[:, :, 0]; G = D.shape[1]
            a = np.ascontiguousarray(a[:, 0]); r = np.ascontiguousarray(r[:, 0]); LE = np.empty((n, G, m, 2)); lc = np.empty((n, G)); k_emission(a, r, self._junk(a, r), eps, np.ascontiguousarray(D), rho, amp, self.amp_f, LE, lc); return LE, lc
        n, m = a.shape; D = np.ascontiguousarray(np.broadcast_to(np.asarray(d, np.float64).reshape(-1, 1) if np.ndim(d) else d, (n, 1)))
        a = np.ascontiguousarray(a); r = np.ascontiguousarray(r); LE = np.empty((n, 1, m, 2)); lc = np.empty((n, 1)); k_emission(a, r, self._junk(a, r), eps, D, rho, amp, self.amp_f, LE, lc); return LE[:, 0], lc[:, 0]

    def _emission_lin(self, a, r, eps, d, rho=None, amp=None):
        """Linear-space emissions scaled to max 1 per cell-site (the compiled table-driven kernel): (n, m, 2) / (n, G, m, 2) and
        the dropped log scale (n,) / (n, G). exp(_emission(...)) to rounding, without the log/exp per cell-site. Computed in row
        chunks so the float64 count copies and the outlier term never exceed ~1.6 GB each (the count matrices are stored as int32)."""
        rho = self.rho if rho is None else rho; amp = self.amp if amp is None else amp; a = np.asarray(a); r = np.asarray(r); three = a.ndim == 3
        if three:
            n, m = a.shape[0], a.shape[2]; D = np.ascontiguousarray(np.broadcast_to(np.asarray(d, np.float64), (n, np.asarray(d).shape[1], 1))[:, :, 0]); G = D.shape[1]
            a = a[:, 0]; r = r[:, 0]; E = np.empty((n, G, m, 2)); lc = np.empty((n, G))
        else:
            n, m = a.shape; D = np.ascontiguousarray(np.broadcast_to(np.asarray(d, np.float64).reshape(-1, 1) if np.ndim(d) else d, (n, 1))); E = np.empty((n, 1, m, 2)); lc = np.empty((n, 1))
        CH = int(os.environ.get("PHYLO_EMIS_CHUNK_ROWS", "0")) or max(1, int(2e8 // max(m, 1)))   # rows per chunk (env override for tests)
        JO = self._junk_own() if (a.shape == self.alt.shape and a.__array_interface__["data"][0] == self.alt.__array_interface__["data"][0] and r.__array_interface__["data"][0] == self.ref.__array_interface__["data"][0] and a.strides == self.alt.strides and r.strides == self.ref.strides) else None
        for i0 in range(0, n, CH):
            i1 = min(n, i0 + CH); ac = np.ascontiguousarray(a[i0:i1], np.float64); rc = np.ascontiguousarray(r[i0:i1], np.float64)
            _CORE.k_emission_lin(ac, rc, (JO[i0:i1] if JO is not None else self._junk(ac, rc, cache=(n <= CH))), eps, np.ascontiguousarray(D[i0:i1]), rho * self.share, rho, amp * self.share, self.amp_f, E[i0:i1], lc[i0:i1])
        return (E, lc) if three else (E[:, 0], lc[:, 0])

    @property
    def LE(self):
        """Scaled log emissions (n, m, 2); computed from leafP on demand when the compiled engine produced the emissions."""
        if self._LE is None: self._LE = np.log(np.maximum(np.asarray(self.leafP, np.float64), 1e-300))
        return self._LE

    @LE.setter
    def LE(self, v): self._LE = v

    def LE_rows(self, rows):
        """lik.LE[rows] without building the whole (n, m, 2) array when it does not exist yet: the same elementwise log of the same
        float64 values, so the rows are bit-identical. A forked region worker that read lik.LE built its own private copy of the
        full array (16 bytes per cell-site per worker, after every emission refit). PHYLO_LE_ROWS=0: the old full-array read."""
        if self._LE is not None or os.environ.get("PHYLO_LE_ROWS", "1") in ("", "0"): return self.LE[rows]
        return np.log(np.maximum(np.asarray(self.leafP[rows], np.float64), 1e-300))

    def _junk_own(self):
        """The outlier term for the dataset's own count matrices (never mutated after construction), computed once and kept (8 bytes per
        cell-site). Above 2e8 / m cells `_junk` used to recompute it on every emission evaluation, three gammaln per cell-site: 10 s per
        1e8 cell-sites, about 66 times per emission fit, single-threaded, i.e. roughly 1.8 h per fit at 100k x 10k, six times the
        likelihood passes of the fit. Filled from log-factorial tables indexed by the integer counts: the same doubles as the gammaln
        expression (checked equal bit for bit), 3 times faster. PHYLO_JUNK_CACHE=0, or counts above 1e7: the old path (returns None)."""
        J = getattr(self, "_junk_full", None)
        if J is None:
            if os.environ.get("PHYLO_JUNK_CACHE", "1") == "0" or self.n * self.m == 0: return None
            m = self.alt.shape[1]; M = int(self.alt.max()) + int(self.ref.max()) + 1
            if M > 10_000_000 or int(self.alt.min()) < 0 or int(self.ref.min()) < 0: return None
            from scipy.special import gammaln
            x = np.arange(M, dtype=np.float64); LG = np.log(x + 1); GL = gammaln(x + 1); J = np.empty((self.n, m)); B = max(1, int(2e7 // max(m, 1)))
            for i in range(0, self.n, B):
                ai = self.alt[i:i + B]; ri = self.ref[i:i + B]; ci = ai + ri; J[i:i + B] = -LG[ci] - (GL[ci] - GL[ai] - GL[ri])
            self._junk_full = J
        return J

    def _junk(self, a, r, cache=True):
        """Outlier term of the emission (uniform allele fraction, minus the dropped binomial coefficient); depends on the counts only,
        so it is computed once per count matrix (cached on shape + a few entries; not cached for row chunks of a large matrix)."""
        from scipy.special import gammaln
        if not cache: cov = a + r; return np.ascontiguousarray(-np.log(cov + 1) - (gammaln(cov + 1) - gammaln(a + 1) - gammaln(r + 1)))
        key = (a.shape, float(a.sum()), float(r.sum()))
        if getattr(self, "_junk_key", None) != key:
            cov = a + r; self._junk_val = np.ascontiguousarray(-np.log(cov + 1) - (gammaln(cov + 1) - gammaln(a + 1) - gammaln(r + 1))); self._junk_key = key
        return self._junk_val

    def _emission_np(self, a, r, eps, d, rho=None, amp=None):
        """log P(reads | genotype) up to the binomial coefficient for alt/ref count arrays and per-row ADO d (broadcastable);
        scaled to max 0 per cell-site; uncovered sites: 0, 0 (uninformative). Genotype 1 = heterozygous: with prob w0 both
        alleles amplified (allele fraction 1/2), with prob w1 each one allele dropped (reads look homozygous ref / alt).
        rho: outlier mixture -- with prob rho the cell-site is 'junk' (allele fraction uniform on [0,1], whatever the genotype),
        which absorbs amplification errors that propagate to a fraction of the reads; fitted from data like eps and ADO."""
        cov = a + r; rho = self.rho if rho is None else rho
        def logB(p): return a * np.log(p) + r * np.log(1 - p)
        w0 = (1 - d) ** 2 / (1 - d ** 2); w1 = d * (1 - d) / (1 - d ** 2)
        L0 = logB(eps); L1 = np.logaddexp(np.logaddexp(np.log(w0) + cov * np.log(0.5), np.log(w1) + logB(eps)), np.log(w1) + logB(1 - eps))
        amp = self.amp if amp is None else amp
        if amp > 0: L0 = np.logaddexp(np.log1p(-amp) + L0, np.log(amp) + logB(self.amp_f))   # amplification error: a ref/ref cell-site where a fraction amp_f of the reads carry the alt base (first-cycle error: 1/4)
        if rho > 0:
            from scipy.special import gammaln
            junk = -np.log(cov + 1) - (gammaln(cov + 1) - gammaln(a + 1) - gammaln(r + 1))      # uniform allele fraction, minus the dropped binomial coefficient
            L0 = np.logaddexp(np.log1p(-rho) + L0, np.log(rho) + junk); L1 = np.logaddexp(np.log1p(-rho) + L1, np.log(rho) + junk)
        L0, L1 = np.broadcast_arrays(L0, L1); LE = np.stack([L0, L1], -1); LE = np.where((cov > 0)[..., None], LE, 0.0); mx = LE.max(-1, keepdims=True)
        return LE - mx, mx[..., 0].sum(-1)                              # (scaled log emissions, dropped per-row constant)

    def set_emissions(self, eps, ado):
        self.eps = eps; self.ado = np.broadcast_to(np.asarray(ado, np.float64), (self.n,)).copy()
        if _CORE is not None:
            E, self.lconst = self._emission_lin(self.alt, self.ref, eps, self.ado[:, None])
            if self.unseen is not None: E, self.lconst = self.unseen.extend(E, self.lconst, self.ado, self.rho, self.amp)
            self.leafP = np.ascontiguousarray(E); self._LE = None; return
        self.LE, self.lconst = self._emission(self.alt, self.ref, eps, self.ado[:, None]); self.leafP = np.ascontiguousarray(np.exp(self.LE), dtype=DTYPE)   # (n, m, 2); lconst (n,)

    def set_gl(self, LE):
        """Use externally computed genotype log-likelihoods (n, m, 2: ref/ref, ref/alt; natural log) as the leaf emissions, e.g. a
        caller's or simulator's GLs that encode an amplification-error model our read-count emission lacks. Disables fitting."""
        LE = np.asarray(LE, float); mx = LE.max(-1, keepdims=True); self.LE = LE - mx; self.lconst = mx[..., 0].sum(-1) if self.wl == 1.0 else mx[..., 0].sum(-1) + (self.wl - 1.0) * mx[:, -1, 0]; self.leafP = np.ascontiguousarray(np.exp(self.LE), dtype=DTYPE); self.fixed_gl = True

    def fit_emissions(self, bt, eps_grid=(0.001, 0.002, 0.005, 0.01, 0.02, 0.04), ado_grid=None, rounds=2, per_cell=True, rho_grid=(0.0, 0.001, 0.003, 0.01, 0.03, 0.1), amp_grid=(0.0, 0.001, 0.003, 0.01, 0.03, 0.05, 0.1)):
        """Profile-likelihood fit of the read error rate (global) and ADO (per cell) on the given tree, branch lengths fixed.
        Error: one pass per grid value. ADO: one set of partials, then every cell is re-scored with k_leaf_ll for each grid value
        (its up partial does not depend on its own emissions), i.e. a coordinate-ascent step for all cells at once."""
        if getattr(self, "fixed_gl", False): return
        if self.colonies: return self.eps, self.ado
        if ado_grid is None: ado_grid = (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6) if self.unseen is None else (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6)   # 0: colonies have no allelic dropout
        for _ in range(rounds):
            best = (-np.inf, self.eps)
            for e in eps_grid:
                self.set_emissions(e, self.ado); ll = self.loglik(bt) + self.lconst.sum()
                if ll > best[0]: best = (ll, e)
            self.set_emissions(best[1], self.ado)
            if rho_grid is not None:                                        # outlier fraction (global)
                best = (-np.inf, self.rho)
                for q in rho_grid:
                    self.rho = q; self.set_emissions(self.eps, self.ado); ll = self.loglik(bt) + self.lconst.sum()
                    if ll > best[0]: best = (ll, q)
                self.rho = best[1]; self.set_emissions(self.eps, self.ado)
            if amp_grid is not None:                                        # amplification-error fraction (global): ref/ref sites with a quarter of the reads alt
                best = (-np.inf, self.amp)
                for q in amp_grid:
                    self.amp = q; self.set_emissions(self.eps, self.ado); ll = self.loglik(bt) + self.lconst.sum()
                    if ll > best[0]: best = (ll, q)
                self.amp = best[1]; self.set_emissions(self.eps, self.ado)
            if not per_cell: 
                best = (-np.inf, None)
                for d in ado_grid:
                    self.set_emissions(self.eps, d); ll = self.loglik(bt) + self.lconst.sum()
                    if ll > best[0]: best = (ll, d)
                self.set_emissions(self.eps, best[1]); continue
            A, P, ls, U, lu = self.partials(bt); T = self._T(A.t); G = len(ado_grid); out = np.empty((self.n, G)); cg = np.empty((self.n, G)); leaf_idx = np.array([A.idx[x] for x in range(self.n)])
            for g, d in enumerate(ado_grid):                                # one grid value at a time: the (n, G, m, 2) emission grid was the memory peak of a run (160 B per cell-site, twice)
                if _CORE is not None:
                    E1, c1 = self._emission_lin(self.alt[:, None], self.ref[:, None], self.eps, np.asarray([d])[None, :, None])
                    if self.unseen is not None: E1, c1 = self.unseen.extend(E1[:, 0], c1[:, 0], np.full(self.n, d), self.rho, self.amp); E1 = np.ascontiguousarray(E1[:, None]); c1 = c1[:, None]
                else: LE1, c1 = self._emission(self.alt[:, None], self.ref[:, None], self.eps, np.asarray([d])[None, :, None]); E1 = np.ascontiguousarray(np.exp(LE1))   # (n, 1, m, 2), (n, 1)
                o1 = np.empty((self.n, 1)); k_leaf_ll_grid(U, lu, leaf_idx, T, self.pi, E1, o1, self.wl); out[:, g] = o1[:, 0]; cg[:, g] = c1[:, 0]
            self.set_emissions(self.eps, np.asarray(ado_grid)[np.argmax(out + cg, 1)]); self.work += G * self.n / (3 * A.N) * 0.5
        return self.eps, self.ado

    # ------------------------------------------------------------ tree arrays
    def arrays(self, bt: BLTree, slots=None, root=None):
        """Root at an internal node; compact indices (leaves keep ids < n, internals n.. in BFS order, dummy = N).
        slots=(idx, free, N): persistent slot assignment for a LikState — internal nodes keep their slot across tree edits, new
        ones take a free slot, nodes no longer in the tree release theirs; arrays are sized to the fixed capacity N + 1."""
        t = bt.t; nodes = sorted(t.adj); internals = [v for v in nodes if not t.is_leaf(v)]
        root = root if (root is not None and root in t.adj and not t.is_leaf(root)) else (internals[0] if internals else nodes[0])
        order = [root]; par = {root: None}; h = 0
        while h < len(order):                                                           # BFS with an index (list.pop(0) was O(n) per node)
            v = order[h]; h += 1
            for w in t.adj[v]:
                if w not in par: par[w] = v; order.append(w)
        ints = [v for v in order if not t.is_leaf(v)]
        if slots is None: idx = {v: v for v in order if t.is_leaf(v)}; idx.update({v: self.n + k for k, v in enumerate(ints)}); N = self.n + len(ints)
        else:
            idx, free, N = slots; alive = set(order)
            for v in [v for v in idx if v not in alive]: free.append(idx.pop(v))
            for v in order:
                if v not in idx: idx[v] = v if t.is_leaf(v) else free.pop()
        A = Arrays(); A.N = N; A.idx = idx; A.inv = {i: v for v, i in idx.items() if v in par}; A.root = idx[root]; A.root_node = root
        A.par = np.full(N + 1, N, np.int64); A.t = np.zeros(N + 1); depth = np.zeros(N + 1, np.int64); live = np.zeros(N + 1, bool)
        ch = [[] for _ in range(N + 1)]
        for v in order:
            i = idx[v]; live[i] = True
            if par[v] is not None: j = idx[par[v]]; A.par[i] = j; A.t[i] = bt.length(v, par[v]); depth[i] = depth[j] + 1; ch[j].append(i)
        A.children = np.full((N + 1, 3), N, np.int64); A.sib = np.full((N + 1, 2), N, np.int64)
        for i in range(N):
            for j, c in enumerate(ch[i]): A.children[i, j] = c
            if live[i] and A.par[i] != N:
                for j, c in enumerate([c for c in ch[A.par[i]] if c != i]): A.sib[i, j] = c
        A.post = np.array([idx[v] for v in reversed(order) if not t.is_leaf(v)], np.int64)       # children before parents
        A.pre = np.array([idx[v] for v in order[1:]], np.int64)                                  # parents before children
        A.kids = np.array([i for i in range(N) if live[i] and A.par[i] != N], np.int64)          # one per edge (child end)
        A.live = live; A.depth = depth; return A

    def _T(self, t): return _all_trans(np.asarray(t, np.float64), self.rates, self.mu, self.pi)

    # ------------------------------------------------------------ passes
    def _block(self):
        """Site block for the passes: ~2 blocks per thread, at least 64 sites."""
        import numba; return max(64, -(-self.m // (2 * numba.get_num_threads())))

    scratch = None     # (P, ls, U, lu) of at least A.N + 1 rows: the full passes write into these arrays instead of allocating (the caller owns them and what they held is lost)

    def _buf(self, A):
        s = self.scratch; return s if (s is not None and s[0].shape[0] >= A.N + 1 and s[0].shape[1:] == (self.m, self.K, 2)) else None

    def postorder(self, A, T=None):
        T = self._T(A.t) if T is None else T; s = self._buf(A)
        if s is None: P = np.empty((A.N + 1, self.m, self.K, 2), DTYPE); ls = np.empty((A.N + 1, self.m))
        else: P = s[0][:A.N + 1]; ls = s[1][:A.N + 1]
        k_post(A.post, A.children, T, self.leafP, P, ls, self._block()); self.n_pass += 1; self.work += 1; return P, ls

    def preorder(self, A, P, ls, T=None):
        T = self._T(A.t) if T is None else T; s = self._buf(A)
        if s is None or P.base is not s[0]: U = np.empty_like(P); lu = np.empty_like(ls)
        else: U = s[2][:A.N + 1]; lu = s[3][:A.N + 1]
        k_pre(A.pre, A.par, A.sib, T, P, ls, U, lu, A.root, self._block()); self.n_pass += 1; self.work += 1; return U, lu

    def loglik(self, bt: BLTree, A=None):
        A = self.arrays(bt) if A is None else A; P, ls = self.postorder(A); out = np.empty(self.m); k_root_ll(P, ls, A.root, self.pi, out); return self._total(out)

    def partials(self, bt: BLTree):
        A = self.arrays(bt); T = self._T(A.t); P, ls = self.postorder(A, T); U, lu = self.preorder(A, P, ls, T); return A, P, ls, U, lu

    def state(self, bt: BLTree, bufs=None, leaves=None): return LikState(self, bt, bufs=bufs, leaves=leaves)

    @staticmethod
    def _st(state): return state.tuple() if isinstance(state, LikState) else state

    # ------------------------------------------------------------ placement queries
    def place_all(self, bt, part, lpart, pend=PEND, frac=0.5, state=None, refine_top=0, refine_margin=5.0, kids=None):
        """Score attaching a unit (part (m,K,2), lpart (m,K)) on every edge of bt (or the subset `kids`, child-end indices), over
        a grid of pendant lengths. With refine_top=k, the k best edges (within refine_margin of the best) get the three adjacent
        lengths optimised by Newton (as RAxML does) and their scores replaced by the optimised log-likelihood.
        Returns dict(edges=[(child, parent)], ll (E,G), best_ll (E,), best_pend (E,), frac (E,), probs (E,), A)."""
        if isinstance(state, LikState): A = state.A; kids = A.kids if kids is None else np.asarray(kids, np.int64); state.ensure(kids); A, P, ls, U, lu = state.tuple()
        else: A, P, ls, U, lu = self.partials(bt) if state is None else state; kids = A.kids if kids is None else np.asarray(kids, np.int64)
        if pend is Lik.PEND and getattr(self, "pend_grid", None): pend = tuple(self.pend_grid)                      # lik.pend_grid (a shorter grid) applies to ADD/REPLACE scans too, not only SPR
        te = A.t[kids]; pend = np.asarray(pend, np.float64); assert len(A.kids) > 2, "place_all needs a tree with an internal node (>= 3 leaves)"
        out = np.empty((len(kids), len(pend))); Bu = np.empty((len(pend), self.m, self.K, 2), DTYPE); k_unit_grid(self._T(pend), np.ascontiguousarray(part), Bu)
        k_place(kids, self._T(te * frac), self._T(te * (1 - frac)), Bu, P, ls, U, lu, lpart, self.pi, out, self.wl); self.work += len(kids) * (len(pend) + 1) / (3 * A.N)
        best = out.argmax(1); lls = out[np.arange(len(kids)), best]; bp = pend[best].copy(); fr = np.full(len(kids), frac); el = te.copy()
        if refine_top:
            top = np.argsort(-lls)[:refine_top]; top = [i for i in top if lls[i] >= lls[top[0]] - refine_margin]
            for i in top:
                v = kids[i]; c = self._total(ls[v] + lu[v] + lpart) - self.m * np.log(self.K)
                ta, tb, tx, ll = k_local_opt(P[v], U[v], part, c, te[i] * frac, te[i] * (1 - frac), bp[i], self.rates, self.mu, self.pi, 2, 4, 1e-6, 3.0, self.wl); self.work += 40 / (3 * A.N)
                if ll > lls[i]: lls[i] = ll; bp[i] = tx; fr[i] = ta / (ta + tb); el[i] = ta + tb
        z = lls - lls.max(); pr = np.exp(z); pr /= pr.sum()
        return dict(edges=[(A.inv[c], A.inv[A.par[c]]) for c in kids], ll=out, best_ll=lls, best_pend=bp, frac=fr, elen=el, probs=pr, A=A)

    def leaf_partial(self, x):
        return np.ascontiguousarray(np.repeat(self.leafP[x][:, None], self.K, 1)), np.zeros(self.m)

    def place_leaf(self, bt, x, state=None, **kw):
        part, lp = self.leaf_partial(x); return self.place_all(bt, part, lp, state=state, **kw)

    @staticmethod
    def apply_insert(bt, x, r, i=None):
        """Insert leaf x at edge i of a place_all result (default: the best edge), with its lengths."""
        i = int(r["best_ll"].argmax()) if i is None else i; u, v = r["edges"][i]
        return bt.insert_leaf(x, u, v, float(r["best_pend"][i]), float(r["frac"][i]), float(r["elen"][i]))

    @staticmethod
    def apply_spr(bt, s, p, r, i=None):
        i = int(r["best_ll"].argmax()) if i is None else i; u, v = r["edges"][i]
        bt.spr(s, p, u, v, pendant=float(r["best_pend"][i]), frac=float(r["frac"][i]), elen=float(r["elen"][i]))

    def root_ll(self, state):
        if isinstance(state, LikState): state.ensure_down(state.A.root)
        A, P, ls, U, lu = self._st(state); out = np.empty(self.m); k_root_ll(P, ls, A.root, self.pi, out); return self._total(out)

    def replace_leaf(self, bt, x, cur_ll=None, **kw):
        """Misfit query: remove placed leaf x, score every edge for it. Adds cur_ll (exact current log-lik), gain (= best -
        current), cur_edge, cur_idx (its current edge in the scan)."""
        p = next(iter(bt.t.adj[x])); a, b = [v for v in bt.t.adj[p] if v != x]
        if cur_ll is None: cur_ll = self.loglik(bt)
        bt2 = bt.copy(); bt2.remove_leaf(x); r = self.place_leaf(bt2, x, **kw)
        i = {edge_key(*e): k for k, e in enumerate(r["edges"])}[edge_key(a, b)]
        r["cur_ll"] = cur_ll; r["gain"] = float(r["best_ll"].max() - cur_ll); r["cur_edge"] = (a, b); r["cur_idx"] = i; return r

    def subtree_partial(self, bt, s, p, state=None):
        """Partial of the subtree on s's side of edge (s,p), evaluated at s (a 'unit' for regrafting)."""
        if isinstance(state, LikState): return self.dpart(state, p, s)
        A, P, ls, U, lu = self.partials(bt) if state is None else state; i, j = A.idx[s], A.idx[p]
        if A.par[i] == j: return P[i], ls[i]
        return U[j], lu[j]


    # ------------------------------------------------------------ local (radius-limited) queries: O(radius x sites), not O(nodes x sites)
    def dpart(self, state, x, y):
        """Directional partial of the current tree: component containing y when edge (x,y) is cut, evaluated at y; (part, logscale)."""
        if isinstance(state, LikState):
            A = state.A; i, j = A.idx[x], A.idx[y]
            if A.par[j] == i: state.ensure_down(j); return state.P[j], state.ls[j]
            assert A.par[i] == j; state.ensure_up(i); return state.U[i], state.lu[i]
        A, P, ls, U, lu = state; i, j = A.idx[x], A.idx[y]
        if A.par[j] == i: return P[j], ls[j]
        assert A.par[i] == j; return U[i], lu[i]

    def local_kids(self, bt, state, start_nodes, radius):
        """Child-end indices of edges within `radius` edges of any start node (for place_all(kids=...))."""
        A = state.A if isinstance(state, LikState) else state[0]; seen = {}; dq = []
        for v in start_nodes: seen[v] = 0; dq.append(v)
        while dq:
            v = dq.pop(0)
            if seen[v] >= radius: continue
            for w in bt.t.adj[v]:
                if w not in seen: seen[w] = seen[v] + 1; dq.append(w)
        return np.array(sorted({A.idx[v] for v in seen if A.par[A.idx[v]] != A.N} | {A.idx[w] for v in seen for w in bt.t.adj[v] if w in seen and A.par[A.idx[w]] == A.idx[v]}), np.int64)

    def spr_local(self, bt, s, p, radius, state, pend=None, frac=0.5, refine_top=3, refine_margin=5.0, targets=None, sites=None):
        """Regraft scores for the subtree on s's side of (s,p) on every edge of the pruned tree within `radius` edges of the
        prune point, with the pruned tree's partials computed incrementally along the walk (RAxML-style). `targets` (edge keys)
        adds far-away edges: the walk follows the paths to them and scores them too ("jumps" proposed by a cheap heuristic).
        Same return format as place_all (edges are (u, v) pairs of tree node ids; the merged edge is included at distance 0)."""
        if _CORE is not None and isinstance(state, LikState): return self._spr_local_core(bt, s, p, radius, state, pend, frac, refine_top, refine_margin, targets, sites)
        if isinstance(state, LikState) and FAST_WALK: return self._spr_local_fast(bt, s, p, radius, state, pend, frac, refine_top, refine_margin, targets)   # off: at 2048 cells the generic walk is kernel-bound (10.7 ms/candidate) and the planning overhead makes the single-kernel version slower (13.5 ms)
        a, b = [v for v in bt.t.adj[p] if v != s]; unit, lunit = self.dpart(state, p, s); L0 = bt.length(s, p)
        allowed = set(); targets = set(targets) if targets else set()
        if targets:                                                                         # nodes on the paths from a / b to each target edge (never through p)
            for start in (a, b):
                par = {start: None}; dq = [start]
                while dq:
                    u = dq.pop(0)
                    for w in bt.t.adj[u]:
                        if w != p and w not in par: par[w] = u; dq.append(w)
                for (u, v) in targets:
                    for x in (u, v):
                        while x in par and x is not None: allowed.add(x); x = par[x]
        pend = np.asarray(pend if pend is not None else sorted(set(getattr(self, "pend_grid", None) or (0.002, 0.01, 0.03, 0.1, 0.3)) | {L0}), np.float64); Tg = self._T(pend); G = len(pend)   # pend_grid: a smaller pendant grid (the Newton refinement finishes the job)
        Bu = np.empty((G, self.m, self.K, 2), DTYPE); k_unit_grid(Tg, unit, Bu)
        Da, la = self.dpart(state, p, a); Db, lb = self.dpart(state, p, b)                 # unchanged sides of the merged edge
        edges = []; lls = []; sides = []                                                    # sides: (near, lnear, far, lfar, elen) per edge for refinement
        def ev(near, lnear, far, lfar, elen, u, v):
            out = np.empty(G); Tn = self._T(np.array([elen * frac]))[0]; Tf = self._T(np.array([elen * (1 - frac)]))[0]
            k_eval_edge(near, lnear, far, lfar, Tn, Tf, Bu, lunit, self.pi, out, self.wl); self.work += (G + 1) / (3 * _N(state)) * 1.0
            edges.append((u, v)); lls.append(out); sides.append((near, lnear, far, lfar, elen))
        ev(Da, la, Db, lb, bt.length(a, p) + bt.length(b, p), a, b)
        # walk into a's component carrying the near side (= everything on b's side plus what we pass), then into b's component
        for start, other, Dother, lother, t_other in ((a, b, Db, lb, bt.length(b, p)), (b, a, Da, la, bt.length(a, p))):
            # near side at `start` for edges leaving start: product of T(merged-edge part)·D_other and the other neighbour's unchanged partial
            frontier = [(start, other, Dother, lother, t_other + bt.length(start, p), 1)]   # (node u, predecessor w, D[u->w] evaluated at w, its scale, length(u,w), depth)
            while frontier:
                u, w, Dw, lw, tw, depth = frontier.pop(0)
                if bt.t.is_leaf(u) or (depth > radius and u not in allowed): continue
                nb = [x for x in bt.t.adj[u] if x != w and x != p]
                for v in nb:
                    if depth > radius and v not in allowed: continue
                    sibs = [x for x in nb if x != v]; near = np.empty_like(Dw); lnear = np.empty_like(lw)
                    Dsib, lsib = self.dpart(state, u, sibs[0]); Tprev = self._T(np.array([tw]))[0]; Tsib = self._T(np.array([bt.length(u, sibs[0])]))[0]
                    k_near_step(Dw, lw, Tprev, Dsib, lsib, Tsib, near, lnear); self.work += 2.0 / (3 * _N(state))
                    if depth <= radius or edge_key(u, v) in targets:
                        far, lfar = self.dpart(state, u, v); ev(near, lnear, far, lfar, bt.length(u, v), u, v)
                    frontier.append((v, u, near, lnear, bt.length(u, v), depth + 1))
        ll = np.array(lls); best = ll.argmax(1); best_ll = ll[np.arange(len(ll)), best]; bp = pend[best].copy(); fr = np.full(len(ll), frac); el = np.array([sd[4] for sd in sides])
        if refine_top:
            gate = getattr(self, "refine_gate", None); order = [int(i) for i in np.argsort(-best_ll) if gate is None or i != 0]   # refine gate: the current edge (index 0) is never refined (that is branch-length optimisation, not a move) and alternatives only if their grid score is within `gate` of the current edge's
            top = order[:refine_top]; top = [i for i in top if best_ll[i] >= best_ll[top[0]] - refine_margin and (gate is None or best_ll[i] >= best_ll[0] - gate)] if top else []
            for i in top:
                near, lnear, far, lfar, elen = sides[i]; c = self._total(lnear + lfar + lunit) - self.m * np.log(self.K)
                ta, tb, tx, l2 = k_local_opt(np.ascontiguousarray(near), np.ascontiguousarray(far), np.ascontiguousarray(unit), c, elen * frac, elen * (1 - frac), bp[i], self.rates, self.mu, self.pi, 2, 4, 1e-6, 3.0, self.wl); self.work += 40 / (3 * _N(state))
                if l2 > best_ll[i]: best_ll[i] = l2; bp[i] = tx; fr[i] = ta / (ta + tb); el[i] = ta + tb
        z = best_ll - best_ll.max(); pr = np.exp(z); pr /= pr.sum()
        return dict(edges=edges, ll=ll, best_ll=best_ll, best_pend=bp, frac=fr, elen=el, probs=pr, cur_idx=0)

    def _spr_local_core(self, bt, s, p, radius, st, pend=None, frac=0.5, refine_top=3, refine_margin=5.0, targets=None, sites=None):
        """spr_local in the compiled engine: the walk is planned and run over the slot arrays (neighbours in slot order: parent,
        then children), the partials it needs are filled on the way, the edges of one BFS level are scored in parallel, and
        the top edges are refined, all in one call. Same return format as the generic path (edge 0 = the merged edge)."""
        A = st.A; idx = A.idx; inv = A.inv; par = A.par; a, b = [v for v in bt.t.adj[p] if v != s]; tgt = []
        if targets:
            for (u, v) in targets:
                if u in idx and v in idx:
                    iu, iv = idx[u], idx[v]
                    if par[iu] == iv: tgt.append(iu)
                    elif par[iv] == iu: tgt.append(iv)
        L0 = bt.length(s, p); pend = np.asarray(pend if pend is not None else sorted(set(getattr(self, "pend_grid", None) or (0.002, 0.01, 0.03, 0.1, 0.3)) | {L0}), np.float64); gate = getattr(self, "refine_gate", None)
        s_idx, n_act, w_s = (np.zeros(0, np.int64), 0, 0.0) if sites is None else (np.ascontiguousarray(sites[0], np.int64), int(sites[1]), float(sites[2]))   # sparse walk: (site indices: active then sampled, #active, sample weight)
        eu, ev, ll, best_ll, bp, fr, el, w, we, nvis, nsc = _CORE.spr_walk(int(idx[s]), int(idx[p]), int(idx[a]), int(idx[b]), int(radius), np.asarray(tgt, np.int64), pend, self.rates, float(self.mu), self.pi, float(frac), int(refine_top), float(refine_margin), None if gate is None else float(gate), s_idx, n_act, w_s, self.wl,
                                                            par, A.children, A.sib, A.t, st.T, st.P, st.ls, st.U, st.lu, st.valid_down, st.up_epoch, int(st.epoch), int(self.n), int(st.n_live))
        self.work += w; st.ensure_work = getattr(st, "ensure_work", 0.0) + we; self.n_visit = getattr(self, "n_visit", 0) + int(nvis); self.n_scored = getattr(self, "n_scored", 0) + int(nsc); z = best_ll - best_ll.max(); pr = np.exp(z); pr /= pr.sum()
        return dict(edges=[(inv[int(u)], inv[int(v)]) for u, v in zip(eu, ev)], ll=ll, best_ll=best_ll, best_pend=bp, frac=fr, elen=el, probs=pr, cur_idx=0, sparse=sites is not None)

    def spr_local_batch(self, bt, cands, radius, st, targets_list, pend=None, frac=0.5, refine_top=3, refine_margin=5.0):
        """K spr_local calls at once in the compiled engine (candidates planned, their partials filled serially, the walks run in
        parallel over the candidates on the frozen state). Same result dicts as spr_local, in candidate order."""
        A = st.A; idx = A.idx; inv = A.inv; par = A.par; gate = getattr(self, "refine_gate", None); grid = tuple(getattr(self, "pend_grid", None) or (0.002, 0.01, 0.03, 0.1, 0.3))
        cv = []; tg_flat = []; tg_off = [0]; pd_flat = []; pd_off = [0]
        for (s, p), targets in zip(cands, targets_list):
            a, b = [v for v in bt.t.adj[p] if v != s]; cv.append((idx[s], idx[p], idx[a], idx[b]))
            if targets:
                for (u, v) in targets:
                    if u in idx and v in idx:
                        iu, iv = idx[u], idx[v]
                        if par[iu] == iv: tg_flat.append(iu)
                        elif par[iv] == iu: tg_flat.append(iv)
            tg_off.append(len(tg_flat)); pd = sorted(set(grid) | {bt.length(s, p)}) if pend is None else list(pend); pd_flat += pd; pd_off.append(len(pd_flat))
        res, we = _CORE.spr_walk_batch(np.asarray(cv, np.int64).reshape(-1, 4), np.asarray(tg_flat, np.int64), np.asarray(tg_off, np.int64), int(radius), np.asarray(pd_flat, np.float64), np.asarray(pd_off, np.int64), self.rates, float(self.mu), self.pi, float(frac), int(refine_top), float(refine_margin), None if gate is None else float(gate), self.wl,
                                       par, A.children, A.sib, A.t, st.T, st.P, st.ls, st.U, st.lu, st.valid_down, st.up_epoch, int(st.epoch), int(self.n), int(st.n_live))
        st.ensure_work = getattr(st, "ensure_work", 0.0) + we; self.work += we; out = []
        for eu, ev, ll, best_ll, bp, fr, el, w, nvis, nsc in res:
            self.work += w; self.n_visit = getattr(self, "n_visit", 0) + int(nvis); self.n_scored = getattr(self, "n_scored", 0) + int(nsc); z = best_ll - best_ll.max(); pr = np.exp(z); pr /= pr.sum()
            out.append(dict(edges=[(inv[int(u)], inv[int(v)]) for u, v in zip(eu, ev)], ll=ll, best_ll=best_ll, best_pend=bp, frac=fr, elen=el, probs=pr, cur_idx=0, sparse=False))
        return out

    def _spr_local_fast(self, bt, s, p, radius, st, pend=None, frac=0.5, refine_top=3, refine_margin=5.0, targets=None):
        """spr_local on the lazy state: the walk is planned in Python over slot arrays (no numpy per visit), the partials it
        needs are ensured, and all transports / scores run in one kernel (`k_spr_walk`). Same results as the generic path."""
        A = st.A; idx = A.idx; inv = A.inv; par = A.par; ch = A.children; t_up = A.t; N = st.N; m, K = self.m, self.K
        adj = bt.t.adj
        def nbrs(i): return [idx[x] for x in adj[inv[i]]]                                   # the tree's own neighbour order, so the walk order (and edge list) equals the generic path's
        def elen(i, j): return t_up[i] if par[i] == j else t_up[j]                         # length of edge (i, j) in slots
        def dspec(i, j):                                                                   # component containing j when (i, j) is cut, evaluated at j: (is_up, slot)
            if par[j] == i: return False, j
            return True, i
        ps, ss = idx[p], idx[s]; a, b = [v for v in bt.t.adj[p] if v != s]; a_, b_ = idx[a], idx[b]        # same a / b order as the generic walk
        tgt_child = set()                                                                  # target edges as their child-end slot
        if targets:
            for (u, v) in targets:
                if u in idx and v in idx:
                    iu, iv = idx[u], idx[v]
                    if par[iu] == iv: tgt_child.add(iu)
                    elif par[iv] == iu: tgt_child.add(iv)
        allowed = set()
        if tgt_child:                                                                      # nodes on the paths from a / b to each target edge, via the rooted arrays (never through p)
            dep = A.depth
            def path(x, y):
                out = set()
                while x != y:
                    if dep[x] >= dep[y]: out.add(x); x = par[x]
                    else: out.add(y); y = par[y]
                out.add(x); return out
            for start in (a_, b_):
                for c in tgt_child:
                    for x in (c, par[c]):
                        pth = path(start, x)
                        if ps not in pth: allowed |= pth
        # plan the walk
        vis = []                                                                           # (u, w, prev, tw, sib, tsib, score, v, tuv)
        for start, other, prev0 in ((a_, b_, -1), (b_, a_, -2)):
            frontier = [(start, other, prev0, elen(other, ps) + elen(start, ps), 1)]
            while frontier:
                u, w, prev, tw, depth = frontier.pop(0)
                if u < self.n: continue                                                      # a leaf: no onward edges
                if depth > radius and u not in allowed: continue
                nb = [x for x in nbrs(u) if x != w and x != ps]
                for v in nb:
                    if depth > radius and v not in allowed: continue
                    sib = [x for x in nb if x != v][0]; score = depth <= radius or (v in tgt_child and par[v] == u) or (u in tgt_child and par[u] == v)
                    vis.append((u, w, prev, tw, sib, elen(u, sib), score, v, elen(u, v))); frontier.append((v, u, len(vis) - 1, elen(u, v), depth + 1))
        nv = len(vis); v_prev = np.array([x[2] for x in vis], np.int64); v_tw = np.array([x[3] for x in vis]); v_tsib = np.array([x[5] for x in vis]); v_score = np.array([x[6] for x in vis], bool); v_tuv = np.array([x[8] for x in vis])
        sib_spec = [dspec(x[0], x[4]) for x in vis]; far_spec = [dspec(x[0], x[7]) for x in vis]
        v_sib_up = np.array([q[0] for q in sib_spec], bool); v_sib = np.array([q[1] for q in sib_spec], np.int64); v_far_up = np.array([q[0] for q in far_spec], bool); v_far = np.array([q[1] for q in far_spec], np.int64)
        for q in sib_spec: (st.ensure_up if q[0] else st.ensure_down)(int(q[1]))
        for q, sc in zip(far_spec, v_score):
            if sc: (st.ensure_up if q[0] else st.ensure_down)(int(q[1]))
        unit, lunit = self.dpart(st, p, s); Da, la = self.dpart(st, p, a); Db, lb = self.dpart(st, p, b)
        L0 = elen(ss, ps); pend = np.asarray(pend if pend is not None else sorted(set(getattr(self, "pend_grid", None) or (0.002, 0.01, 0.03, 0.1, 0.3)) | {L0}), np.float64); G = len(pend)
        Bu = np.empty((G, m, K, 2), DTYPE); k_unit_grid(self._T(pend), unit, Bu)
        n_scored = int(v_score.sum()); e_of_v = np.cumsum(v_score) - 1 + 1                 # scored edge index: 0 = the merged edge (a, b)
        out = np.empty((n_scored + 1, G)); near = np.empty((max(nv, 1), m, K, 2), DTYPE); lnear = np.empty((max(nv, 1), m))
        # edge 0: the merged edge (a, b): near = Da transported? no -- scored directly from the two unchanged sides
        o0 = np.empty(G); tab = elen(a_, ps) + elen(b_, ps); Tn = self._T(np.array([tab * frac]))[0]; Tf = self._T(np.array([tab * (1 - frac)]))[0]
        k_eval_edge(np.ascontiguousarray(Da), la, np.ascontiguousarray(Db), lb, Tn, Tf, Bu, lunit, self.pi, o0, self.wl); out[0] = o0
        if nv: k_spr_walk(nv, v_prev, v_tw, v_sib_up, v_sib, v_tsib, v_score, v_far_up, v_far, v_tuv, e_of_v.astype(np.int64), st.P, st.U, st.ls, st.lu, np.ascontiguousarray(Db), lb, np.ascontiguousarray(Da), la, Bu, lunit, self.rates, self.mu, self.pi, frac, near, lnear, out)
        self.work += nv * 2.0 / (3 * st.n_live) + (n_scored + 1) * (G + 1) / (3 * st.n_live); self.n_visit = getattr(self, "n_visit", 0) + nv; self.n_scored = getattr(self, "n_scored", 0) + n_scored + 1
        edges = [(a, b)] + [(inv[x[0]], inv[x[7]]) for x in vis if x[6]]
        sides = [(Da, la, Db, lb, tab)] + [(near[i], lnear[i], (st.U if v_far_up[i] else st.P)[v_far[i]], (st.lu if v_far_up[i] else st.ls)[v_far[i]], v_tuv[i]) for i in range(nv) if v_score[i]]
        ll = out; best = ll.argmax(1); best_ll = ll[np.arange(len(ll)), best]; bp = pend[best].copy(); fr = np.full(len(ll), frac); el = np.array([sd[4] for sd in sides])
        if refine_top:
            gate = getattr(self, "refine_gate", None); order = [int(i) for i in np.argsort(-best_ll) if gate is None or i != 0]   # refine gate: the current edge (index 0) is never refined (that is branch-length optimisation, not a move) and alternatives only if their grid score is within `gate` of the current edge's
            top = order[:refine_top]; top = [i for i in top if best_ll[i] >= best_ll[top[0]] - refine_margin and (gate is None or best_ll[i] >= best_ll[0] - gate)] if top else []
            for i in top:
                nr, lnr, fr_, lfr, elen_ = sides[i]; c = float((lnr + lfr + lunit).sum() - self.m * np.log(self.K))
                ta, tb, tx, l2 = k_local_opt(np.ascontiguousarray(nr), np.ascontiguousarray(fr_), np.ascontiguousarray(unit), c, elen_ * frac, elen_ * (1 - frac), bp[i], self.rates, self.mu, self.pi, 2, 4, 1e-6, 3.0, self.wl); self.work += 40 / (3 * st.n_live)
                if l2 > best_ll[i]: best_ll[i] = l2; bp[i] = tx; fr[i] = ta / (ta + tb); el[i] = ta + tb
        z = best_ll - best_ll.max(); pr = np.exp(z); pr /= pr.sum()
        return dict(edges=edges, ll=ll, best_ll=best_ll, best_pend=bp, frac=fr, elen=el, probs=pr, cur_idx=0)

    # ------------------------------------------------------------ branch lengths and pi
    def optimize(self, bt: BLTree, rounds=5, damp=0.8, min_len=1e-6, max_len=3.0, max_mult=4.0, tol=0.01):
        """Newton-Raphson on every branch length (analytic first and second derivatives, all edges updated together with
        damping), up to `rounds` times; a round that lowers the likelihood is reverted with half the damping. Each round costs
        two passes plus one for the check. Updates bt.bl in place; returns the final log-likelihood."""
        best_bl = dict(bt.bl); best_ll = self.loglik(bt)
        for r in range(rounds):
            A, P, ls, U, lu = self.partials(bt); kids = A.kids; te = A.t[kids]; out = np.empty((len(kids), 2))
            k_edge_newton(kids, te, self.rates, self.mu, self.pi, P, ls, U, lu, out, self.wl); g1, g2 = out[:, 0], out[:, 1]; self.work += 2 * len(kids) / (3 * A.N)
            step = np.where(g2 < 0, -g1 / np.minimum(g2, -1e-12), np.sign(g1) * te)          # non-concave: move by one length
            new = np.clip(te + damp * step, te / max_mult, te * max_mult); new = np.clip(new, min_len, max_len)
            for c, L in zip(kids, new): bt.bl[edge_key(A.inv[c], A.inv[A.par[c]])] = float(L)
            ll = self.loglik(bt)
            if ll < best_ll - 1e-9: bt.bl = dict(best_bl); damp *= 0.5
            else:
                gain = ll - best_ll; best_bl = dict(bt.bl); best_ll = ll
                if gain < tol: break
        bt.bl = dict(best_bl); return best_ll

    # ------------------------------------------------------------ site focus: which sites carry topological information
    def site_info(self, bt: BLTree):
        """Per-site TOPOLOGICAL information on bt: the site's log-likelihood on the tree minus on the star tree that keeps every
        cell's pendant length (what pendant-edge gains alone explain is topology-independent). False candidate sites (scattered
        carriers) score ~0, sites of a resolved clade score by their support. Charged one pass. All cells must be placed."""
        A = self.arrays(bt); P, ls = self.postorder(A); out = np.empty(self.m); k_root_ll(P, ls, A.root, self.pi, out)
        pend = np.array([bt.length(x, next(iter(bt.t.adj[x]))) for x in range(self.n)]); T = _all_trans(pend, self.rates, self.mu, self.pi)[:, 0]
        LP = np.asarray(self.leafP, np.float64)
        c0 = np.log(T[:, 0, 0, None] * LP[:, :, 0] + T[:, 0, 1, None] * LP[:, :, 1] + 1e-300).sum(0); c1 = np.log(T[:, 1, 0, None] * LP[:, :, 0] + T[:, 1, 1, None] * LP[:, :, 1] + 1e-300).sum(0)
        self.work += 1
        return out - np.logaddexp(np.log(self.pi[0]) + c0, np.log(self.pi[1]) + c1)

    def site_noise_resp(self, bt: BLTree, q_grid=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)):
        """Two-component site model on the current tree: a site is phylogenetic (its likelihood on bt) or non-phylogenetic
        (cells independent with a site-specific alt rate q, fitted per site over q_grid); the mixing weight pi is fitted by
        maximum likelihood over all sites. Returns (responsibility of the noise component per site, pi_hat). Charged one pass."""
        A = self.arrays(bt); P, ls = self.postorder(A); lt = np.empty(self.m); k_root_ll(P, ls, A.root, self.pi, lt)
        LP = np.asarray(self.leafP, np.float64); P0, P1 = LP[:, :, 0], LP[:, :, 1]; lf = np.full(self.m, -np.inf)
        for q in q_grid: np.maximum(lf, np.log((1.0 - q) * P0 + q * P1 + 1e-300).sum(0), out=lf)
        ps = np.linspace(0.01, 0.99, 99); tot = [np.logaddexp(np.log(p) + lf, np.log1p(-p) + lt).sum() for p in ps]; p_hat = float(ps[int(np.argmax(tot))])
        resp = 1.0 / (1.0 + np.exp((np.log1p(-p_hat) + lt) - (np.log(p_hat) + lf))); self.work += 1
        return resp, p_hat

    def subset(self, mask):
        """A Lik over the site columns in `mask` with this engine's fitted parameters (eps, per-cell ADO, rho, amp, pi, rates)."""
        sub = Lik(self.ref[:, mask], self.alt[:, mask], eps=self.eps, ado=self.ado, pi1=float(self.pi[1]), K=self.K, rho=self.rho, amp=self.amp, amp_f=self.amp_f, unseen=self.unseen)
        sub.rates = self.rates.copy(); sub.set_emissions(self.eps, self.ado)
        if getattr(self, "fixed_gl", False): sub.set_gl(self.LE[:, mask])
        sub.pend_grid = getattr(self, "pend_grid", None); sub.refine_gate = getattr(self, "refine_gate", None); return sub

    def over(self, LE):
        """A Lik over other leaves at the same sites: their log partials LE (units, m, 2), this engine's rate and last-site weight."""
        z = np.zeros(LE.shape[:2]); L = Lik(z, z, eps=self.eps, ado=0.1, K=1, pi1=float(self.pi[1])); L.wl = self.wl; L.share = self.share; L.set_pi(float(self.pi[1])); L.set_gl(LE); L.work = 0.0; return L

    def fit_pi(self, bt: BLTree, grid=(0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35)):
        """Choose pi1 by profile likelihood on the given tree (branch lengths fixed)."""
        best = (-np.inf, None)
        for p1 in grid:
            self.set_pi(p1); ll = self.loglik(bt)
            if ll > best[0]: best = (ll, p1)
        self.set_pi(best[1]); return best


def _N(state):
    """Live node count of a state (tuple or LikState), for work accounting."""
    return state.n_live if isinstance(state, LikState) else state[0].N


class LikState:
    """Persistent partial likelihoods of a tree that is being edited: down partials (P, ls) and up partials (U, lu) in slot
    arrays of fixed capacity, recomputed LAZILY. After a tree edit, `rebuild(bt)` re-derives the node arrays with stable slots,
    invalidates the down partials of every node whose parent, children or branch length changed and of their ancestors, and
    invalidates all up partials (epoch); `ensure_down(i)` / `ensure_up(i)` then recompute only what a query touches, walking the
    paths (O(depth x sites) per node instead of a full O(nodes x sites) pass). Unpacks like the (A, P, ls, U, lu) tuple."""
    def __init__(self, lik, bt, bufs=None, leaves=None):
        self.leaf_rows = None if leaves is None else np.array(sorted(int(x) for x in leaves), np.int64)   # a state of a tree on a subset of the cells that will not grow: only these leaf rows are written (resident memory ~ own cells, not all cells)
        self.lik = lik; n = lik.n; self.N = 2 * n - 1; cap = self.N + 1; m, K = lik.m, lik.K
        self.idx = {}; self.free = list(range(self.N - 1, n - 1, -1)); self.root_node = None
        if bufs is not None and bufs[0].shape == (cap, m, K, 2): self.P, self.ls, self.U, self.lu = bufs; self.ls[self.N] = 0.0; self.lu[self.N] = 0.0   # the arrays of a retired state of the same engine (every row but the dummy's is written before it is read)
        else: self.P = np.empty((cap, m, K, 2), DTYPE); self.ls = np.zeros((cap, m)); self.U = np.empty((cap, m, K, 2), DTYPE); self.lu = np.zeros((cap, m))
        self.P[self.N] = 1.0; self.U[self.N] = 1.0; self.valid_down = np.zeros(cap, bool); self.up_epoch = np.full(cap, -1, np.int64); self.epoch = 0
        self.par_prev = np.full(cap, self.N, np.int64); self.t_prev = np.zeros(cap); self.ch_prev = np.full((cap, 3), self.N, np.int64)
        self.set_leaves(); self.rebuild(bt)

    def set_leaves(self):
        """Leaf down partials from the current emissions (call again after fit_emissions)."""
        n = self.lik.n; R = self.leaf_rows
        if R is None: self.P[:n] = self.lik.leafP[:, :, None, :]; self.ls[:n] = 0.0
        else: self.P[R] = self.lik.leafP[R][:, :, None, :]; self.ls[R] = 0.0
        self.valid_down[:n] = True; self.valid_down[n:self.N] = False; self.epoch += 1

    def warm(self, up=None):
        """Make the down partials of every live node current, and the up partials of the slots `up` (default: all), in THIS
        process, e.g. before forking workers that read the state: a worker that meets a cold state fills its own
        copy-on-write copy of nearly all the partials (workers x 48-96 bytes per cell-site). A mostly cold state takes one full
        threaded pass written in place (the same arithmetic per node as the lazy path, so the values are identical);
        otherwise only the stale nodes are recomputed."""
        A = self.A; N = self.N; ch = A.children; root = int(A.root); assert A.par[root] == N
        live = np.flatnonzero(A.live[:N]); internal = live[ch[live, 0] != N]; cold = int((~self.valid_down[internal]).sum()); order = None
        def bfs():
            o = [root]; h = 0
            while h < len(o):
                for c in ch[o[h]]:
                    if c != N: o.append(int(c))
                h += 1
            return o
        if self.leaf_rows is None and 2 * cold > len(internal):
            order = bfs(); post = np.array([v for v in reversed(order) if ch[v, 0] != N], np.int64)
            k_post(post, ch, self.T, self.lik.leafP, self.P, self.ls, self.lik._block()); self.valid_down[internal] = True; self._ens(1.0)
        elif cold: self.ensure_down(root)
        if up is None and self.leaf_rows is None:
            order = bfs() if order is None else order
            k_pre(np.array(order[1:], np.int64), A.par, A.sib, self.T, self.P, self.ls, self.U, self.lu, root, self.lik._block()); self.up_epoch[live] = self.epoch; self._ens(1.0); return
        slots = np.unique(np.asarray(live if up is None else up, np.int64))
        if _CORE is not None and len(slots): self._ens(_CORE.ensure(slots, True, A.par, ch, A.sib, A.t, self.T, self.P, self.ls, self.U, self.lu, self.valid_down, self.up_epoch, int(self.epoch), int(self.lik.n), int(self.n_live)))
        else:
            for i in slots: self.ensure_up(int(i))

    def rebuild(self, bt, all=False, moves=None):
        """moves: a list of ("spr", s, p, a, b, u, v) / ("add", x, w, u, v) tree edits (node ids) since the last rebuild; when
        every one can be applied to the slot arrays in place (O(1) each) the O(n) re-derivation is skipped."""
        if moves is not None and not all and self._apply_moves(bt, moves): A = self.A; self.T = self.lik._T(A.t)
        else: A = self.lik.arrays(bt, slots=(self.idx, self.free, self.N), root=self.root_node); self.A = A; self.root_node = A.root_node; self.T = self.lik._T(A.t)
        self.n_live = int(A.live.sum()); changed = (A.par != self.par_prev) | (A.t != self.t_prev) | (A.children != self.ch_prev).any(1)
        if all: changed[:] = True
        for i in np.flatnonzero(changed & A.live):                                     # a changed node and all its ancestors are stale
            j = i
            while j != self.N: self.valid_down[j] = False; j = A.par[j]
        self.valid_down[:self.lik.n] = True; self.valid_down[~A.live] = False
        self.par_prev = A.par.copy(); self.t_prev = A.t.copy(); self.ch_prev = A.children.copy(); self.epoch += 1


    def side_mask(self, s, p, n):
        """Boolean mask over cells of the leaves on s's side of edge (s, p), from the slot arrays: a DFS over the smaller side
        (O(|subtree|)) instead of a precomputed index of every edge (O(n^2) per rebuild)."""
        A = self.A; N = self.N; idx = self.idx; ss, ps = idx[s], idx[p]; mask = np.zeros(n, bool)
        if A.par[ss] == ps: root, invert = ss, False                                      # s below p: enumerate s's subtree
        elif A.par[ps] == ss: root, invert = ps, True                                     # p below s: enumerate p's subtree and invert
        else: raise ValueError((s, p))
        st = getattr(self, "_sm_stack", None)
        if st is None or len(st) < len(A.children): st = self._sm_stack = np.empty(len(A.children), np.int64)   # scratch stack (a subtree never holds more slots than exist)
        _side_mask_core(A.children, int(root), int(n), int(N), st, mask)
        return ~mask if invert else mask

    def _resib(self, P):
        """Sibling slots of every child of P (the root has three children, others two)."""
        A = self.A; kids = [c for c in A.children[P] if c != self.N]
        for c in kids:
            o = [d for d in kids if d != c]; A.sib[c, 0] = o[0] if o else self.N; A.sib[c, 1] = o[1] if len(o) > 1 else self.N

    def _reroot(self, r):
        """Re-root the slot arrays at the internal slot r by reversing the parent pointers on the path r -> root (O(depth)): branch
        lengths travel with their edges (t[child] = length to the parent), the children and sibling lists of the path nodes are rebuilt,
        kids swaps the root slot. Down partials of the path nodes are invalidated by rebuild()'s change detection (their parent
        changes); every other node keeps the same subtree below it, so its down partial stays valid."""
        A = self.A; N = self.N; path = [int(r)]
        while A.par[path[-1]] != N: path.append(int(A.par[path[-1]]))
        if len(path) == 1: return
        old_root = path[-1]; tl = [float(A.t[x]) for x in path[:-1]]                     # tl[i] = length of the edge (path[i], path[i+1])
        for i in range(len(path) - 1):
            x, y = path[i], path[i + 1]
            for j in range(3):
                if A.children[y, j] == x: A.children[y, j] = N; break
            for j in range(3):
                if A.children[x, j] == N: A.children[x, j] = y; break
            A.par[y] = x; A.t[y] = tl[i]
        A.par[r] = N; A.t[r] = 0.0
        for x in path:                                                                   # compact the children slots, rebuild the sibling slots of the path nodes' children
            ch = [int(c) for c in A.children[x] if c != N]; A.children[x, :] = N
            for j, c in enumerate(ch): A.children[x, j] = c
            self._resib(x)
        A.root = int(r); A.root_node = A.inv[int(r)]; self.root_node = A.root_node
        if getattr(A, "kids", None) is not None: A.kids = np.append(A.kids[A.kids != r], old_root)

    def _apply_moves(self, bt, moves):
        """In-place update of par / t / children / sib / live / kids / idx for a sequence of SPR and leaf-insertion edits. Returns
        False (caller re-derives everything) when the rooted orientation would flip (the root sits on the moved side)."""
        A = self.A; N = self.N; idx = self.idx; inv = A.inv; L = bt.length
        if getattr(A, "post", None) is not None: A.post = None; A.pre = None; A.depth = None        # full-pass orders are no longer maintained (the lazy paths do not use them)
        def swap_child(P, old, new):
            for j in range(3):
                if A.children[P, j] == old: A.children[P, j] = new; return True
            return False
        for mv in moves:
            if mv[0] == "spr":
                _, s, p, a, b, u, v = mv; ps, ss, as_, bs = idx[p], idx[s], idx[a], idx[b]
                if (A.par[ps] == ss or A.par[ps] == N) and not _NO_REROOT:                   # the root lies on s's side, or p is the root: move the root to p's other side first (O(depth) path reversal), then the standard case applies
                    nr = as_ if A.children[as_, 0] != N else bs                                # an internal child of p (a leaf cannot be the root; both leaves => the candidate was skipped as n_side < 3)
                    if A.children[nr, 0] != N: self._reroot(nr)
                if A.par[ps] not in (as_, bs): return False                                   # root on the moved side (or p is the root)
                q = A.par[ps]; r = bs if q == as_ else as_; us, vs = idx[u], idx[v]
                if {us, vs} == {as_, bs}:                                                      # regraft onto the merged edge: p stays between a and b, only lengths change
                    A.t[ps] = L(p, inv[q]); A.t[r] = L(inv[r], p); A.t[ss] = L(s, p); continue
                A.par[r] = q; swap_child(q, ps, r); A.t[r] = L(inv[r], inv[q])                   # prune: p's other two neighbours joined
                if A.par[vs] == us: X, Y = us, vs
                elif A.par[us] == vs: X, Y = vs, us
                else: return False
                A.par[ps] = X; A.par[Y] = ps; swap_child(X, Y, ps); A.children[ps, 0] = ss; A.children[ps, 1] = Y; A.children[ps, 2] = N
                A.t[ps] = L(p, inv[X]); A.t[Y] = L(inv[Y], p); A.t[ss] = L(s, p)
                for P in (q, X, ps): self._resib(P)
            elif mv[0] == "add":
                _, x, w, u, v = mv; us, vs = idx[u], idx[v]
                if A.par[vs] == us: X, Y = us, vs
                elif A.par[us] == vs: X, Y = vs, us
                else: return False
                ws = self.free.pop(); idx[w] = ws; inv[ws] = w; xs = x; idx[x] = xs; inv[xs] = x
                A.par[ws] = X; A.par[Y] = ws; A.par[xs] = ws; swap_child(X, Y, ws); A.children[ws, 0] = Y; A.children[ws, 1] = xs; A.children[ws, 2] = N; A.children[xs, :] = N
                A.live[ws] = True; A.live[xs] = True; A.t[ws] = L(w, inv[X]); A.t[Y] = L(inv[Y], w); A.t[xs] = L(x, w); A.kids = np.append(A.kids, [ws, xs])
                for P in (X, ws): self._resib(P)
            else: return False
        return True

    def _ens(self, w):
        """Charge lazy-recompute work (also kept apart in ensure_work for the profile)."""
        self.lik.work += w; self.ensure_work = getattr(self, "ensure_work", 0.0) + w

    def ensure_down(self, i):
        """Recompute the down partials of slot i (and of its stale descendants) in post-order."""
        if self.valid_down[i]: return
        if _CORE is not None: self._ens(_CORE.ensure(np.array([i], np.int64), False, self.A.par, self.A.children, self.A.sib, self.A.t, self.T, self.P, self.ls, self.U, self.lu, self.valid_down, self.up_epoch, int(self.epoch), int(self.lik.n), int(self.n_live))); return
        stack = [i]; order = []
        while stack:
            v = stack.pop()
            if self.valid_down[v]: continue
            order.append(v); stack.extend(c for c in self.A.children[v] if c != self.N and not self.valid_down[c])
        C = self.lik._block()
        for v in reversed(order):
            if self.valid_down[v]: continue
            c0, c1, c2 = self.A.children[v]; k_node_post(v, c0, c1, c2, self.T, self.P, self.ls, C); self.valid_down[v] = True; self._ens(1.0 / max(1, self.n_live))

    def ensure_up(self, i):
        """Recompute the up partial of slot i: walk up to the nearest slot whose up partial is current, then come back down."""
        if _CORE is not None:
            if self.up_epoch[i] == self.epoch: return
            self._ens(_CORE.ensure(np.array([i], np.int64), True, self.A.par, self.A.children, self.A.sib, self.A.t, self.T, self.P, self.ls, self.U, self.lu, self.valid_down, self.up_epoch, int(self.epoch), int(self.lik.n), int(self.n_live))); return
        path = []; v = i
        while v != self.N and self.up_epoch[v] != self.epoch: path.append(v); v = self.A.par[v]
        C = self.lik._block()
        for v in reversed(path):
            p = self.A.par[v]
            if p == self.N: self.U[v] = 1.0; self.lu[v] = 0.0                                   # the root: nothing above it
            else:
                a, c = self.A.sib[v]; self.ensure_down(a); self.ensure_down(c); k_node_pre(v, p, a, c, self.T, self.P, self.ls, self.U, self.lu, C); self._ens(1.0 / max(1, self.n_live))
            self.up_epoch[v] = self.epoch

    def ensure(self, slots):
        slots = np.unique(np.asarray(slots, np.int64))
        if _CORE is not None:                                                             # one call per direction instead of one per slot
            args = (self.A.par, self.A.children, self.A.sib, self.A.t, self.T, self.P, self.ls, self.U, self.lu, self.valid_down, self.up_epoch, int(self.epoch), int(self.lik.n), int(self.n_live))
            self._ens(_CORE.ensure(slots, False, *args) + _CORE.ensure(slots, True, *args)); return
        for i in slots: self.ensure_down(int(i)); self.ensure_up(int(i))

    def tuple(self): return (self.A, self.P, self.ls, self.U, self.lu)
    def __iter__(self): return iter(self.tuple())
    def __getitem__(self, k): return self.tuple()[k]
    def __len__(self): return 5
