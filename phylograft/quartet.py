"""Quartet evidence: scorers that map four cells' observed counts to probabilities over the three unrooted resolutions
(0: ab|cd, 1: ac|bd, 2: ad|bc), with caching and query accounting. Includes the learned model (site encoder -> pooling -> head,
permutation symmetry by augmentation + test-time averaging), the four-point-condition baseline and the truth oracle."""
import numpy as np, itertools
try:
    import torch, torch.nn as nn, torch.nn.functional as F; HAVE_TORCH = True
except ImportError:                                     # torch is optional (learned policy / proposer only)
    class _TorchStub:                                     # torch is optional: no-op decorators so the modules import; learned parts raise a clear error when used
        @staticmethod
        def no_grad(): return lambda f: f
    torch = _TorchStub(); F = None; HAVE_TORCH = False
    class _NN:
        Module = object
    nn = _NN()


PERMS = list(itertools.permutations(range(4)))
PAIR_OF = {0: (0, 1), 1: (0, 2), 2: (0, 3)}          # class -> positions paired with each other (the other two form the second pair)


def relabel(cls, perm):
    """Class of the quartet after cells are reordered so that new position i holds old position perm[i]."""
    i, j = PAIR_OF[cls]; new_pos = {old: new for new, old in enumerate(perm)}
    a, b = sorted((new_pos[i], new_pos[j]))
    if a == 0: return {1: 0, 2: 1, 3: 2}[b]
    other = sorted(set(range(4)) - {a, b}); return {1: 0, 2: 1, 3: 2}[other[1]] if other[0] == 0 else None


def site_features(ref, alt):
    """(cells, sites) counts -> (cells, sites, 4): log1p ref, log1p alt, covered, alt fraction (0 when uncovered)."""
    cov = ref + alt; covered = (cov > 0).astype(np.float32)
    af = np.divide(alt, cov, out=np.zeros(cov.shape, np.float32), where=cov > 0)
    return np.stack([np.log1p(ref), np.log1p(alt), covered, af], -1).astype(np.float32)


class QuartetNet(nn.Module):
    """Per-site MLP over the 4 cells' features (16 -> h), masked mean + max pooling over sites, MLP head to 3 logits."""
    def __init__(self, h=64, n_feat=4):
        super().__init__()
        self.site = nn.Sequential(nn.Linear(4 * n_feat, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))
        self.head = nn.Sequential(nn.Linear(2 * h + 1, h), nn.GELU(), nn.Linear(h, 3))

    def forward(self, x, mask=None):
        """x: (B, S, 4, n_feat); mask (B, S) of usable sites (any coverage among the four)."""
        B, S = x.shape[:2]
        if mask is None: mask = (x[..., 2] > 0).any(-1).float()
        e = self.site(x.reshape(B, S, -1)) * mask[..., None]
        n = mask.sum(1, keepdim=True).clamp(min=1)
        mean = e.sum(1) / n; mx = (e - (1 - mask[..., None]) * 1e4).max(1).values
        return self.head(torch.cat([mean, mx, torch.log1p(n)], -1))


# -------------------------------------------------------------------- data
def sample_quartets(ds, n_q, rng, utree=None):
    """Random quartets (sorted ids) with true classes from a simulated dataset."""
    from .tree import UTree
    utree = utree or UTree.from_rooted(ds["tree"]); n = ds["tree"].n
    Q = np.array([sorted(rng.choice(n, 4, replace=False)) for _ in range(n_q)])
    D = {x: utree.dists_from(x) for x in range(n)}
    y = np.array([utree.quartet_topology(*q, D) for q in Q])
    return Q, y


def quartet_batch(feat, Q, y, rng=None, n_perm=1):
    """Stack features for quartets Q (n_q, 4) -> (n_q*n_perm, S, 4, F) with random cell permutations and relabelled y."""
    X, Y = [], []
    for q, c in zip(Q, y):
        for _ in range(n_perm):
            perm = PERMS[rng.integers(24)] if rng is not None else (0, 1, 2, 3)
            X.append(feat[q[list(perm)]].transpose(1, 0, 2)); Y.append(relabel(c, perm))
    return np.stack(X), np.array(Y)


# -------------------------------------------------------------------- scorers (common interface: probs(a,b,c,d) -> (3,))
class Scorer:
    def __init__(self): self.cache = {}; self.n_calls = 0; self.n_eval = 0

    def probs(self, a, b, c, d):
        self.n_calls += 1; key = tuple(sorted((a, b, c, d)))
        if key not in self.cache: self.cache[key] = self._eval(*key); self.n_eval += 1
        p = self.cache[key]                                   # p is for the sorted order; relabel to the requested order
        order = [key.index(v) for v in (a, b, c, d)]           # new position i holds sorted position order[i]
        return np.array([p[c_] for c_ in _inverse_classes(order)])

    def reset(self): self.cache = {}; self.n_calls = 0; self.n_eval = 0


def _inverse_classes(perm):
    """For each class of the permuted quartet, the class of the sorted quartet it corresponds to."""
    inv = [None] * 3
    for c in range(3): inv[relabel(c, perm)] = c
    return inv


class OracleScorer(Scorer):
    """Truth, optionally corrupted: with prob noise(q) the answer is a random wrong class. noise may be a float or a function
    of the quartet's internal path length in the true tree (structured errors)."""
    def __init__(self, utree, noise=0.0, rng=None):
        super().__init__(); self.t = utree; self.noise = noise; self.rng = rng or np.random.default_rng(0)
        self.D = {x: utree.dists_from(x) for x in utree.leaves()}

    def _eval(self, a, b, c, d):
        c_true = self.t.quartet_topology(a, b, c, d, self.D)
        eps = self.noise(self.t, a, b, c, d) if callable(self.noise) else self.noise
        if self.rng.random() < eps: c_true = (c_true + self.rng.integers(1, 3)) % 3
        p = np.full(3, eps / 2); p[c_true] = 1 - eps; return p


def call_genotypes(ref, alt, min_alt=2, min_af=0.2, min_cov=2):
    """Hard calls: 1 = het, 0 = hom ref, -1 = missing."""
    cov = ref + alt; af = np.divide(alt, cov, out=np.zeros(cov.shape), where=cov > 0)
    g = np.full(ref.shape, -1, np.int8); g[(cov >= min_cov)] = 0; g[(alt >= min_alt) & (af >= min_af)] = 1; return g


def hamming_distances(g):
    """Pairwise mismatch fraction over jointly called sites (n x n). Matrix form: with calls c in {0,1} and mask w, the
    jointly-called count is w w^T and the mismatch count is c(1-c)^T + (1-c)c^T restricted to joint calls (BLAS, not a
    Python double loop: the loop was 2 x 260 s at 2,048 cells)."""
    w = (g >= 0).astype(np.float64); c = np.where(g > 0, 1.0, 0.0) * w; d = (1.0 - c) * w                     # d: called and 0
    joint = w @ w.T; mism = c @ d.T; mism = mism + mism.T
    D = np.divide(mism, joint, out=np.ones_like(joint), where=joint > 0); np.fill_diagonal(D, 0.0); return D


class FourPointScorer(Scorer):
    """Four-point condition on hard-call Hamming distances; soft output via a temperature on the score gaps."""
    def __init__(self, ref, alt, temp=0.02):
        super().__init__(); self.D = hamming_distances(call_genotypes(ref, alt)); self.temp = temp

    def _eval(self, a, b, c, d):
        D = self.D; s = np.array([D[a, b] + D[c, d], D[a, c] + D[b, d], D[a, d] + D[b, c]])
        z = -(s - s.min()) / self.temp; p = np.exp(z); return p / p.sum()


class NetScorer(Scorer):
    """Trained QuartetNet on one dataset's features; test-time averaging over n_perm random permutations."""
    def __init__(self, model, ref, alt, device="cpu", n_perm=8, rng=None):
        super().__init__(); self.model = model.to(device).eval(); self.feat = site_features(ref, alt); self.device = device
        self.n_perm = n_perm; self.rng = rng or np.random.default_rng(0)

    @torch.no_grad()
    def _eval(self, a, b, c, d):
        perms = [PERMS[i] for i in self.rng.choice(24, self.n_perm, replace=False)]
        X = np.stack([self.feat[np.array([a, b, c, d])[list(pm)]].transpose(1, 0, 2) for pm in perms])
        logp = F.log_softmax(self.model(torch.from_numpy(X).to(self.device)), -1).cpu().numpy()
        acc = np.zeros(3)
        for pm, lp in zip(perms, logp):
            for c_ in range(3): acc[c_] += lp[relabel(c_, pm)]       # map permuted-class log-probs back to the sorted order
        p = np.exp(acc / len(perms)); return p / p.sum()


def k_smallest_stable(d, k):
    """Indices of the k smallest entries of d in the order np.argsort(d, kind="stable")[:k] would give (value, then index),
    in O(n) instead of O(n log n): the full-row argsort per cell was an n^2 log n term at 100k cells."""
    d = np.asarray(d); n = d.shape[0]
    if k >= n or n <= 256: return np.argsort(d, kind="stable")[:k]
    part = np.argpartition(d, k - 1)[:k]; v = d[part].max()
    lt = np.flatnonzero(d < v); eq = np.flatnonzero(d == v)
    return np.concatenate([lt[np.argsort(d[lt], kind="stable")], eq])[:k]


class HamRows:
    """Exact rows of hamming_distances(g) computed on demand from sparse indicator products (the n x n matrix is 80 GB at
    100k cells). D[x, cols], D[x], D[np.ix_(rows, cols)] give the same float64 values as the dense matrix would. Rows are
    cached (LRU, `cache` rows)."""
    def __init__(self, g, cache=1024):
        import scipy.sparse as sp
        n, m = g.shape; self.n = n; self.m = m; self.shape = (n, n)
        self.C = sp.csr_matrix((g > 0).astype(np.float64)); self.M = sp.csr_matrix((g < 0).astype(np.float64))      # calls / not called
        self.nc = np.asarray(self.C.sum(1)).ravel(); self.nm = np.asarray(self.M.sum(1)).ravel()
        self.CT = self.C.T.tocsr(); self.MT = self.M.T.tocsr(); self._cache = {}; self._order = []; self.cache = cache
    def rows(self, idx):
        idx = np.atleast_1d(np.asarray(idx, int)); need = [int(i) for i in dict.fromkeys(idx.tolist()) if int(i) not in self._cache]
        if need:
            Cr = self.C[need]; Mr = self.M[need]
            cc = (Cr @ self.CT).toarray(); cm = (Cr @ self.MT).toarray(); mc = (Mr @ self.CT).toarray(); mm = (Mr @ self.MT).toarray()
            mism = self.nc[need][:, None] + self.nc[None, :] - 2.0 * cc - cm - mc                   # = c d^T + d c^T with d = called-and-0
            joint = self.m - self.nm[need][:, None] - self.nm[None, :] + mm                        # = w w^T
            D = np.divide(mism, joint, out=np.ones_like(joint), where=joint > 0)
            for k, i in enumerate(need):
                D[k, i] = 0.0; self._cache[i] = D[k]; self._order.append(i)
        out = np.stack([self._cache[int(i)] for i in idx])
        while len(self._order) > self.cache: self._cache.pop(self._order.pop(0), None)     # trim AFTER serving (a batch may exceed the cache)
        return out
    def __getitem__(self, key):
        if isinstance(key, tuple):
            r, c = key
            if isinstance(r, (int, np.integer)): return self.rows(r)[0][c]
            return self.rows(np.asarray(r).ravel())[:, np.asarray(c).ravel()]
        if isinstance(key, (int, np.integer)): return self.rows(key)[0]
        return self.rows(key)

    def build_topk(self, K=None, chunk=256):
        """Per-cell K nearest other cells (distance, index order), computed once in row chunks (n x K; 20k cells ~2 min, 100k ~1 h)."""
        import os
        K = int(os.environ.get("PHYLO_HAM_TOPK", "64")) if K is None else K; K = min(K, self.n - 1); n = self.n
        self.K = K; self.nb_idx = np.empty((n, K), np.int64); self.nb_d = np.empty((n, K))
        for i0 in range(0, n, chunk):
            i1 = min(n, i0 + chunk); R = self.rows(np.arange(i0, i1)); self._cache.clear(); self._order.clear()
            for j in range(i1 - i0):
                o = k_smallest_stable(R[j], K + 1); o = o[o != i0 + j][:K]; self.nb_idx[i0 + j] = o; self.nb_d[i0 + j] = R[j][o]

    def near_k(self, rows, valid, k):
        """The k nearest cells with valid[c] True to ANY of `rows` (min over rows), in np.argsort(kind="stable") order of
        (distance, index), from the top-K lists when that is provably exact, else None (caller falls back to full rows).
        Exactness: a cell absent from row r's list has d_r >= that list's K-th distance; so with thr = min over rows of the K-th
        distance, every candidate with min-listed distance <= thr has its true min-distance exactly, and the k chosen are exact
        when the k-th chosen distance is < thr (no unlisted cell can tie or precede it)."""
        if not hasattr(self, "nb_idx"): self.build_topk()
        if k <= 0: return np.zeros(0, np.int64)
        thr = np.inf; cand = {}
        for r in rows:
            idx = self.nb_idx[r]; d = self.nb_d[r]; thr = min(thr, d[-1])
            for c, dc in zip(idx.tolist(), d.tolist()):
                if valid[c] and dc < cand.get(c, np.inf): cand[c] = dc
        items = sorted((d, c) for c, d in cand.items() if d <= thr)
        if len(items) < k or items[k - 1][0] >= thr: return None
        return np.array([c for _, c in items[:k]], np.int64)


class EmbRows:
    """Drop-in for HamRows backed by a cell embedding Z (n x d, rows L2-normalised): distance = 1 - cosine. D[x, cols],
    D[x], D[np.ix_(rows, cols)] as for the dense matrix; near_k is exact (a dot product against the valid cells)."""
    def __init__(self, Z):
        Z = np.asarray(Z, np.float32); self.Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); self.n = Z.shape[0]; self.shape = (self.n, self.n)
    def rows(self, idx):
        idx = np.atleast_1d(np.asarray(idx, int)); D = 1.0 - self.Z[idx] @ self.Z.T; D = D.astype(np.float64)
        for k, i in enumerate(idx): D[k, i] = 0.0
        return D
    def __getitem__(self, key):
        if isinstance(key, tuple):
            r, c = key
            if isinstance(r, (int, np.integer)): return self.rows(r)[0][c]
            return self.rows(np.asarray(r).ravel())[:, np.asarray(c).ravel()]
        if isinstance(key, (int, np.integer)): return self.rows(key)[0]
        return self.rows(key)
    def build_topk(self, K=None, threads=1):
        """Per-cell lists of the K nearest other cells (nb_idx, n x K) and the K-th distance (nb_cut): every cell absent from row
        r's list is at distance >= nb_cut[r] from r. One blocked n x n product, once, in `threads` Python threads (the product
        and the partition release the GIL); 51 MB at 100k cells. near_k then answers from the lists whenever that is provably
        the same answer as the full scan (which copies and scans all n cells: 71 ms per query at 100k cells, the quadratic term
        of every REPLACE pass and SPR sweep there)."""
        import os
        n = self.n; K = int(os.environ.get("PHYLO_NN_K", "64")) if K is None else int(K); K = min(K, n - 1)
        if K < 1: self.nb_idx = None; return self
        idx = np.empty((n, K), np.int32); cut = np.empty(n, np.float32); step = int(max(16, min(2048, 3e7 // n))); Z = self.Z
        def blk(i0):
            i1 = min(n, i0 + step); D = 1.0 - Z[i0:i1] @ Z.T; D[np.arange(i1 - i0), np.arange(i0, i1)] = np.inf
            if K >= n - 1: idx[i0:i1] = np.argsort(D, axis=1, kind="stable")[:, :K]; cut[i0:i1] = np.inf
            else: part = np.argpartition(D, K - 1, axis=1)[:, :K]; idx[i0:i1] = part; cut[i0:i1] = np.take_along_axis(D, part, 1).max(1)
        starts = list(range(0, n, step))
        if threads > 1 and len(starts) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(int(threads)) as ex: list(ex.map(blk, starts))
        else:
            for i0 in starts: blk(i0)
        self.nb_idx = idx; self.nb_cut = cut; return self
    NN_MARGIN = 1e-4                                                                       # far above the float32 rounding of a 256-term dot product (~1e-6)
    def near_k(self, rows, valid, k):
        """The k cells with valid[c] nearest to any of `rows` (min over rows), in stable (distance, index) order. With the
        top-K lists: candidates = the rows' listed cells (and the rows) that are valid, distances recomputed exactly for them;
        any other cell is at >= min_r nb_cut[r] from every row, so when the k-th candidate distance is below that bound (by
        NN_MARGIN) the candidates' top k is the top k of the full scan. Otherwise the full scan."""
        rows = np.asarray(rows, int); nb = getattr(self, "nb_idx", None)
        if nb is not None and k > 0:
            cand = np.unique(np.concatenate([nb[rows].ravel(), rows])); cand = cand[valid[cand]]
            if len(cand) >= k:
                d = (1.0 - self.Z[rows] @ self.Z[cand].T).min(0).astype(np.float64); o = k_smallest_stable(d, int(k))
                if d[o[-1]] < float(self.nb_cut[rows].min()) - self.NN_MARGIN: self.n_fast = getattr(self, "n_fast", 0) + 1; return cand[o].astype(np.int64)
            self.n_full = getattr(self, "n_full", 0) + 1
        vc = np.flatnonzero(valid); k = min(int(k), len(vc))
        if k <= 0: return np.zeros(0, np.int64)
        if nb is not None and 2 * len(vc) >= self.n: d = (1.0 - self.Z[rows] @ self.Z.T).min(0)[vc].astype(np.float64)   # most cells valid: no n x d copy (same values; 27 vs 71 ms at 100k)
        else: d = (1.0 - self.Z[rows] @ self.Z[vc].T).min(0).astype(np.float64)
        return vc[k_smallest_stable(d, k)].astype(np.int64)


def emb_matrix(path):
    """EmbRows from a saved embedding (.npy, or .npz with key Z / Z3 / Z2)."""
    z = np.load(path, allow_pickle=True)
    if hasattr(z, "files"): Z = z["Z"] if "Z" in z.files else (z["Z3"] if "Z3" in z.files else z["Z2"])
    else: Z = z
    return EmbRows(Z)


EMB_BLOCK = 2e7   # cell-sites per block in emb_from_reads


def emb_from_reads(ref, alt, d=256, seed=0):
    """In-run cell embedding (design: docs/design/embedding_prototype.md): IDF x alt-depth-confidence weighted alt-call indicator,
    truncated SVD to d dims (seeded ARPACK start), as EmbRows. 10k x 10k: seconds once the calls exist."""
    from scipy.sparse import csr_matrix, vstack; from scipy.sparse.linalg import svds
    # built in blocks of cells: the dense n x m float temporaries (three of 8 GB at 100k x 10k) never exist; the sparse matrix, and so the
    # embedding, is bit-identical to the one-shot construction (same values, same row-major order)
    n, m = ref.shape; B = max(1, int(EMB_BLOCK // max(m, 1))); blocks = range(0, n, B); cnt = np.zeros(m, np.int64)
    for i in blocks: cnt += (call_genotypes(ref[i:i + B], alt[i:i + B]) > 0).sum(0)
    idf = np.log((n + 1.0) / (cnt + 1.0))
    X = vstack([csr_matrix(((call_genotypes(ref[i:i + B], alt[i:i + B]) > 0) * (np.minimum(alt[i:i + B], 3) / 3.0) * idf[None, :]).astype(np.float64)) for i in blocks], format="csr")
    k = int(min(d, min(n, m) - 1))
    U, S, Vt = svds(X, k=k, v0=np.random.default_rng(seed).standard_normal(min(n, m)))
    return EmbRows((U * S).astype(np.float32))


def ham_matrix(g, dense_max=None):
    """hamming_distances(g) below `dense_max` cells (default env PHYLO_HAM_DENSE_MAX, 20000), HamRows above."""
    import os
    dense_max = int(os.environ.get("PHYLO_HAM_DENSE_MAX", "20000")) if dense_max is None else dense_max
    return hamming_distances(g) if g.shape[0] <= dense_max else HamRows(g)
