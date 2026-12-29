"""Unrooted tree operations and comparison metrics. Leaves are ints 0..n-1; internal nodes are ints >= n (any value).
Topology only (no branch lengths): this is what the toy agent manipulates and what RF / quartet distance score."""
import sys
import numpy as np
from itertools import combinations
from collections import deque
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))   # merge/skeleton clade recursions scale with tree depth


class UTree:
    def __init__(self):
        self.adj = {}                 # node -> set of neighbours
        self._next = None

    def canon(self):
        """Rebuild every neighbour set from its sorted elements: iteration order then depends on the tree alone, not on the history of
        edits (which a pickled set does not keep, so a resumed run could break ties differently)."""
        for v in self.adj.values(): s = sorted(v); v.clear(); v.update(s)

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_rooted(cls, tree):
        """Unroot a sim.Tree: drop the root node, join its two children."""
        t = cls(); n = tree.n; t._next = 2 * n - 1
        for v, p in enumerate(tree.parent):
            if p >= 0 and p != tree.root: t._add_edge(v, p)
        a, b = [v for v, p in enumerate(tree.parent) if p == tree.root]; t._add_edge(a, b)
        return t

    @classmethod
    def from_quartet(cls, a, b, c, d, next_id):
        """Tree ab|cd on four leaves."""
        t = cls(); t._next = next_id + 2; u, v = next_id, next_id + 1
        for x, y in [(a, u), (b, u), (c, v), (d, v), (u, v)]: t._add_edge(x, y)
        return t

    @classmethod
    def from_newick(cls, s, name_to_id):
        """Minimal Newick parser (names, optional lengths, nested parens); result is unrooted (root of degree 2 is suppressed)."""
        t = cls(); t._next = 10 ** 6; pos = 0; stack = []; root = None   # iterative: a stack of open internal nodes
        def skip_label(pos):
            while pos < len(s) and s[pos] not in ",);": pos += 1
            return pos
        while True:
            c = s[pos]
            if c == "(":
                node = t._next; t._next += 1; t.adj.setdefault(node, set()); stack.append(node); pos += 1
            elif c == ",": pos += 1
            elif c == ")":
                node = stack.pop(); pos = skip_label(pos + 1)
                if not stack: root = node; break
                t._add_edge(stack[-1], node)                              # after the subtree, same insertion order as the recursive parser
            else:
                start = pos
                while s[pos] not in ",):;": pos += 1
                name = s[start:pos].strip(); pos = skip_label(pos); leaf = name_to_id[name]
                if stack: t._add_edge(stack[-1], leaf)
                else: root = leaf; break
        if len(t.adj[root]) == 2:
            a, b = t.adj[root]; t.adj[a].discard(root); t.adj[b].discard(root); del t.adj[root]; t._add_edge(a, b)
        return t

    def _add_edge(self, a, b):
        self.adj.setdefault(a, set()).add(b); self.adj.setdefault(b, set()).add(a)

    def copy(self):
        t = UTree(); t.adj = {k: set(v) for k, v in self.adj.items()}; t._next = self._next; return t

    # ---------------------------------------------------------------- queries
    def leaves(self): return sorted(v for v, nb in self.adj.items() if len(nb) == 1)
    def edges(self): return [(a, b) for a in self.adj for b in self.adj[a] if a < b]
    def is_leaf(self, v): return len(self.adj[v]) == 1

    def side(self, a, b):
        """Nodes reachable from b without crossing edge (a,b)."""
        seen = {b}; dq = deque([b])
        while dq:
            v = dq.popleft()
            for w in self.adj[v]:
                if w not in seen and not (v == b and w == a): seen.add(w); dq.append(w)
        return seen

    def leaves_side(self, a, b): return [v for v in self.side(a, b) if self.is_leaf(v)]

    def dists_from_set(self, srcs):
        """Topological distances from the nearest of several sources."""
        d = {v: 0 for v in srcs}; dq = deque(srcs)
        while dq:
            v = dq.popleft()
            for w in self.adj[v]:
                if w not in d: d[w] = d[v] + 1; dq.append(w)
        return d

    def dists_from(self, src):
        """Topological distances (edge counts) from src to all nodes."""
        d = {src: 0}; dq = deque([src])
        while dq:
            v = dq.popleft()
            for w in self.adj[v]:
                if w not in d: d[w] = d[v] + 1; dq.append(w)
        return d

    def quartet_topology(self, a, b, c, d, D=None):
        """0: ab|cd, 1: ac|bd, 2: ad|bc using the four-point condition on path lengths."""
        if D is None: D = {x: self.dists_from(x) for x in (a, b, c)}
        s = [D[a][b] + D[c][d], D[a][c] + D[b][d], D[a][d] + D[b][c]]
        return int(np.argmin(s))

    def bipartitions(self):
        """Non-trivial splits as frozensets containing the smaller side (ties: the side without leaf 0)."""
        leaves = set(self.leaves()); out = set()
        for a, b in self.edges():
            if self.is_leaf(a) or self.is_leaf(b): continue
            s = frozenset(self.leaves_side(a, b)); o = frozenset(leaves - s)
            out.add(s if (len(s), 0 not in s) < (len(o), 0 not in o) else o)
        return out

    # ---------------------------------------------------------------- moves
    def insert_leaf(self, leaf, a, b):
        """Attach leaf to edge (a,b) via a new internal node."""
        w = self._next; self._next += 1
        self.adj[a].discard(b); self.adj[b].discard(a)
        for x, y in [(a, w), (b, w), (leaf, w)]: self._add_edge(x, y)
        return w

    def remove_leaf(self, leaf):
        """Prune leaf and its (degree-3) attachment node; reconnect the two remaining neighbours. Returns that edge."""
        w = next(iter(self.adj[leaf])); a, b = [x for x in self.adj[w] if x != leaf]
        del self.adj[leaf]; del self.adj[w]; self.adj[a].discard(w); self.adj[b].discard(w); self._add_edge(a, b)
        return a, b

    def nni(self, u, v, x, y):
        """Swap subtree x (neighbour of u) with subtree y (neighbour of v) across internal edge (u,v)."""
        assert x in self.adj[u] and y in self.adj[v] and x != v and y != u
        self.adj[u].discard(x); self.adj[x].discard(u); self.adj[v].discard(y); self.adj[y].discard(v)
        self._add_edge(u, y); self._add_edge(v, x)

    def newick(self, names=None):
        """Iterative (explicit stack): deep caterpillar-like trees of thousands of leaves must not hit the recursion limit."""
        leaves = self.leaves(); names = names or {v: f"c{v}" for v in leaves}
        start = next(v for v in self.adj if not self.is_leaf(v))
        out = []; stack = [(start, None)]                                  # (node, parent) to open; (None, token) to emit
        while stack:
            v, p = stack.pop()
            if v is None: out.append(p); continue
            if self.is_leaf(v): out.append(names[v]); continue
            kids = [w for w in self.adj[v] if w != p]
            out.append("("); stack.append((None, ")"))
            for i, w in enumerate(reversed(kids)):
                stack.append((w, v))
                if i < len(kids) - 1: stack.append((None, ","))
        return "".join(out) + ";"


# -------------------------------------------------------------------- metrics
def supported_true_splits(ds):
    """Non-trivial splits of the true tree whose branch carries >= 1 ascertained mutation (observable splits); same side
    convention as UTree.bipartitions. The root's two child branches form one unrooted edge: supported if either has mutations."""
    tree = ds["tree"]; n = tree.n; below = tree.leaves_below(); bm = ds["branch_mut"]; leaves = set(range(n)); out = set()
    a, b = [v for v in range(2 * n - 1) if tree.parent[v] == tree.root]
    for v in range(n, 2 * n - 1):
        if v == tree.root: continue
        supp = bm[v] + (bm[b] if v == a else bm[a] if v == b else 0) if v in (a, b) else bm[v]
        if supp == 0: continue
        s = frozenset(below[v]); o = frozenset(leaves - s)
        if len(s) < 2 or len(o) < 2: continue
        out.add(s if (len(s), 0 not in s) < (len(o), 0 not in o) else o)
    return out


def inferred_splits(t, bl=None, min_len=1e-4):
    """Non-trivial splits of an inferred tree; with bl (edge_key -> length) splits on branches shorter than min_len are dropped."""
    leaves = set(t.leaves()); out = set()
    for a, b in t.edges():
        if t.is_leaf(a) or t.is_leaf(b): continue
        if bl is not None and bl[(a, b) if a < b else (b, a)] < min_len: continue
        s = frozenset(t.leaves_side(a, b)); o = frozenset(leaves - s); out.add(s if (len(s), 0 not in s) < (len(o), 0 not in o) else o)
    return out


def collapsed_rf(ds, t, bl=None, min_len=1e-4):
    """RF between the true tree with unobservable splits collapsed and the inferred tree with ~zero-length splits collapsed,
    plus recall of supported true splits and precision of retained inferred splits."""
    S = supported_true_splits(ds); I = inferred_splits(t, bl, min_len); d = len(S ^ I)
    return dict(rf=d / max(1, len(S) + len(I)), recall=len(S & I) / max(1, len(S)), precision=len(S & I) / max(1, len(I)), n_true=len(S), n_inf=len(I))


def rf_distance(t1, t2, normalise=True):
    b1, b2 = t1.bipartitions(), t2.bipartitions(); d = len(b1 ^ b2)
    return d / (len(b1) + len(b2)) if normalise and (b1 or b2) else d


def quartet_distance(t1, t2, rng=None, n_sample=2000):
    """Fraction of (sampled) quartets resolved differently."""
    leaves = t1.leaves(); allq = list(combinations(leaves, 4))
    if rng is not None and len(allq) > n_sample: allq = [allq[i] for i in rng.choice(len(allq), n_sample, replace=False)]
    D1 = {x: t1.dists_from(x) for x in leaves}; D2 = {x: t2.dists_from(x) for x in leaves}
    return float(np.mean([t1.quartet_topology(*q, D1) != t2.quartet_topology(*q, D2) for q in allq]))
