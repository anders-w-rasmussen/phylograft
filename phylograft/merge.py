"""MERGE: recombination of two trees over the same cells. Root both at the same leaf, take the clades they share (the strict
consensus); every consensus node where the acceptor tree A resolves its k >= 3 consensus children one way and the donor tree B
another is a 'region'. Importing a region replaces A's binary arrangement of those k child clades with B's, keeping the child
subtrees as they are in A. Regions are independent edits, so each can be scored on its own and the improving ones applied.
Motivation: independent search starts agree on the twigs and disagree on the backbone; a region import is the backbone
rearrangement that radius-limited SPR cannot reach in one move."""
import numpy as np
from .tree import UTree
from .lik import BLTree, edge_key


def rooted(t: UTree, root_leaf=0):
    """Children lists of t viewed as rooted at root_leaf's neighbour (root_leaf itself is excluded). Returns (root, children, parent)."""
    root = next(iter(t.adj[root_leaf])); children = {}; parent = {root: None}; order = [root]; h = 0
    while h < len(order):
        v = order[h]; h += 1; kids = [w for w in t.adj[v] if w != parent[v] and w != root_leaf]; children[v] = kids
        for w in kids: parent[w] = v; order.append(w)
    return root, children, parent


def clade_map(t: UTree, root_leaf=0):
    """node -> frozenset of leaves below it (rooted at root_leaf), and the inverse for internal nodes."""
    root, children, parent = rooted(t, root_leaf); below = {}
    def rec(v):
        s = frozenset([v]) if not children[v] else frozenset().union(*[rec(w) for w in children[v]]); below[v] = s; return s
    rec(root); inv = {s: v for v, s in below.items() if len(s) > 1}
    return root, children, parent, below, inv


def regions(tA: UTree, tB: UTree, root_leaf=0, min_k=3):
    """Consensus regions where A and B differ. Each region: dict(node=A's node for the shared clade, kids=[A nodes of the maximal
    shared sub-clades], topo=B's binary nesting over those kids as nested tuples of A node ids)."""
    rA, chA, pA, belA, invA = clade_map(tA, root_leaf); rB, chB, pB, belB, invB = clade_map(tB, root_leaf)
    shared = set(invA) & set(invB); out = []
    def cons_kids(v):                                                       # maximal shared clades strictly below v (in A)
        res = []
        for w in chA[v]:
            if belA[w] in shared or len(belA[w]) == 1: res.append(w)
            else: res.extend(cons_kids(w))
        return res
    for s in shared:
        vA = invA[s]; kids = cons_kids(vA)
        if len(kids) < min_k: continue
        kid_of = {belA[w]: w for w in kids}
        def topoB(u):                                                       # descend B from the clade's node until the consensus kids
            if belB[u] in kid_of: return kid_of[belB[u]]
            return tuple(topoB(w) for w in chB[u])
        out.append(dict(clade=s, node=vA, kids=kids, topo=topoB(invB[s])))
    out.sort(key=lambda r: -len(r["kids"])); return out


def import_region(bt: BLTree, reg, root_leaf=0, new_len=None):
    """Rewrite A (in place) so that the region's child clades are arranged as in the donor. New internal edges start at new_len
    (default: the mean length of the edges they replace). Returns the new internal nodes."""
    t = bt.t; vA = reg["node"]; kids = set(reg["kids"]); rA, chA, pA, belA, invA = clade_map(t, root_leaf)
    # delete A's internal nodes strictly between vA and the kids
    stack = [w for w in chA[vA]]; gone = []
    while stack:
        w = stack.pop()
        if w in kids: continue
        gone.append(w); stack.extend(chA[w])
    old = []
    for w in [vA] + gone:
        for u in list(t.adj[w]):
            if u in gone or (u in kids) or (w in gone):
                t.adj[w].discard(u); t.adj[u].discard(w); L = bt.bl.pop(edge_key(w, u), None)
                if L is not None: old.append(L)
    if new_len is None: new_len = float(np.mean(old)) if old else 0.03
    for w in gone: del t.adj[w]
    # rebuild B's nesting under vA; vA keeps its parent edge and must end with degree 3, so the top tuple's two parts hang off vA
    new = []
    def build(x):
        if not isinstance(x, tuple): return x
        v = t._next; t._next += 1; t.adj.setdefault(v, set()); new.append(v)
        for y in x:
            c = build(y); t._add_edge(v, c); bt.bl[edge_key(v, c)] = new_len
        return v
    topo = reg["topo"]; assert isinstance(topo, tuple) and len(topo) == 2, "donor nesting must be binary"
    for y in topo:
        c = build(y); t._add_edge(vA, c); bt.bl[edge_key(vA, c)] = new_len
    return new


def merge(lik, btA: BLTree, tB: UTree, root_leaf=0, opt_rounds=5, tol=0.5, log=None, max_regions=None):
    """Greedy region import from donor topology tB into acceptor btA (copied): regions are scored one at a time against the
    current tree (branch lengths re-optimised); an improving one is applied and the regions re-derived (node ids change).
    Each shared clade is tried at most once. Returns (bt, ll, list of (k, gain, accepted))."""
    bt = btA.copy(); cur = lik.optimize(bt, rounds=20); hist = []; tried = set(); n_tried = 0          # acceptor converged once; candidates inherit its lengths
    while True:
        regs = [r for r in regions(bt.t, tB, root_leaf) if r["clade"] not in tried]
        if not regs or (max_regions is not None and n_tried >= max_regions): break
        accepted = False
        for r in regs:
            tried.add(r["clade"]); n_tried += 1; cand = bt.copy()
            try: import_region(cand, r, root_leaf)
            except AssertionError: continue
            ll = lik.optimize(cand, rounds=opt_rounds); gain = ll - cur; acc = gain > tol; hist.append((len(r["kids"]), float(gain), bool(acc)))
            if log: log(f"  region k={len(r['kids'])} gain {gain:+.1f} {'ACCEPT' if acc else ''}")
            if acc: bt, cur = cand, ll; accepted = True; break
            if max_regions is not None and n_tried >= max_regions: break
        if not accepted: break
    return bt, cur, hist
