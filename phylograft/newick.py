"""Newick trees with branch lengths and internal-node labels: parse, serialise, bipartitions, pruning to a leaf subset,
Robinson-Foulds distance. Independent of the search engine so that any tree (ours, CellPhy's, a truth) can be handled."""
import re


class Node:
    __slots__ = ("name", "length", "label", "children")

    def __init__(self, name=None, length=None, label=None, children=None): self.name = name; self.length = length; self.label = label; self.children = children if children is not None else []

    def leaves(self):
        if not self.children: return [self.name]
        return [x for c in self.children for x in c.leaves()]

    def nodes(self):
        yield self
        for c in self.children: yield from c.nodes()


def parse(s):
    """One Newick string (trailing ';' optional; quoted names, [comments] and NHX blocks are not supported)."""
    s = s.strip()
    if s.endswith(";"): s = s[:-1]
    pos = 0
    def token():
        nonlocal pos
        j = pos
        while j < len(s) and s[j] not in ",():;": j += 1
        t = s[pos:j]; pos = j; return t.strip()
    def node():
        nonlocal pos
        nd = Node()
        if s[pos] == "(":
            pos += 1
            while True:
                nd.children.append(node())
                if s[pos] == ",": pos += 1; continue
                if s[pos] == ")": pos += 1; break
            nd.label = token() or None
        else: nd.name = token()
        if pos < len(s) and s[pos] == ":": pos += 1; nd.length = float(token())
        return nd
    return node()


def parse_many(text):
    """Every tree in a file: one per line or ';'-separated."""
    return [parse(t) for t in text.split(";") if t.strip()]


def to_newick(nd, label=lambda n: n.label, lengths=True):
    def rec(n):
        if not n.children: s = n.name or ""
        else:
            lab = label(n); s = "(" + ",".join(rec(c) for c in n.children) + ")" + (str(lab) if lab not in (None, "") else "")
        if lengths and n.length is not None: s += f":{n.length:.10g}"
        return s
    return rec(nd) + ";"


def rename(nd, fn):
    for x in nd.nodes():
        if x.name is not None: x.name = fn(x.name)
    return nd


def restrict(nd, keep):
    """Copy of the tree pruned to the leaves in `keep`, unary nodes collapsed (lengths summed), root unwrapped."""
    def rec(n):
        if not n.children: return Node(n.name, n.length, n.label) if n.name in keep else None
        kids = [k for k in (rec(c) for c in n.children) if k is not None]
        if not kids: return None
        if len(kids) == 1:
            k = kids[0]; k.length = (k.length or 0.0) + (n.length or 0.0) if (k.length is not None or n.length is not None) else None; return k
        return Node(None, n.length, n.label, kids)
    r = rec(nd)
    if r is not None and len(r.children) == 1: r = r.children[0]
    return r


def splits(nd, leaf_order=None):
    """Non-trivial bipartitions as canonical frozensets of leaf names (the side without leaf_order[0]), mapped to the nodes that
    carry them (two nodes when the root is bifurcating). Returns (dict clade -> [nodes], leaf names)."""
    names = leaf_order or nd.leaves(); allL = frozenset(names); n = len(allL); anchor = names[0]; out = {}
    def rec(x):
        if not x.children: return frozenset([x.name])
        side = frozenset().union(*[rec(c) for c in x.children])
        if 1 < len(side) < n - 1: out.setdefault(allL - side if anchor in side else side, []).append(x)
        return side
    rec(nd); return out, names


def smaller(clade, allL): return min(clade, allL - clade, key=lambda c: (len(c), sorted(c)))


def rf(clades_a, clades_b):
    """Robinson-Foulds distance (number of bipartitions in exactly one tree) and its normalisation by the total count."""
    a, b = set(clades_a), set(clades_b); d = len(a ^ b); return d, d / max(1, len(a) + len(b))


def label_value(nd):
    """Numeric value of an internal label, or None."""
    try: return float(nd.label)
    except (TypeError, ValueError): return None
