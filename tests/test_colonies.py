"""Colonies (--samples colonies): the leaf likelihoods against their definition, nothing is fitted, and a mixed colony stays at its own place
in the tree.   python tests/test_colonies.py"""
import sys, os, numpy as np
from scipy.stats import binom
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from phylograft.ascertain import with_germline
from phylograft.lik import Lik, BLTree, COLONY_ERROR
from phylograft.tree import UTree, rf_distance

rng = np.random.default_rng(1)


def simulate(vaf, mixed, n=12, per_branch=60, depth=20, k=4):
    """Colonies on a ladder ((((0,1),2),3)...): every branch carries per_branch variants; mixed: {colony: (other colony, fraction)}."""
    clades = [frozenset([i]) for i in range(n)] + [frozenset(range(i + 1)) for i in range(1, n - 1)] + [frozenset(range(n))]; X = np.array([[i in c for i in range(n)] for c in clades for _ in range(per_branch)]).T
    f = np.where(X, vaf, 0.0)
    for i, (j, x) in mixed.items(): f[i] = (1 - x) * f[i] + x * np.where(X[j], vaf, 0.0)
    dep = rng.poisson(depth, X.shape); alt = rng.binomial(dep, f * 0.999 + (1 - f) * 0.001); keep = (alt >= k).any(0); nwk = "0"
    for i in range(1, n): nwk = f"({nwk},{i})"
    return dict(ref=(dep - alt)[:, keep].astype(np.int32), alt=alt[:, keep].astype(np.int32), cell_names=[str(i) for i in range(n)]), f"({nwk},germline);"


# 1. leaf likelihoods: binomial, allele fraction 1/2 (mutated) or 1% (reference); P(not written | mutated) against simulated reads
ds, un = with_germline(simulate(0.5, {})[0], colonies=True); L = Lik(ds["ref"], ds["alt"], eps=0.003, ado=0.2, rho=0.1, amp=0.1, K=1, unseen=un); n, m = len(ds["cell_names"]) - 1, ds["ref"].shape[1]
a, c = ds["alt"][:n], (ds["ref"] + ds["alt"])[:n]; want = binom.logpmf(a, c, 0.5) - binom.logpmf(a, c, COLONY_ERROR); got = np.log(L.leafP[:n, :m, 1]) - np.log(L.leafP[:n, :m, 0]); assert np.abs(got - want).max() < 1e-8
s = (rng.binomial(rng.choice(c[3], 400000), 0.5) < un.k).mean(); print("P(not written | mutated)", L.leafP[3, m, 1], "simulated", s); assert abs(L.leafP[3, m, 1] - s) < 0.004 and (L.leafP[:n, m, 0] == 1).all()

# 2. nothing is fitted, and a colony that is 30% another lineage is placed where its major lineage belongs, also when the allele fraction is 0.27 and not 1/2
for vaf, depth in ((0.5, 20), (0.27, 30)):
    ds, nwk = simulate(vaf, {2: (9, 0.3)}, depth=depth); ds, un = with_germline(ds, colonies=True); L = Lik(ds["ref"], ds["alt"], K=1, unseen=un); bt = BLTree.from_topology(UTree.from_newick(nwk, {c: i for i, c in enumerate(ds["cell_names"])}))
    L.optimize(bt); L.fit_emissions(bt); assert (L.eps, L.rho, L.amp) == (COLONY_ERROR, 0.0, 0.0) and (L.ado == 0).all(); L.optimize(bt); true = L.loglik(bt)
    b2 = bt.copy(); b2.remove_leaf(2); r = L.place_leaf(b2, 2, refine_top=3); Lik.apply_insert(b2, 2, r, int(np.argmax(r["best_ll"]))); L.optimize(b2); print(f"allele fraction {vaf}: best place of the mixed colony, log-likelihood minus the true place", round(L.loglik(b2) - true, 3))
    assert rf_distance(b2.t, bt.t) == 0
print("ok")
