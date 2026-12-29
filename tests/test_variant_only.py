"""Variant-only input (ascertain.py): the engine's whole-genome likelihood against its definition, its derivatives against finite
differences, every move score against the likelihood of the edited tree, and the unwritten-site probabilities against simulation."""
import sys, os, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from phylograft.sim import simulate_dataset, ObsParams
from phylograft.lik import Lik, BLTree, edge_key
from phylograft.ascertain import Unseen, with_germline

rng = np.random.default_rng(3); n = 14
d = simulate_dataset(n, 3000, rng, obs=ObsParams(cov_mean=12, ado_mean=0.1, seq_err=0.002)); keep = (d["alt"] >= 3).any(0)
ds, un = with_germline(dict(ref=d["ref"][:, keep], alt=d["alt"][:, keep], cell_names=[f"c{i}" for i in range(n)]), genome=1e6)
N, m = ds["ref"].shape; kw = dict(eps=0.002, ado=np.r_[np.full(n, 0.1), 0.0], rho=0.02, amp=0.01, K=1); lik = Lik(ds["ref"], ds["alt"], unseen=un, **kw)
bt0 = BLTree.from_sim(d["tree"]); bt = BLTree(bt0.t.copy(), dict(bt0.bl))
if max(bt.t.adj) >= n:                                                            # shift the internal node ids by one to make room for the germline leaf
    f = lambda v: v if v < n else v + 1; t = bt.t; adj = {f(v): {f(w) for w in ws} for v, ws in t.adj.items()}; t.adj = adj; t._next = max(adj) + 1; bt.bl = {edge_key(f(a), f(b)): x for (a, b), x in bt.bl.items()}
u, v = next(iter(e for e in bt.t.edges() if min(e) > n)); bt.insert_leaf(n, u, v, 0.05, 0.5, bt.length(u, v)); assert sorted(bt.t.leaves()) == list(range(N))
print("written sites", m, "k", un.k, "weight of the unwritten site", lik.wl)

# 1. definition: written sites + (G - m) log Q, each term from an ordinary one-matrix engine with the scaled rate
E = lik.leafP; a = Lik(np.zeros((N, m)), np.zeros((N, m)), K=1); a.set_gl(np.log(np.maximum(E[:, :m], 1e-300))); a.mu = lik.mu
q = Lik(np.zeros((N, 1)), np.zeros((N, 1)), K=1); q.set_gl(np.log(np.maximum(E[:, m:], 1e-300))); q.mu = lik.mu
want = a.loglik(bt) + a.lconst.sum() + (un.genome - m) * (q.loglik(bt) + q.lconst.sum()); got = lik.loglik(bt); print("whole genome", got, "by definition", want); assert abs(got - want) < 1e-4

# 2. derivatives
from phylograft import lik as LK
A, P, ls, U, lu = lik.partials(bt); out = np.empty((len(A.kids), 2)); LK.k_edge_newton(A.kids, A.t[A.kids], lik.rates, lik.mu, lik.pi, P, ls, U, lu, out, lik.wl); worst = 0
for j, c in enumerate(A.kids):
    key = edge_key(A.inv[c], A.inv[A.par[c]]); x = bt.bl[key]; h = 1e-4 * x; bt.bl[key] = x + h; fp = lik.loglik(bt); bt.bl[key] = x - h; fm = lik.loglik(bt); bt.bl[key] = x; worst = max(worst, abs((fp - fm) / (2 * h) - out[j, 0]) / max(1.0, abs(out[j, 0])))
print("worst relative gradient error", worst); assert worst < 1e-3

# 3. move scores = likelihood of the edited tree (placement, and the regraft walk for every subtree)
st = lik.state(bt); assert abs(lik.root_ll(st) - got) < 1e-6; bad = 0; k = 0
for x in range(N):
    b2 = bt.copy(); b2.remove_leaf(x); r = lik.place_leaf(b2, x, refine_top=3)
    for i in np.argsort(-r["best_ll"])[:4]: b3 = b2.copy(); Lik.apply_insert(b3, x, r, int(i)); bad = max(bad, abs(lik.loglik(b3) - r["best_ll"][i])); k += 1
for p in [v for v in bt.t.adj if not bt.t.is_leaf(v)]:
    for s in list(bt.t.adj[p]):
        if len(bt.t.leaves_side(s, p)) < 4: continue
        r = lik.spr_local(bt, s, p, 4, st)
        for i in np.argsort(-r["best_ll"])[:4]: b3 = bt.copy(); Lik.apply_spr(b3, s, p, r, int(i)); bad = max(bad, abs(lik.loglik(b3) - r["best_ll"][i])); k += 1
print("worst move-score error", bad, "over", k, "moves"); assert bad < 1e-5

# 4. the fits and the length optimiser only go up
l0 = lik.loglik(bt); l1 = lik.optimize(bt, rounds=20); assert l1 >= l0; l1 += lik.lconst.sum(); lik.fit_emissions(bt, rounds=2); l2 = lik.loglik(bt) + lik.lconst.sum(); print("start", l0, "lengths", l1, "error model", l2, "eps/rho/amp", lik.eps, lik.rho, lik.amp); assert l2 >= l1 - 1e-6

# 5. P(not written | genotype) against simulated reads
ado, rho, amp = 0.2, 0.05, 0.03; i = 4; dep = (ds["ref"] + ds["alt"])[i]; R = 400000; D = dep[rng.integers(0, m, R)]
tab = un.extend(E[:, :m], np.zeros(N), np.full(N, ado), rho / un.share(m), amp / un.share(m))[0][i, m]      # fractions given per genome site here, so that the reference-cell term is large enough to simulate
p = np.where(rng.random(R) < amp, 0.25, 1e-12); aa = rng.binomial(D, p); aa = np.where(rng.random(R) < rho, rng.integers(0, D + 1), aa); s0 = (aa < un.k).mean()
tab1 = un.extend(E[:, :m], np.zeros(N), np.full(N, ado), rho, amp)[0][i, m]; w1 = ado * (1 - ado) / (1 - ado ** 2); z = rng.random(R); p = np.where(z < w1, 1e-12, np.where(z < 2 * w1, 1 - 1e-12, 0.5)); aa = rng.binomial(D, p); aa = np.where(rng.random(R) < rho, rng.integers(0, D + 1), aa); s1 = (aa < un.k).mean()
print("P(not written): reference cell", tab[0], "simulated", s0, "| mutated cell", tab1[1], "simulated", s1); assert abs(tab[0] - s0) < 0.004 and abs(tab1[1] - s1) < 0.004
print("ok")
