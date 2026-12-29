"""Correctness of phylograft.lik against brute force on a tiny tree, edge-invariance of the likelihood, placement = insertion."""
import sys, os, itertools, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from phylograft.sim import simulate_dataset, ObsParams
from phylograft.lik import Lik, BLTree, edge_key
from phylograft.tree import UTree

n = 6; ds = simulate_dataset(n, 400, np.random.default_rng(3), obs=ObsParams(cov_mean=6, ado_mean=0.2, seq_err=0.01))
lik = Lik(ds["ref"], ds["alt"], K=3); bt = BLTree.from_sim(ds["tree"]); m = lik.m
print("sites", m, "pi", lik.pi.round(3))


def brute(bt):
    """Enumerate internal states; root at internal node; sum over gamma categories."""
    t = bt.t; nodes = sorted(t.adj); ints = [v for v in nodes if not t.is_leaf(v)]; LE = lik.LE; pi = lik.pi; tot = np.zeros(m)
    out = np.zeros(m)
    for k, r in enumerate(lik.rates):
        def P(tl):
            mu = 1 / (2 * pi[0] * pi[1]); e = np.exp(-mu * r * tl); return pi[None, :] + (np.eye(2) - pi[None, :]) * e
        acc = np.zeros(m)
        for states in itertools.product([0, 1], repeat=len(ints)):
            st = dict(zip(ints, states)); lp = np.full(m, np.log(pi[st[ints[0]]]))
            for a, b in t.edges():
                Tm = P(bt.length(a, b))
                if t.is_leaf(a) and t.is_leaf(b): raise RuntimeError
                if t.is_leaf(a): lp = lp + np.log(Tm[st[b], 0]) + LE[a, :, 0]; lp2 = lp
                sa = (lambda v: None)
            # redo cleanly: per-site product over edges with leaf emissions summed over leaf states
            lp = np.full(m, np.log(pi[st[ints[0]]]))
            for a, b in t.edges():
                Tm = P(bt.length(a, b))
                if t.is_leaf(a): lp += np.log(np.exp(LE[a, :, 0]) * Tm[st[b], 0] + np.exp(LE[a, :, 1]) * Tm[st[b], 1])
                elif t.is_leaf(b): lp += np.log(np.exp(LE[b, :, 0]) * Tm[st[a], 0] + np.exp(LE[b, :, 1]) * Tm[st[a], 1])
                else: lp += np.log(Tm[st[a], st[b]])
            acc += np.exp(lp)
        out += acc / len(lik.rates)
    return np.log(out).sum()


ll = lik.loglik(bt); bf = brute(bt); print("pruning", round(ll, 6), "brute", round(bf, 6)); assert abs(ll - bf) < 1e-6
# edge invariance: combine down/up partials at every edge
A, P, ls, U, lu = lik.partials(bt); T = lik._T(A.t)
for i in A.kids:
    d = np.einsum("kij,skj->ski", T[i], P[i]); L = (lik.pi * d * U[i]).sum(-1).sum(-1); x = np.log(L) + ls[i] + lu[i] - np.log(lik.K)
    v = x.sum(); assert abs(v - ll) < 1e-6, (i, v, ll)
print("edge invariance ok")
# placement == insertion with the same lengths
x = 5; bt2 = bt.copy(); bt2.remove_leaf(x); r = lik.place_leaf(bt2, x, pend=(0.02,), frac=0.5)
for (c, p), v in zip(r["edges"], r["ll"][:, 0].tolist()):
    bt3 = bt2.copy(); bt3.insert_leaf(x, c, p, 0.02, 0.5); assert abs(lik.loglik(bt3) - v) < 1e-6
print("placement ok; probs", r["probs"].round(3))
# subtree partial == regraft
s, p = next((a, b) for a, b in bt.t.edges() if min(len(bt.t.leaves_side(a, b)), len(bt.t.leaves_side(b, a))) >= 3); part, lp_ = lik.subtree_partial(bt, s, p)
rem = bt.detach(s, p); r = lik.place_all(rem, part, lp_, pend=(bt.length(s, p),), frac=0.5); bt4 = bt.copy(); bt4.prune(s, p)
for (c, q), v in zip(r["edges"], r["ll"][:, 0].tolist()):
    bt6 = bt4.copy(); bt6.regraft(p, c, q, None, 0.5); assert abs(lik.loglik(bt6) - v) < 1e-6, (v, lik.loglik(bt6))
print("regraft ok")
# edge scan == rescaled edge
A, P, ls, U, lu = lik.partials(bt); from phylograft.lik import k_edge_scan
mult = np.array([0.5, 1.0, 2.0]); Tm = np.stack([lik._T(A.t[A.kids] * mm) for mm in mult], 1); out = np.empty((len(A.kids), 3)); k_edge_scan(A.kids, Tm, P, ls, U, lu, lik.pi, out)
for e, c in enumerate(A.kids):
    for g, mm in enumerate(mult):
        bt7 = bt.copy(); bt7.bl[edge_key(A.inv[c], A.inv[A.par[c]])] *= mm; assert abs(lik.loglik(bt7) - out[e, g]) < 1e-6
print("edge scan ok")
# optimisation increases ll, gradient flows
bt7 = BLTree.from_topology(bt.t, 0.1); l0 = lik.loglik(bt7); l1 = lik.optimize(bt7, rounds=8); print("opt", round(l0, 2), "->", round(l1, 2), "true lengths", round(ll, 2)); assert l1 > l0

# Newton derivatives vs finite differences
from phylograft.lik import k_edge_newton
A, P, ls, U, lu = lik.partials(bt); out = np.empty((len(A.kids), 2)); k_edge_newton(A.kids, A.t[A.kids], lik.rates, lik.mu, lik.pi, P, ls, U, lu, out, lik.wl)
for e, c in enumerate(A.kids[:4]):
    from phylograft.lik import DTYPE; f32 = DTYPE == np.float32                       # float32 partials: the log-likelihood carries ~1e-4 noise, so the finite differences need a wider step and only the gradient is checkable
    key = edge_key(A.inv[c], A.inv[A.par[c]]); h = (1e-2 if f32 else 1e-4) * bt.bl[key]; f = []
    for d in (-h, 0, h): b8 = bt.copy(); b8.bl[key] += d; f.append(lik.loglik(b8))
    g1 = (f[2] - f[0]) / (2 * h); g2 = (f[2] - 2 * f[1] + f[0]) / h ** 2
    if f32: assert abs(g1 - out[e, 0]) < 3e-2 * max(1, abs(g1)), (g1, out[e, 0])
    else: assert abs(g1 - out[e, 0]) < 1e-3 * max(1, abs(g1)) and abs(g2 - out[e, 1]) < 1e-2 * max(1, abs(g2)), (g1, out[e, 0], g2, out[e, 1])
print("newton derivatives ok")
# refined placement: optimised score equals the log-lik of the inserted tree with those lengths, and is >= the crude score
x = 5; bt2 = bt.copy(); bt2.remove_leaf(x); r0 = lik.place_leaf(bt2, x); r = lik.place_leaf(bt2, x, refine_top=3, refine_margin=1e9)
for i in np.argsort(-r0["best_ll"])[:3]:
    bt3 = bt2.copy(); Lik.apply_insert(bt3, x, r, int(i)); assert abs(lik.loglik(bt3) - r["best_ll"][i]) < 1e-6 and r["best_ll"][i] >= r0["best_ll"][i] - 1e-9, (lik.loglik(bt3), r["best_ll"][i], r0["best_ll"][i])
print("refined placement ok", r0["best_ll"].max().round(3), "->", r["best_ll"].max().round(3))

# spr_local == exact regraft scores on the edges it visits (n = 6 tree; radius large enough to reach every edge)
state = lik.partials(bt)
for (s_, p_) in [(a_, b_) for a_, b_ in bt.t.edges() if min(len(bt.t.leaves_side(a_, b_)), len(bt.t.leaves_side(b_, a_))) >= 2 for (a_, b_) in ((a_, b_), (b_, a_)) if not bt.t.is_leaf(b_)][:6]:
    if len(bt.t.leaves_side(s_, p_)) < 3: continue
    rl = lik.spr_local(bt, s_, p_, 10, state, pend=(0.02,), refine_top=0); bt4 = bt.copy(); bt4.prune(s_, p_)
    for (u, v), val in zip(rl["edges"], rl["ll"][:, 0].tolist()):
        bt6 = bt4.copy(); bt6.regraft(p_, u, v, 0.02, 0.5); assert abs(lik.loglik(bt6) - val) < 1e-6, (s_, p_, u, v, val, lik.loglik(bt6))
    assert len(rl["edges"]) == len(bt.detach(s_, p_).t.edges()), (len(rl["edges"]), len(bt.detach(s_, p_).t.edges()))
print("spr_local ok")

# targets: far edges reached through the path walk score exactly
for (s_, p_) in [(a_, b_) for a_, b_ in bt.t.edges() for (a_, b_) in ((a_, b_), (b_, a_)) if not bt.t.is_leaf(b_) and len(bt.t.leaves_side(a_, b_)) >= 3][:4]:
    rem = bt.detach(s_, p_); far_edges = [edge_key(u, v) for u, v in rem.t.edges()]
    rl = lik.spr_local(bt, s_, p_, 0, state, pend=(0.02,), refine_top=0, targets=far_edges); bt4 = bt.copy(); bt4.prune(s_, p_)
    assert len(rl["edges"]) == len(far_edges), (len(rl["edges"]), len(far_edges))
    for (u, v), val in zip(rl["edges"], rl["ll"][:, 0].tolist()):
        bt6 = bt4.copy(); bt6.regraft(p_, u, v, 0.02, 0.5); assert abs(lik.loglik(bt6) - val) < 1e-6
print("spr_local targets ok")
