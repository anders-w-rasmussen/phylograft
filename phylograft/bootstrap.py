"""Site bootstrap for phylograft trees. A replicate resamples sites with replacement, keeps the emission parameters fixed at the
full-data fit and runs one random start of the pinned schedule from scratch; the reference tree is the main run's best tree.
Supports: Felsenstein bootstrap proportion (FBP, the fraction of replicates containing the clade) and transfer bootstrap
expectation (TBE, Lemoine et al. 2018: 1 - mean transfer distance / (p - 1), p the smaller side), the latter from a blocked
matrix product of boolean clade rows. `score` works on any reference tree against any replicate file (ours or raxml-ng's)."""
import os, sys, json, time, glob
import numpy as np
from . import newick as nw

SEED_BASE = 1_000_003


def resample_sites(ds, rng):
    m = ds["ref"].shape[1]; idx = rng.integers(0, m, m); out = dict(ds)
    for k in ("ref", "alt", "gl", "gt"):
        if k in ds: out[k] = np.ascontiguousarray(np.take(ds[k], idx, axis=1))
    out["sites"] = [ds["sites"][i] for i in idx] if "sites" in ds else None
    return out, idx


def run_replicate(vcf, method, rep, threads, params, outgroup=None, use_pl=False, price=None, log=None, sites="all", genome=None, samples="cells"):
    """One bootstrap replicate: resampled sites, emissions fixed at `params` (the main run's report), one random start."""
    os.environ.setdefault("NUMBA_NUM_THREADS", str(threads)); os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    from .ascertain import load
    from .likenv import LikGame, schedule_policy
    from .versions import game_kwargs, schedule, policy_game_kwargs, policy_file, VERSIONS
    ds, unseen = load(vcf, outgroup, use_pl, sites, genome, samples); n, m = ds["ref"].shape; use_gl = "gl" in ds
    rng = np.random.default_rng(SEED_BASE + rep); ds_b, idx = resample_sites(ds, rng)
    lik_kw = dict(K=1) if unseen is None else dict(K=1, unseen=unseen)                     # the unwritten sites are not resampled: their number and the depth tables are the full data's
    if not use_gl: lik_kw.update(eps=float(params["error_rate"]), ado=np.array([float(params["dropout_per_cell"].get(c, 0.0)) for c in ds["cell_names"]]), rho=float(params["outlier_fraction"]), amp=float(params["amplification_error"]))
    if price is None and VERSIONS[method].get("default_price") is not None: price = VERSIONS[method]["default_price"]
    seed = SEED_BASE + rep
    if price is not None:
        from .policy import load_policy, policy_actor
        g = LikGame(n=n, split="test", seed=seed, fit_emissions=False, use_gl=use_gl, lik_kw=lik_kw, insertion="random", **policy_game_kwargs(method, n)); pol = policy_actor(load_policy(policy_file(method))); beta = float(price)
    else:
        g = LikGame(n=n, split="test", seed=seed, fit_emissions=False, use_gl=use_gl, lik_kw=lik_kw, insertion="random", **game_kwargs(method, n)); pol = schedule_policy(schedule(method)); beta = 0.0
    t0 = time.time(); obs = g.reset(ds=ds_b, beta=beta); done = False; step = 0
    while not done:
        obs, r, done, info = g.step(pol(obs, g.legal(), g)); step += 1
        if log is not None and step % 10 == 0: print(f"  replicate {rep}: step {step} {g.hist[-1][0]} ll {g.ll:.1f} ({time.time() - t0:.0f}s)", file=log, flush=True)
    t = g.bt.t
    if unseen is not None: t.remove_leaf(unseen.root)                                       # replicates are trees of the cells
    return dict(newick=t.newick(dict(enumerate(ds["cell_names"]))), ll=float(g.ll), work=float(g.lik.work), sec=time.time() - t0, rep=rep, seed=seed, steps=step, sites=m, distinct_sites=int(len(np.unique(idx))), n=n, use_gl=use_gl)


# ------------------------------------------------------------------ support from a reference tree and replicate trees
def clade_matrix(tree, names):
    """Boolean rows (clades x cells), one per non-trivial bipartition, oriented so that names[0] is False; plus the carrying nodes."""
    idx = {nm: i for i, nm in enumerate(names)}; n = len(names); rows = []; nodes = []; seen = {}
    def rec(nd):
        if not nd.children: v = np.zeros(n, bool); v[idx[nd.name]] = True; return v
        v = np.zeros(n, bool)
        for c in nd.children: v |= rec(c)
        k = int(v.sum())
        if 1 < k < n - 1:
            r = ~v if v[0] else v; key = np.packbits(r).tobytes()
            if key in seen: nodes[seen[key]].append(nd)
            else: seen[key] = len(rows); rows.append(r); nodes.append([nd])
        return v
    rec(tree); M = np.array(rows, bool) if rows else np.zeros((0, n), bool); return M, nodes


def transfer_distances(R, B, block=2048):
    """For every row of R (k x n), the minimum over the internal rows of B of min(hamming, n - hamming); the caller caps it at p - 1,
    the distance to the nearest external branch, which completes the transfer distance to tree B."""
    n = R.shape[1]
    if R.shape[0] == 0 or B.shape[0] == 0: return np.full(R.shape[0], n, np.float32)
    Bf = B.astype(np.float32); rB = Bf.sum(1); BT = np.ascontiguousarray(Bf.T); best = np.empty(R.shape[0], np.float32)
    for i in range(0, R.shape[0], block):
        Rf = R[i:i + block].astype(np.float32); H = Rf.sum(1)[:, None] + rB[None, :] - 2.0 * (Rf @ BT); best[i:i + block] = np.minimum(H, n - H).min(1)
    return best


def support(ref, reps, metrics=("fbp", "tbe")):
    """Per-clade support of `ref` (a parsed tree) over `reps` (parsed trees) on their common leaves. Returns (clades, names) where
    clades is a list of dicts {members, size, fbp, tbe, nodes} in the reference tree's own node order."""
    common = set(ref.leaves())
    for t in reps: common &= set(t.leaves())
    ref = nw.restrict(ref, common); names = sorted(common); R, nodes = clade_matrix(ref, names); n = len(names); k = R.shape[0]
    fbp = np.zeros(k); tbe = np.zeros(k); keys = {np.packbits(R[i]).tobytes(): i for i in range(k)}; p = np.minimum(R.sum(1), n - R.sum(1)).astype(np.float64)
    for t in reps:
        B, _ = clade_matrix(nw.restrict(t, common), names)
        if "fbp" in metrics:
            for j in range(B.shape[0]):
                i = keys.get(np.packbits(B[j]).tobytes())
                if i is not None: fbp[i] += 1
        if "tbe" in metrics: tbe += np.minimum(transfer_distances(R, B), p - 1.0)      # a replicate's external branches are at distance p - 1, the bound
    m = max(1, len(reps)); fbp /= m; tbe = 1.0 - (tbe / m) / np.maximum(p - 1.0, 1.0)
    allL = frozenset(names); out = []
    for i in range(k):
        side = frozenset(nm for nm, b in zip(names, R[i]) if b); cl = dict(members=sorted(nw.smaller(side, allL)), size=int(p[i]), nodes=nodes[i])
        if "fbp" in metrics: cl["fbp"] = float(fbp[i])
        if "tbe" in metrics: cl["tbe"] = float(tbe[i])
        out.append(cl)
    return out, ref, names


def write_support(ref_path, reps, out_dir, prefix, metrics, extra=None):
    """Score a reference tree file against replicate trees; write {prefix}_{metric}.nwk and {prefix}_support.json. Returns the summary."""
    ref = nw.parse(open(ref_path).read()); clades, ref_r, names = support(ref, reps, metrics); os.makedirs(out_dir, exist_ok=True); files = {}
    for met in metrics:
        lab = {id(nd): f"{c[met]:.3f}" for c in clades for nd in c["nodes"]}
        f = os.path.join(out_dir, f"{prefix}_{met}.nwk"); open(f, "w").write(nw.to_newick(ref_r, label=lambda nd: lab.get(id(nd), "")) + "\n"); files[met] = f
    js = dict(reference=os.path.abspath(ref_path), replicates=len(reps), cells=len(names), metrics=list(metrics), semantics=dict(fbp="Felsenstein bootstrap proportion: fraction of replicate trees containing the clade", tbe="transfer bootstrap expectation: 1 - mean transfer distance / (p - 1), p = size of the smaller side (Lemoine et al. 2018)"),
              clades=[{k: v for k, v in c.items() if k != "nodes"} for c in clades], **(extra or {}))
    jf = os.path.join(out_dir, f"{prefix}_support.json"); json.dump(js, open(jf, "w"), indent=1); files["json"] = jf
    summ = {met: dict(ge50=int(sum(c[met] >= 0.5 for c in clades)), ge70=int(sum(c[met] >= 0.7 for c in clades)), ge95=int(sum(c[met] >= 0.95 for c in clades)), mean=float(np.mean([c[met] for c in clades])) if clades else float("nan")) for met in metrics}
    return dict(files=files, n_clades=len(clades), summary=summ, cells=len(names))


def collect(out_dir, metrics=("fbp", "tbe"), say=print):
    """Gather bootstrap/rep_*.json into replicates.nwk, score tree.nwk, write bootstrap_{fbp,tbe}.nwk + bootstrap_support.json, update report.json."""
    bd = os.path.join(out_dir, "bootstrap"); reps = []
    for f in sorted(glob.glob(os.path.join(bd, "rep_*.json")), key=lambda s: int(os.path.basename(s)[4:-5])): reps.append(json.load(open(f)))
    if not reps: raise SystemExit(f"no replicates in {bd}")
    open(os.path.join(bd, "replicates.nwk"), "w").write("".join(r["newick"].strip() + "\n" for r in reps))
    rep_path = os.path.join(out_dir, "report.json"); rep = json.load(open(rep_path)) if os.path.exists(rep_path) else {}
    trees = [nw.parse(r["newick"]) for r in reps]
    res = write_support(os.path.join(out_dir, "tree.nwk"), trees, out_dir, "bootstrap", metrics, extra=dict(replicate_wall_sec=[r["sec"] for r in reps], replicate_loglik=[r["ll"] for r in reps], distinct_sites=[r["distinct_sites"] for r in reps]))
    rep["bootstrap"] = dict(replicates=len(reps), requested=(rep.get("bootstrap") or {}).get("requested", len(reps)), metrics=list(metrics), resampling="sites with replacement; emission parameters fixed at the full-data fit; one random start of the pinned schedule per replicate; reference = the main run's best tree",
                            replicate_wall_sec_median=float(np.median([r["sec"] for r in reps])), summary=res["summary"], outputs=dict(replicates="bootstrap/replicates.nwk", **{m: f"bootstrap_{m}.nwk" for m in metrics}, support="bootstrap_support.json"))
    rep["support_semantics"] = dict(tree_support="fraction of independent search starts whose best tree contains the clade (a search-stability measure, NOT a bootstrap)", **{m: res["files"][m] and ("bootstrap " + m.upper() + " over resampled sites") for m in metrics})
    json.dump(rep, open(rep_path, "w"), indent=1)
    s = res["summary"]; say(f"bootstrap: {len(reps)} replicates, {res['n_clades']} clades; " + "; ".join(f"{m.upper()} >=0.7: {s[m]['ge70']}, >=0.95: {s[m]['ge95']}, mean {s[m]['mean']:.3f}" for m in metrics) + f" -> {', '.join(os.path.relpath(res['files'][m], out_dir) for m in metrics)}, bootstrap_support.json")
    return res


# ------------------------------------------------------------------ compare support-labelled trees
def infer_metric(path):
    b = os.path.basename(path).lower()
    if "tbe" in b: return "tbe"
    if "fbp" in b or b.endswith(".raxml.support") or b.endswith(".support"): return "fbp"
    if "tree_support" in b or "starts" in b: return "starts"
    return "unknown"


def _values(tree, leaf_order=None):
    """Support per canonical clade from the labels (clades oriented by one shared anchor leaf); raxml-ng FBP percentages are scaled to [0, 1]."""
    cl, names = nw.splits(tree, leaf_order); vals = {}
    for c, nodes in cl.items():
        v = [nw.label_value(nd) for nd in nodes]; v = [x for x in v if x is not None]; vals[c] = max(v) if v else None
    mx = max((v for v in vals.values() if v is not None), default=0.0)
    if mx > 1.0: vals = {c: (None if v is None else v / 100.0) for c, v in vals.items()}
    return vals, names


def compare(paths, truth=None, outgroup=None, labels=None, allow_mixed=False, strip=None, threshold=0.7, out=None, say=print, cells=None):
    trees = [nw.parse(open(p).read()) for p in paths]; metrics = list(labels) if labels else [infer_metric(p) for p in paths]
    names_ = [os.path.basename(p) for p in paths]
    if len(set(names_)) < len(names_): names_ = [os.path.join(os.path.basename(os.path.dirname(os.path.abspath(p))), os.path.basename(p)) for p in paths]
    short = dict(zip(paths, names_))
    if len(metrics) != len(trees): raise SystemExit("--labels must name one metric per tree")
    if {"fbp", "tbe"} <= set(metrics) and not allow_mixed: raise SystemExit("refusing to compare FBP-labelled and TBE-labelled trees (they are different quantities); pass --allow-mixed to override, or --labels to correct the inferred metrics: " + ", ".join(f"{os.path.basename(p)}={m}" for p, m in zip(paths, metrics)))
    tr = nw.parse(open(truth).read()) if truth else None
    if strip:
        for t in trees + ([tr] if tr else []): nw.rename(t, lambda s: s[len(strip):] if s.startswith(strip) else s)
    common = set(trees[0].leaves())
    for t in trees[1:] + ([tr] if tr else []): common &= set(t.leaves())
    if cells is not None: common &= set(cells)
    sizes = [len(t.leaves()) for t in trees] + ([len(tr.leaves())] if tr else [])
    trees = [nw.restrict(t, common) for t in trees]; tr = nw.restrict(tr, common) if tr else None; n = len(common)
    order = sorted(common); V = [_values(t, order) for t in trees]; vals = [v for v, _ in V]; allL = frozenset(common); T = set(nw.splits(tr, order)[0]) if tr else None
    def desc(c):
        side = allL - c if (outgroup and outgroup in c) else (c if not outgroup else c); side = nw.smaller(c, allL) if not outgroup else side
        s = sorted(side); return "+".join(s) if len(s) <= 4 else f"{len(s)} cells: {'+'.join(s[:3])}+..."
    lines = [f"compare: {len(trees)} trees on {n} common cells" + (f" (input leaf counts {sizes}; restricted to the intersection)" if len(set(sizes)) > 1 or sizes[0] != n else "") + (f"; truth {truth}" if truth else "")]
    report = dict(trees=[], pairs=[], clades=[], calibration={}, cells=n, threshold=threshold)
    for p, m, (v, _) in zip(paths, metrics, V):
        cl = set(v); labelled = sum(x is not None for x in v.values()); vv = [x for x in v.values() if x is not None]
        d = dict(file=p, metric=m, clades=len(cl), labelled=labelled, ge50=sum(x >= 0.5 for x in vv), ge70=sum(x >= 0.7 for x in vv), ge95=sum(x >= 0.95 for x in vv))
        if T is not None: d["true_clades"] = len(cl & T); d["rf"], d["nrf"] = nw.rf(cl, T)
        report["trees"].append(d)
        lines.append(f"  {short[p]}: metric {m}; {len(cl)} clades, {labelled} labelled; >=0.5: {d['ge50']}, >=0.7: {d['ge70']}, >=0.95: {d['ge95']}" + (f"; true {d['true_clades']}/{len(T)} (RF {d['rf']}, nRF {d['nrf']:.3f})" if T is not None else ""))
    for i in range(len(trees)):
        for j in range(len(trees)):
            if i == j: continue
            a, b = vals[i], vals[j]; well = [c for c, x in a.items() if x is not None and x >= threshold]; shared = sum(c in b for c in well)
            d = dict(a=short[paths[i]], b=short[paths[j]], well_supported_in_a=len(well), of_which_in_b=shared, fraction=shared / len(well) if well else None)
            if i < j: d["rf"], d["nrf"] = nw.rf(set(a), set(b))
            report["pairs"].append(d)
            lines.append(f"  {d['a']} -> {d['b']}: {shared}/{len(well)} clades with support >= {threshold} are in the other tree" + (f" ({d['fraction']:.2f})" if well else "") + (f"; RF {d['rf']} (nRF {d['nrf']:.3f})" if i < j else ""))
    union = set().union(*[set(v) for v in vals]) | (T or set()); rows = []
    for c in sorted(union, key=lambda c: (-(len(nw.smaller(c, allL))), sorted(c))):
        row = dict(clade=desc(c), size=len(nw.smaller(c, allL)), in_truth=(c in T) if T is not None else None, support=[(None if c not in v else v[c]) for v in vals], present=[c in v for v in vals]); rows.append(row)
    report["clades"] = rows
    hdr = "  " + "clade".ljust(34) + "size".rjust(5) + ("  truth" if T is not None else "") + "".join(f"  {short[p][-18:]:>18s}" for p in paths); lines.append("per-clade (support, '-' = absent):"); lines.append(hdr)
    for row in rows: lines.append("  " + row["clade"][:34].ljust(34) + str(row["size"]).rjust(5) + (("  " + ("yes" if row["in_truth"] else "no ").rjust(5)) if T is not None else "") + "".join(f"  {('-' if not pr else ('n/a' if s is None else f'{s:.2f}')):>18s}" for s, pr in zip(row["support"], row["present"])))
    if T is not None:
        bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.99), (0.99, 1.01)]; lines.append("calibration by support bin (count, fraction true):")
        for p, v in zip(paths, vals):
            cal = []
            for lo, hi in bins:
                cs = [c for c, x in v.items() if x is not None and lo <= x < hi]; cal.append(dict(bin=f"[{lo:.2f},{min(hi, 1.0):.2f}{')' if hi <= 1.0 else ']'}", n=len(cs), true=sum(c in T for c in cs)))
            report["calibration"][short[p]] = cal; lines.append(f"  {short[p]}: " + "  ".join(f"{c['bin']} {c['true']}/{c['n']}" + (f" ({c['true'] / c['n']:.2f})" if c['n'] else "") for c in cal))
    if any(m == "unknown" for m in metrics): lines.append("note: metric not inferable from the file name for " + ", ".join(os.path.basename(p) for p, m in zip(paths, metrics) if m == "unknown") + "; pass --labels")
    txt = "\n".join(lines); say(txt)
    if out:
        os.makedirs(out, exist_ok=True); json.dump(report, open(os.path.join(out, "compare.json"), "w"), indent=1); open(os.path.join(out, "compare.txt"), "w").write(txt + "\n")
        with open(os.path.join(out, "clades.tsv"), "w") as f:
            f.write("clade\tsize" + ("\tin_truth" if T is not None else "") + "".join(f"\t{short[p]}" for p in paths) + "\n")
            for row in rows: f.write(row["clade"] + f"\t{row['size']}" + (f"\t{int(row['in_truth'])}" if T is not None else "") + "".join("\t" + ("" if not pr else ("NA" if s is None else f"{s:.4f}")) for s, pr in zip(row["support"], row["present"])) + "\n")
    return report
