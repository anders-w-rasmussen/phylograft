"""phylograft command line: `run` (a VCF in, a tree out, optional site bootstrap), `bootstrap-collect` (gather array replicates),
`support` (score any reference tree against any replicate file), `compare` (support-labelled trees against each other and a truth),
`check` (validate a VCF), `methods` (the pinned versions)."""
import os, sys, json, time, argparse, subprocess, re
import numpy as np


def _bipartitions(newick, names_to_id, n):
    """Set of clades (frozensets of cell names, the smaller side) of an unrooted Newick string."""
    from .tree import UTree
    s = re.sub(r":[0-9.eE+-]+", "", newick.strip()); t = UTree.from_newick(s if s.endswith(";") else s + ";", names_to_id); inv = {v: k for k, v in names_to_id.items()}
    out = set(); seen = set()
    for a in list(t.adj):
        for b in t.adj[a]:
            if (b, a) in seen: continue
            seen.add((a, b)); side = frozenset(inv[x] for x in t.leaves_side(a, b)); other = frozenset(names_to_id) - side
            if 1 < len(side) < n - 1: out.add(min(side, other, key=lambda c: (len(c), sorted(c))))
    return out


def _rooted_newick(bt, root_leaf, names, support=None, all_cells=None):
    """Newick rooted at the edge to `root_leaf`, internal labels = support (fraction of starts) when given."""
    def lab(v, par):
        if support is None or bt.t.is_leaf(v): return ""
        side = frozenset(names[x] for x in bt.t.leaves_side(par, v)) - {names[root_leaf]}; other = frozenset(all_cells) - side
        key = min(side, other, key=lambda c: (len(c), sorted(c))); return f"{support.get(key, 0.0):.2f}" if 1 < len(side) else ""
    def rec(v, par):
        kids = [w for w in bt.t.adj[v] if w != par]
        return (names[v] if not kids else "(" + ",".join(rec(w, v) for w in kids) + ")" + lab(v, par)) + f":{bt.length(v, par):.6f}"
    p = next(iter(bt.t.adj[root_leaf])); return "(" + rec(p, root_leaf) + f",{names[root_leaf]}:0.000000);"


def _newick_with_support(bt, names, support, n):
    """Unrooted tree with branch lengths and a clade-support label (fraction of starts) on every internal node."""
    all_cells = frozenset(names.values()); root = next(v for v in bt.t.adj if not bt.t.is_leaf(v))
    def rec(v, par):
        kids = [w for w in bt.t.adj[v] if w != par]
        if not kids: return f"{names[v]}:{bt.length(v, par):.6f}"
        lab = ""
        if par is not None:
            side = frozenset(names[x] for x in bt.t.leaves_side(par, v))
            if support is not None and 1 < len(side) < n - 1: key = min(side, all_cells - side, key=lambda c: (len(c), sorted(c))); lab = f"{support.get(key, 0.0):.2f}"
        return "(" + ",".join(rec(w, v) for w in kids) + ")" + lab + (f":{bt.length(v, par):.6f}" if par is not None else "")
    return rec(root, None) + ";"


def _bs_metrics(a):
    m = [x.strip().lower() for x in a.bs_metric.split(",") if x.strip()]
    if any(x not in ("fbp", "tbe") for x in m): raise SystemExit(f"--bs-metric: unknown metric in {a.bs_metric!r} (fbp, tbe)")
    return m


def _replicate_cmd(a, name, i, out_json):
    return [sys.executable, "-m", "phylograft.runner", "--vcf", a.vcf, "--method", name, "--seed", "0", "--threads", str(a.threads), "--bootstrap_rep", str(i), "--params", os.path.join(a.out, "report.json"), "--out", out_json] + (["--outgroup", a.outgroup] if a.outgroup else []) + (["--use_pl"] if a.use_pl else []) + (["--price", str(a.price)] if a.price is not None else []) + _sites_args(a)


def _sites_args(a): return ["--sites", a.sites, "--samples", a.samples] + (["--genome_sites", repr(a.genome_sites)] if a.genome_sites else [])


def _n_samples(vcf):
    """Number of sample columns in a VCF (from the #CHROM header line)."""
    import gzip
    if str(vcf).endswith(".npz"):
        import numpy as np
        with np.load(vcf, allow_pickle=True) as z: return int(len(z["cells"]))
    with (gzip.open(vcf, "rt") if str(vcf).endswith(".gz") else open(vcf)) as f:
        for l in f:
            if l.startswith("#CHROM"): return max(0, len(l.rstrip("\n").split("\t")) - 9)
            if not l.startswith("#"): break
    raise SystemExit(f"{vcf}: no #CHROM header line")


def cmd_run(a):
    os.environ.setdefault("NUMBA_NUM_THREADS", str(a.threads)); os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))   # before numba is imported: it refuses a new thread count afterwards, which stopped the first run of a fresh installation
    from . import versions
    if getattr(a, "sweeps", None) in ("on", "off"): os.environ["PHYLO_SWEEPS"] = a.sweeps    # inherited by the start and bootstrap subprocesses
    if getattr(a, "workers", None): os.environ["PHYLO_WORKERS"] = str(a.workers)          # inherited by the start and bootstrap subprocesses
    name, cfg = versions.config(a.method); starts = a.starts if a.starts is not None else versions.starts(name, _n_samples(a.vcf) - (1 if a.outgroup else 0) if cfg.get("starts_above") else None); os.makedirs(a.out, exist_ok=True)
    if a.sites == "variant" and not cfg.get("variant_only"): raise SystemExit(f"--sites variant needs --method v4.4 or later (this is {name})")
    if a.sites == "variant" and _n_samples(a.vcf) >= 500: raise SystemExit("--sites variant supports fewer than 500 samples: the whole-tree repair passes used from 500 on do not count the unwritten sites yet")
    if a.samples == "colonies" and a.sites != "variant": raise SystemExit("--samples colonies needs --sites variant")
    log = open(os.path.join(a.out, "run.log"), "a"); t0 = time.time(); H = os.path.dirname(os.path.abspath(__file__))
    def say(msg): print(msg, flush=True); print(msg, file=log, flush=True)
    if a.bootstrap_rep is not None:                                                        # one array task of a site bootstrap: the main run must already be in --out
        if not os.path.exists(os.path.join(a.out, "report.json")): raise SystemExit(f"--bootstrap-rep needs the main run's report.json in {a.out}; run without --bootstrap-rep first")
        if a.method is None:                                                               # the replicates search with the main run's method, not with today's default
            m = json.load(open(os.path.join(a.out, "report.json"))).get("method")
            if m in versions.VERSIONS: name, cfg = m, versions.VERSIONS[m]
        if getattr(a, "sweeps", "auto") == "auto":                                         # and with its --sweeps setting
            sw = json.load(open(os.path.join(a.out, "report.json"))).get("sweeps", "auto")
            if sw in ("on", "off"): os.environ["PHYLO_SWEEPS"] = sw
        main_run = json.load(open(os.path.join(a.out, "report.json"))); a.sites = main_run.get("sites", "all"); a.genome_sites = main_run.get("genome_sites"); a.samples = main_run.get("samples", "cells")   # and on the main run's likelihood
        bd = os.path.join(a.out, "bootstrap"); os.makedirs(bd, exist_ok=True); o = os.path.join(bd, f"rep_{a.bootstrap_rep}.json")
        from .bootstrap import run_replicate
        res = run_replicate(a.vcf, name, a.bootstrap_rep, a.threads, main_run, outgroup=a.outgroup, use_pl=a.use_pl, price=a.price, log=log, sites=a.sites, genome=a.genome_sites, samples=a.samples); json.dump(res, open(o, "w"))
        say(f"bootstrap replicate {a.bootstrap_rep}: {res['distinct_sites']}/{res['sites']} distinct sites, ll {res['ll']:.1f}, {res['sec']:.0f}s -> {o}; collect with: phylograft bootstrap-collect {a.out}"); return
    from .lik import ENGINE
    say(f"phylograft {_version()} method {name} ({cfg['status']}, {cfg['note']}); engine {ENGINE}; {starts} start(s), {a.threads} thread(s) each; " + (f"price-aware policy at price {a.price}; " if a.price is not None else "") + f"input {a.vcf}")
    jobs = max(1, a.jobs if a.jobs is not None else starts)                                 # concurrent start processes (memory: each holds the full data set)
    pool = os.path.join(a.out, "pool"); import shutil; shutil.rmtree(pool, ignore_errors=True); os.makedirs(pool)   # the starts publish their trees here; consensus moves (BACKBONE) read the other starts' trees
    def start_cmd(s, o): return [sys.executable, "-m", "phylograft.runner", "--vcf", a.vcf, "--method", name, "--seed", str(s), "--threads", str(a.threads), "--out", o, "--pool_dir", pool, "--start_id", str(s)] + (["--outgroup", a.outgroup] if a.outgroup else []) + (["--use_pl"] if a.use_pl else []) + (["--price", str(a.price)] if a.price is not None else []) + _sites_args(a)
    pending = list(range(1, starts)); running = []; finished = []
    def launch():
        while pending and len(running) < jobs - 1:
            s = pending.pop(0); o = os.path.join(a.out, f"start_{s}.json"); running.append((o, subprocess.Popen(start_cmd(s, o), env=dict(os.environ, NUMBA_NUM_THREADS=str(a.threads), OMP_NUM_THREADS=str(a.threads)), stdout=log, stderr=subprocess.STDOUT)))
    def reap(block=False):
        nonlocal running
        still = []
        for o, p in running:
            if block: p.wait()
            if p.poll() is None: still.append((o, p)); continue
            finished.append((o, p.returncode))
        running = still
    launch()
    from .runner import run_start
    res = [run_start(a.vcf, name, 0, a.threads, outgroup=a.outgroup, insertion="fps", log=log, use_pl=a.use_pl, price=a.price, pool_dir=pool, start_id=0, sites=a.sites, genome=a.genome_sites, samples=a.samples)]
    while pending or running:                                                              # the in-process start counts as one job; the rest are fed through the remaining slots
        reap(); launch()
        if running and len(running) >= jobs - 1 or (not pending and running): time.sleep(1.0)
        if not pending and not running: break
        if jobs == 1 and pending:                                                          # one at a time, in-process
            s = pending.pop(0); res.append(run_start(a.vcf, name, s, a.threads, outgroup=a.outgroup, insertion="random", log=log, use_pl=a.use_pl, price=a.price, pool_dir=pool, start_id=s, sites=a.sites, genome=a.genome_sites, samples=a.samples))
    reap(block=True); finished.sort(key=lambda x: int(re.search(r"start_(\d+)\.json$", x[0])[1]))     # by start number, not by finishing time: the best tree is the first of equal ones
    for o, rc in finished:
        if rc == 0 and os.path.exists(o): res.append(json.load(open(o)))
        else: say(f"warning: start {o} failed (exit {rc}); continuing with {len(res)} start(s)")
    # score every start's tree under the first start's fitted model, keep the best
    from .ascertain import load
    from .vcfio import dataset_from_vcf
    from .lik import Lik, BLTree
    from .tree import UTree
    ds, unseen = load(a.vcf, a.outgroup, a.use_pl, a.sites, a.genome_sites, a.samples); names = ds["cell_names"]; n2i = {nm: i for i, nm in enumerate(names)}; n = len(names)
    lik = Lik(ds["ref"], ds["alt"], K=1, unseen=unseen)
    if unseen is not None and float(((ds["alt"] >= unseen.k).sum(0) == 1).mean()) < 0.01: say("note: almost no site of this file has the variant in one sample only. Such sites seem to have been left out, so the branches to single samples come out too short")
    if unseen is None and "gl" not in ds and float((ds["alt"].max(0) >= 2).mean()) > 0.99: say("note: in almost every site of this file some sample shows the variant. If sites without a variant were left out, --method v4.4 --sites variant is the model for it")
    if "gl" in ds: lik.set_gl(ds["gl"])
    else: lik.rho = res[0]["rho"]; lik.amp = res[0]["amp"]; lik.set_emissions(res[0]["eps"], np.array(res[0]["ado"]))
    lls = []
    for r in res:
        t = UTree.from_newick(re.sub(r":[0-9.eE+-]+", "", r["newick"].strip()).rstrip(";") + ";", n2i); bt = BLTree.from_topology(t); lls.append(float(lik.optimize(bt, rounds=10))); r["tree"] = bt
    best = int(np.argmax(lls)); bt = res[best]["tree"]; say(f"starts: log-likelihoods {[round(x, 1) for x in lls]} -> start {best}")
    if unseen is not None:                                                                 # the germline leaf was in the search: from here on the trees are those of the cells, and the best one is already rooted
        bt_all = bt.copy(); og = unseen.root; names_all = names; names = names[:og]; n = og; n2i = {nm: i for i, nm in enumerate(names)}
        for r in res: r["tree"].remove_leaf(og); r["newick"] = r["tree"].t.newick(dict(enumerate(names)))
    clades = [_bipartitions(r["newick"], n2i, n) for r in res]; support = {}
    for c in clades[best]: support[c] = sum(c in cl for cl in clades) / len(clades)
    nwk = _newick_with_support(bt, dict(enumerate(names)), None, n); open(os.path.join(a.out, "tree.nwk"), "w").write(nwk + "\n")   # unrooted, with optimised branch lengths
    open(os.path.join(a.out, "tree_support.nwk"), "w").write(_newick_with_support(bt, dict(enumerate(names)), support, n) + "\n")
    rooted = None
    if unseen is not None: rooted = _rooted_newick(bt_all, og, dict(enumerate(names_all)), support=support, all_cells=names); open(os.path.join(a.out, "tree_rooted.nwk"), "w").write(rooted + "\n")
    elif a.outgroup:                                                                       # place the outgroup on the inferred tree with the likelihood engine and root there
        ds_all = dataset_from_vcf(a.vcf, prefer_ad=not a.use_pl); names_all = ds_all["cell_names"]; og = names_all.index(a.outgroup); n2i_all = {nm: i for i, nm in enumerate(names_all)}
        lik_all = Lik(ds_all["ref"], ds_all["alt"], K=1)
        if "gl" in ds_all: lik_all.set_gl(ds_all["gl"])
        else: lik_all.rho = res[0]["rho"]; lik_all.amp = res[0]["amp"]; ado_all = np.full(len(names_all), float(np.mean(res[0]["ado"]))); ado_all[[n2i_all[nm] for nm in names]] = res[0]["ado"]; lik_all.set_emissions(res[0]["eps"], ado_all)
        t_all = UTree.from_newick(re.sub(r":[0-9.eE+-]+", "", nwk).rstrip(";") + ";", n2i_all); bt_all = BLTree.from_topology(t_all); lik_all.optimize(bt_all, rounds=10)
        r = lik_all.place_leaf(bt_all, og, refine_top=3); Lik.apply_insert(bt_all, og, r); lik_all.optimize(bt_all, rounds=10)
        rooted = _rooted_newick(bt_all, og, dict(enumerate(names_all)), support=support, all_cells=names); open(os.path.join(a.out, "tree_rooted.nwk"), "w").write(rooted + "\n")
    rep = dict(version=_version(), method=name, status=cfg["status"], engine=ENGINE, command=" ".join(sys.argv), input=os.path.abspath(a.vcf), cells=n, snvs=int(ds["ref"].shape[1]), sites=a.sites, samples=a.samples, genome_sites=unseen.genome if unseen is not None else None, written_if_alt_reads=unseen.k if unseen is not None else None, emissions="PL genotype likelihoods" if "gl" in ds else "AD read counts",
               outgroup=a.outgroup, sweeps=getattr(a, "sweeps", "auto"), price=a.price, mode="price-aware policy" if a.price is not None else "fixed schedule", starts=len(res), chosen_start=best, start_loglik=lls, loglik=lls[best], error_rate=res[0]["eps"], dropout_mean=res[0]["ado_mean"] if unseen is None else float(np.mean(res[0]["ado"][:n])), dropout_per_cell=dict(zip(names, res[0]["ado"])) if res[0]["ado"] else None,
               outlier_fraction=res[0]["rho"], amplification_error=res[0]["amp"], threads=a.threads, wall_sec=time.time() - t0, start_wall_sec=[r["sec"] for r in res],
               outputs=dict(tree="tree.nwk", tree_support="tree_support.nwk", tree_rooted="tree_rooted.nwk" if rooted else None, report="report.json", log="run.log"),
               support_semantics=dict(tree_support="fraction of independent search starts whose best tree contains the clade (a search-stability measure, NOT a bootstrap)"),
               bootstrap=dict(requested=a.bootstrap, metrics=_bs_metrics(a)) if a.bootstrap else None)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    say(f"done in {rep['wall_sec']:.0f}s: {a.out}/tree.nwk (unrooted), tree_support.nwk (clade support = fraction of {len(res)} starts)" + (", tree_rooted.nwk (rooted at the " + ("germline" if unseen is not None else "outgroup") + ")" if rooted else "") + ", report.json")
    if a.bootstrap:                                                                        # single-node site bootstrap: replicates spread over the start workers, then the same collect as the array path
        jobs = max(1, a.bs_jobs if a.bs_jobs is not None else starts); bd = os.path.join(a.out, "bootstrap"); os.makedirs(bd, exist_ok=True); t1 = time.time()
        say(f"bootstrap: {a.bootstrap} site-resampled replicates, emissions fixed at the fitted values, one random start each, {jobs} at a time")
        pending = list(range(a.bootstrap)); running = []; done_n = 0; failed = 0
        while pending or running:
            while pending and len(running) < jobs:
                i = pending.pop(0); o = os.path.join(bd, f"rep_{i}.json"); running.append((i, o, subprocess.Popen(_replicate_cmd(a, name, i, o), env=dict(os.environ, NUMBA_NUM_THREADS=str(a.threads), OMP_NUM_THREADS=str(a.threads)), stdout=log, stderr=subprocess.STDOUT)))
            time.sleep(0.5); still = []
            for i, o, p in running:
                if p.poll() is None: still.append((i, o, p)); continue
                if p.returncode == 0 and os.path.exists(o): done_n += 1
                else: failed += 1; say(f"warning: bootstrap replicate {i} failed (exit {p.returncode})")
                if (done_n + failed) % max(1, a.bootstrap // 10) == 0: say(f"  bootstrap: {done_n}/{a.bootstrap} replicates done ({time.time() - t1:.0f}s)")
            running = still
        from .bootstrap import collect
        collect(a.out, _bs_metrics(a), say=say); say(f"bootstrap done in {time.time() - t1:.0f}s ({failed} failed)")


def cmd_bootstrap_collect(a):
    from .bootstrap import collect
    collect(a.out, _bs_metrics(a))


def cmd_support(a):
    from . import newick as nw
    from .bootstrap import write_support
    reps = nw.parse_many(open(a.replicates).read()); out = a.out or os.path.dirname(os.path.abspath(a.reference)); metrics = _bs_metrics(a)
    res = write_support(a.reference, reps, out, a.prefix, metrics, extra=dict(replicate_file=os.path.abspath(a.replicates)))
    s = res["summary"]; print(f"support: {len(reps)} replicates, {res['cells']} cells, {res['n_clades']} clades; " + "; ".join(f"{m.upper()} >=0.7: {s[m]['ge70']}, >=0.95: {s[m]['ge95']}, mean {s[m]['mean']:.3f}" for m in metrics) + f" -> " + ", ".join(res["files"].values()))


def cmd_compare(a):
    from .bootstrap import compare
    compare(a.trees, truth=a.truth, outgroup=a.outgroup, labels=[x.strip().lower() for x in a.labels.split(",")] if a.labels else None, allow_mixed=a.allow_mixed, strip=a.strip, threshold=a.threshold, out=a.out, cells=[l.strip() for l in open(a.cells) if l.strip()] if a.cells else None)


def cmd_check(a):
    from .vcfio import read_vcf
    v = read_vcf(a.vcf); n, m = v["gt"].shape; has_ad = v["ad"] is not None; has_pl = v["pl"] is not None
    cov = (v["ad"].sum(-1) if has_ad else None); miss = float((v["gt"] < 0).mean())
    print(f"{a.vcf}: {n} cells, {m} sites; fields: GT{' AD' if has_ad else ''}{' PL' if has_pl else ''}; emissions will use {'AD read counts (fitted error/dropout model)' if has_ad else ('PL genotype likelihoods' if has_pl else 'hard calls only (weak)')}")
    if has_ad: print(f"  mean coverage {cov.mean():.1f}x, uncovered cell-sites {float((cov == 0).mean()) * 100:.0f}%")
    print(f"  missing genotypes {miss * 100:.0f}%; cells: {', '.join(v['cells'][:6])}{' ...' if n > 6 else ''}")
    if a.outgroup and a.outgroup not in v["cells"]: print(f"  ERROR: outgroup {a.outgroup!r} is not a cell in this VCF"); sys.exit(1)


def cmd_convert(a):
    from .vcfio import read_vcf, write_npz
    t0 = time.time(); v = read_vcf(a.vcf, need_pl=not a.no_pl); write_npz(v, a.out); n, m = v["gt"].shape
    print(f"{a.vcf}: {n} cells, {m} biallelic SNVs; fields {'AD ' if v['ad'] is not None else ''}{'PL' if v['pl'] is not None else ''} -> {a.out} ({os.path.getsize(a.out) / 1e6:.0f} MB, {time.time() - t0:.0f}s)")


def cmd_methods(a):
    from . import versions
    for k, v in versions.VERSIONS.items(): print(f"{k:5s} {v['status']:10s} {v['date']}  starts {v['starts']}  {v['note']}" + ("   <- default" if k == versions.default() else ""))


def _version():
    try:
        from importlib.metadata import version; return version("phylograft")
    except Exception: return "dev"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="phylograft", description="phyloGRAFT: single-cell phylogeny from a VCF of read counts or genotype likelihoods"); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="infer a tree"); r.add_argument("vcf"); r.add_argument("--out", required=True); r.add_argument("--method", default=None, help="pinned method version (default: latest approved; see `phylograft methods`)")
    r.add_argument("--sweeps", choices=["auto", "on", "off"], default="auto", help="far sweep and big-subtree stage of v4.3 (whole-tree repair passes after the build and at convergence). auto (default): on from 500 cells, off below; on / off force them at any size (they need at least 16 cells)")
    r.add_argument("--workers", type=int, default=None, help="worker processes per start for the parallel stages of v4.3 and later (default: the method's, 16); set it to the cores available. The tree is deterministic given the seed and this number, and can differ between worker counts"); r.add_argument("--starts", type=int, default=None, help="independent starts, best likelihood kept (default: the method's)"); r.add_argument("--jobs", type=int, default=None, help="starts run concurrently (default: all; lower it when memory is tight, each start holds the full data set)"); r.add_argument("--threads", type=int, default=1, help="threads per start (1 is best; use cores for starts)"); r.add_argument("--price", type=float, default=None, help="price-aware mode: the learned policy chooses how much search to buy at this price per unit of likelihood work (0.01 = thorough, 1 = frugal); needs torch"); r.add_argument("--use-pl", dest="use_pl", action="store_true", help="use PL genotype likelihoods as emissions even when AD read counts are present"); r.add_argument("--outgroup", default=None, help="name of a healthy/outgroup cell: excluded from the search, placed afterwards, tree rooted there")
    r.add_argument("--sites", choices=["all", "variant"], default="all", help="what the file holds (v4.4 and later). variant: only sites a caller reported, as in most single-cell and colony VCFs; the likelihood then also counts the genome sites that were not reported, and the tree is rooted at the germline genotype. all (default): every site examined, invariant ones included")
    r.add_argument("--samples", choices=["cells", "colonies"], default="cells", help="with --sites variant: what one sample is. cells (default): single cells, amplified, with a dropout rate per cell. colonies: colonies grown from one cell each, sequenced in bulk: no dropout, no amplification error, read error 1%%")
    r.add_argument("--genome-sites", dest="genome_sites", type=float, default=None, help="with --sites variant: number of genome sites that could have been called (default 2.7e9, a human genome; the size of the target for exomes and panels)")
    r.add_argument("--bootstrap", type=int, default=0, help="site bootstrap with N replicates (sites resampled with replacement, emissions fixed at the fitted values, one random start each); writes bootstrap_fbp.nwk / bootstrap_tbe.nwk"); r.add_argument("--bs-metric", dest="bs_metric", default="fbp,tbe", help="bootstrap support metrics: fbp (Felsenstein proportion), tbe (transfer bootstrap expectation), or both (default)")
    r.add_argument("--bootstrap-rep", dest="bootstrap_rep", type=int, default=None, help="run only replicate i of the bootstrap (for a Slurm array after the main run); then `phylograft bootstrap-collect OUT`"); r.add_argument("--bs-jobs", dest="bs_jobs", type=int, default=None, help="replicates run concurrently on this node (default: the number of starts)")
    r.set_defaults(fn=cmd_run)
    b = sub.add_parser("bootstrap-collect", help="gather bootstrap/rep_*.json of a run into support-labelled trees"); b.add_argument("out", help="the run's --out directory"); b.add_argument("--bs-metric", dest="bs_metric", default="fbp,tbe"); b.set_defaults(fn=cmd_bootstrap_collect)
    p = sub.add_parser("support", help="score a reference tree against replicate trees (ours or raxml-ng's) with FBP and/or TBE"); p.add_argument("reference", help="Newick file"); p.add_argument("replicates", help="file of replicate trees, one per line (e.g. a .raxml.bootstraps file or bootstrap/replicates.nwk)")
    p.add_argument("--out", default=None, help="output directory (default: next to the reference)"); p.add_argument("--prefix", default="support", help="output file prefix: PREFIX_fbp.nwk, PREFIX_tbe.nwk, PREFIX_support.json"); p.add_argument("--bs-metric", dest="bs_metric", default="fbp,tbe"); p.set_defaults(fn=cmd_support)
    q = sub.add_parser("compare", help="compare two or more support-labelled trees (ours or CellPhy's), optionally against a truth"); q.add_argument("trees", nargs="+", help="Newick files with support labels"); q.add_argument("--truth", default=None, help="true tree (Newick)"); q.add_argument("--outgroup", default=None, help="cell used to orient clades in the per-clade table")
    q.add_argument("--labels", default=None, help="metric carried by each tree, comma-separated in order (fbp, tbe, starts); default: inferred from file names"); q.add_argument("--allow-mixed", dest="allow_mixed", action="store_true", help="allow FBP-labelled and TBE-labelled trees in one comparison"); q.add_argument("--strip", default=None, help="prefix to strip from leaf names (e.g. Ultima_)")
    q.add_argument("--threshold", type=float, default=0.7, help="support threshold for 'well-supported' in the directional similarities (default 0.7)"); q.add_argument("--cells", default=None, help="file of cell names (one per line): restrict every tree to these cells"); q.add_argument("--out", default=None, help="write compare.json, compare.txt and clades.tsv here"); q.set_defaults(fn=cmd_compare)
    c = sub.add_parser("check", help="validate a VCF"); c.add_argument("vcf"); c.add_argument("--outgroup", default=None); c.set_defaults(fn=cmd_check)
    m = sub.add_parser("methods", help="list pinned method versions"); m.set_defaults(fn=cmd_methods)
    v = sub.add_parser("convert", help="parse a VCF once into a compact .npz usable by every command in place of the VCF"); v.add_argument("vcf"); v.add_argument("out", help="output .npz"); v.add_argument("--no-pl", dest="no_pl", action="store_true", help="skip the PL field (smaller; read counts only)"); v.set_defaults(fn=cmd_convert)
    a = ap.parse_args(argv); a.fn(a)


if __name__ == "__main__": main()
