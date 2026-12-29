"""One search start on a VCF: `run_start(...)` in-process, or `python -m phylograft.runner` as a subprocess for the extra
starts of best-of-k (and, with --bootstrap_rep, for one site-bootstrap replicate). Writes {newick, ll, work, sec, seed, eps, ado_mean, rho, amp} as JSON."""
import os, sys, json, time, argparse


def run_start(vcf, method, seed, threads, outgroup=None, insertion="fps", log=None, use_pl=False, price=None, pool_dir=None, start_id=0, sites="all", genome=None, samples="cells"):
    """pool_dir: directory where the concurrent starts of one run publish their trees (the BACKBONE move reads the other starts' trees there; without it, or for a start run alone, BACKBONE is skipped)."""
    os.environ.setdefault("NUMBA_NUM_THREADS", str(threads)); os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    from .ascertain import load
    from .likenv import LikGame, schedule_policy
    from .versions import game_kwargs, schedule, policy_game_kwargs, policy_file
    ds, unseen = load(vcf, outgroup, use_pl, sites, genome, samples); lik_kw = dict(K=1) if unseen is None else dict(K=1, unseen=unseen); n, m = ds["ref"].shape; use_gl = "gl" in ds
    from .versions import VERSIONS
    if price is None and VERSIONS[method].get("default_price") is not None: price = VERSIONS[method]["default_price"]   # methods where the agent plays by default
    if price is not None:                                                                  # price-aware mode: the PPO policy chooses the actions at this price per unit of likelihood work
        from .policy import load_policy, policy_actor
        g = LikGame(n=n, split="test", seed=seed, fit_emissions=not use_gl, use_gl=use_gl, lik_kw=lik_kw, insertion=insertion, **policy_game_kwargs(method, n)); pol = policy_actor(load_policy(policy_file(method))); beta = float(price)
    else:
        kw = game_kwargs(method, n); sched = schedule(method)
        for tok in [t for t in os.environ.get("PHYLO_OVERRIDE", "").split(";") if t.strip()]:              # experiments: "key=value;..." (schedule=... replaces the method's schedule); never set in production
            k, v = tok.split("=", 1)
            if k == "schedule": sched = v
            else:
                try: kw[k] = json.loads(v)
                except ValueError: kw[k] = v
        g = LikGame(n=n, split="test", seed=seed, fit_emissions=not use_gl, use_gl=use_gl, lik_kw=lik_kw, insertion=insertion, pool_dir=pool_dir, start_id=start_id, **kw); pol = schedule_policy(sched); beta = 0.0
    t0 = time.time(); obs = g.reset(ds=ds, beta=beta)
    ck = dict(sched=sched, method=method, seed=seed, use_gl=use_gl) if price is None and "topdown" not in sched else None   # checkpoints: fixed schedules only (the policy is then a function of the game alone)
    return _play(g, pol, obs, t0, 0, seed, use_gl, log, ck, n, m)


def _play(g, pol, obs, t0, step, seed, use_gl, log, ck, n, m):
    """The step loop of a start and its result record. PHYLO_CKPT=<file>: after a step, once PHYLO_CKPT_SEC (default 1800) seconds have
    passed since the last one, the whole game is pickled to <file> (atomic replace), and resume_start(<file>) continues it in a new
    process. A resumed run plays the same steps on the same state, so it ends on the same tree and likelihood as the uninterrupted run."""
    ckf = os.environ.get("PHYLO_CKPT") if ck is not None else None; every = float(os.environ.get("PHYLO_CKPT_SEC", "1800")); last = time.time(); done = False; ds = g.ds
    canon = os.environ.get("PHYLO_CANON") == "1"                                      # prototype (idea 15): history-free neighbour order at every step boundary, which makes a resume exact
    at = set(x for x in os.environ.get("PHYLO_CKPT_AT", "").split(",") if x) if ckf else set()   # phase names (e.g. "BUILD_W,RSPR"): the first time a step ends on that phase, a checkpoint is written and kept as <file>.<phase>, so experiments on a large tier can start after the build
    def save(keep=None):
        import pickle, shutil; t_ = time.time()
        with open(ckf + ".tmp", "wb") as f: pickle.dump(dict(ck, g=g, obs=obs, step=step, sec=time.time() - t0, n=n, m=m), f, protocol=5)
        os.replace(ckf + ".tmp", ckf)
        if os.environ.get("PHYLO_CKPT_KEEP"): shutil.copyfile(ckf, f"{ckf}.{step}")   # tests: one file per step
        if keep: shutil.copyfile(ckf, f"{ckf}.{keep}")
        if log is not None: print(f"  start {seed}: checkpoint at step {step} ({g.hist[-1][0]}), {os.path.getsize(ckf) / 1e9:.2f} GB in {time.time() - t_:.0f}s", file=log, flush=True)
    if at and step == 0 and g.hist and g.hist[-1][0] in at: at.discard(g.hist[-1][0]); save(keep=g.hist[-1][0])   # the build ran inside reset()
    while not done:
        if canon: g.bt.t.canon()
        obs, r, done, info = g.step(pol(obs, g.legal(), g)); step += 1
        if log is not None and step % 10 == 0: print(f"  start {seed}: step {step} {g.hist[-1][0]} ll {g.ll:.1f} ({time.time() - t0:.0f}s)", file=log, flush=True)
        if ckf and not done and (time.time() - last >= every or g.hist[-1][0] in at):
            nm = g.hist[-1][0] if g.hist[-1][0] in at else None; at.discard(nm); save(keep=nm); last = time.time()
    lik = g.lik
    return dict(newick=g.bt.t.newick(dict(enumerate(ds["cell_names"]))), ll=float(g.ll), ll_exact=(float(g.lik.root_ll(g._state())) if g.lazy else float(g.ll)), sparse=getattr(g, "sparse_stats", None), work=float(g.lik.work), sec=time.time() - t0, seed=seed, steps=step,
                phases=[h[0] for h in g.hist], hist_sec=[(h[0], h[3]) for h in g.hist if len(h) > 3], hist_full=[list(h) for h in g.hist], n_refit=int(getattr(g, "n_refit", 0)), n_backbone=int(getattr(g, "n_backbone", 0)), batch_stale=int(getattr(g, "n_batch_stale", 0)), spr_rounds=json.loads(json.dumps(getattr(g, "spr_rounds", None) or [], default=float)), backbone=list(getattr(g, "backbone_log", []) or []), far=json.loads(json.dumps(getattr(g, "far_log", None) or [], default=float)), big=json.loads(json.dumps(getattr(g, "big_log", None) or [], default=float)),
                eps=float(lik.eps) if not use_gl else None, ado_mean=float(lik.ado.mean()) if not use_gl else None, rho=float(getattr(lik, "rho", 0.0)), amp=float(getattr(lik, "amp", 0.0)),
                ado=[float(x) for x in lik.ado] if not use_gl else None, cells=list(ds["cell_names"]), n=n, m=m, use_gl=use_gl)


def resume_start(ckpt, log=None):
    """Continue a start from a PHYLO_CKPT checkpoint (same code version, same environment switches). Seconds count from the original start."""
    import pickle
    from .likenv import schedule_policy
    with open(ckpt, "rb") as f: c = pickle.load(f)
    g = c["g"]; g._set_engine_threads()
    if log is not None: print(f"  start {c['seed']}: resumed at step {c['step']} ({g.hist[-1][0]}) after {c['sec']:.0f}s", file=log, flush=True)
    return _play(g, schedule_policy(c["sched"]), c["obs"], time.time() - c["sec"], c["step"], c["seed"], c["use_gl"], log, {k: c[k] for k in ("sched", "method", "seed", "use_gl")}, c["n"], c["m"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--vcf", required=True); ap.add_argument("--method", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--outgroup", default=None); ap.add_argument("--out", required=True); ap.add_argument("--insertion", default="random"); ap.add_argument("--use_pl", action="store_true"); ap.add_argument("--price", type=float, default=None); ap.add_argument("--pool_dir", default=None); ap.add_argument("--start_id", type=int, default=0); ap.add_argument("--sites", default="all"); ap.add_argument("--samples", default="cells"); ap.add_argument("--genome_sites", type=float, default=None)
    ap.add_argument("--bootstrap_rep", type=int, default=None, help="run bootstrap replicate i instead of a start (needs --params)"); ap.add_argument("--params", default=None, help="report.json of the main run (fitted emission parameters)"); a = ap.parse_args()
    if a.bootstrap_rep is not None:
        from .bootstrap import run_replicate
        res = run_replicate(a.vcf, a.method, a.bootstrap_rep, a.threads, json.load(open(a.params)), outgroup=a.outgroup, use_pl=a.use_pl, price=a.price, log=sys.stderr, sites=a.sites, genome=a.genome_sites, samples=a.samples)
    else: res = run_start(a.vcf, a.method, a.seed, a.threads, outgroup=a.outgroup, insertion=a.insertion, log=sys.stderr, use_pl=a.use_pl, price=a.price, pool_dir=a.pool_dir, start_id=a.start_id, sites=a.sites, genome=a.genome_sites, samples=a.samples)
    json.dump(res, open(a.out, "w"))
