"""The likelihood game (env v3). The agent builds a tree for one dataset by choosing priced routines on the explicit likelihood:
add the next cell(s) (every edge scored, best few refined), re-optimise branch lengths, re-place the least confident cells,
try SPR moves on the weakest subtrees or on all of them, and stop. Reward at the end:
    (LL_final - LL_ref) / m * 100  -  beta * work / 100
with work in pruning-pass units (lik.work), LL_ref the log-likelihood of the TRUE tree with optimised lengths (a per-dataset
anchor; in simulation it is free), and beta sampled per episode and shown to the agent, so one policy covers the whole
accuracy-cost frontier. The reward is delivered per step (shaped=True, default): each step pays its own work cost at once and
receives the change in the accuracy term, which is 0 while the tree is incomplete; the sum over an episode equals the formula
above. RF to the truth is reported, never trained on."""
import os, sys
import numpy as np, time
from .lik import Lik, BLTree, edge_key, LikState, _CORE
from .likagent import insertion_order, replace_pass, best_spr, spr_candidates
from .baselines import call_genotypes, hamming_distances, ham_matrix, k_smallest_stable
from .propose import spr_features_batch, rep_features_batch, add_features, load_proposer, SubtreeIndex
from .tree import UTree, rf_distance
from .sim import simulate_dataset, ObsParams

ACTIONS = ["ADD_1", "ADD_4", "ADD_16", "ADD_L1", "ADD_L4", "ADD_L16", "OPT_BL", "REPLACE_K", "REPLACE_ALL", "SPR_K", "SPR_KW", "SPR_ALL", "SPR_FULL", "STOP", "MERGE", "REFIT", "HEAT", "BACKBONE"]   # SPR_K: small ranked slice per round; SPR_KW: wide slice (k_spr_wide / k_spr_frac); SPR_ALL: exhaustive radius-3 sweep (the convergence certificate)
# ADD_b: next b cells scored on every edge with one set of partials; ADD_Lb: scored only within radius 4 of the attachment points
# of the cell's 2 nearest placed cells (hard-call Hamming); SPR_K/SPR_ALL: radius 3 regrafts; SPR_FULL: every edge.
N_ACTIONS = len(ACTIONS); OBS_DIM = 28; A_IDX = {k: i for i, k in enumerate(ACTIONS)}
TEST_SEED = 5_000_000; TRAIN_SEED = 1_000_000


_MEMLOG = os.environ.get("PHYLO_MEMLOG", "") not in ("", "0")
_LEAN = os.environ.get("PHYLO_LEAN", "") not in ("", "0")       # full passes reuse the lazy state's arrays, a new state adopts the old one's (peak memory = steady memory)
_WARM = os.environ.get("PHYLO_WARM", "1") not in ("", "0")   # 0: forked workers meet the state as it is (the pre-warm-up behaviour, for the equivalence check)


def _memlog(tag):
    """PHYLO_MEMLOG=1: print this process's peak RSS since the last call (VmHWM, then reset through clear_refs) and its current RSS.
    Forked workers are not included (their private pages show in the job's cgroup peak)."""
    try:
        st = dict(l.split(":", 1) for l in open("/proc/self/status") if l.startswith(("VmHWM", "VmRSS")))
        print(f"MEM {tag} peak {int(st['VmHWM'].split()[0]) / 1048576:.2f} GB cur {int(st['VmRSS'].split()[0]) / 1048576:.2f} GB | {time.strftime('%H:%M:%S')} pid {os.getpid()}", file=sys.stderr, flush=True)
        open("/proc/self/clear_refs", "w").write("5")
    except Exception as e: print("MEM", tag, "unavailable", e, file=sys.stderr)


def make_dataset(n, seed, m_sites=10000, obs=None):
    rng = np.random.default_rng(seed); return simulate_dataset(n, m_sites, rng, obs=obs or ObsParams(cov_mean=10, ado_mean=0.2, seq_err=0.01))


def gl_distances(gl):
    """Cell-cell distance from genotype likelihoods: expected mismatch rate of the mutated/not state over sites both cells cover,
    with the posterior P(mutated) = softmax of the two-state log-likelihoods (a flat prior). Robust to ADO-induced hard-call errors."""
    L = np.asarray(gl, float); cov = (L != 0).any(-1); p = np.exp(L[..., 1] - np.logaddexp(L[..., 0], L[..., 1])); p = np.where(cov, p, 0.0); c = cov.astype(float)
    both = c @ c.T; mis = p @ (c - p * c).T + (c - p * c) @ p.T                       # sum over shared sites of p_i(1-p_j) + (1-p_i)p_j
    return np.where(both > 0, mis / np.maximum(both, 1), 1.0)


def _n_take(eg_sorted, tau, mass):
    """How many of the (descending) expected gains to evaluate: all above tau, or the smallest prefix holding `mass` of the total."""
    if mass is not None:
        pos = np.clip(eg_sorted, 0, None); c = np.cumsum(pos); tot = c[-1] if len(c) else 0.0
        return int(np.searchsorted(c, mass * tot) + 1) if tot > 0 else 0
    return int((eg_sorted > (tau if tau is not None else 0.0)).sum())


_BATCH = {}   # frozen tree / state / likelihood for forked SPR workers (inherited copy-on-write; set just before the pool forks)


def _batch_init():
    try:
        import numba; numba.set_num_threads(1)
    except Exception: pass
    try:
        from .lik import _CORE
        if _CORE is not None: _CORE.set_threads(1)                                   # a forked child has none of the parent's rayon pool threads: parallel kernels would deadlock
    except Exception: pass


def _spr_eval_chunk(chunk):
    """Score a chunk of SPR candidates (s, p, jump targets) against the frozen tree in _BATCH; returns the results and the work spent."""
    L = _BATCH["lik"]; bt = _BATCH["bt"]; st = _BATCH["state"]; w0 = L.work; out = []
    for s, p, targets in chunk:
        try: g, r, i, _ = best_spr(L, bt, s, p, cur_ll=_BATCH["cur_ll"], state=st, radius=_BATCH["radius"], targets=targets)
        except Exception: continue
        out.append((s, p, float(g), r, int(i)))
    return out, L.work - w0


def _add_eval_chunk(chunk):
    """Placement scores of a chunk of queued cells against the frozen tree in _BATCH (LikGame._add_score in the child)."""
    g = _BATCH["game"]; L = _BATCH["lik"]; w0 = L.work; out = []
    for x in chunk:
        try: r, ng, ne = g._add_score(x, _BATCH["state"], _BATCH["placed"], _BATCH["local"], _BATCH["radius"], _BATCH["k_near"])
        except Exception: continue
        out.append((x, r, ng, ne))
    return out, L.work - w0


def _rep_eval_chunk(chunk):
    """Re-placement scores of a chunk of (cell, parent) pairs against the frozen tree in _BATCH (LikGame._rep_targets in the child)."""
    g = _BATCH["game"]; L = _BATCH["lik"]; bt = _BATCH["bt"]; st = _BATCH["state"]; w0 = L.work; out = []
    for x, p in chunk:
        try: r = L.spr_local(bt, x, p, _BATCH["radius"], st, targets=g._rep_targets(x, p, _BATCH["placed"], _BATCH["k_near"]))
        except Exception: continue
        out.append((x, p, r))
    return out, L.work - w0


class _StateSides:
    """side_mask(s, p) from the lazy state's slot arrays (see LikState.side_mask); the state must be current."""
    def __init__(self, state, n): self.state = state; self.n = n; self._memo = {}
    def side_mask(self, s, p):
        """Memoised per instance: every caller makes a new instance after a move, and a batched sweep asks for each candidate's
        mask twice on the same tree (eligibility, then jump targets). Callers only read the mask."""
        m = self._memo.get((s, p))
        if m is None:
            if len(self._memo) >= 64: self._memo.clear()
            m = self._memo[(s, p)] = self.state.side_mask(s, p, self.n)
        return m


class _Clean(dict):
    """The clean set (edge -> True) with a per-node index, so 'clean edges with an endpoint in this node set' costs the answer
    instead of a scan of every clean edge per accepted move (an n-per-move term: 122 s of the 795 s at 50k cells, with the scan below)."""
    def __init__(self): super().__init__(); self.by_node = {}
    def __setitem__(self, e, v):
        if e not in self:
            for x in e: self.by_node.setdefault(x, set()).add(e)
        super().__setitem__(e, v)
    def pop(self, e, *d):
        if e in self:
            for x in e:
                b = self.by_node.get(x)
                if b is not None:
                    b.discard(e)
                    if not b: del self.by_node[x]
        return super().pop(e, *d)
    def __reduce__(self): return (self.__class__, (), None, None, iter(list(self.items())))   # rebuilt through __setitem__ (checkpoints)
    def touching(self, nodes):
        out = set()
        for x in nodes:
            b = self.by_node.get(x)
            if b: out |= b
        return out


class _JumpCells(dict):
    """edge -> the cells whose surroundings were its jump targets (array or None), with a per-cell index of the edges."""
    def __init__(self): super().__init__(); self.by_cell = {}
    def _unindex(self, e):
        near = super().get(e)
        if near is not None:
            for c in np.asarray(near).ravel().tolist():
                b = self.by_cell.get(c)
                if b is not None:
                    b.discard(e)
                    if not b: del self.by_cell[c]
    def __setitem__(self, e, near):
        if e in self: self._unindex(e)
        if near is not None:
            for c in np.asarray(near).ravel().tolist(): self.by_cell.setdefault(c, set()).add(e)
        super().__setitem__(e, near)                                                   # the stored value is the caller's object, unchanged
    def pop(self, e, *d):
        if e in self: self._unindex(e)
        return super().pop(e, *d)
    def __reduce__(self): return (self.__class__, (), None, None, iter(list(self.items())))
    def touching(self, cells):
        out = set()
        for c in cells:
            b = self.by_cell.get(c)
            if b: out |= b
        return out



def _tune_gc():
    """Python's cyclic garbage collector made the SPR phase 2.9x slower at 20,000 cells (31,341 -> 18,392 s game, identical trajectory)
    and was invisible below ~10k: every collection walks every tracked container, the tree's adjacency dicts and the clean / jump-target
    caches hold O(n) of them, and collections fire every few hundred allocations. Default: move everything built so far out of the
    collector's reach and collect generation 0 every 50,000 allocations. PHYLO_GC=off disables the cyclic collector during the
    search; PHYLO_GC=legacy leaves the interpreter defaults (the pre-4.1.1 behaviour)."""
    import gc
    mode = os.environ.get("PHYLO_GC", "freeze")
    if mode == "legacy": return
    gc.collect()
    if mode == "off": gc.disable()
    else: gc.freeze(); gc.set_threshold(int(os.environ.get("PHYLO_GC_T0", "50000")), 20, 20)

class LikGame:
    def __init__(self, n=32, beta_range=(1e-2, 1.0), k_replace=8, k_spr=8, seed=0, split="train", max_steps=None, ref="truth", shaped=True, proposer=None, log_spr=False, m_sites=10000, spr_radius=5, spr_jumps=4, fit_emissions=False, lik_kw=None, use_gl=False, sprk_patience=2, k_spr_frac=None, explore=0.0, sprk_tau=None, rep_proposer=None, rep_tau=None, k_rep_frac=None, log_rep=False, log_add=False, add_proposer=None, add_tau=None, pool=None, pool_seed0=7000, pool_size=200, force_add=None, add_mode="global", add_radius=4, sprk_mass=None, rep_mass=None, insertion="fps", dist="calls", spr_rank="proposer", rep_rank="proposer", k_spr_wide=None, lazy=True, add_knear=2, dirty=False, dirty_cert=True, refine_gate=None, pend_grid=Lik.PEND_GRID, self_move=False, coarse_fit=False, incremental=False, pool_scenario="base", pool_sites=None, index_sides=False, coarse_rounds=1, pool_dir=None, start_id=0, merge_max=2, merge_fork=True, merge_opt_rounds=2, merge_tol=0.5, merge_max_regions=None, refit_max=2, anneal_T=5.0, anneal_rounds=2, anneal_decay=0.5, heat_max=1, workers=0, builders=0, builder_clusters=0, builder_schedule="add4_rep_refit_sprc", builder_join="pairs", builder_rejoin=0, region_workers=0, region_cap=0, region_radius=0, region_rounds=4, region_replace=1, region_rep_cap=0, region_deep_radius=0, region_reloc=1, region_threads=1, region_seed_clean=0, region_cycles=1, region_opt_rounds=1, region_batch_spr=0, spr_batch_k=0, spr_batch_acc=1.0, spr_batch_rescore=1, engine_threads=0, focus_mode="info", focus_mix_thr=0.5, add_mult=1, batch_rescore=False, batch_R=2, backbone_max=0, backbone_cap=40, backbone_radius=10, backbone_rounds=8, backbone_units="consensus", backbone_polish=False, backbone_max_units=1024, backbone_polish_rounds=4, backbone_polish_caps=(40,), backbone_polish_radius=None, backbone_skeleton=True, backbone_cells_radius=0, backbone_cells_knear=3, backbone_cells_frac=1.0, backbone_iters=1, backbone_cells_rel=False, backbone_iter_min=0.01, cand_order="random", spr_stop_frac=0.0, dirty_radius=None, screen="off", screen_acc=0.2, backbone_cells_ball=0, backbone_switch=1000, backbone_probe=0.0, backbone_probe_min=0.02, sketch_frac=0.0, sketch_until="spr", sketch_replay="full", fit_site_frac=1.0, lazy_jumps=0, graft_core=0, graft_spr=True, graft_stages=(), sparse=False, sparse_T=300, sparse_T_frac=0.125, sparse_sample=1000, sparse_carrier="any", sparse_min_m=20000, sparse_max_frac=0.1, sparse_max_radius=6, init_eps=0.005, init_ado=0.1, build_fit=True, topdown_frac=0.0, topdown_radius=20, resweep_max=3, focus_thr=None, focus_polish=True, far_sweeps=0, far_nc=4, far_tol=0.5, far_at="end", rep_max=2, far_par=0, big_at="", big_T=50, big_D=30, big_tol=0.5, big_rounds=3, big_par=0, rep_lead=0):
        self._init_kwargs = {k: v for k, v in locals().items() if k != "self"}   # for forks (a second build of the same game)
        self.backbone_units = backbone_units; self.backbone_polish = backbone_polish; self.backbone_max_units = backbone_max_units; self.backbone_polish_rounds = backbone_polish_rounds; self.backbone_polish_caps = tuple(backbone_polish_caps); self.backbone_polish_radius = backbone_polish_radius; self.backbone_skeleton = backbone_skeleton; self.backbone_cells_radius = backbone_cells_radius; self.backbone_cells_knear = backbone_cells_knear; self.backbone_cells_frac = backbone_cells_frac; self.backbone_iters = backbone_iters; self.backbone_cells_rel = backbone_cells_rel; self.backbone_iter_min = backbone_iter_min; self.cand_order = cand_order; self.spr_stop_frac = spr_stop_frac; self.dirty_radius = dirty_radius; self.screen = screen; self.screen_acc = screen_acc; self.backbone_cells_ball = backbone_cells_ball; self.backbone_switch = backbone_switch; self.backbone_probe = backbone_probe; self.backbone_probe_min = backbone_probe_min; self.sketch_frac = sketch_frac; self.sketch_until = sketch_until; self.sketch_replay = sketch_replay; self.sketched = False; self._fit_site_frac = fit_site_frac; self.lazy_jumps = lazy_jumps; self.graft_core = graft_core; self.graft_spr = graft_spr if isinstance(graft_spr, str) else ("full" if graft_spr else "none"); self.graft_rest = None; self.grafted = None; self.graft_stages = tuple(graft_stages); self.sparse = bool(sparse); self.sparse_T = int(sparse_T); self.sparse_T_frac = float(sparse_T_frac); self.sparse_max_frac = float(sparse_max_frac); self.sparse_max_radius = int(sparse_max_radius); self.sparse_sample = int(sparse_sample); self.sparse_carrier = sparse_carrier; self.sparse_min_m = int(sparse_min_m); self.sparse_stats = dict(cands=0, dense=0, frac_sum=0.0, sec_index=0.0); self._sparse_rng = np.random.default_rng(seed + 977); self.rep_rounds = []; self.coarse_rounds = coarse_rounds; self.pool_dir = pool_dir; self.start_id = start_id; self.merge_max = merge_max; self.merge_fork = merge_fork; self.merge_opt_rounds = merge_opt_rounds; self.merge_tol = merge_tol; self.merge_max_regions = merge_max_regions; self.refit_max = refit_max; self.anneal_T = anneal_T; self.anneal_rounds = anneal_rounds; self.anneal_decay = anneal_decay; self.heat_max = heat_max; self.workers = int(workers or 0); self.region_workers = int(region_workers or 0); self.builders = int(builders or 0); self.builder_clusters = int(builder_clusters or 0); self.builder_schedule = builder_schedule; self.builder_join = builder_join; self.builder_rejoin = int(builder_rejoin); self.build_log = []; self.region_cap = [int(x) for x in str(region_cap).split(':')] if isinstance(region_cap, str) and ':' in str(region_cap) else int(region_cap or 0); self.region_radius = int(region_radius or 0); self.region_rounds = int(region_rounds); self.region_replace = int(region_replace); self.region_rep_cap = int(region_rep_cap or 0); self.region_deep_radius = int(region_deep_radius or 0); self.region_reloc = int(region_reloc); self.region_threads = int(region_threads); self.region_seed_clean = int(region_seed_clean); self.region_cycles = int(region_cycles or 1); self.region_opt_rounds = int(region_opt_rounds); self.region_batch_spr = int(region_batch_spr); self.spr_batch_k = int(spr_batch_k or 0); self.spr_batch_acc = float(spr_batch_acc); self.spr_batch_rescore = int(spr_batch_rescore); self.engine_threads = int(engine_threads or 0); self.region_deep = set(); self.region_log = []; self.add_mult = int(add_mult or 1); self.batch_rescore = batch_rescore; self.batch_R = int(batch_R); self.backbone_max = backbone_max; self.backbone_cap = backbone_cap; self.backbone_radius = backbone_radius; self.backbone_rounds = backbone_rounds
        self.big_at = tuple(x for x in str(big_at or "").split(",") if x); self.big_T = int(big_T); self.big_D = int(big_D); self.big_tol = float(big_tol); self.big_rounds = int(big_rounds); self.big_par = int(big_par or 0); self.big_log = []; self.big_done = set()   # big-subtree stage (bigspr.py), opt-in: positions among build / end, after the far sweep of that position
        self.far_sweeps = int(far_sweeps or 0); self.far_nc = int(far_nc); self.far_tol = float(far_tol); self.far_log = []; self.far_at = tuple(str(far_at).split(",")); self.far_done = set(); self.rep_max = rep_max; self.rep_lead = int(rep_lead or 0); self.far_par = far_par   # far_at: sweep positions among build / backbone / end; rep_max: re-placement rounds per cycle, a number or a list [first cycle, later cycles]   # far sweep before STOP (farsweep.py); off in every pinned method
        self.init_eps = init_eps; self.init_ado = init_ado; self.build_fit = build_fit; self.topdown_frac = topdown_frac; self.topdown_radius = topdown_radius; self.resweep_max = resweep_max   # portfolio members: wrong-model start, top-down build, persistent re-sweeps
        self.focus_thr = focus_thr; self.focus_mode = focus_mode; self.focus_mix_thr = float(focus_mix_thr); self.focus_pi = None; self.focus_polish = focus_polish; self.focused = False; self.n_focus = 0; self.lik_full = None; self.focus_mask = None
        self.add_knear = add_knear; self.lazy = lazy; self.dirty = dirty; self.dirty_cert = dirty_cert; self.refine_gate = refine_gate; self.pend_grid = pend_grid; self.self_move = self_move; self.coarse_fit = coarse_fit; self.incremental = incremental; self.pool_scenario = pool_scenario; self.pool_sites = pool_sites; self.index_sides = index_sides; self.pending_moves = []; self.need_full = True; self.feat_cache = {}; self.clean = _Clean(); self.jump_cells = _JumpCells(); self._last_near = None; self.k_spr_wide = k_spr_wide; self.spr_rank = spr_rank; self.rep_rank = rep_rank; self.dist = dist; self.insertion = insertion; self.sprk_mass = sprk_mass; self.rep_mass = rep_mass; self.add_mode = add_mode; self.add_radius = add_radius; self.pool = pool; self.pool_size = pool_size; self.pool_seed0 = pool_seed0; self.force_add = force_add; self._pool_cache = {}; self.log_add = [] if log_add else None; self.add_proposer = load_proposer(add_proposer) if isinstance(add_proposer, str) else add_proposer; self.add_tau = add_tau; self.explore = explore; self.sprk_tau = sprk_tau; self.rep_proposer = load_proposer(rep_proposer) if isinstance(rep_proposer, str) else rep_proposer; self.rep_tau = rep_tau; self.k_rep_frac = k_rep_frac; self.log_rep = [] if log_rep else None; self.n = n; self.m_sites = m_sites; self.fit_emissions = fit_emissions; self.lik_kw = lik_kw or {}; self.spr_radius = spr_radius; self.spr_jumps = spr_jumps; self.beta_range = beta_range; self.k_replace = k_replace; self.k_spr = k_spr; self.rng = np.random.default_rng(seed); self.use_gl = use_gl; self.sprk_patience = sprk_patience; self.k_spr_frac = k_spr_frac
        self.split = split; self.max_steps = max_steps or (4 * n); self.ref = ref; self.ds_counter = 0; self.shaped = shaped
        self.proposer = load_proposer(proposer) if isinstance(proposer, str) else proposer; self.log_spr = [] if log_spr else None

    def phi(self): return 0.0 if self.queue else (self.ll - self.ll_ref) / self.lik.m * 100

    # ------------------------------------------------------------------ episode
    def reset(self, ds_idx=None, beta=None, ds=None):
        if ds is None:
            if ds_idx is None: ds_idx = self.ds_counter; self.ds_counter += 1
            if self.pool: ds = self._pool_ds(ds_idx)
            else: seed = (TEST_SEED if self.split == "test" else TRAIN_SEED) + ds_idx; ds = make_dataset(self.n, seed, self.m_sites)
        self.ds = ds; self.truth = UTree.from_rooted(ds["tree"]) if "tree" in ds else None; self.m = ds["ref"].shape[1]   # real data: no truth
        # realistic mode: the error model starts from generic guesses and is fitted on the agent's own tree (see _refit)
        self.lik = Lik(ds["ref"], ds["alt"], eps=self.init_eps, ado=self.init_ado, **self.lik_kw) if self.fit_emissions else Lik(ds["ref"], ds["alt"], **self.lik_kw)
        self.lik.refine_gate = self.refine_gate
        self.lik.pend_grid = self.pend_grid
        if self.use_gl: self.lik.set_gl(ds["gl"])                                   # external genotype likelihoods as emissions (no fitting)
        if self.truth is not None: self.truth_bt = BLTree.from_sim(ds["tree"]); self.ll_ref = self._lik_opt(self.truth_bt, rounds=20)
        else: self.truth_bt = None; self.ll_ref = 0.0
        self.ll_truth = self.ll_ref; self.lik.work = 0.0; self.fitted = False; self.n_merge = 0; self.n_refit = 0; self.n_backbone = 0; self.backbone_from = {}; self.backbone_log = []; self.merged_from = {}; self.n_fork = 0; self.merge_log = []; self.n_resync = 0; self.focused = False; self.n_focus = 0; self.lik_full = None; self.focus_mask = None; self.temp = 0.0; self.anneal_left = 0; self.n_heat = 0; self.best_ll = -np.inf; self.best_bt = None
        self.sketched = False
        if self.sketch_frac and 0 < self.sketch_frac < 1: self._sketch(ds)
        self.beta = float(np.exp(self.rng.uniform(*np.log(self.beta_range)))) if beta is None else float(beta)
        self._ds = ds; self._sparse_csr = None; self.cov_frac = ((ds["ref"] + ds["alt"]) > 0).mean(1); self.ham = gl_distances(ds["gl"]) if (self.use_gl and "gl" in ds) else (gl_distances(self.lik.LE) if self.dist == "post" else ((__import__("phylograft.quartet", fromlist=["emb_matrix"]).emb_matrix(os.environ["PHYLO_EMB"]) if os.environ.get("PHYLO_EMB") else __import__("phylograft.quartet", fromlist=["emb_from_reads"]).emb_from_reads(ds["ref"], ds["alt"], d=int(os.environ.get("PHYLO_EMB_D", "256")), seed=int(os.environ.get("PHYLO_EMB_SEED", "0")))) if self.dist == "emb" else ham_matrix(call_genotypes(ds["ref"], ds["alt"]))))
        if hasattr(self.ham, "build_topk") and hasattr(self.ham, "Z") and os.environ.get("PHYLO_NN_K", "64") != "0": self.ham.build_topk(threads=max(1, int(self.region_workers or 0), int(self.builders or 0), int(self.engine_threads or 0)))   # neighbour lists once, before any fork (workers share them)
        self._will_build = bool(self.builders > 1 and self.n >= 32 * self.builders and not (self.graft_core and 3 < self.graft_core < self.n))
        # the parallel build never reads the parent's insertion order (each builder orders its own cluster), and the farthest-point traversal is
        # n Hamming rows = quadratic in cells (50k x 3k: 560 s of serial prefix before the builders fork); PHYLO_BUILD_ORDER=1 computes it anyway
        self.order = list(range(self.n)) if (self._will_build and os.environ.get("PHYLO_BUILD_ORDER", "0") != "1") else insertion_order(ds, self.insertion, rng=self.rng); self.queue = list(self.order); self.conf = {}; self.gain = {}
        a, b, c = [self.queue.pop(0) for _ in range(3)]; t = UTree(); t._next = 2 * self.n; w = t._next; t._next += 1
        for x in (a, b, c): t._add_edge(x, w)
        self.bt = BLTree(t, {edge_key(x, w): 0.03 for x in (a, b, c)}); self.conf.update({a: 1.0, b: 1.0, c: 1.0})
        self.graft_rest = None
        if self.graft_core and 3 < self.graft_core < self.n:                         # GRAFT mode: the full search runs on a core of the first graft_core cells of the insertion order (fps spans the tree early); the rest is grafted on afterwards (local placement + backbone repair)
            k = self.graft_core - 3; self.graft_rest = self.queue[k:]; self.queue = self.queue[:k]
        self.state = self.lik.state(self.bt) if self.lazy else None; self.ll = self.lik.root_ll(self.state) if self.lazy else self.lik.loglik(self.bt); self.steps = 0; self.t0 = time.time(); self.last = dict(action=-1, dll=0.0, work=0.0, moves=0, conf_mean=1.0, conf_min=1.0)
        self.big_log = []; self.big_done = set(); self.far_log = []; self.far_done = set(); self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.since_improve = 0; self.n_opt = 0; self.n_rep = 0; self.n_spr = 0; self.n_global = 0; self.n_repk = 0; self.n_sprk = 0; self.n_expand = 0; self.last_take = 0.0; self.last_mass = 0.0; self.spr_rounds = []; self.hist = []; self.moves_hist = []
        self._set_engine_threads()
        if self._will_build and not self.graft_rest:   # BUILDERS (prototype): clusters built in parallel, joined by ML placement; the queue is then empty
            from .builders import build_parallel
            _tb = time.time(); _w = self.lik.work; _l0 = self.ll; r = build_parallel(self, self.builders, self.builder_clusters, self.builder_schedule); self.build_log.append(r)
            self.hist.append(("BUILD_W", round(self.ll - _l0, 2), round(self.lik.work - _w, 1), round(time.time() - _tb, 2))); self.moves_hist.append(self.n)
            if self.fit_emissions and self.build_fit and not self.fitted: self._refit(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}
            if self.builder_rejoin and getattr(self, "_build_groups", None):                # opt-in: move whole cluster blocks of the joined tree to their best edge anywhere (the join fixed each pair in its first round)
                if self.pool_dir: self._publish()
                self._block_rejoin(self.builder_rejoin)
            if self.pool_dir: self._publish()
        _tune_gc()                                                                      # the search allocates millions of small objects; see _tune_gc
        return self.obs()

    # dist="post": cell distances = expected mismatch under the emission posteriors (initial eps/ADO; a later refit does not change the heuristics)
    def _pool_ds(self, ds_idx):
        """CellCoal dataset ds_idx of the pool directory (work_<i>/cellcoal/results, simulated on first use), cached."""
        from . import cellcoal
        i = int(ds_idx) % self.pool_size
        if i not in self._pool_cache:
            d = f"{self.pool}/work_{i}/cellcoal"
            if not os.path.exists(f"{d}/results/vcf"): cellcoal.simulate(self.n, self.pool_seed0 + i, d, scenario=self.pool_scenario, sites=self.pool_sites)
            if len(self._pool_cache) > 400: self._pool_cache.clear()
            self._pool_cache[i] = cellcoal.load(f"{d}/results", variant_only=self.pool_scenario in cellcoal.PAPER or str(self.pool_scenario).startswith("paper:"))
        return self._pool_cache[i]

    def _sparse_init(self):
        """Per-cell carrier-site lists for the sparse walk (sites with alt reads / calls per cell) and the always-active set."""
        if getattr(self, "_sparse_csr", None) is not None: return
        ds = self._ds; alt = np.asarray(ds["alt"]); ref = np.asarray(ds["ref"])
        car = (alt >= 1) if self.sparse_carrier == "any" else ((alt >= 2) & (alt >= 0.2 * np.maximum(ref + alt, 1)))
        self._sparse_csr = [np.flatnonzero(car[i]).astype(np.int64) for i in range(car.shape[0])]
        k = car.sum(0); self._sparse_always = np.flatnonzero(k > self.sparse_T).astype(np.int64)
        self._sparse_m = car.shape[1]; self._sparse_mask = np.zeros(car.shape[1], bool)

    def _leaves_capped(self, start, away, cap):
        """Leaves of the component containing `start` when edge (start, away) is cut, or None once more than `cap` are seen."""
        t = self.bt.t; seen = {away}; st = [start]; out = []
        while st:
            y = st.pop()
            if y in seen: continue
            seen.add(y)
            if y < self.n: 
                out.append(y)
                if len(out) > cap: return None
            st.extend(t.adj[y])
        return out

    def _sparse_for(self, s, p, radius, targets=None):
        """(sites, n_active, weight) for scoring the regraft of the subtree on s's side of (s, p) within `radius` (+ jump targets),
        or None when the walk should run dense: active = sites carried by a cell of the pruned subtree or of any SMALL block
        (<= sparse_T leaves) hanging off the search region, plus sites with > sparse_T carriers; the rest is represented by
        a random sample of sparse_sample sites with weight (#inactive / sample)."""
        if not self.sparse or self.lik.m < self.sparse_min_m or self.lik.unseen is not None: return None   # the sampled walk has no slot for the weighted last site
        if radius > self.sparse_max_radius: self.sparse_stats["dense"] += 1; return None          # wide regions (backbone relocation balls): gathers + generic kernels cost more than the dense split path saves
        import time as _t; t0 = _t.time(); self._sparse_init(); T = max(8, min(self.sparse_T, int(self.sparse_T_frac * self.n))); t = self.bt.t; cells = []
        S = self._leaves_capped(s, p, T)
        if S is None: self.sparse_stats["dense"] += 1; return None
        cells.extend(S)
        depth = {p: 0}; st = [p]; cut = []
        while st:
            u = st.pop()
            for v in t.adj[u]:
                if v == s or v in depth: continue
                if depth[u] + 1 > radius: cut.append((u, v)); continue
                depth[v] = depth[u] + 1; st.append(v)
        cells.extend(u for u in depth if u < self.n and u != p)
        for u, v in cut:
            if v < self.n: cells.append(v); continue
            B = self._leaves_capped(v, u, T)
            if B is not None: cells.extend(B)
        for (u, v) in (targets or ()):
            for x, y in ((u, v), (v, u)):
                if x < self.n: cells.append(x); continue
                B = self._leaves_capped(x, y, T)
                if B is not None: cells.extend(B)
        csr = self._sparse_csr; m = self._sparse_m; mask = self._sparse_mask; mask[:] = False; mask[self._sparse_always] = True
        for c in set(cells): mask[csr[c]] = True                                           # bitmap union (np.unique over the concatenated lists cost ~70 ms per candidate)
        act = np.flatnonzero(mask); n_in = m - len(act); k = min(self.sparse_sample, n_in)
        if len(act) > self.sparse_max_frac * m: self.sparse_stats["dense"] += 1; self.sparse_stats["sec_index"] += _t.time() - t0; return None   # large active set: the dense walk is as fast and exact
        if k > 0:
            inact = np.flatnonzero(~mask); samp = np.sort(inact[self._sparse_rng.choice(n_in, k, replace=False)]); w = n_in / k
        else: samp = np.zeros(0, np.int64); w = 0.0
        st_ = self.sparse_stats; st_["cands"] += 1; st_["frac_sum"] += len(act) / m; st_["sec_index"] += _t.time() - t0
        return (np.concatenate([act, samp]).astype(np.int64), int(len(act)), float(w))

    def _ll_after(self, r, i, g):
        """Log-lik after accepting edge i of result r: exact total when dense; current + estimated gain when sparse."""
        return self.ll + g if r.get("sparse") else float(r["best_ll"][i])

    def _sparse_resync(self):
        if self.sparse and self.lazy: self.ll = self.lik.root_ll(self._state())

    def _near(self, rows, valid_cells, k):
        """The k cells among valid_cells nearest (Hamming, min over `rows`) in stable (distance, index) order: the dense matrix
        when it exists, else the row provider's top-K lists with an exact fallback to full rows."""
        H = self.ham; valid_cells = np.asarray(valid_cells); k = min(int(k), len(valid_cells))
        if k <= 0: return valid_cells[:0]
        if hasattr(H, "near_k"):
            vm = np.zeros(self.n, bool); vm[valid_cells] = True; r = H.near_k(rows, vm, k)
            if r is not None: return r.astype(valid_cells.dtype)
        d = H[rows[0], valid_cells] if len(rows) == 1 else H[np.ix_(rows, valid_cells)].min(0)
        return valid_cells[k_smallest_stable(d, k)]

    def _placed(self):
        """np.array(self.bt.t.leaves()) cached on (tree object, node count, next node id): leaves() sorts every node, an n^2 term
        when called per build step at 100k cells. Any insertion bumps the tree's next id and any removal changes the node count."""
        t = self.bt.t; key = (id(t), len(t.adj), getattr(t, "_next", None)); c = getattr(self, "_placed_cache", None)
        if c is None or c[0] != key: self._placed_cache = (key, np.array(t.leaves()))
        return self._placed_cache[1]

    def _scratch(self):
        """PHYLO_LEAN=1: the full passes of the block (branch-length rounds, emission fit) are computed in the lazy state's own
        partial arrays instead of a second and a third copy. The block must not query the state; on exit the state is fully
        invalid with its leaf rows restored, so it is recomputed lazily exactly as after rebuild(all=True)."""
        import contextlib
        @contextlib.contextmanager
        def cm():
            st = getattr(self, "state", None); L = self.lik
            if not (_LEAN and self.lazy and st is not None and st.lik is L and L.scratch is None): yield; return
            L.scratch = (st.P, st.ls, st.U, st.lu)
            try: yield
            finally: L.scratch = None; st.set_leaves(); self.need_full = True
        return cm()

    def _lik_opt(self, bt, rounds=5):
        with self._scratch(): return self.lik.optimize(bt, rounds=rounds)

    def _bufs(self):
        """PHYLO_LEAN=1: the game state's arrays, for a region stage that derives its own state of the same engine. The caller
        must replace or fully invalidate the game state afterwards."""
        st = getattr(self, "state", None)
        return (st.P, st.ls, st.U, st.lu) if (_LEAN and self.lazy and st is not None and st.lik is self.lik) else None

    def _new_state(self, lik=None):
        """A fresh lazy state of the current tree. PHYLO_LEAN=1: it adopts the retired state's arrays (same engine), or the retired
        state is released first (other engine), so two sets of partials are never alive together."""
        lik = self.lik if lik is None else lik; old = getattr(self, "state", None)
        if not _LEAN or old is None: return lik.state(self.bt)
        bufs = (old.P, old.ls, old.U, old.lu) if old.lik is lik else None; self.state = None; del old
        return lik.state(self.bt, bufs=bufs)

    def _state(self):
        """Current partials: the persistent lazy state (synced to the tree) or a fresh full pass."""
        if self.lazy:
            if self.incremental and not self.need_full: self.state.rebuild(self.bt, moves=self.pending_moves) if self.pending_moves else None
            else: self.state.rebuild(self.bt)
            self.pending_moves = []; self.need_full = False; return self.state
        return self.lik.partials(self.bt)

    def _far(self, log=None, pos="end"):
        """Far sweep stage (farsweep.py): up to far_sweeps whole-tree screens, each followed by exact scoring of the screened edges,
        then three length rounds. Runs once, before STOP."""
        import time as _t
        from .farsweep import far_sweep
        t0 = _t.time(); w0 = self.lik.work; ll0 = self.ll; self.far_done.add(pos)
        for _ in range(self.far_sweeps):
            r = far_sweep(self, nc=self.far_nc, tol=self.far_tol, log=log, par=int(self.far_par or 0)); self.far_log.append(dict(r, pos=pos, moves=len(r["moves"]), gain=round(r["ll1"] - r["ll0"], 2), over2=int(sum(g > 2 for _, g, _, _ in r["moves"]))))
            if not r["moves"]: break
        self.need_full = True; float(self._lik_opt(self.bt, rounds=3))
        self.need_full = True; self.pending_moves = []; self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.ll = self._ll_now()
        self.hist.append(("FAR", round(self.ll - ll0, 2), round(self.lik.work - w0, 1), round(_t.time() - t0, 2))); self.moves_hist.append(0)

    def _big(self, log=None, pos="end"):
        """Big-subtree stage (bigspr.py): long-range moves of subtrees of at least big_T cells along the skeleton, then three length rounds. Runs once per position."""
        import time as _t
        from .bigspr import big_stage
        t0 = _t.time(); w0 = self.lik.work; ll0 = self.ll; self.big_done.add(pos)
        r = big_stage(self, T=self.big_T, D=self.big_D, tol=self.big_tol, rounds=self.big_rounds, log=log, par=self.big_par); self.big_log.append(dict(r, pos=pos, n_moves=len(r["moves"]), gain=round(r["ll1"] - r["ll0"], 2)))
        if r["moves"]: self.need_full = True; float(self._lik_opt(self.bt, rounds=3))
        self.need_full = True; self.pending_moves = []; self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.ll = self._ll_now()
        self.hist.append(("BIG", round(self.ll - ll0, 2), round(self.lik.work - w0, 1), round(_t.time() - t0, 2))); self.moves_hist.append(0)

    def _ll_now(self):
        return self.lik.root_ll(self._state()) if self.lazy else self.lik.loglik(self.bt)

    def legal(self):
        done_adding = not self.queue; L = np.ones(N_ACTIONS, bool)
        L[A_IDX["MERGE"]] = done_adding and self.n_merge < self.merge_max and len(self.bt.t.leaves()) >= 8 and (self.merge_fork or bool(self._donors(peek=True)))
        L[A_IDX["REFIT"]] = done_adding and self.fit_emissions and not self.use_gl and self.n_refit < self.refit_max
        L[A_IDX["HEAT"]] = done_adding and self.n_heat < self.heat_max and len(self.bt.t.leaves()) >= 8
        L[A_IDX["BACKBONE"]] = done_adding and self.n_backbone < self.backbone_max and len(self.bt.t.leaves()) >= 8 and (self.backbone_units in ("own", "auto") or self.merge_fork or bool(self._donors(peek=True)))
        if done_adding: L[0:6] = False
        else:
            L[A_IDX["STOP"]] = False
            if self.force_add: L[:] = False; L[A_IDX[self.force_add]] = True; return L
        if len(self.bt.t.leaves()) < 6: L[A_IDX["REPLACE_K"]:A_IDX["STOP"]] = False
        return L

    def obs(self):
        n_pl = len(self.bt.t.leaves()); confs = np.array([self.conf[x] for x in self.bt.t.leaves()]); L = self.last
        o = np.zeros(OBS_DIM, np.float32)
        # scale-free: work and last work per cell (a policy keyed on absolute work stops right after building at large n)
        o[0] = n_pl / self.n; o[1] = len(self.queue) / self.n; o[2] = np.log(self.n) / 7; o[3] = (np.log10(self.beta) if self.beta > 0 else -3.0) / 3; o[4] = np.log1p(self.lik.work / self.n) / 4
        o[5] = self.ll / (self.lik.m * max(n_pl, 1)) * 10; o[6] = np.clip(L["dll"] / max(L["work"], 1e-3) / 10, -5, 5); o[7] = np.log1p(10 * L["work"] / self.n) / 5
        o[8] = L["moves"] / 10; o[9] = L["conf_mean"]; o[10] = L["conf_min"]; o[11] = (confs < 0.9).mean(); o[12] = (confs < 0.6).mean(); o[13] = confs.mean()
        o[14] = min(self.since_improve, 10) / 10; o[15] = min(self.n_opt, 10) / 10; o[16] = min(self.n_rep, 10) / 10; o[17] = min(self.n_spr, 10) / 10
        o[18] = float(not self.queue); o[19] = self.steps / self.max_steps
        if L["action"] >= 0: o[20 + min(L["action"] // 3, 3)] = 1.0       # coarse one-hot of the last action family (add / add-local / opt+replace / spr+stop)
        o[24] = self.last_take; o[25] = np.log1p(self.last_mass) / 5; o[26] = min(self.n_repk, 10) / 10; o[27] = min(self.n_sprk, 10) / 10   # learned sub-policies: share evaluated last time, their predicted gain mass, counts
        return o

    # ------------------------------------------------------------------ routines
    def _add(self, b, local=False, radius=None, k_near=None):
        """Place up to b queued cells with ONE set of partials (they do not see each other). Cells are inserted most-confident
        first; a cell whose preferred edges are already taken by batch-mates (next-best edge > 3 log-lik units worse) is put back
        at the front of the queue for the next batch, so batching trades work for accuracy without piling relatives onto one edge."""
        radius = self.add_radius if radius is None else radius; k_near = self.add_knear if k_near is None else k_near; state = self._state(); cells = [self.queue.pop(0) for _ in range(min(b * self.add_mult, len(self.queue)))]; placed = self._placed(); A = state[0]
        def kids(x):
            near = self._near([x], placed, k_near); starts = [next(iter(self.bt.t.adj[int(c)])) for c in near]
            ks = self.lik.local_kids(self.bt, state, starts, radius); dist = self.bt.t.dists_from_set(starts); bd = np.array([dist.get(A.inv[int(k)], radius) >= radius for k in ks]); return ks, bd
        cascade = self.add_proposer is not None or self.log_add is not None; res = {}; n_global = 0; local = local or self.add_mode != "global"
        if self.workers > 1 and not cascade and len(cells) >= 2 * self.workers:   # batch placement: the cells scored in forked workers against the frozen partials
            for x, r, ng, ne in self._batch_map(_add_eval_chunk, list(cells), state, placed=placed, local=local, radius=radius, k_near=k_near): res[x] = r; n_global += ng; self.n_expand += ne
        for x in cells:
            if x in res: continue
            if not cascade: res[x], ng, ne = self._add_score(x, state, placed, local, radius, k_near); n_global += ng; self.n_expand += ne; continue
            if local or cascade:
                ks, bd = kids(x); r_loc = self.lik.place_leaf(self.bt, x, state=state, refine_top=3, kids=ks); f = add_features(x, self.ham, placed, self.cov_frac, self.n, r_loc, bd)
                if self.log_add is not None:                                    # log both answers; the pinned (global) one is used
                    r_glob = self.lik.place_leaf(self.bt, x, state=state, refine_top=3); gl = float(r_glob["best_ll"].max() - r_loc["best_ll"].max()); self.log_add.append((f, gl, len(placed))); res[x] = r_glob; n_global += 1
                else:                                                            # learned cascade: pay for the global scan only when the expected gain over the local answer exceeds add_tau
                    if self.add_proposer.score(f[None])[0] > self.add_tau: res[x] = self.lik.place_leaf(self.bt, x, state=state, refine_top=3); n_global += 1   # add_tau = P(global scan finds a better edge)
                    else: res[x] = r_loc
            else: res[x] = self.lik.place_leaf(self.bt, x, state=state, refine_top=3); n_global += 1
        self.n_global += n_global
        cells.sort(key=lambda x: -res[x]["probs"].max()); taken = set(); confs = []; back = []
        for x in cells:
            r = res[x]; order = np.argsort(-r["best_ll"]); i = int(order[0]); ok = None
            for j in order[:4]:
                if edge_key(*r["edges"][j]) not in taken and r["best_ll"][j] >= r["best_ll"][i] - 3.0: ok = int(j); break
            if ok is None: back.append(x); continue
            u, v = r["edges"][ok]; taken.add(edge_key(u, v)); Lik.apply_insert(self.bt, x, r, ok); self.pending_moves.append(("add", x, next(iter(self.bt.t.adj[x])), u, v)); self.conf[x] = float(r["probs"][ok]); confs.append(self.conf[x])
        self.queue = back + self.queue; self.ll = self._ll_now()
        return dict(moves=len(confs), conf_mean=float(np.mean(confs)) if confs else 0.0, conf_min=float(np.min(confs)) if confs else 0.0, deferred=len(back))

    def _add_score(self, x, state, placed, local, radius, k_near):
        """Placement scores of queued cell x on the frozen partials: global scan, or local (radius around the attachment points of
        its k_near Hamming-nearest placed cells), or expand (local, re-searched with a larger radius while the best edge sits on
        the region boundary). Returns (result, n_global, n_expand); pure in the tree, so it runs in forked workers too."""
        if not local: return self.lik.place_leaf(self.bt, x, state=state, refine_top=3), 1, 0
        A = state[0]
        def kids(starts, rad):
            ks = self.lik.local_kids(self.bt, state, starts, rad); dist = self.bt.t.dists_from_set(starts); return ks, np.array([dist.get(A.inv[int(k)], rad) >= rad for k in ks])
        near = self._near([x], placed, k_near); starts = [next(iter(self.bt.t.adj[int(c)])) for c in near]
        ks, bd = kids(starts, radius); r_loc = self.lik.place_leaf(self.bt, x, state=state, refine_top=3, kids=ks); ne = 0
        if self.add_mode == "expand":
            rad = radius
            for _ in range(4):
                i = int(r_loc["best_ll"].argmax())
                if not bd[i]: break
                rad += 2; ks, bd = kids(list(r_loc["edges"][i]), rad); r_loc = self.lik.place_leaf(self.bt, x, state=state, refine_top=3, kids=ks); ne += 1
        return r_loc, 0, ne

    def _batch_map(self, fn, jobs, state, **extra):
        """Score `jobs` with `fn` in forked workers against the frozen tree (copy-on-write partials; the children fill the lazy
        partials they need and drop them; numba single-threaded in the children). The children's likelihood work is charged."""
        import multiprocessing as mp
        W = max(1, min(self.workers, len(jobs)))
        if W > 1 and _WARM and hasattr(state, "warm"): state.warm(up=None if 20 * len(jobs) >= state.n_live else [])   # down partials once here instead of once per worker (copy-on-write); the up pass too when the jobs cover a good part of the tree
        _BATCH.update(game=self, lik=self.lik, bt=self.bt, state=state, cur_ll=self.ll, radius=self.spr_radius); _BATCH.update(extra)
        nchunk = W * 4; chunks = [c for c in (jobs[i::nchunk] for i in range(nchunk)) if c]
        try:
            with mp.get_context("fork").Pool(W, initializer=_batch_init) as pool: res = pool.map(fn, chunks)
        finally: _BATCH.clear()
        out = []
        for o, w in res: out += o; self.lik.work += w
        return out

    def _opt(self):
        self.ll = self._lik_opt(self.bt, rounds=2); self.n_opt += 1; self.need_full = True
        if self.lazy: self.state.rebuild(self.bt, all=True)
        return dict(moves=0)

    def _replace(self, k=None, radius=2, k_near=3, tol=0.3, cells=None):
        """Re-place cells (all, or the k least confident): each is pruned and scored within `radius` of its current position
        plus "jumps" to the edges around its k_near Hamming-nearest placed cells, with incremental partials (no full passes)."""
        leaves = self.bt.t.leaves(); placed = np.array(leaves); F = None
        if (self.rep_proposer is not None and k is not None) or self.log_rep is not None: F = rep_features_batch(self.bt, leaves, self.conf, self.ham, placed, self.cov_frac, self.gain, rnd=self.n_rep)
        if cells is not None: cells = [x for x in cells if x in self.bt.t.adj]; cells = cells if self.cand_order != "dfs" else sorted(cells, key=self._tree_order().get); k = len(cells)
        elif k is None: cells = leaves if self.cand_order != "dfs" else sorted(leaves, key=self._tree_order().get)
        elif self.rep_rank == "random" and self.rep_proposer is not None:                    # control: random cells, as many as the learned policy would pick
            eg = self.rep_proposer.expected_gain(F); n_take = max(1, min(k, _n_take(np.sort(eg)[::-1], self.rep_tau if self.rep_mass is None else None, self.rep_mass)))
            cells = [leaves[int(i)] for i in self.rng.choice(len(leaves), n_take, replace=False)]; self.last_take = n_take / max(1, len(leaves)); self.n_repk += 1
        elif self.rep_proposer is not None:                                     # learned re-placement policy: cells in expected-gain order while E[gain] > rep_tau (k caps it)
            eg = self.rep_proposer.expected_gain(F); order = np.argsort(-eg); n_take = _n_take(eg[order], self.rep_tau if self.rep_mass is None else None, self.rep_mass); chosen = [int(i) for i in order[:max(1, min(k, n_take))]]
            self.last_take = len(chosen) / max(1, len(leaves)); self.last_mass = float(np.clip(eg, 0, None).sum()); self.n_repk += 1
            if self.explore > 0:
                rest = np.setdiff1d(np.arange(len(leaves)), chosen); n_x = int(round(self.explore * len(rest)))
                if n_x: chosen += [int(i) for i in self.rng.choice(rest, n_x, replace=False)]
            cells = [leaves[i] for i in chosen]
        else: cells = sorted(leaves, key=lambda x: self.conf[x])[:k]
        fmap = dict(zip(leaves, F)) if F is not None else None; state = self._state(); mv = 0; w0 = self.lik.work; ll0 = self.ll; e0 = getattr(state, "ensure_work", 0.0); v0 = getattr(self.lik, "n_visit", 0); s0 = getattr(self.lik, "n_scored", 0)
        if self.workers > 1 and k is None and F is None and len(cells) >= 2 * self.workers: return self._replace_batch(cells, placed, radius, k_near, tol, state)
        if k is None and F is None and self._screen_on(self.rep_rounds[-1]["moves"] / max(1, self.rep_rounds[-1]["cells"]) if self.rep_rounds else 1.0): return self._replace_screen(cells, placed, radius, k_near, tol, state, w0, ll0, e0, v0, s0)
        for x in cells:
            p = next(iter(self.bt.t.adj[x])); targets = self._rep_targets(x, p, placed, k_near)
            if self.lazy_jumps: targets = self._lazy_targets(x, p, targets, state, self.lazy_jumps)
            r = self.lik.spr_local(self.bt, x, p, radius, state, targets=targets, sites=self._sparse_for(x, p, radius, targets)); i = int(r["best_ll"].argmax()); g = float(r["best_ll"][i] - (r["best_ll"][0] if r.get("sparse") else self.ll))
            if self.log_rep is not None: self.log_rep.append((fmap[x], g, self.n_rep))
            self.gain[x] = g
            if g > tol: ab_ = [y for y in self.bt.t.adj[p] if y != x]; uv_ = list(r["edges"][i]); Lik.apply_spr(self.bt, x, p, r, i); self.pending_moves.append(("spr", x, p, ab_[0], ab_[1], uv_[0], uv_[1])); self.ll = self._ll_after(r, i, g); mv += 1; state = self._state(); self.conf[x] = float(r["probs"][i]); self.tried_spr = set()
            else: self.conf[x] = max(self.conf[x], float(r["probs"][r["cur_idx"]]))
        self._sparse_resync(); self.n_rep += 1; self.rep_rounds.append(dict(cells=len(cells), moves=mv, gain=self.ll - ll0, work=self.lik.work - w0, work_ensure=getattr(self._state(), "ensure_work", 0.0) - e0, visits=getattr(self.lik, "n_visit", 0) - v0, scored=getattr(self.lik, "n_scored", 0) - s0)); return dict(moves=mv)

    def _replace_screen(self, cells, placed, radius, k_near, tol, state, w0, ll0, e0, v0, s0):
        """Re-placement in screen-then-verify mode (see _screen_on)."""
        mv = 0; prom = []
        for x in cells:
            p = next(iter(self.bt.t.adj[x])); r = self.lik.spr_local(self.bt, x, p, radius, state, targets=self._rep_targets(x, p, placed, k_near)); i = int(r["best_ll"].argmax()); g = float(r["best_ll"][i] - self.ll); self.gain[x] = g
            if g > tol: prom.append((g, x))
            else: self.conf[x] = max(self.conf[x], float(r["probs"][r["cur_idx"]]))
        prom.sort(key=lambda t: -t[0]); n_prom = len(prom)
        for g0, x in prom:
            p = next(iter(self.bt.t.adj[x])); r = self.lik.spr_local(self.bt, x, p, radius, state, targets=self._rep_targets(x, p, placed, k_near)); i = int(r["best_ll"].argmax()); g = float(r["best_ll"][i] - self.ll); self.gain[x] = g
            if g > tol: ab_ = [y for y in self.bt.t.adj[p] if y != x]; uv_ = list(r["edges"][i]); Lik.apply_spr(self.bt, x, p, r, i); self.pending_moves.append(("spr", x, p, ab_[0], ab_[1], uv_[0], uv_[1])); self.ll = self._ll_after(r, i, g); mv += 1; state = self._state(); self.conf[x] = float(r["probs"][i]); self.tried_spr = set()
            else: self.conf[x] = max(self.conf[x], float(r["probs"][r["cur_idx"]]))
        self._sparse_resync(); self.n_rep += 1; self.rep_rounds.append(dict(cells=len(cells), moves=mv, gain=self.ll - ll0, work=self.lik.work - w0, screened=True, promising=n_prom, work_ensure=getattr(self._state(), "ensure_work", 0.0) - e0, visits=getattr(self.lik, "n_visit", 0) - v0, scored=getattr(self.lik, "n_scored", 0) - s0)); return dict(moves=mv)

    def _ball_radius(self, target, r_max=15, sample=64):
        """Largest radius whose mean leaf-centred ball (nodes within r edges) stays below `target` nodes: a relocation pass then
        costs about the same per cell at any n."""
        adj = self.bt.t.adj; leaves = [v for v in adj if len(adj[v]) == 1]; rng = np.random.default_rng(len(leaves)); pick = rng.choice(leaves, min(sample, len(leaves)), replace=False)
        counts = np.zeros(r_max + 1)
        for x in pick:
            seen = {x: 0}; dq = [x]
            while dq:
                v = dq.pop(0)
                if seen[v] >= r_max: continue
                for w in adj[v]:
                    if w not in seen: seen[w] = seen[v] + 1; dq.append(w)
            for d in seen.values(): counts[d:] += 1
        mean = counts / len(pick); ok = [r for r in range(3, r_max + 1) if mean[r] <= target]
        return max(ok) if ok else 3

    def _tree_order(self):
        """node -> position in a depth-first traversal of the current tree (from an internal node)."""
        adj = self.bt.t.adj; root = next(v for v in adj if len(adj[v]) > 1); pos = {}; stack = [(root, None)]
        while stack:
            v, p = stack.pop(); pos[v] = len(pos)
            for w in adj[v]:
                if w != p: stack.append((w, v))
        return pos

    def _rep_targets(self, x, p, placed, k_near):
        """Jump targets for re-placing leaf x (parent p): the edges around the attachment points of its k_near Hamming-nearest placed cells."""
        others = placed[placed != x]; near = self._near([x], others, k_near); targets = set()
        for c in near:
            q = next(iter(self.bt.t.adj[int(c)])); targets |= {edge_key(q, w) for w in self.bt.t.adj[q]}
        return targets - ({edge_key(x, p)} | {edge_key(p, w) for w in self.bt.t.adj[p]})

    def _replace_batch(self, cells, placed, radius, k_near, tol, state):
        """REPLACE_ALL with the cells scored in parallel against the frozen tree, then moved greedily in gain order; a cell whose
        move lies within spr_radius+1 of a move already taken is left for the next round (stale score)."""
        results = self._batch_map(_rep_eval_chunk, [(x, next(iter(self.bt.t.adj[x]))) for x in cells], state, placed=placed, radius=radius, k_near=k_near)
        scored = []
        for x, p, r in results:
            i = int(r["best_ll"].argmax()); scored.append((float(r["best_ll"][i] - self.ll), x, p, r, i))
        scored.sort(key=lambda t: -t[0]); R = self.batch_R; touched = set(); mv = 0; deferred = 0
        for g, x, p, r, i in scored:
            self.gain[x] = g
            if g <= tol: self.conf[x] = max(self.conf[x], float(r["probs"][r["cur_idx"]])); continue
            if p not in self.bt.t.adj or x not in self.bt.t.adj[p]: continue
            ab = [y for y in self.bt.t.adj[p] if y != x]; u, v = r["edges"][i]
            if any(y in touched for y in (x, p, u, v, ab[0], ab[1])): deferred += 1; continue
            Lik.apply_spr(self.bt, x, p, r, i); self.pending_moves.append(("spr", x, p, ab[0], ab[1], u, v)); mv += 1; self.conf[x] = float(r["probs"][i]); touched |= self._ball([p, x] + ab + [u, v], R)
        if mv: self.tried_spr = set()
        self.ll = self._ll_now(); self.n_rep += 1; return dict(moves=mv, deferred=deferred)

    def _lazy_targets(self, s, p, targets, state, keep):
        """Lazy-SPR prefilter of far jump targets (RAxML style): score every target by attaching the pruned subtree's partial
        to the target edge with the tree's UNADJUSTED partials (the subtree still counted at its old place: no path transport,
        one placement evaluation per target), keep the `keep` best; only those are visited exactly by the walk."""
        if not targets or keep <= 0 or len(targets) <= keep or not isinstance(state, LikState): return targets
        A = state.A; idx = A.idx; kids = []; tl = []
        for (u, v) in targets:
            if u not in idx or v not in idx: continue
            iu, iv = idx[u], idx[v]; c = iu if A.par[iu] == iv else iv if A.par[iv] == iu else None
            if c is not None: kids.append(c); tl.append((u, v))
        if len(kids) <= keep: return targets
        unit, lunit = self.lik.dpart(state, p, s)                                    # the pruned subtree's own partial (local, kept current)
        raw = state.tuple()                                                            # far partials as stored, stale or not: no recomputation for the screen (the kept target is transported and ensured exactly by the walk)
        with np.errstate(all="ignore"): r = self.lik.place_all(self.bt, np.ascontiguousarray(unit), lunit, pend=np.asarray(self.pend_grid or (0.01, 0.1), float), state=raw, kids=np.asarray(kids, np.int64))
        sc = np.where(np.isfinite(r["best_ll"]), r["best_ll"], -np.inf)
        return {tl[int(i)] for i in np.argsort(-sc)[:keep]}

    def _jump_targets(self, s, p, k_near, index=None, placed=None):
        """Far regraft candidates for the subtree on s's side of (s,p): the edges around the k_near placed cells outside the
        subtree that are Hamming-nearest to any of its leaves (capped at 8 leaves sampled from the subtree)."""
        if index is not None: inL = index.side_mask(s, p); L = np.flatnonzero(inL)            # kept as an array: half the candidates of a sweep have the large side here, and a list of n cells per candidate was 7.5 ms at 100k
        else: L = self.bt.t.leaves_side(p, s); inL = np.zeros(self.n, bool); inL[L] = True
        placed = self._placed() if placed is None else placed; others = placed[~inL[placed]]
        self._last_near = None
        if len(others) == 0 or k_near == 0: return None
        Ls = [int(x) for x in L] if len(L) <= 8 else [int(L[i]) for i in self.rng.choice(len(L), 8, replace=False)]; near = self._near(Ls, others, k_near)   # choice(len) draws the same indices from the same stream as choice(list)
        self._last_near = near; targets = set()
        for c in near:
            q = next(iter(self.bt.t.adj[int(c)])); targets |= {edge_key(q, w) for w in self.bt.t.adj[q]}
        return targets - {edge_key(p, w) for w in self.bt.t.adj[p]} or None

    def _spr(self, k=None, radius=None, tol=0.3):
        """SPR over candidate subtrees: all of them (k=None, random order) or the k most promising untried ones, ranked by the
        learned proposer if present, else by shortest edge. Each subtree is scored within `radius` of its prune point plus
        "jumps" to the edges around its Hamming-nearest cells. Logs (features, gain) when log_spr is on."""
        radius = self.spr_radius if radius is None else radius; cands = spr_candidates(self.bt); placed = self._placed()
        if k is not None:
            cands = [c for c in cands if edge_key(*c) not in self.clean] if self.dirty else [c for c in cands if c not in self.tried_spr]   # dirty mode: the clean set is the exact 'tried, no gain, still valid' record (tried_spr resets on every move)
            if self.spr_rank == "random" and cands:                                      # control: a random subset of the same size the learned ranking would evaluate
                F = self._features(cands, placed) if (self.proposer is not None and (self.sprk_tau is not None or self.sprk_mass is not None)) else None
                n_take = k if F is None else max(1, min(k, _n_take(np.sort(self.proposer.expected_gain(F))[::-1], self.sprk_tau, self.sprk_mass)))
                self.last_take = n_take / max(1, len(cands)); cands = [cands[int(i)] for i in self.rng.choice(len(cands), min(n_take, len(cands)), replace=False)]
            elif self.proposer is not None and cands:
                F = self._features(cands, placed)   # (own traversal; the sweep index below is built after ranking)
                if self.sprk_tau is not None or self.sprk_mass is not None:     # budget rule: evaluate in expected-gain order while E[gain] > tau, or until a fraction `mass` of the predicted gain is covered (scale-free in LL units); k caps it
                    eg = self.proposer.expected_gain(F); order = np.argsort(-eg); n_take = _n_take(eg[order], self.sprk_tau, self.sprk_mass); chosen = [int(i) for i in order[:max(1, min(k, n_take))]]
                    self.last_take = len(chosen) / max(1, len(cands)); self.last_mass = float(np.clip(eg, 0, None).sum()); self.n_sprk += 1
                else: pr = self.proposer.score(F); chosen = [int(i) for i in np.argsort(-pr)[:k]]
                if self.explore > 0:                                            # off-policy exploration: a random share of the rest, so the logs keep labelling what the policy would skip
                    rest = np.setdiff1d(np.arange(len(cands)), chosen); n_x = int(round(self.explore * len(rest)))
                    if n_x: chosen += [int(i) for i in self.rng.choice(rest, n_x, replace=False)]
                cands = [cands[i] for i in chosen]
            else: cands.sort(key=lambda sp: self.bt.length(*sp)); cands = cands[:k]
        elif self.cand_order == "dfs": pos = self._tree_order(); cands.sort(key=lambda sp: (pos[sp[1]], pos[sp[0]]))   # tree order: consecutive candidates share their lazy-recompute chains
        else: self.rng.shuffle(cands)
        state = self._state(); mv = 0; ev = 0; w0 = self.lik.work; ll0 = self.ll; Fmap = None; e0 = getattr(state, "ensure_work", 0.0); v0 = getattr(self.lik, "n_visit", 0); s0 = getattr(self.lik, "n_scored", 0)            # logged features: batch over the remaining candidates, redone after a move
        skipped = 0
        if self.dirty and k is None:                                                 # dirty-set SPR: subtrees scored without gain stay clean until the tree changes within their reach
            full = cands
            if getattr(self, "_cert_cands", None) is not None: cands = self._cert_cands; self._cert_cands = None   # certificate: the clean subtrees only (the dirty ones were just scored)
            else: self._skipped_cands = [c for c in full if edge_key(*c) in self.clean]; cands = [c for c in full if edge_key(*c) not in self.clean]; skipped = len(self._skipped_cands)
        index = _StateSides(state, self.n) if (self.incremental and self.lazy and isinstance(state, LikState) and not self.index_sides) else SubtreeIndex(self.bt, self.n)   # leaf masks per directed edge: on demand from the slot arrays (O(|subtree|)) or one index per sweep (O(n^2) per rebuild)
        if self.workers > 1 and k is None and not getattr(self, "_certifying", False) and self.log_spr is None and len(cands) >= 2 * self.workers: return self._spr_batch(cands, radius, tol, state, placed, index, skipped, w0, ll0)
        if k is None and self.log_spr is None and self.temp <= 0 and self._screen_on(self.spr_rounds[-1]["moves"] / max(1, self.spr_rounds[-1]["evals"]) if self.spr_rounds else 1.0): return self._spr_screen(cands, radius, tol, state, placed, index, skipped, w0, ll0, e0, v0, s0)
        prev_acc = (self.spr_rounds[-1]["moves"] / max(1, self.spr_rounds[-1]["evals"])) if (self.spr_rounds and self.spr_rounds[-1].get("evals")) else 1.0   # batching pays when moves are rare: a batch whose earlier move touched a later candidate wastes that candidate's walk
        if self.spr_batch_k > 1 and k is None and prev_acc <= self.spr_batch_acc and self.log_spr is None and self.temp <= 0 and _CORE is not None and isinstance(state, LikState) and self._sparse_csr is None: return self._spr_batched(cands, radius, tol, state, placed, index, skipped, w0, ll0, e0, v0, s0)
        for ci, (s, p) in enumerate(cands):
            if p not in self.bt.t.adj or s not in self.bt.t.adj[p] or self.bt.t.is_leaf(p): continue
            n_side = len(placed) - int(index.side_mask(s, p).sum())                   # leaves on p's side = the tree left after pruning s's side (must keep >= 3)
            if n_side < 3: continue
            if self.log_spr is not None and Fmap is None:
                rest = [c for c in cands[ci:] if c[1] in self.bt.t.adj and c[0] in self.bt.t.adj[c[1]]]; Fmap = dict(zip(rest, self._features(rest, placed)))
            f = Fmap[(s, p)] if Fmap is not None else None
            tg = self._jump_targets(s, p, self.spr_jumps, index=index, placed=placed)
            if self.lazy_jumps: tg = self._lazy_targets(s, p, tg, state, self.lazy_jumps)
            rad = self.region_deep_radius if (self.region_deep and p in self.region_deep) else radius
            g, r, i, _ = best_spr(self.lik, self.bt, s, p, cur_ll=self.ll, state=state, radius=rad, targets=tg, sites=self._sparse_for(s, p, rad, tg)); self.tried_spr.add((s, p)); ev += 1
            if f is not None: self.log_spr.append((f, g, self.n_spr, n_side))
            if (g > tol or self._anneal_accept(g, tol)) and (i != 0 or self.refine_gate is None or self.self_move):   # with the gate a move must go to another edge; annealed rounds also take downhill moves
                ab = [v for v in self.bt.t.adj[p] if v != s]; uv = list(r["edges"][i]); Lik.apply_spr(self.bt, s, p, r, i); self.pending_moves.append(("spr", s, p, ab[0], ab[1], uv[0], uv[1])); mv += 1; self.ll = self._ll_after(r, i, g); state = self._state(); self.tried_spr = set(); placed = self._placed(); Fmap = None; index = _StateSides(state, self.n) if isinstance(index, _StateSides) else SubtreeIndex(self.bt, self.n)
                if self.dirty and set(uv) != set(ab): self._dirty_after([p, s] + ab + uv)                 # a self-move (same edge, new lengths) leaves the clean set and feature cache alone
            elif self.dirty: self.clean[edge_key(s, p)] = True; self.jump_cells[edge_key(s, p)] = self._last_near
        if self.dirty and self.dirty_cert and k is None and mv == 0 and skipped and not getattr(self, '_certifying', False):   # nothing dirty gained: certify with one full pass before the round can count as converged (dirty_cert=False: converge on the dirty set alone, RAxML-style epsilon stop)
            self._cert_cands = self._skipped_cands; self._certifying = True
            try: out = self._spr(None, radius=radius, tol=tol)
            finally: self._certifying = False
            self.spr_rounds[-1]["certificate"] = True; self.spr_rounds[-1]["skipped"] = skipped; self.spr_rounds[-1]["evals"] += ev; self.spr_rounds[-1]["work"] += 0; return dict(moves=out["moves"], evals=out["evals"] + ev)
        self._sparse_resync(); self.n_spr += 1; self.region_deep = set(); self.spr_rounds.append(dict(evals=ev, moves=mv, gain=self.ll - ll0, work=self.lik.work - w0, skipped=skipped, work_ensure=getattr(self._state(), "ensure_work", 0.0) - e0, visits=getattr(self.lik, "n_visit", 0) - v0, scored=getattr(self.lik, "n_scored", 0) - s0)); return dict(moves=mv, evals=ev)


    def _ball(self, nodes, R):
        """Tree nodes within R edges of `nodes` (current tree)."""
        adj = self.bt.t.adj; seen = {x for x in nodes if x in adj}; frontier = list(seen)
        for _ in range(R):
            nxt = []
            for x in frontier:
                for y in adj[x]:
                    if y not in seen: seen.add(y); nxt.append(y)
            frontier = nxt
        return seen

    def _spr_batched(self, cands, radius, tol, state, placed, index, skipped, w0, ll0, e0, v0, s0):
        """The sweep with candidates scored K at a time in the engine (plan + ensure serially, walks in parallel on the frozen
        state): results are taken in candidate order; a candidate whose neighbourhood was changed by a move accepted earlier in
        the same batch is re-scored exactly before its decision. Same acceptance rule and bookkeeping as the serial loop."""
        K = self.spr_batch_k; mv = 0; ev = 0; i0 = 0; cands = list(cands); R = self.dirty_radius or (self.spr_radius + 1)
        while i0 < len(cands):
            chunk = []
            while i0 < len(cands) and len(chunk) < K:
                s, p = cands[i0]; i0 += 1
                if p not in self.bt.t.adj or s not in self.bt.t.adj[p] or self.bt.t.is_leaf(p): continue
                if len(placed) - int(index.side_mask(s, p).sum()) < 3: continue
                chunk.append((s, p))
            if not chunk: continue
            tgs = []; nears = []
            for s, p in chunk:
                tg = self._jump_targets(s, p, self.spr_jumps, index=index, placed=placed); nears.append(self._last_near)
                if self.lazy_jumps: tg = self._lazy_targets(s, p, tg, state, self.lazy_jumps)
                tgs.append(tg)
            res = self.lik.spr_local_batch(self.bt, chunk, radius, state, tgs); touched = set(); ll_chunk0 = self.ll
            for (s, p), tg, near, r in zip(chunk, tgs, nears, res):
                if p not in self.bt.t.adj or s not in self.bt.t.adj[p] or self.bt.t.is_leaf(p): continue
                ab = [v for v in self.bt.t.adj[p] if v != s]; self._last_near = near
                if touched and any(x in touched for x in [s, p] + ab):                      # the tree changed within reach since the batch was scored
                    if not self.spr_batch_rescore: continue                                    # leave it dirty for the next round
                    g, r, i, _ = best_spr(self.lik, self.bt, s, p, cur_ll=self.ll, state=state, radius=radius, targets=tg); ev += 1; exact = True   # or re-score exactly on the live state
                else:
                    i = int(r["best_ll"].argmax()); g = float(r["best_ll"][i] - ll_chunk0); ev += 1; exact = False
                    if touched and g > tol and any(x in touched for x in r["edges"][i]):   # the winning target edge (a jump target can be anywhere in the tree) lies where a move accepted earlier in this batch changed the tree: the edge may be gone (dry 50k: KeyError in regraft) and its score is stale
                        self.n_batch_stale = getattr(self, "n_batch_stale", 0) + 1
                        if not self.spr_batch_rescore: continue
                        g, r, i, _ = best_spr(self.lik, self.bt, s, p, cur_ll=self.ll, state=state, radius=radius, targets=tg); exact = True
                self.tried_spr.add((s, p))
                if g > tol and (i != 0 or self.refine_gate is None or self.self_move):
                    uv = list(r["edges"][i]); Lik.apply_spr(self.bt, s, p, r, i); self.pending_moves.append(("spr", s, p, ab[0], ab[1], uv[0], uv[1])); mv += 1
                    self.ll = self._ll_after(r, i, g) if exact else self.ll + g; state = self._state(); self.tried_spr = set(); placed = self._placed(); index = _StateSides(state, self.n) if isinstance(index, _StateSides) else SubtreeIndex(self.bt, self.n)
                    if self.dirty and set(uv) != set(ab): self._dirty_after([p, s] + ab + uv)
                    touched |= self._ball([p, s] + ab + uv, R)
                elif self.dirty: self.clean[edge_key(s, p)] = True; self.jump_cells[edge_key(s, p)] = near
            if touched: self.ll = self._ll_now()                                                 # exact total after a batch with moves (estimated gains were added for the non-rescored ones)
        if self.dirty and self.dirty_cert and mv == 0 and skipped and not getattr(self, '_certifying', False):
            self._cert_cands = self._skipped_cands; self._certifying = True
            try: out = self._spr(None, radius=radius, tol=tol)
            finally: self._certifying = False
            self.spr_rounds[-1]["certificate"] = True; self.spr_rounds[-1]["skipped"] = skipped; self.spr_rounds[-1]["evals"] += ev; return dict(moves=out["moves"], evals=out["evals"] + ev)
        self._sparse_resync(); self.n_spr += 1; self.region_deep = set(); self.spr_rounds.append(dict(evals=ev, moves=mv, gain=self.ll - ll0, work=self.lik.work - w0, skipped=skipped, batched=K, stale_target=int(getattr(self, "n_batch_stale", 0)), work_ensure=getattr(self._state(), "ensure_work", 0.0) - e0, visits=getattr(self.lik, "n_visit", 0) - v0, scored=getattr(self.lik, "n_scored", 0) - s0)); return dict(moves=mv, evals=ev)

    def _screen_on(self, prev_acceptance):
        """Screen-then-verify mode: score every candidate on the frozen state first (no moves, so no lazy recomputation), then
        re-score and apply only the promising ones in gain order. 'auto' = only when the previous round accepted < screen_acc."""
        return self.screen == "on" or (self.screen == "auto" and prev_acceptance < self.screen_acc)

    def _spr_screen(self, cands, radius, tol, state, placed, index, skipped, w0, ll0, e0, v0, s0):
        mv = 0; ev = 0; prom = []
        for (s, p) in cands:                                                          # phase 1: frozen-state screen
            if p not in self.bt.t.adj or s not in self.bt.t.adj[p] or self.bt.t.is_leaf(p): continue
            if len(placed) - int(index.side_mask(s, p).sum()) < 3: continue
            tg = self._jump_targets(s, p, self.spr_jumps, index=index, placed=placed); g, r, i, _ = best_spr(self.lik, self.bt, s, p, cur_ll=self.ll, state=state, radius=radius, targets=tg, sites=self._sparse_for(s, p, radius, tg)); ev += 1
            if g > tol and (i != 0 or self.refine_gate is None or self.self_move): prom.append((g, s, p))
            elif self.dirty: self.clean[edge_key(s, p)] = True; self.jump_cells[edge_key(s, p)] = self._last_near
        prom.sort(key=lambda x: -x[0]); n_prom = len(prom)
        for g0, s, p in prom:                                                          # phase 2: exact re-score on the current tree, apply if still a gain
            if p not in self.bt.t.adj or s not in self.bt.t.adj[p] or self.bt.t.is_leaf(p): continue
            if len(placed) - int(index.side_mask(s, p).sum()) < 3: continue
            tg = self._jump_targets(s, p, self.spr_jumps, index=index, placed=placed); g, r, i, _ = best_spr(self.lik, self.bt, s, p, cur_ll=self.ll, state=state, radius=radius, targets=tg, sites=self._sparse_for(s, p, radius, tg)); ev += 1
            if g > tol and (i != 0 or self.refine_gate is None or self.self_move):
                ab = [v for v in self.bt.t.adj[p] if v != s]; uv = list(r["edges"][i]); Lik.apply_spr(self.bt, s, p, r, i); self.pending_moves.append(("spr", s, p, ab[0], ab[1], uv[0], uv[1])); mv += 1; self.ll = self._ll_after(r, i, g); state = self._state(); self.tried_spr = set(); placed = self._placed(); index = _StateSides(state, self.n) if isinstance(index, _StateSides) else SubtreeIndex(self.bt, self.n)
                if self.dirty and set(uv) != set(ab): self._dirty_after([p, s] + ab + uv)
            elif self.dirty: self.clean[edge_key(s, p)] = True; self.jump_cells[edge_key(s, p)] = self._last_near
        self._sparse_resync(); self.n_spr += 1; self.spr_rounds.append(dict(evals=ev, moves=mv, gain=self.ll - ll0, work=self.lik.work - w0, skipped=skipped, screened=True, promising=n_prom, work_ensure=getattr(self._state(), "ensure_work", 0.0) - e0, visits=getattr(self.lik, "n_visit", 0) - v0, scored=getattr(self.lik, "n_scored", 0) - s0)); return dict(moves=mv, evals=ev)

    def _spr_batch(self, cands, radius, tol, state, placed, index, skipped, w0, ll0):
        """One SPR sweep scored in parallel: every candidate subtree is scored against the frozen tree in forked workers, then
        the moves are taken greedily in gain order. A candidate within spr_radius+1 of a move already taken is deferred (its
        score is stale; it stays dirty and is scored again next round); the others are applied on their frozen-tree score
        (disjoint balls: exact up to the weak coupling through the outer partials), and the sweep's true gain is the exact
        likelihood afterwards, logged next to the estimate. batch_rescore=True re-scores every accepted move on the live tree
        first (exact, but sequential)."""
        jobs = []; near = {}
        for (s, p) in cands:
            if p not in self.bt.t.adj or s not in self.bt.t.adj[p] or self.bt.t.is_leaf(p): continue
            if len(placed) - int(index.side_mask(s, p).sum()) < 3: continue
            jobs.append((s, p, self._jump_targets(s, p, self.spr_jumps, index=index, placed=placed))); near[edge_key(s, p)] = self._last_near
        if isinstance(state, LikState): state.ensure_down(state.A.root)
        results = self._batch_map(_spr_eval_chunk, jobs, state, radius=radius) if jobs else []
        results.sort(key=lambda x: -x[2]); R = self.dirty_radius or (self.spr_radius + 1); touched = set(); mv = 0; deferred = 0; est = 0.0; nogain = []; ev = len(results); near_mv = set()
        for s, p, g, r, i in results:
            e = edge_key(s, p)
            if g <= tol: nogain.append((s, p, e)); continue
            if i == 0 and self.refine_gate is not None and not self.self_move: continue
            if p not in self.bt.t.adj or s not in self.bt.t.adj[p] or self.bt.t.is_leaf(p): continue
            ab = [x for x in self.bt.t.adj[p] if x != s]; u, v = r["edges"][i]
            if any(x in near_mv for x in (s, p, u, v, ab[0], ab[1])): deferred += 1; continue                  # within batch_R of a move taken: stale score, next round
            if self.batch_rescore and mv > 0:                                                               # exact gain on the live tree
                g, r, i, _ = best_spr(self.lik, self.bt, s, p, cur_ll=self.ll, state=state, radius=radius, targets=self._jump_targets(s, p, self.spr_jumps, index=index, placed=placed)); ev += 1
                if g <= tol or (i == 0 and self.refine_gate is not None and not self.self_move): nogain.append((s, p, e)); continue
                u, v = r["edges"][i]
            Lik.apply_spr(self.bt, s, p, r, i); self.pending_moves.append(("spr", s, p, ab[0], ab[1], u, v)); mv += 1; est += g
            if self.batch_rescore: self.ll = float(r["best_ll"][i]); state = self._state(); placed = np.array(self.bt.t.leaves()); index = _StateSides(state, self.n) if isinstance(index, _StateSides) else SubtreeIndex(self.bt, self.n)
            if self.dirty and {u, v} != set(ab): self._dirty_after([p, s] + ab + [u, v])
            touched |= self._ball([p, s] + ab + [u, v], R); near_mv |= self._ball([p, s] + ab + [u, v], self.batch_R)
        if mv: self.tried_spr = set()
        self.ll = self._ll_now()
        if self.dirty:
            for s, p, e in nogain:
                if s not in touched and p not in touched: self.clean[e] = True; self.jump_cells[e] = near.get(e)
        self._sparse_resync(); self.n_spr += 1; self.spr_rounds.append(dict(evals=ev, moves=mv, gain=self.ll - ll0, gain_est=est, work=self.lik.work - w0, skipped=skipped, deferred=deferred, batch=True)); return dict(moves=mv, evals=ev)

    def _features(self, cands, placed):
        """Proposer features of the candidates; in dirty mode cached per edge and invalidated with the clean set (a ranked round
        then recomputes features only for candidates a move touched, instead of for every not-yet-clean candidate)."""
        if not self.dirty: return spr_features_batch(self.bt, cands, self.conf, self.ham, placed, rnd=self.n_spr)
        miss = [c for c in cands if edge_key(*c) not in self.feat_cache]
        if miss:
            F = spr_features_batch(self.bt, miss, self.conf, self.ham, placed, rnd=self.n_spr)
            for c, row in zip(miss, F): self.feat_cache[edge_key(*c)] = row
        return np.array([self.feat_cache[edge_key(*c)] for c in cands])

    def _dirty_after(self, nodes):
        """After a move touching `nodes`: every clean subtree whose prune point lies within spr_radius+1 of them, or whose
        jump-target cells sit in that region, is scored again."""
        adj = self.bt.t.adj; R = self.dirty_radius or (self.spr_radius + 1); seen = {x for x in nodes if x in adj}; frontier = list(seen)   # dirty_radius: how far from a move the clean marks are dropped (default spr_radius + 1)
        for _ in range(R):
            nxt = []
            for x in frontier:
                for y in adj[x]:
                    if y not in seen: seen.add(y); nxt.append(y)
            frontier = nxt
        if not self.clean and not self.feat_cache: return
        leaves = [x for x in seen if x < self.n]                                      # cells are the leaf ids
        if not isinstance(self.clean, _Clean) or not isinstance(self.jump_cells, _JumpCells):   # plain dicts from a checkpoint written before the indexes existed
            c = _Clean(); j = _JumpCells()
            for e, v in self.clean.items(): c[e] = v
            for e, v in self.jump_cells.items(): j[e] = v
            self.clean = c; self.jump_cells = j
        drop = self.clean.touching(seen)                                              # was: a scan of every clean edge per accepted move
        if leaves: drop |= {e for e in self.jump_cells.touching(leaves) if e in self.clean}   # was: one mask lookup per clean edge per accepted move
        for e in drop: self.clean.pop(e, None); self.jump_cells.pop(e, None)
        for e in [e for e in self.feat_cache if e[0] in seen or e[1] in seen]: self.feat_cache.pop(e, None)

    # ------------------------------------------------------------------ step
    def _block_rejoin(self, rounds=2, tol=0.3):
        """Block re-join after the parallel build. The hierarchical join pairs clusters greedily by embedding centroid and
        fixes each pair in one tree; a block of whole clusters that belongs next to another block can later be moved neither by
        the radius-limited SPR nor by its jump targets (edges next to the block's nearest cells, not the root edge of the
        other block). Here every edge that cuts no cluster and has whole clusters on both sides (a "block edge") is a unit:
        the subtree on either side is scored against every edge of the rest of the tree in one walk (spr_local with an
        unbounded radius, about one full pass per block edge for both directions together) and moved when the exact
        likelihood gain clears `tol`. Greedy, largest blocks first, block edges recomputed after every round. Logged as
        the history entry REJOIN and in build_log."""
        import time as _t
        from .builders import block_edges
        t0 = _t.time(); w0 = self.lik.work; self.ll = self._ll_now(); ll0 = self.ll; lab = np.full(self.n, -1, np.int64); log = []
        for k, g in enumerate(self._build_groups): lab[np.asarray(g, int)] = k
        K = len(self._build_groups); BIG = 4 * self.n + 8
        for rd in range(int(rounds)):
            units = block_edges(self.bt, lab, self.n, K); mv = 0; ev = 0; gain = 0.0; moved = []
            for (s, p, ns) in units:
                for (x, y, nx) in ((s, p, ns), (p, s, self.n - ns)):                        # both directions: the block as the moved subtree, then the rest moved onto the block's edges
                    adj = self.bt.t.adj
                    if y not in adj or x not in adj[y] or self.bt.t.is_leaf(y) or self.n - nx < 3 or nx < 1: continue
                    state = self._state(); g, r, i, _ = best_spr(self.lik, self.bt, x, y, cur_ll=self.ll, state=state, radius=BIG); ev += 1
                    if g > tol and i != 0:
                        ab = [v for v in adj[y] if v != x]; uv = list(r["edges"][i]); Lik.apply_spr(self.bt, x, y, r, i); self.pending_moves.append(("spr", x, y, ab[0], ab[1], uv[0], uv[1])); self.ll = self._ll_after(r, i, g); mv += 1; gain += g; moved.append((int(min(nx, self.n - nx)), round(float(g), 1))); break
            log.append(dict(units=len(units), evals=ev, moves=mv, gain=round(gain, 2), moved=moved[:40]))
            if mv == 0: break
        self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.ll = self._ll_now()
        self.build_log.append(dict(rejoin=log, sec=round(_t.time() - t0, 1), work=round(self.lik.work - w0, 1), gain=round(self.ll - ll0, 2)))
        self.hist.append(("REJOIN", round(self.ll - ll0, 2), round(self.lik.work - w0, 1), round(_t.time() - t0, 2))); self.moves_hist.append(sum(x["moves"] for x in log))


    def step(self, a):
        import time as _t; _t0 = _t.time()
        assert self.legal()[a], (a, self.legal()); self.steps += 1; w0 = self.lik.work; ll0 = self.ll; name = ACTIONS[a]; phi0 = self.phi()
        if name == "STOP" or self.steps >= self.max_steps and not self.queue: return self._finish(w0, phi0)
        if self.steps >= self.max_steps: a = A_IDX["ADD_16"]; name = "ADD_16"                 # out of steps: finish adding
        if name.startswith("ADD_L"): info = self._add(int(name[5:]), local=True)
        elif name.startswith("ADD"): info = self._add(int(name.split("_")[1]))
        elif name == "OPT_BL": info = self._opt()
        elif name == "REPLACE_K": info = self._replace(max(self.k_replace, int(round(self.k_rep_frac * self.n))) if self.k_rep_frac else self.k_replace)
        elif name == "REPLACE_ALL":
            if self.region_workers > 1 and self.region_replace: info = self._region_replace(); _t0 = self._rrep_t1
            else: info = self._replace(None)
        elif name == "SPR_K": info = self._spr(self.k_spr)
        elif name == "SPR_KW": info = self._spr(self.k_spr_wide if self.k_spr_wide else (max(self.k_spr, int(round(self.k_spr_frac * 2 * self.n))) if self.k_spr_frac else 4 * self.k_spr))
        elif name == "SPR_ALL":
            if self.region_workers > 1 and not self.queue and (not self.hist or not str(self.hist[-1][0]).startswith(("SPR", "RSPR"))): self._region_spr(); w0 = self.lik.work; ll0 = self.ll; _t0 = _t.time()   # region-parallel polish first (its own history entry and clock), then the sequential sweep
            _wk = self.workers
            if self.region_workers > 1 and self.region_batch_spr and not self.queue: self.workers = self.region_workers   # the sweep after a region polish accepts few moves, so scoring its dirty candidates in the forked workers (frozen tree, greedy acceptance with deferral) is rarely stale
            try: info = self._spr(None)
            finally: self.workers = _wk
        elif name == "SPR_FULL": info = self._spr(None, radius=None)
        elif name == "MERGE": info = self._merge()
        elif name == "BACKBONE": info = self._backbone()
        elif name == "REFIT": info = self._refit_action()
        elif name == "HEAT": info = self._heat()
        if name.startswith("SPR") and self.temp > 0: self.anneal_left -= 1; self.temp = self.temp * self.anneal_decay if self.anneal_left > 0 else 0.0   # annealed rounds: the temperature decays, then the search is greedy again
        if self.best_bt is not None and self.ll > self.best_ll: self.best_ll = self.ll; self.best_bt = self.bt.copy()
        if self.fit_emissions and self.build_fit and not self.queue and not self.fitted: self._refit(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}   # first full tree: fit the error model
        if self.pool_dir and not self.queue: self._publish()
        if not name.startswith("SPR"): self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}
        dll = self.ll - ll0; self.since_improve = 0 if (dll > 0.3 or name.startswith("ADD")) else self.since_improve + 1
        self.last = dict(action=a, dll=dll, work=self.lik.work - w0, moves=info.get("moves", 0), conf_mean=info.get("conf_mean", self.last["conf_mean"]), conf_min=info.get("conf_min", self.last["conf_min"]))
        self.hist.append((name, round(dll, 2), round(self.lik.work - w0, 1), round(_t.time() - _t0, 2))); self.moves_hist.append(info.get('moves', 0))
        if _MEMLOG and (not name.startswith("ADD") or self.steps % 500 == 0 or not self.queue): _memlog(f"{self.steps} {name}")
        if self.steps >= self.max_steps and not self.queue: return self._finish(w0, phi0)
        r = (self.phi() - phi0) - self.beta * (self.lik.work - w0) / 100 if self.shaped else 0.0
        return self.obs(), float(r), False, {}

    def _coarse_fit(self, step=4):
        """Coarse-to-fine emission fit: the full grids on every `step`-th site (a separate Lik on the subsample, same tree),
        then one round on all sites over the grid neighbours of the coarse optimum. ~3x fewer full passes than two full rounds."""
        L = self.lik; sub = Lik(L.ref[:, ::step], L.alt[:, ::step], eps=L.eps, ado=L.ado, **self.lik_kw); sub.rho = L.rho; sub.amp = L.amp; sub.set_emissions(sub.eps, sub.ado)
        sub.fit_emissions(self.bt, rounds=self.coarse_rounds); L.work += sub.work / step
        def nb(grid, x):
            g = sorted(grid); i = min(range(len(g)), key=lambda k: abs(g[k] - x)); return tuple(g[max(0, i - 1):i + 2])
        L.rho = sub.rho; L.amp = sub.amp; L.set_emissions(sub.eps, sub.ado)
        L.fit_emissions(self.bt, rounds=1, eps_grid=nb((0.001, 0.002, 0.005, 0.01, 0.02, 0.04), sub.eps), rho_grid=nb((0.0, 0.001, 0.003, 0.01, 0.03, 0.1), sub.rho), amp_grid=nb((0.0, 0.001, 0.003, 0.01, 0.03, 0.05, 0.1), sub.amp))

    def _refit(self):
        """Fit error/ADO on the current tree (charged), then recompute the truth reference under the new parameters (not charged:
        it is a bookkeeping constant, not something the agent could buy)."""
        with self._scratch():
            if self.graft_rest: self._fit_core(rounds=2)                              # GRAFT: only the core is placed
            elif self.focused: self._fit_full(rounds=1)
            elif self.coarse_fit and not self.fitted and not self.use_gl: self._coarse_fit()
            else: self._fit_lik(rounds=1 if self.fitted else 2)
        self.fitted = True; w = self.lik.work
        self.ll_ref = self._lik_opt(self.truth_bt, rounds=5) if self.truth_bt is not None else 0.0; self.lik.work = w
        if self.lazy: self.state.set_leaves(); self.state.rebuild(self.bt, all=True)
        self.need_full = True
        self.ll = self._ll_now()

    # ------------------------------------------------------------------ cross-start moves (MERGE, with a fork as the fallback donor) and REFIT
    def _set_engine_threads(self):
        """Engine thread count of the parent process (reset, and again when a checkpoint is resumed in a new process)."""
        if (self.region_workers > 1 and self.region_threads) or self.engine_threads:     # the W cores are idle during the sequential phases: let the engine's site-block / level-parallel kernels (and the candidate-batch walks) use them (children reset to 1 thread at fork)
            from .lik import _CORE as _C
            if _C is not None: _C.set_threads(self.engine_threads or self.region_workers)

    def _publish(self):
        """Deposit the current complete tree in the shared start pool (atomic write) so the other starts can MERGE from it."""
        import os, tempfile
        os.makedirs(self.pool_dir, exist_ok=True); p = f"{self.pool_dir}/start_{self.start_id}.nwk"
        fd, tmp = tempfile.mkstemp(dir=self.pool_dir, prefix=f".s{self.start_id}_"); os.write(fd, (self.bt.t.newick({i: str(i) for i in range(self.n)}) + "\n").encode()); os.close(fd); os.replace(tmp, p)

    def _donors(self, peek=False):
        """Trees of the other starts in the pool that this game has not merged yet (by content): (start id, newick) pairs."""
        import glob, os
        if not self.pool_dir or not os.path.isdir(self.pool_dir): return []
        out = []
        for p in sorted(glob.glob(f"{self.pool_dir}/start_*.nwk")):
            sid = os.path.basename(p)[6:-4]
            if sid == str(self.start_id): continue
            try: s = open(p).read().strip()
            except OSError: continue
            if not s or self.merged_from.get(sid) == s: continue
            out.append((sid, s))
            if peek: break
        return out

    def _fork(self):
        """A second stepwise build (another insertion order, same fitted model), charged to this game: the donor when no other
        start has deposited a tree (training, single-start runs)."""
        kw = dict(self._init_kwargs, seed=self._init_kwargs["seed"] * 7919 + 101 + self.n_fork, pool=None, pool_dir=None, fit_emissions=False, insertion="random", split=self.split, far_sweeps=0, big_at="")
        g2 = LikGame(**kw); g2.reset(ds=self.ds, beta=self.beta)
        if not self.use_gl: g2.lik.rho = self.lik.rho; g2.lik.amp = self.lik.amp; g2.lik.set_emissions(self.lik.eps, self.lik.ado)
        g2.lik.work = 0.0; a = A_IDX[self.force_add or "ADD_4"]
        while g2.queue: g2.step(a)
        self.lik.work += g2.lik.work; self.n_fork += 1
        return g2.bt.t

    def resync(self, opt_rounds=3):
        """What MERGE / BACKBONE do to the search state without importing anything: re-optimise branch lengths, rebuild the partials,
        forget the clean marks and the tried-SPR set, so the next SPR_ALL is a full fresh sweep. The control for the cross-start
        moves and the `resweep` schedule token. Charged (branch-length rounds); logged in hist as RESYNC."""
        w0 = self.lik.work; ll0 = self.ll
        self._lik_opt(self.bt, rounds=opt_rounds)
        if self.lazy: self.state = self._new_state()
        self.need_full = True; self.pending_moves = []; self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.ll = self._ll_now(); self.n_resync += 1
        self.hist.append(("RESYNC", round(self.ll - ll0, 2), round(self.lik.work - w0, 1))); self.moves_hist.append(0)
        if self.pool_dir and not self.queue: self._publish()

    # ------------------------------------------------------------------ site focus (search on the informative sites, finish on all)
    def focus(self):
        """Restrict the search to the sites that carry topological information on the current tree (Lik.site_info > focus_thr):
        a sub-engine over those columns replaces self.lik until unfocus(). Refocusing takes the union with the previous mask (a
        clade found since makes its sites informative; nothing is dropped). Charged: the info pass; the subset's work is charged
        at its share of the sites. Logged as FOCUS (second field = kept fraction); the schedule treats it as a segment marker."""
        if self.queue: return
        w0 = self.lik.work; ll0 = self.ll
        if self.focused: self.unfocus(log=False)
        L = self.lik
        if self.focus_mode == "mix":                                                   # two-component site model: keep the sites the mixture calls phylogenetic (noise responsibility <= focus_mix_thr)
            resp, p_hat = L.site_noise_resp(self.bt); info = 1.0 - resp; mask = resp <= self.focus_mix_thr; self.focus_pi = p_hat
        else: info = L.site_info(self.bt); mask = info > self.focus_thr
        if self.focus_mask is not None: mask |= self.focus_mask
        k_min = max(50, int(0.02 * L.m))
        if mask.sum() < k_min: mask |= info >= np.sort(info)[-k_min]
        self.focus_mask = mask; self.lik_full = L; sub = L.subset(mask); sub.work = L.work; self.focus_w0 = L.work; self.focus_hist0 = len(self.hist) + 1
        self.lik = sub; self.focused = True; self.n_focus += 1
        self.ll_ref = sub.optimize(self.truth_bt, rounds=5) if self.truth_bt is not None else 0.0; sub.work = L.work      # bookkeeping constant, not charged
        if self.lazy: self.state = self._new_state(sub)
        self.need_full = True; self.pending_moves = []; self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.ll = self._ll_now()
        self.hist.append(("FOCUS", round(float(mask.mean()), 3), round(self.lik.work - w0, 1))); self.moves_hist.append(0)

    def _sketch(self, ds):
        """Site sketch: the build and the early search run on a random, carrier-stratified fraction `sketch_frac` of the sites
        (tree-independent, unlike focus); unsketch() returns to all sites, refits the error model there and the schedule
        replays its post-build phases on the full objective. Attacks the site axis: the redundant sites of a large cohort
        are left out of the expensive phases, the few-mutation branches are recovered by the full-site local search."""
        L = self.lik; mask = self._site_mask(self.sketch_frac); sub = L.subset(mask); sub.work = L.work; self.lik_full = L; self.focus_mask = mask; self.focus_w0 = L.work; self.focus_hist0 = len(getattr(self, "hist", []))
        self.lik = sub; self.focused = True; self.sketched = True
        self.ll_ref = sub.optimize(self.truth_bt, rounds=5) if self.truth_bt is not None else 0.0; sub.work = L.work

    def _site_mask(self, frac, min_sites=200):
        """Random site mask stratified by the number of called carriers (0 / 1 / 2 / 3-5 / 6-20 / 21+), `frac` of every stratum."""
        m = self.ds["ref"].shape[1]; car = (call_genotypes(self.ds["ref"], self.ds["alt"]) > 0).sum(0); rng = self.rng
        mask = np.zeros(m, bool); edges = [0, 1, 2, 3, 6, 21, 10 ** 9]
        for lo, hi in zip(edges[:-1], edges[1:]):
            idx = np.flatnonzero((car >= lo) & (car < hi))
            if len(idx) == 0: continue
            k = max(1, int(round(frac * len(idx)))); mask[rng.choice(idx, k, replace=False)] = True
        if mask.sum() < min(m, min_sites): mask[rng.choice(np.flatnonzero(~mask), min(m, min_sites) - int(mask.sum()), replace=False)] = True
        return mask

    def _fit_lik(self, rounds):
        """Emission fit on the live engine; with fit_site_frac < 1 the profile-likelihood grids run on a stratified random site
        fraction (an unbiased, cheaper fit) and the fitted parameters are copied back to all sites."""
        L = self.lik
        if self.fit_site_frac >= 1 or L.m < 2000: L.fit_emissions(self.bt, rounds=rounds); return
        if self.focused: L.fit_emissions(self.bt, rounds=rounds); return                  # the live engine is already a site subset
        mask = self._site_mask(self.fit_site_frac)
        sub = L.subset(mask); w = L.work; sub.work = 0.0; sub.fit_emissions(self.bt, rounds=rounds); L.work = w + sub.work * (sub.m / L.m)
        L.rho = sub.rho; L.amp = sub.amp; L.set_emissions(sub.eps, sub.ado)

    @property
    def fit_site_frac(self):
        """Site fraction for the in-search emission fits; 'auto' = 0.1 on matrices wider than 20,000 sites, else all sites."""
        v = self._fit_site_frac
        if v == "auto": return 0.1 if self.lik.m > 20000 else 1.0
        return float(v)

    @fit_site_frac.setter
    def fit_site_frac(self, v): self._fit_site_frac = v

    def _fit_core(self, rounds=1):
        """Emission fit while only the GRAFT core is placed: a Lik over the placed cells and the core tree (leaves relabelled),
        eps / rho / amp and the placed cells' ADO copied back; the grafted cells keep their ADO until the post-graft refit."""
        L = self.lik; t = self.bt.t; cells = sorted(t.leaves()); k = len(cells); idx = {c: i for i, c in enumerate(cells)}
        ado_all = np.array(L.ado, float) if np.ndim(L.ado) else np.full(self.n, float(L.ado))
        sub = Lik(self.ds["ref"][cells], self.ds["alt"][cells], eps=L.eps, ado=ado_all[cells], pi1=float(L.pi[1]), K=L.K, rho=L.rho, amp=L.amp, amp_f=L.amp_f); sub.rates = L.rates.copy(); sub.set_emissions(L.eps, ado_all[cells])
        internal = [v for v in t.adj if not t.is_leaf(v)]; nid = {v: k + i for i, v in enumerate(internal)}; m = lambda v: idx[v] if v in idx else nid[v]
        tc = UTree(); tc._next = k + len(internal); bl = {}
        for a, b in t.edges(): tc._add_edge(m(a), m(b)); bl[edge_key(m(a), m(b))] = self.bt.length(a, b)
        w = L.work; sub.work = 0.0; sub.fit_emissions(BLTree(tc, bl), rounds=rounds); L.work = w + sub.work * k / self.n
        ado_all[cells] = np.asarray(sub.ado, float).reshape(-1) if np.ndim(sub.ado) else float(sub.ado)
        L.rho = sub.rho; L.amp = sub.amp; L.set_emissions(sub.eps, ado_all)

    def unsketch(self):
        """Back to all sites (work converted to full-site units), refit the error model on the full data, mark the segment."""
        if not self.sketched: return
        frac = self.lik.m / self.lik_full.m; self.unfocus(log=False); self.sketched = False; w0 = self.lik.work
        self._refit()
        if self.lazy: self.state = self._new_state()
        self.need_full = True; self.pending_moves = []; self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.ll = self._ll_now()
        self.hist.append(("UNSKETCH", round(frac, 3), round(self.lik.work - w0, 1))); self.moves_hist.append(0)
        if self.sketch_replay == "light" and self.backbone_max and self.n_backbone < self.backbone_max:   # light replay: full-site refit (done) + the backbone's local repair now, then SPR to convergence only (no re-placement passes)
            w1 = self.lik.work; info = self._backbone(); self.hist.append(("BACKBONE", round(self.ll - self.hist[-1][1] if False else 0.0, 2), round(self.lik.work - w1, 1))); self.moves_hist.append(info.get("moves", 0))

    def unfocus(self, log=True):
        """Back to all sites: the full engine, its partials, the truth reference; the subset's work converted to full-site units."""
        if not self.focused: return
        sub = self.lik; L = self.lik_full; frac = sub.m / L.m; L.work = self.focus_w0 + (sub.work - self.focus_w0) * frac
        for i in range(self.focus_hist0, len(self.hist)): h = self.hist[i]; self.hist[i] = (h[0], h[1], round(h[2] * frac, 1))
        self.lik = L; self.focused = False; w = L.work
        self.ll_ref = L.optimize(self.truth_bt, rounds=5) if self.truth_bt is not None else 0.0; L.work = w
        if self.lazy: self.state = self._new_state(L)
        self.need_full = True; self.pending_moves = []; self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.ll = self._ll_now()
        if log: self.hist.append(("UNFOCUS", 0.0, 0.0)); self.moves_hist.append(0)

    def _fit_full(self, rounds=1):
        """Emission fit on ALL sites while focused (charged to the live engine), then the subset's emissions follow the fit."""
        L = self.lik_full; sub = self.lik; wl = L.work; L.fit_emissions(self.bt, rounds=rounds); sub.work += L.work - wl; L.work = wl
        sub.rho = L.rho; sub.amp = L.amp; sub.set_emissions(L.eps, L.ado)

    def _merge(self):
        """MERGE: import, one region at a time, the backbone regions of the other starts' trees (or of a fork) that raise the
        likelihood (merge.regions / merge.merge); then re-sync partials, caches and the SPR bookkeeping."""
        from .merge import merge as _merge_regions
        donors = self._donors()
        if not donors and self.merge_fork: donors = [("fork", None)]
        names = {str(i): i for i in range(self.n)}; acc = 0; tried = 0; w0 = self.lik.work; ll0 = self.ll
        for sid, s in donors:
            t = self._fork() if s is None else UTree.from_newick(s, names)
            if s is not None: self.merged_from[sid] = s
            if set(t.leaves()) != set(self.bt.t.leaves()): continue
            bt, ll, hist = _merge_regions(self.lik, self.bt, t, opt_rounds=self.merge_opt_rounds, tol=self.merge_tol, max_regions=self.merge_max_regions)
            acc += sum(1 for h in hist if h[2]); tried += len(hist); self.bt = bt
        self.n_merge += 1
        self._lik_opt(self.bt, rounds=3)
        if self.lazy: self.state = self._new_state()
        self.need_full = True; self.pending_moves = []; self.tried_spr = set(); self.ll = self._ll_now()
        self.merge_log.append(dict(donors=[d[0] for d in donors], tried=tried, accepted=acc, gain=round(self.ll - ll0, 2), work=round(self.lik.work - w0, 1)))
        return dict(moves=acc, evals=tried)

    def _region_spr(self):
        """RSPR (prototype): partition the tree into its maximal clades of 4..region_cap cells and SPR-polish every region as a
        standalone problem in region_workers forked workers at once (skeleton.polish_regions_parallel); then re-derive the
        state once. Cross-region moves are left to the sequential sweep that follows and to the backbone relocation."""
        from .skeleton import own_clades, polish_regions_parallel
        import time as _tm; t0 = _tm.time(); w0 = self.lik.work; ll0 = self.ll; n = len(self.bt.t.leaves()); W = self.region_workers
        c1 = int(min(400, max(40, n // (4 * W)))); caps = self.region_cap if isinstance(self.region_cap, list) else ([self.region_cap] if self.region_cap else [c1, 4 * c1])   # default: two levels scaled to n and W (608 cells/16 workers -> 40:160, 10k -> 156:625, 20k -> 312:1250)   # region_cap "a:b": levels, small regions first, each level on the tree the previous one left
        r = None; levels = []; leaves_ = None
        for cyc in range(max(1, self.region_cycles)):                          # cycles: the partition is re-rooted at a random leaf each cycle so region boundaries move and yesterday's boundary moves become interior ones; stop when a whole cycle moves nothing
            if cyc > 0:
                leaves_ = leaves_ if leaves_ is not None else self.bt.t.leaves(); root_leaf = int(leaves_[int(self.rng.integers(len(leaves_)))])
            else: root_leaf = 0
            cyc_moves = 0
            for cap in caps:
                cl = own_clades(self.bt.t, root_leaf=root_leaf, cap=cap, min_size=4)[0]
                r1 = polish_regions_parallel(self.lik, self.bt, cl, radius=self.region_radius or self.spr_radius, max_rounds=self.region_rounds, tol=0.5, workers=W, root_leaf=root_leaf, opt_rounds=self.region_opt_rounds, bufs=self._bufs()); self.lik.work += r1["work"]
                levels.append(dict(cycle=cyc, cap=cap, regions=r1["regions"], moves=r1["moves"], gain=r1["gain"], sec=r1["sec"])); cyc_moves += r1["moves"]
                if r is None: r = r1
                else: r["moves"] += r1["moves"]; r["gain"] += r1["gain"]; r["work"] += r1["work"]; r["sec"] += r1["sec"]; r["regions"] += r1["regions"]; r["changed"] += r1["changed"]; r["converged"] = r1["converged"]
            if cyc_moves == 0: break
        r["levels"] = levels; cap = caps[-1]
        if self.lazy: self.state = self._new_state()
        self.need_full = True; self.pending_moves = []; self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.ll = self._ll_now()
        conv = r.pop("converged", []); r.pop("covered", None); r.pop("boundary", None); self.region_deep = set()
        if (self.region_deep_radius or self.region_seed_clean) and conv:        # prune points deeper than spr_radius inside a CONVERGED region: the next sequential sweep walks them with region_deep_radius only (their radius ball lies inside the region, which just converged) but still scores their jump targets
            adj = self.bt.t.adj
            for v, p in conv:
                if v not in adj or p not in adj: continue
                dep = {v: 0}; st_ = [v]
                while st_:
                    x = st_.pop()
                    for y in adj[x]:
                        if y != p and y not in dep: dep[y] = dep[x] + 1; st_.append(y)
                self.region_deep |= {x for x, d_ in dep.items() if d_ > self.spr_radius and len(adj[x]) > 1}
        n_seed = 0
        if self.region_seed_clean and self.region_deep and self.dirty:            # seed the clean set: candidates whose prune point AND pruned side lie deep inside a converged region were just searched to convergence there (the certificate pass still re-checks them before the round can converge)
            from .likagent import spr_candidates
            for s_, p_ in spr_candidates(self.bt):
                if p_ in self.region_deep and s_ in self.region_deep: self.clean[edge_key(s_, p_)] = True; self.jump_cells[edge_key(s_, p_)] = None; n_seed += 1
            if not self.region_deep_radius: self.region_deep = set()
        r.update(cap=cap, dll=round(self.ll - ll0, 2), sec_total=round(_tm.time() - t0, 1), n_converged=len(conv), n_deep=len(self.region_deep), n_seed=n_seed); self.region_log.append(r)
        self.spr_rounds.append(dict(evals=0, moves=r["moves"], gain=self.ll - ll0, work=self.lik.work - w0, skipped=0, region=True))   # the region polish IS part of the SPR phase: its gain counts in the sprc stopping rule (a round gaining < spr_stop_frac of all SPR gain so far ends the phase), else the sequential rounds run on far longer at tiny gains
        self.hist.append(("RSPR", round(self.ll - ll0, 2), round(self.lik.work - w0, 1), round(_tm.time() - t0, 2))); self.moves_hist.append(r["moves"])
        return r

    def _region_replace(self):
        """RREP (prototype): every cell re-placed exactly inside its region's unit problem, regions in parallel; then the
        sequential radius/jump re-placement only for the BOUNDARY cells (those that preferred, or nearly preferred, the
        pseudo-leaf edge) and the cells no region covers. Counts as the REPLACE_ALL step; RREP gets its own history entry."""
        from .skeleton import own_clades, polish_regions_parallel
        import time as _tm; t0 = _tm.time(); w0 = self.lik.work; ll0 = self.ll; n = len(self.bt.t.leaves()); W = self.region_workers
        cap = self.region_rep_cap or int(min(200, max(40, n // (4 * W))))
        cl = own_clades(self.bt.t, cap=cap, min_size=4)[0]
        r = polish_regions_parallel(self.lik, self.bt, cl, tol=0.3, workers=W, kind="replace", bufs=self._bufs())
        self.lik.work += r["work"]
        if self.lazy: self.state = self._new_state()
        self.need_full = True; self.pending_moves = []; self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.ll = self._ll_now()
        covered = set(r.pop("covered")); r.pop("converged", None); rest = sorted(set(self.bt.t.leaves()) - covered); cells = sorted(set(r.pop("boundary")) | set(rest))
        r.update(cap=cap, dll=round(self.ll - ll0, 2), uncovered=len(rest), seq_cells=len(cells), sec_total=round(_tm.time() - t0, 1)); self.region_log.append(r)
        self.hist.append(("RREP", round(self.ll - ll0, 2), round(self.lik.work - w0, 1), round(_tm.time() - t0, 2))); self.moves_hist.append(r["moves"]); self._rrep_t1 = _tm.time()
        info = self._replace(cells=cells) if cells else dict(moves=0); info["moves"] = info.get("moves", 0) + r["moves"]; info["boundary"] = len(cells)
        return info

    def _backbone(self):
        """'own' = the v4.1 scale backbone; 'consensus' = the v3.9/v4.0 donor-clade skeleton; 'auto' = own above backbone_switch cells
        (its cost is constant per cell, so on small trees the consensus skeleton is cheaper for the same recall)."""
        mode = self.backbone_units
        if mode == "auto": mode = "own" if (self.n > self.backbone_switch or not (self.merge_fork or self._donors(peek=True))) else "consensus"   # no donors (single start): the own backbone needs none
        if mode == "own": return self._backbone_own()
        return self._backbone_consensus()

    def _backbone_own(self):
        """BACKBONE (v4.1): units are the start's OWN maximal clades of 3..backbone_cap cells (cap doubled until the skeleton has
        <= backbone_max_units leaves), so the skeleton climb costs units x radius, not n x radius, at any n; then (optional) an
        exhaustive SPR inside every unit with the rest of the tree fixed. No donors needed. Skeleton work is charged x units/n."""
        from .skeleton import own_clades, collapse, expand, polish_regions
        from .likagent import climb
        w0 = self.lik.work; ll0 = self.ll; self.n_backbone += 1; n = len(self.bt.t.leaves())
        self._lik_opt(self.bt, rounds=1); clades = []; cap = 0; units = []; mv = 0; traj = []; stats = []
        if self.backbone_skeleton:
            clades, cap = own_clades(self.bt.t, cap=self.backbone_cap, min_size=3, max_units=self.backbone_max_units)
            lik_s, bt_s, units = collapse(self.lik, self.bt, clades)
            bt_s2, traj = climb(lik_s, bt_s, max_rounds=self.backbone_rounds, tol=0.5, opt_rounds=3, kind="spr", radius=self.backbone_radius, stats=stats)
            self.lik.work += lik_s.work * len(units) / n; mv = int(sum(x["moves"] for x in traj))
            if mv: self.bt = expand(bt_s2, units, self.bt)
        w_sk = round(self.lik.work - w0, 1); ll_sk = self._lik_opt(self.bt, rounds=1)
        import time as _tm; pol = []; cells = []; r_cells = self.backbone_cells_radius; sec_pol = 0.0; sec_cells = 0.0
        if r_cells and self.backbone_cells_rel:                               # radius relative to the tree: a fixed radius 15 is the whole tree at 1,000 cells but a local ball at 10,000
            pos = self._tree_order(); adj = self.bt.t.adj; root = next(v for v in adj if len(adj[v]) > 1); dep = {root: 0}; st_ = [root]
            while st_:
                v = st_.pop()
                for w in adj[v]:
                    if w not in dep: dep[w] = dep[v] + 1; st_.append(w)
            mean_depth = float(np.mean([dep[v] for v in adj if len(adj[v]) == 1])); r_cells = int(max(5, min(self.backbone_cells_radius, round(mean_depth) - 2)))
        if r_cells and self.backbone_cells_ball: r_cells = min(r_cells, self._ball_radius(self.backbone_cells_ball, r_max=self.backbone_cells_radius))   # bounded ball: the same cost per cell at any n
        _wk = self.workers; self.workers = self.region_workers if (self.region_workers > 1 and self.region_reloc) else _wk   # relocation pass: cells scored in the forked workers against the frozen tree (_replace_batch; moves are rare here, so stale scores cost little)
        for it in range(max(1, self.backbone_iters)):                         # (region polish once, then single-cell relocation) repeated while it still moves >= backbone_iter_min of the cells
            moved = 0
            if self.backbone_polish and it == 0:
                _tp = _tm.time(); from .skeleton import own_clades as _oc
                cl_all = _oc(self.bt.t, cap=self.backbone_polish_caps[0], min_size=4)[0] if len(self.backbone_polish_caps) == 1 else None
                _pb = self._bufs()                                              # lean: the polish states live in the game state's arrays; the game state is invalidated in full afterwards
                if self.backbone_probe and cl_all and self.region_workers <= 1:   # probe: the least-confident 10% of regions first; skip the rest when none of them moves (easy / converged data)
                    cl_all.sort(key=lambda s_: float(np.mean([self.conf.get(x, 1.0) for x in s_]))); kp = max(1, int(round(max(0.1, self.backbone_probe) * len(cl_all))))
                    pl = polish_regions(self.lik, self.bt, caps=self.backbone_polish_caps, radius=self.backbone_polish_radius, max_rounds=self.backbone_polish_rounds, tol=0.5, clades=cl_all[:kp], bufs=_pb); pl[0]["probe"] = True
                    if pl[0]["moves"] > 0: pl += polish_regions(self.lik, self.bt, caps=self.backbone_polish_caps, radius=self.backbone_polish_radius, max_rounds=self.backbone_polish_rounds, tol=0.5, clades=cl_all[kp:], bufs=_pb)
                elif self.region_workers > 1:                                    # all regions at once in the forked workers (one state re-derivation)
                    from .skeleton import polish_regions_parallel as _prp
                    pl = [_prp(self.lik, self.bt, cl_all if cl_all else _oc(self.bt.t, cap=self.backbone_polish_caps[0], min_size=4)[0], radius=self.backbone_polish_radius, max_rounds=self.backbone_polish_rounds, tol=0.5, workers=self.region_workers, bufs=_pb)]; pl[0]["cap"] = self.backbone_polish_caps[0]; [pl[0].pop(k_, None) for k_ in ("covered", "converged", "boundary")]
                else: pl = polish_regions(self.lik, self.bt, caps=self.backbone_polish_caps, radius=self.backbone_polish_radius, max_rounds=self.backbone_polish_rounds, tol=0.5, bufs=_pb)
                if _pb is not None: self.state.set_leaves(); self.need_full = True
                self.lik.work += sum(x["work"] for x in pl); pol += pl; moved += sum(x["moves"] for x in pl); sec_pol += _tm.time() - _tp
            if self.backbone_cells_radius:                                    # long-range relocation of single cells: a wide-radius re-placement pass (the move type the full-tree radius-10 backbone mostly made)
                _tc = _tm.time(); self.need_full = True; self.pending_moves = []; self.ll = self._ll_now(); w1 = self.lik.work; l1 = self.ll
                k = None if self.backbone_cells_frac >= 1 else max(1, int(round(self.backbone_cells_frac * n)))
                if self.backbone_probe and k is None:                        # probe: the least-confident 5% of cells first (kept under batching too: at 500 cells the batched full pass cost 385 work units for 0 moves); the full pass only if they still move at >= backbone_probe_min
                    kp = max(10, int(round(self.backbone_probe * n))); r0 = self._replace(k=kp, radius=r_cells, k_near=self.backbone_cells_knear, tol=0.5)
                    cells.append(dict(moves=int(r0["moves"]), cells=kp, radius=r_cells, probe=True, gain=round(self.ll - l1, 2), work=round(self.lik.work - w1, 1))); moved += int(r0["moves"])
                    if r0["moves"] < self.backbone_probe_min * kp: break
                    w1 = self.lik.work; l1 = self.ll
                r = self._replace(k=k, radius=r_cells, k_near=self.backbone_cells_knear, tol=0.5)
                cells.append(dict(moves=int(r["moves"]), cells=(n if k is None else k), radius=r_cells, gain=round(self.ll - l1, 2), work=round(self.lik.work - w1, 1))); moved += int(r["moves"]); sec_cells += _tm.time() - _tc
            if moved < max(1, self.backbone_iter_min * n): break
        self.workers = _wk
        self._lik_opt(self.bt, rounds=3)
        if self.lazy: self.state = self._new_state()
        self.need_full = True; self.pending_moves = []; self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.ll = self._ll_now()
        hist = self._move_hist(stats)
        self.backbone_log.append(dict(donors=0, mode="own", cap=cap, n_clades=len(clades), units=len(units), moves=mv, rounds=len(traj), gain_skeleton=round(ll_sk - ll0, 2), move_dist=hist, work_skeleton=w_sk,
                                      polish=pol, cells=cells, sec_polish=round(sec_pol, 1), sec_cells=round(sec_cells, 1), gain=round(self.ll - ll0, 2), work=round(self.lik.work - w0, 1)))
        return dict(moves=mv + sum(x["moves"] for x in pol) + sum(c["moves"] for c in cells), evals=len(traj))

    @staticmethod
    def _move_hist(stats):
        """Accepted skeleton moves by (distance travelled, pruned size class): {'d<dist>_s<1|2-5|6-20|21+>': count}."""
        out = {}
        for d, k in stats:
            if d < 0: continue
            c = "1" if k <= 1 else "2-5" if k <= 5 else "6-20" if k <= 20 else "21+"; key = f"d{d}_s{c}"; out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items(), key=lambda x: (int(x[0][1:x[0].index('_')]), x[0])))

    def _backbone_consensus(self):
        """BACKBONE: collapse the clades (3..backbone_cap cells) shared with every other start's tree in the pool (or with a
        fork when the pool is empty) into pseudo-leaves carrying their partials, climb that skeleton with SPR of radius
        backbone_radius (whole-clade moves far beyond the full tree's local sweep), expand, re-sync. The skeleton work is charged
        scaled by units/n (a pass over the skeleton costs that fraction of a full pass)."""
        from .skeleton import shared_clades, collapse, expand
        from .likagent import climb
        names = {str(i): i for i in range(self.n)}; trees = [self.bt.t]; w0 = self.lik.work; ll0 = self.ll; self.n_backbone += 1
        for sid, s in self._donors():
            t = UTree.from_newick(s, names)
            if set(t.leaves()) == set(self.bt.t.leaves()): trees.append(t); self.backbone_from[sid] = s
        if len(trees) == 1 and self.merge_fork: trees.append(self._fork())
        if len(trees) == 1: self.backbone_log.append(dict(donors=0, units=0, moves=0, gain=0.0, work=0.0)); return dict(moves=0, evals=0)
        clades = shared_clades(trees, cap=self.backbone_cap, min_size=3)
        if self.backbone_units == "auto" and sum(len(c) for c in clades) < 0.5 * self.n:   # the donors agree on less than half the cells: the skeleton would be most of the tree (a radius-10 climb of everything) -> the scale backbone instead
            return self._backbone_own()
        if not clades: self.backbone_log.append(dict(donors=len(trees) - 1, units=0, moves=0, gain=0.0, work=round(self.lik.work - w0, 1))); return dict(moves=0, evals=0)
        self._lik_opt(self.bt, rounds=1)
        lik_s, bt_s, units = collapse(self.lik, self.bt, clades)
        stats = []; bt_s2, traj = climb(lik_s, bt_s, max_rounds=self.backbone_rounds, tol=0.5, opt_rounds=3, kind="spr", radius=self.backbone_radius, stats=stats)
        self.lik.work += lik_s.work * len(units) / self.n; mv = int(sum(x["moves"] for x in traj))
        if mv: self.bt = expand(bt_s2, units, self.bt)
        self._lik_opt(self.bt, rounds=3)
        if self.lazy: self.state = self._new_state()
        self.need_full = True; self.pending_moves = []; self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells(); self.feat_cache = {}; self.ll = self._ll_now()
        self.backbone_log.append(dict(donors=len(trees) - 1, units=len(units), moves=mv, rounds=len(traj), gain=round(self.ll - ll0, 2), work=round(self.lik.work - w0, 1), move_dist=self._move_hist(stats)))
        return dict(moves=mv, evals=len(traj))

    def _anneal_accept(self, g, tol):
        """Metropolis acceptance of a downhill SPR while the temperature is on (HEAT), bounded to -10 T."""
        return self.temp > 0 and g > -10 * self.temp and self.rng.random() < np.exp((g - tol) / self.temp)

    def _heat(self):
        """HEAT: the next `anneal_rounds` SPR rounds accept downhill moves at temperature anneal_T (halving per round); the best
        tree seen from here on is restored at STOP if the search ends below it."""
        self.temp = self.anneal_T; self.anneal_left = self.anneal_rounds; self.n_heat += 1; self.best_ll = self.ll; self.best_bt = self.bt.copy(); self.tried_spr = set(); self.clean = _Clean(); self.jump_cells = _JumpCells()
        return dict(moves=0)

    def _refit_action(self):
        """REFIT: re-fit the error model on the current tree (charged, full grids), re-sync the partials and the truth reference."""
        if not self.fit_emissions or self.use_gl: return dict(moves=0)
        ll0 = self.ll
        with self._scratch():
            if self.graft_rest: self._fit_core(rounds=1)
            elif self.focused: self._fit_full(rounds=1)
            else: self._fit_lik(rounds=1)
        self.fitted = True; w = self.lik.work
        self.ll_ref = self._lik_opt(self.truth_bt, rounds=5) if self.truth_bt is not None else 0.0; self.lik.work = w
        if self.lazy: self.state.set_leaves(); self.state.rebuild(self.bt, all=True)
        self.need_full = True; self.pending_moves = []; self.n_refit += 1; self.ll = self._ll_now()
        return dict(moves=int(abs(self.ll - ll0) > 0.3))

    def _finish(self, w0=None, phi0=None):
        if self.focused: self.unfocus()
        if self.fit_emissions: self._refit()
        if self.pool_dir: self._publish()
        self.ll = self._lik_opt(self.bt, rounds=3); self.need_full = True
        if self.best_bt is not None:                                                     # annealing: fall back to the best tree seen if the walk ended below it
            b = self.best_bt.copy(); lb = self._lik_opt(b, rounds=3)
            if lb > self.ll + 1e-6:
                self.bt = b; self.ll = lb
                if self.lazy: self.state = self._new_state()
                self.pending_moves = []
        work = self.lik.work; sec = time.time() - self.t0
        acc = (self.ll - self.ll_ref) / self.lik.m * 100; cost = self.beta * work / 100; ret = acc - cost
        r = (acc - phi0) - self.beta * (work - w0) / 100 if self.shaped else ret
        info = dict(rf=rf_distance(self.truth, self.bt.t) if self.truth is not None else float("nan"), ll=self.ll, dll=self.ll - self.ll_ref, acc=acc, cost=cost, work=work, sec=sec, steps=self.steps, beta=self.beta, hist=self.hist, ret=ret, merge=self.merge_log, n_resync=self.n_resync, n_fork=self.n_fork, n_refit=self.n_refit, n_heat=self.n_heat, n_backbone=self.n_backbone, backbone=self.backbone_log, n_focus=self.n_focus, focus_frac=float(self.focus_mask.mean()) if self.focus_mask is not None else 1.0)
        if "branch_mut" in self.ds:                                                      # CellCoal data: strong-clade recall (the benchmark's headline metric)
            from .tree import collapsed_rf
            ds3 = dict(self.ds, branch_mut=np.where(self.ds["branch_mut"] >= 3, self.ds["branch_mut"], 0)); info["recall3"] = collapsed_rf(ds3, self.bt.t, self.bt.bl)["recall"]
        return self.obs(), float(r), True, info


# ---------------------------------------------------------------------- fixed schedules (baselines)
def schedule_policy(kind):
    """kind: 'add1' | 'add4' | 'add16' | 'add1_rep' | 'add1_rep_spr' | 'full' ...; returns policy(obs, legal, game) -> action.
    Extra tokens: 'mergeb' = one MERGE right after the build; 'mergea' = one MERGE after SPR convergence, then re-placement + SPR
    again (skipped to STOP if it imported nothing); 'refit' = one REFIT after the re-placement rounds, before SPR (per segment);
    'backbone' = one BACKBONE after SPR convergence (before any mergea / anneal), then re-placement + SPR again."""
    td = {"phase": None, "radius": None}                                          # 'topdown': one wide-radius SPR convergence on the partial tree once topdown_frac of the cells are placed
    def pol(obs, legal, g: LikGame):
        A = {k: i for i, k in enumerate(ACTIONS)}
        if g.queue:
            if "topdown" in kind and td["phase"] != "done" and g.topdown_frac > 0 and len(g.bt.t.leaves()) >= max(8, g.topdown_frac * g.n):
                if td["phase"] is None: td["phase"] = "sweep"; td["radius"] = g.spr_radius; g.spr_radius = g.topdown_radius; g.clean = _Clean(); g.tried_spr = set(); return A["SPR_ALL"]
                if g.hist[-1][0] == "SPR_ALL" and g.last["moves"] > 0 and g.hist[-1][1] > 1.0: return A["SPR_ALL"]
                g.spr_radius = td["radius"]; td["phase"] = "done"; g.clean = _Clean(); g.tried_spr = set(); g.hist.append(("TOPDOWN", 0.0, 0.0)); g.moves_hist.append(0)   # segment marker: the final phases count from here
            first = kind.split("_")[0]; return A[{"add1": "ADD_1", "add4": "ADD_4", "add16": "ADD_16", "addl1": "ADD_L1", "addl4": "ADD_L4", "addl16": "ADD_L16"}.get(first, "ADD_4")]
        if getattr(g, "sketched", False) and g.sketch_until == "build" and not g.queue: g.unsketch()   # site sketch for the build only
        done_all = [h[0] for h in g.hist]; n_merge = done_all.count("MERGE")
        if "mergeb" in kind and n_merge == 0 and legal[A["MERGE"]]: return A["MERGE"]
        merged_nothing = bool(done_all) and done_all[-1] in ("MERGE", "BACKBONE") and g.last["moves"] == 0 and ("mergea" in kind or done_all[-1] == "BACKBONE") and not (len(done_all) >= 2 and done_all[-2] == "UNSKETCH")   # merged / moved nothing: the tree is converged already -> next phase or STOP (not after an unsketch: the full-site SPR has not run yet)
        n_backbone = done_all.count("BACKBONE"); last_m = max([i for i, h in enumerate(done_all) if h in ("MERGE", "HEAT", "BACKBONE", "RESYNC", "TOPDOWN", "FOCUS", "UNFOCUS", "UNSKETCH", "GRAFT")], default=-1); done = done_all[last_m + 1:]; moves_hist = list(g.moves_hist)[last_m + 1:]   # the search phases restart after a MERGE / HEAT
        seg_heat = last_m >= 0 and done_all[last_m] == "HEAT"; n_heat = done_all.count("HEAT")
        spr_only = seg_heat or (last_m >= 0 and (done_all[last_m] == "UNFOCUS" or (done_all[last_m] == "FOCUS" and done_all.count("FOCUS") > 1) or (done_all[last_m] in ("UNSKETCH", "BACKBONE") and getattr(g, "sketch_replay", "full") == "light" and "UNSKETCH" in done_all)))   # after HEAT, after UNFOCUS (the polish) and after a refocus: SPR rounds only, no re-placement / refit
        n_rep = done.count("REPLACE_ALL"); n_sprk = done.count("SPR_K") + done.count("SPR_KW")
        full = kind.endswith("sprfull") or "sprfull" in kind; spr_name = "SPR_FULL" if full else "SPR_ALL"; n_spr = done.count(spr_name)
        def stop():
            if getattr(g, "sketched", False): g.unsketch(); return pol(obs, legal, g)       # site sketch up to the first convergence: back to all sites, replay the post-build phases
            if g.focused:                                                                  # focus: refocus once on the improved tree ('refocus'), then back to all sites and polish
                if "refocus" in kind and g.n_focus < 2: g.focus(); return pol(obs, legal, g)
                g.unfocus()
                if g.focus_polish: return A[spr_name]
            if "resweep" in kind and g.n_resync < g.resweep_max and (g.n_resync == 0 or sum(moves_hist) > 0):   # persistent sweeper: fresh full sweeps until one finds nothing
                g.resync(); return A["SPR_ALL"]
            nb_seg = done.count("BACKBONE") if "GRAFT" in done_all else n_backbone          # after a graft the grafted tree gets its own backbone round
            if "backbone" in kind and nb_seg == 0 and legal[A["BACKBONE"]]:
                if g.far_sweeps and "backbone" in g.far_at and "backbone%d" % n_backbone not in g.far_done and len(g.bt.t.leaves()) >= 16: g._far(pos="backbone%d" % n_backbone)
                return A["BACKBONE"]
            if "mergea" in kind and n_merge == 0 and legal[A["MERGE"]]: return A["MERGE"]
            if "anneal" in kind and n_heat == 0 and legal[A["HEAT"]]: return A["HEAT"]
            if getattr(g, "graft_rest", None):                                                # GRAFT: the core is done -> add the remaining cells, then re-place / refit / (SPR) / backbone on the grafted tree
                placed = len(g.bt.t.leaves()); nxt = [s_ for s_ in g.graft_stages if s_ > placed]; take = (nxt[0] - placed) if nxt else len(g.graft_rest)   # staged grafting: grow to the next stage size, repair, repeat
                g.queue = list(g.graft_rest[:take]); g.grafted = list(g.queue); g.graft_rest = g.graft_rest[take:] or None; g.backbone_max += 1; g.hist.append(("GRAFT", float(len(g.queue)), 0.0)); g.moves_hist.append(0); return pol(obs, legal, g)
            if g.far_sweeps and "end" in g.far_at and "end" not in g.far_done and len(g.bt.t.leaves()) >= 16: g._far()                 # opt-in far sweep, once, on the converged tree (then the full-site fit and STOP; not a new segment)
            if g.big_at and "end" in g.big_at and "end" not in g.big_done and len(g.bt.t.leaves()) >= 16: g._big()                   # opt-in big-subtree stage, once, after the end sweep
            if g.fit_site_frac < 1 and g.fit_emissions and not g.use_gl and not getattr(g, "final_refit_done", False) and g.lik.m >= 2000:   # subsampled fits steered the search; one full-site fit so the reported model is clean
                import time as _t; t0 = _t.time(); w0 = g.lik.work; ll0 = g.ll; g.lik.fit_emissions(g.bt, rounds=1); g.fitted = True
                if g.lazy: g.state.set_leaves(); g.state.rebuild(g.bt, all=True)
                g.need_full = True; g.ll = g._ll_now(); g.final_refit_done = True
                g.hist.append(("REFIT_FULL", round(g.ll - ll0, 2), round(g.lik.work - w0, 1), round(_t.time() - t0, 2))); g.moves_hist.append(0)   # then STOP: the segment logic must not see this as a new segment
            return A["STOP"]
        if merged_nothing: return stop()
        if "focus" in kind and (g.focus_thr is not None or g.focus_mode == "mix") and g.n_focus == 0 and not g.focused: g.focus(); return pol(obs, legal, g)   # right after the build (and its fit): the sweeps run on the informative sites
        if g.far_sweeps and "build" in g.far_at and "build" not in g.far_done and not any(h in ("REPLACE_ALL", "REPLACE_K", "REFIT", "RSPR", "SPR_ALL", "SPR_FULL", "SPR_K", "SPR_KW", "BACKBONE", "MERGE", "HEAT", "GRAFT") for h in done_all) and not g.queue and not getattr(g, "sketched", False) and len(g.bt.t.leaves()) >= 16: g._far(pos="build")   # opt-in: far sweep straight after the build
        if g.big_at and "build" in g.big_at and "build" not in g.big_done and not any(h in ("REPLACE_ALL", "REPLACE_K", "REFIT", "RSPR", "SPR_ALL", "SPR_FULL", "SPR_K", "SPR_KW", "BACKBONE", "MERGE", "HEAT", "GRAFT") for h in done_all) and not g.queue and not getattr(g, "sketched", False) and len(g.bt.t.leaves()) >= 16: g._big(pos="build")   # opt-in: big-subtree stage after the build (and its sweep)
        rr = g.rep_max; rr = int(rr[min(n_backbone, len(rr) - 1)] if isinstance(rr, (list, tuple)) else rr)
        if spr_only: pass                                                         # SPR rounds only in this segment
        elif "repk" in kind:
            n_repk = done.count("REPLACE_K")
            if n_repk < 4 and (n_repk == 0 or (g.hist[-1][0] == "REPLACE_K" and g.last["moves"] > 0)): return A["REPLACE_K"]
        elif "rep" in kind and n_rep < rr and (n_rep == 0 or g.hist[-1][0] != "REPLACE_ALL" or g.last["moves"] > 0) and not ("GRAFT" in done_all and getattr(g, "graft_spr", "full") == "local") and not (getattr(g, "rep_lead", 0) and (n_spr or n_sprk)): return A["REPLACE_ALL"]   # rep_lead=1: re-placement rounds only lead a segment. Without it, when the first round moves no cell and no REFIT follows (fixed emissions: bootstrap replicates, genotype-likelihood input) the unused second round fires after the first SPR round and ends the SPR phase there
        if "refit" in kind and not spr_only and "REFIT" not in done and legal[A["REFIT"]]: return A["REFIT"]
        if "sprkc" in kind or "sprkca" in kind:   # proposer-ranked SPR_K to convergence: stop after `patience` consecutive rounds without an accepted move
            idle = 0
            for h, m in zip(reversed(done), reversed(moves_hist)):
                if h not in ("SPR_K", "SPR_KW") or m > 0: break
                idle += 1
            if n_spr == 0 and idle < g.sprk_patience: return A["SPR_KW" if g.k_spr_frac else "SPR_K"]
            if "sprkca" in kind:   # ...then full SPR_ALL sweeps to convergence as a safety net (sprc rule)
                if n_spr == 0 or (g.hist[-1][0] == spr_name and g.last["moves"] > 0 and g.hist[-1][1] > 1.0): return A[spr_name]
            return stop()
        if "sprk" in kind and n_sprk < 6 and (n_sprk == 0 or g.last["moves"] > 0 or n_sprk < 2): return A["SPR_KW" if g.k_spr_frac else "SPR_K"]
        if ("_spr" in kind and not "_sprc" in kind or full) and (n_spr == 0 or (g.hist[-1][0] == spr_name and g.last["moves"] > 0)) and n_spr < 5: return A[spr_name]
        # 'sprc': SPR_ALL to convergence (no round cap; stop when a round gains < 1 LL unit) -- what the learned policy does
        if "GRAFT" in done_all and getattr(g, "graft_spr", "full") == "none": return stop()     # graft without a global SPR: the backbone's local repair only
        if "GRAFT" in done_all and getattr(g, "graft_spr", "full") == "local":                  # graft with LOCAL repair: the grafted cells re-placed at the SPR radius with jump targets (twice), refit, backbone, stop
            n_loc = done.count("REPLACE_G")
            if n_loc < 2 and not g.queue:
                w0 = g.lik.work; ll0 = g.ll; r = g._replace(radius=g.spr_radius, k_near=g.spr_jumps, tol=0.3, cells=g.grafted); g.hist.append(("REPLACE_G", round(g.ll - ll0, 2), round(g.lik.work - w0, 1))); g.moves_hist.append(r["moves"]); g.last = dict(g.last, moves=r["moves"])
                return pol(obs, legal, g)
            return stop()
        if "sprc" in kind and (n_spr == 0 or (seg_heat and n_spr <= g.anneal_rounds) or (g.hist[-1][0] == spr_name and g.last["moves"] > 0 and g.hist[-1][1] > max(1.0, g.spr_stop_frac * sum(r["gain"] for r in g.spr_rounds)))): return A[spr_name]   # spr_stop_frac: also stop when a round gains less than that fraction of all SPR gain so far
        return stop()
    return pol


def run_game(g: LikGame, policy, ds_idx=None, beta=None):
    obs = g.reset(ds_idx, beta); done = False
    while not done:
        a = policy(obs, g.legal(), g); obs, r, done, info = g.step(a)
    info["reward"] = info["ret"]; return info
