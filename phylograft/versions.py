"""Method versions: every pinned configuration of the search, by name. `default()` is the most recent APPROVED one (benchmarked
on the sim6 regression suite and recorded in the README); candidates are selectable with --method but not the default."""
LATEST_APPROVED = "v4.3"

VERSIONS = {
    "v3.3": dict(status="superseded", date="2026-10-13", starts=1,
                 note="radius-3 SPR, 2 jump targets, full-pass partials, global build",
                 game=dict(spr_radius=3, spr_jumps=2, lazy=False, add_mode="global")),
    "v3.4": dict(status="superseded", date="2026-10-14", starts=1,
                 note="radius-5 SPR, 4 jump targets, lazy partials (closes the low-signal search gap)",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="global")),
    "v3.5": dict(status="superseded", date="2026-10-15", starts=4,
                 note="v3.4 search + best-of-4 starts; recall3 at 1,000 cells x 10k SNVs 0.82 (CellPhy on reads 0.74), 4-8x faster than CellPhy",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto")),
    "v3.7": dict(status="rejected", date="2026-10-16", starts=4, schedule="add4_rep_sprkca", learned=["proposer_r5_it1.pt"], policy="lik_policy_v5d_best.pt",
                 note="v3.6 engine + learned SPR proposer ordering ranked rounds before the certifying pass; regression suite: 0.001-0.014 below v3.6 with no wall gain (ranked-only variants: -0.01 to -0.03 on 10k/50k-site tiers); kept for reproducibility",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, proposer="proposer_r5_it1.pt", k_spr=16, sprk_patience=2)),
    "v3.8": dict(status="candidate", date="2026-10-16", starts=4, policy="lik_policy_v5d_best.pt", default_price=0.01, learned=["proposer_r5_it1.pt", "rep_it0.pt", "lik_policy_v5d_best.pt"],
                 note="the agent plays: the PPO policy chooses every search action at price 0.01 on the v3.6 engine with the learned proposers; 2,048 cells: same recall as the exhaustive engine at -5% work; regression suite in progress",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True)),
    "v3.6": dict(status="superseded", date="2026-10-16", starts=4,
                 note="v3.5 + dirty-set SPR, certificate-free convergence, incremental slot arrays, coarse-to-fine emission fit; regression suite: recall within 0.003 of v3.5 on every tier, 18-22% less work, ~1.7x faster at 2,048 cells",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, coarse_rounds=2, pend_grid=None)),   # pend_grid None = the 5-point pendant grid v3.6 shipped with; coarse_rounds=2 = the coarse-fit pass that produced the approved regression-suite trees (one round diverges from them)
    "v3.9": dict(status="superseded", date="2026-10-23", starts=4, schedule="add4_rep_refit_sprc_backbone",
                 note="v3.6 search + fused kernels, 2-point pendant grid {0.01, 0.1}, a REFIT of the emission model after re-placement, and one consensus-BACKBONE round (clades shared by all starts collapsed, radius-10 SPR on the skeleton) followed by re-placement + SPR again. Combined gate 2026-10-22/23 (paired vs v3.6, same replicates): sim6 100/500/1,000/2,000 cells x 10k sites recall3 0.907/0.896/0.872/0.848 vs 0.893/0.870/0.827/0.792 (half the gap to the likelihood optimum closed at 500-1,000 cells), base 64/256/2,048x4k within 0.002; work x0.87-1.0 (x0.3 at 2,048x4k from the expanding build); CLI check at 2,000 cells: recall3 0.79 vs 0.78, 86 min wall, 8.6 GB per start. v3.6 stays selectable (--method v3.6; same search on the new kernels, trees identical through 500 cells, within noise above)",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, coarse_rounds=2, pend_grid=(0.01, 0.1),
                           refit_max=2, backbone_max=1, backbone_cap=40, backbone_radius=10, backbone_rounds=8, merge_fork=False)),
    "v4.1": dict(status="superseded", date="2026-10-30", starts=4, schedule="add4_rep_refit_sprc_backbone",
                 note="v3.9 search on the compiled engine with the BACKBONE rebuilt for scale: the consensus skeleton (which collapses nothing above ~2,000 cells and degenerated into a radius-10 search of the full tree = half the work at 10,000 cells) is replaced by (i) a radius-10 local polish inside every maximal clade of <= 40 cells (rest of the tree fixed, likelihood exact) and (ii) up to two wide-radius re-placement passes of every cell (radius chosen so a cell's search ball has ~300 nodes at any n; the moves the old backbone made were single cells travelling 6-10+ edges); plus an SPR tail rule (stop when a round gains < 0.2% of the SPR gain so far) SPR and re-placement candidates are visited in tree (depth-first) order so consecutive candidates share their lazy partial recomputation (10k: SPR work 2,174 -> 1,675, REPLACE 856 -> 595, recall 54/95 vs 50, LL +1,780; the single largest lever at scale). Screen-then-verify rounds are implemented but off (a loss at 1k/2k).. Each pass is probed first (the least-confident 5% of cells / 10% of regions) and skipped when the probe finds nothing, so converged or easy data pays little. Above 1,000 cells only (backbone_units='auto'): below, the consensus skeleton is cheaper for the same recall and is kept. Needs no donor trees above the switch. Single-seed 2k: recall3 92/107 vs 91, LL +370, total work -20%.",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, coarse_rounds=2, pend_grid=(0.01, 0.1),
                           refit_max=2, backbone_max=1, backbone_cap=40, backbone_radius=10, backbone_rounds=8, merge_fork=False,
                           add_switch=400, backbone_units="auto", backbone_switch=1000, backbone_skeleton=False, backbone_polish=True, backbone_polish_caps=(40,), backbone_polish_radius=10, backbone_polish_rounds=4,
                           backbone_cells_radius=15, backbone_cells_ball=300, backbone_cells_knear=3, backbone_iters=2, backbone_iter_min=0.02, backbone_probe=0.05, backbone_probe_min=0.02, spr_stop_frac=0.0, screen="off", screen_acc=0.2, cand_order="dfs")),
    "v4.2": dict(status="candidate", date="2026-11-07", starts=4, schedule="add4_rep_refit_sprc_backbone",
                 note="v4.1 search with (i) the IDF-weighted alt-call SVD-256 cell embedding as the neighbour metric for jump targets, placement candidates and backbone relocation (dist='emb', computed in-run from the read counts; Hamming on hard calls ranked the true sister at median rank 24-47 vs 9-15), and (ii) the v4.1.1 timing fixes (O(depth) re-root in _apply_moves, cyclic GC frozen after the build). Paired one-start evidence (docs/design/embedding_prototype.md): 1k -4% work/-17% wall/+0.8 clades; 2k -11%/-25%/+2.0 clades (4/0/1); 10k two seeds +13 and +19 strong clades of 95 (54->67, 49->68), LL +1.4k/+2.0k, -16% work. Candidate until the 8-tier four-start gate and the cu01/cu03 pairs pass.",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, coarse_rounds=2, pend_grid=(0.01, 0.1),
                           refit_max=2, backbone_max=1, backbone_cap=40, backbone_radius=10, backbone_rounds=8, merge_fork=False,
                           add_switch=400, backbone_units="auto", backbone_switch=1000, backbone_skeleton=False, backbone_polish=True, backbone_polish_caps=(40,), backbone_polish_radius=10, backbone_polish_rounds=4,
                           backbone_cells_radius=15, backbone_cells_ball=300, backbone_cells_knear=3, backbone_iters=2, backbone_iter_min=0.02, backbone_probe=0.05, backbone_probe_min=0.02, spr_stop_frac=0.0, screen="off", screen_acc=0.2, cand_order="dfs", dist="emb")),
    "v4.1f": dict(status="candidate", date="2026-10-31", starts=4, schedule="add4_rep_refit_sprc_backbone",
                 note="v4.1 FAST: fixed-pass budget. SPR stops when a round gains < 10% of the SPR gain so far (3-4 rounds instead of 10-15: rounds 1-3 carry 90% of the gain, the tail re-scores ~2n candidates per round for ~1% of it) and the backbone makes one relocation pass instead of two. Makes every phase a fixed number of O(n) passes (the round count was the log n term). sim6 2k x 10k seed 1001: recall3 89/107 vs 88, work -30%, wall -23%.",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, coarse_rounds=2, pend_grid=(0.01, 0.1),
                           refit_max=2, backbone_max=1, backbone_cap=40, backbone_radius=10, backbone_rounds=8, merge_fork=False,
                           add_switch=400, backbone_units="auto", backbone_switch=1000, backbone_skeleton=False, backbone_polish=True, backbone_polish_caps=(40,), backbone_polish_radius=10, backbone_polish_rounds=4,
                           backbone_cells_radius=15, backbone_cells_ball=300, backbone_cells_knear=3, backbone_iters=1, backbone_iter_min=0.02, backbone_probe=0.05, backbone_probe_min=0.02, spr_stop_frac=0.1, screen="off", screen_acc=0.2, cand_order="dfs")),
    "v4.1sp": dict(status="candidate", date="2026-10-31", starts=4, schedule="add4_rep_refit_sprc_backbone",
                 note="v4.1 + SPARSE WALK: every local-SPR / re-placement candidate is scored on its ACTIVE sites only (sites with an alt read in the pruned subtree or in any block of <= 300 leaves hanging off the search region, plus sites with > 300 carriers) and the remaining sites are represented by a random sample of 1,000 with inflation weight; gains are taken relative to the current edge scored on the same sites, and the exact log-likelihood is resynced after every pass. Below 20,000 sites the walk stays dense. Kernel cost O(active) instead of O(m); exact on the active set, estimated on the rest. PILOT: accuracy vs truth and vs the dense search must be shown before any default use.",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, coarse_rounds=2, pend_grid=(0.01, 0.1),
                           refit_max=2, backbone_max=1, backbone_cap=40, backbone_radius=10, backbone_rounds=8, merge_fork=False,
                           add_switch=400, backbone_units="auto", backbone_switch=1000, backbone_skeleton=False, backbone_polish=True, backbone_polish_caps=(40,), backbone_polish_radius=10, backbone_polish_rounds=4,
                           backbone_cells_radius=15, backbone_cells_ball=300, backbone_cells_knear=3, backbone_iters=2, backbone_iter_min=0.02, backbone_probe=0.05, backbone_probe_min=0.02, spr_stop_frac=0.0, screen="off", screen_acc=0.2, cand_order="dfs", sparse=True, sparse_T=300, sparse_T_frac=0.125, sparse_sample=1000, sparse_carrier="any", sparse_min_m=20000, sparse_max_frac=0.1, sparse_max_radius=6)),
    "v4.1f1": dict(status="candidate", date="2026-10-31", starts=4, schedule="add4_rep_refit_sprc_backbone",
                 note="v4.1 FAST (gentler: tail rule 0.03): fixed-pass budget. SPR stops when a round gains < 10% of the SPR gain so far (3-4 rounds instead of 10-15: rounds 1-3 carry 90% of the gain, the tail re-scores ~2n candidates per round for ~1% of it) and the backbone makes one relocation pass instead of two. Makes every phase a fixed number of O(n) passes (the round count was the log n term). sim6 2k x 10k seed 1001: recall3 89/107 vs 88, work -30%, wall -23%.",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, coarse_rounds=2, pend_grid=(0.01, 0.1),
                           refit_max=2, backbone_max=1, backbone_cap=40, backbone_radius=10, backbone_rounds=8, merge_fork=False,
                           add_switch=400, backbone_units="auto", backbone_switch=1000, backbone_skeleton=False, backbone_polish=True, backbone_polish_caps=(40,), backbone_polish_radius=10, backbone_polish_rounds=4,
                           backbone_cells_radius=15, backbone_cells_ball=300, backbone_cells_knear=3, backbone_iters=1, backbone_iter_min=0.02, backbone_probe=0.05, backbone_probe_min=0.02, spr_stop_frac=0.03, screen="off", screen_acc=0.2, cand_order="dfs")),
    "v4.1fj2": dict(status="candidate", date="2026-10-31", starts=4, schedule="add4_rep_refit_sprc_backbone",
                 note="v4.1 FAST + jump screen keeping the 2 best of 4 jump targets after an unadjusted-partials placement score (the exact path transport then runs for 2 targets instead of 4): fixed-pass budget. SPR stops when a round gains < 10% of the SPR gain so far (3-4 rounds instead of 10-15: rounds 1-3 carry 90% of the gain, the tail re-scores ~2n candidates per round for ~1% of it) and the backbone makes one relocation pass instead of two. Makes every phase a fixed number of O(n) passes (the round count was the log n term). sim6 2k x 10k seed 1001: recall3 89/107 vs 88, work -30%, wall -23%.",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, coarse_rounds=2, pend_grid=(0.01, 0.1),
                           refit_max=2, backbone_max=1, backbone_cap=40, backbone_radius=10, backbone_rounds=8, merge_fork=False,
                           add_switch=400, backbone_units="auto", backbone_switch=1000, backbone_skeleton=False, backbone_polish=True, backbone_polish_caps=(40,), backbone_polish_radius=10, backbone_polish_rounds=4,
                           backbone_cells_radius=15, backbone_cells_ball=300, backbone_cells_knear=3, backbone_iters=1, backbone_iter_min=0.02, backbone_probe=0.05, backbone_probe_min=0.02, spr_stop_frac=0.1, screen="off", screen_acc=0.2, cand_order="dfs", lazy_jumps=2)),
    "v4.1g": dict(status="candidate", date="2026-10-30", starts=4, schedule="add4_rep_refit_sprc_backbone",
                 note="v4.1 + refine gate 5 (alternatives refined only within 5 LL units of the current edge's grid score; the current edge is never refined and a branch-length-only self-move does not count as a move). Single seed: LL +143 (1k) / +375 (2k) over the same search without the gate, at equal work.",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, coarse_rounds=2, pend_grid=(0.01, 0.1),
                           refit_max=2, backbone_max=1, backbone_cap=40, backbone_radius=10, backbone_rounds=8, merge_fork=False, refine_gate=5.0,
                           add_switch=400, backbone_units="auto", backbone_switch=1000, backbone_skeleton=False, backbone_polish=True, backbone_polish_caps=(40,), backbone_polish_radius=10, backbone_polish_rounds=4,
                           backbone_cells_radius=15, backbone_cells_ball=300, backbone_cells_knear=3, backbone_iters=2, backbone_iter_min=0.02, backbone_probe=0.05, backbone_probe_min=0.02, spr_stop_frac=0.0, screen="off", screen_acc=0.2, cand_order="dfs")),
    "v4.1s": dict(status="candidate", date="2026-10-30", starts=4, schedule="add4_rep_refit_sprc_backbone",
                 note="v4.1 + site sketch: the build and the search up to the first convergence run on a carrier-stratified random 20% of the sites (each start draws its own mask = site-bagged starts), then the error model is refitted on all sites and the post-build phases are replayed on the full objective. Attacks the site axis of real cohorts. sim6 1,000 x 50k (one seed): recall 274-284/330 vs 281, wall -10..-20%.",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, coarse_rounds=2, pend_grid=(0.01, 0.1),
                           refit_max=2, backbone_max=1, backbone_cap=40, backbone_radius=10, backbone_rounds=8, merge_fork=False,
                           add_switch=400, backbone_units="auto", backbone_switch=1000, backbone_skeleton=False, backbone_polish=True, backbone_polish_caps=(40,), backbone_polish_radius=10, backbone_polish_rounds=4,
                           backbone_cells_radius=15, backbone_cells_ball=300, backbone_cells_knear=3, backbone_iters=2, backbone_iter_min=0.02, backbone_probe=0.05, backbone_probe_min=0.02, spr_stop_frac=0.0, screen="off", screen_acc=0.2, cand_order="dfs",
                           sketch_frac=0.2, sketch_until="spr")),
    "v4.1sl": dict(status="candidate", date="2026-10-30", starts=4, schedule="add4_rep_refit_sprc_backbone",
                 note="v4.1 + site sketch with a LIGHT replay (after the sketch: full-site refit + backbone repair, then SPR to convergence; no re-placement passes): the build and the search up to the first convergence run on a carrier-stratified random 20% of the sites (each start draws its own mask = site-bagged starts), then the error model is refitted on all sites and the post-build phases are replayed on the full objective. Attacks the site axis of real cohorts. sim6 1,000 x 50k (one seed): recall 274-284/330 vs 281, wall -10..-20%.",
                 game=dict(spr_radius=5, spr_jumps=4, lazy=True, add_mode="auto", dirty=True, dirty_cert=False, incremental=True, coarse_fit=True, coarse_rounds=2, pend_grid=(0.01, 0.1),
                           refit_max=2, backbone_max=1, backbone_cap=40, backbone_radius=10, backbone_rounds=8, merge_fork=False,
                           add_switch=400, backbone_units="auto", backbone_switch=1000, backbone_skeleton=False, backbone_polish=True, backbone_polish_caps=(40,), backbone_polish_radius=10, backbone_polish_rounds=4,
                           backbone_cells_radius=15, backbone_cells_ball=300, backbone_cells_knear=3, backbone_iters=2, backbone_iter_min=0.02, backbone_probe=0.05, backbone_probe_min=0.02, spr_stop_frac=0.0, screen="off", screen_acc=0.2, cand_order="dfs",
                           sketch_frac=0.2, sketch_until="spr", sketch_replay="light")),
}


# v4.3 candidate (2026-11-09, docs/design/parallel_track.md): the v4.2 search on one node's cores. Nothing in the model or the move
# set changes; three scheduling changes do: (i) region SPR / re-placement / backbone polish of disjoint clades in 16 forked workers
# (region caps scale with the cell count), (ii) the global SPR sweep scores 16 candidates at a time against the same tree, (iii)
# above 4,000 cells the build runs as 16 cluster builders joined by maximum-likelihood placement (below that the join costs more
# than it saves; on wide real matrices builders lost outright). On matrices wider than 20,000 sites the in-search emission fits use
# a stratified 10% site sample, with one full-site fit before STOP. Trees are deterministic given the seed and the worker count.
VERSIONS["v4.3r"] = dict(status="rejected", date="2026-11-09", starts=4, schedule=VERSIONS["v4.2"]["schedule"],
                        note="v4.2 search parallelised on one node: region SPR / re-placement / backbone polish in 16 forked workers, 16-candidate batched SPR sweep, 16 cluster builders above 4,000 cells, 10% site sample for in-search emission fits above 20,000 sites. Single-start evidence so far: sim6 10k x 10k 2,239 s vs 6,240 s (recall3 0.758 vs 0.716), 20k 6,905 vs 17,549 s, SMART-PTA cu01/cu08/cu03 2.2-3.0x. This is the preset as first registered under the name v4.3; it did not pass its gates (2,000 cells: exact strong recall below v4.2; 5,000+: wall ratio short of 2) and is kept for reproducibility. The name v4.3 now belongs to the preset below.",
                        game=dict(VERSIONS["v4.2"]["game"], region_workers=16, spr_batch_k=16, builders=16, builders_switch=4000, fit_site_frac="auto"))

# v4.3 (2026-11-13): v4.3r plus two repair stages, with the schedule set by size (docs/design/parallel_track.md, "Lock of v4.3").
# (i) Far sweep (farsweep.py): a whole-tree screen for subtrees whose best attachment is far away, followed by exact scoring of
# the screened moves in 3 workers; run once on the built tree and once on the converged tree. (ii) Big-subtree stage: long moves
# of large subtrees on the converged tree, after the end sweep. Both need at least 16 cells and are skipped below that.
# (iii) Re-placement runs only ahead of SPR (rep_lead), which removes the path on which a bootstrap replicate could stop after one
# SPR round. (iv) Above 4,000 cells, where the build runs as cluster builders, the re-placement and backbone stages are dropped:
# the sweep after the build does their work there at lower cost. At or below 4,000 cells they are kept: without them the
# common-model likelihood is lower at 1,000 and 2,000 cells (20 paired replicates per size, -21 / -55, 3.4 and 4.1 se).
# (v) Below 1,000 cells the search runs in one process per start, as v4.2 does, with the two sweeps added: the workers do not
# save time there (0.6 to 1.0 of the v4.2 wall at 100 and 500 cells) and every arm that ran them was 0.005 to 0.008 lower on the
# transfer index at 500 cells. So the bands are: < 1,000 serial; 1,000 to 4,000 workers, all stages; > 4,000 workers, builders,
# no re-placement or backbone. Model and move set are the same in all three.
VERSIONS["v4.3s"] = dict(status="candidate", date="2026-11-13", starts=4, starts_above=dict(cells=999, starts=1), schedule=VERSIONS["v4.2"]["schedule"],
                        note="v4.2 search parallelised on one node (16 workers per start: region SPR / re-placement / backbone polish, 16-candidate batched SPR sweep, 16 cluster builders above 4,000 cells, 10% site sample for in-search emission fits above 20,000 sites) plus a far sweep after the build and at convergence and a big-subtree stage at convergence; above 4,000 cells re-placement and backbone are dropped; below 1,000 cells the search runs in one process per start (no workers) with the same sweeps. Candidate until gate 43d and the approval list are read.",
                        game=dict(VERSIONS["v4.3r"]["game"], far_sweeps=1, far_at="build,end", far_par=3, big_at="end", big_par=1, rep_lead=1,
                                  above=dict(cells=4000, game=dict(rep_max=0, backbone_max=0)),
                                  below=dict(cells=1000, game=dict(region_workers=0, spr_batch_k=0, fit_site_frac=1.0))))

# v4.3 as released (2026-11-13): v4.3s with the far sweep and the big-subtree stage off below 500 cells, so that band is the v4.2
# search (serial, embedding metric) with rep_lead. Four bands: < 500 cells serial, no sweeps; 500 to 999 serial with the sweeps;
# 1,000 to 4,000 workers, all stages; > 4,000 workers, builders, no re-placement or backbone. Why 500: with the sweeps on, the
# 16-cell DLD-1 best tree of 8 starts was 5.0 log-likelihood units below the v4.1 / v4.2 one, and at 100 cells the sweeps bought
# no accuracy (300 paired replicates); on the 608-cell SMART-PTA donor cu01 they removed starts trapped about 1,450 units low
# (0 of 4 trapped with, 3 of 8 without). `phylograft run --sweeps on|off` overrides the size rule in either direction.
# Names used while this was gated: v4.3s ran in gate 43d as "v4.3" (run directories tagged v43); v4.3b = sweeps off below 1,000
# cells (tagged v43b). The released v4.3 equals v4.3b below 500 cells and v4.3s from 500 cells up.
_SER = dict(region_workers=0, spr_batch_k=0, fit_site_frac=1.0)
VERSIONS["v4.3b"] = dict(VERSIONS["v4.3s"], note=VERSIONS["v4.3s"]["note"].replace("with the same sweeps", "without the sweeps (the v4.2 search)"),
                         game=dict(VERSIONS["v4.3s"]["game"], below=dict(cells=1000, game=dict(_SER, far_sweeps=0, big_at=""))))
VERSIONS["v4.3"] = dict(VERSIONS["v4.3s"], status="approved", note=VERSIONS["v4.3s"]["note"].replace("with the same sweeps", "with the same sweeps from 500 cells, without them (the v4.2 search) below 500").replace(" Candidate until gate 43d and the approval list are read.", " Approved 2026-11-13 (gate 43d, approval list A-F in docs/design/parallel_track.md); one start with 16 workers from 1,000 cells, four serial starts below."),
                        game=dict(VERSIONS["v4.3s"]["game"], below=[dict(cells=1000, game=_SER), dict(cells=500, game=dict(far_sweeps=0, big_at=""))]))

# v4.4 (candidate): the v4.3 search, plus `--sites variant` for input that holds only the sites a caller reported (ascertain.py): the
# likelihood then covers the whole genome, with the germline as a leaf. With `--sites all` (default) it is v4.3, tree for tree.
VERSIONS["v4.4"] = dict(VERSIONS["v4.3"], date="2026-12-15", status="candidate", variant_only=True, note="v4.3 search; --sites variant: likelihood of the whole genome for variant-only input, germline leaf inside the search; --samples colonies: no dropout, no amplification error, read error 1%. With --sites all identical to v4.3.")


def default(): return LATEST_APPROVED


def config(name=None):
    name = name or LATEST_APPROVED
    if name not in VERSIONS: raise KeyError(f"unknown method {name!r}; known: {', '.join(VERSIONS)}")
    return name, VERSIONS[name]


def starts(name, n=None):
    """Default number of starts of a method on n cells (a method may run fewer starts above a size: `starts_above`)."""
    v = VERSIONS[name]; sa = v.get("starts_above")
    return sa["starts"] if (sa is not None and n is not None and n > sa["cells"]) else v["starts"]


def schedule(name): return VERSIONS[name].get("schedule", "add4_rep_sprc")


def game_kwargs(name, n):
    """LikGame keyword arguments for a method on n cells (add_mode 'auto': the expanding local build above 1,000 cells; model
    file names resolve to the bundled models)."""
    import os
    kw = dict(VERSIONS[name]["game"]); M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    for k in ("proposer", "rep_proposer", "add_proposer"):
        if kw.get(k) and not os.path.isabs(kw[k]): kw[k] = os.path.join(M, kw[k])
    add_switch = kw.pop("add_switch", 1000)                                             # cells above which the build places locally (expand) instead of scanning every edge (global)
    if kw.get("add_mode") == "auto": kw["add_mode"] = "expand" if n > add_switch else "global"
    bs = kw.pop("builders_switch", None)                                                # cells above which the build runs as parallel cluster builders
    if bs is not None and n <= bs: kw["builders"] = 0
    ab = kw.pop("above", None)                                                          # dict(cells=N, game={...}): keyword arguments that replace the preset's above N cells (schedule by size)
    if ab is not None and n > ab["cells"]: kw.update(ab["game"])
    be = kw.pop("below", None)                                                          # dict(cells=N, game={...}): the same for fewer than N cells
    for b in ([be] if isinstance(be, dict) else be or []):                              # a list of bands is applied in order (widest first)
        if n < b["cells"]: kw.update(b["game"])
    sw = os.environ.get("PHYLO_SWEEPS", "").lower()                                     # `phylograft run --sweeps on|off`: far sweep and big-subtree stage forced on or off at any size (default: the preset's rule by size)
    base = VERSIONS[name]["game"]
    if sw in ("on", "off") and base.get("far_sweeps"):
        kw["far_sweeps"], kw["big_at"] = (base["far_sweeps"], base.get("big_at", "")) if sw == "on" else (0, "")
    w = os.environ.get("PHYLO_WORKERS")                                                 # `phylograft run --workers N`: worker processes of the parallel stages (default: the preset's). The regions follow the worker count, so the tree can differ from the default's
    if w and kw.get("region_workers"):
        kw["region_workers"] = max(1, int(w))
        if kw.get("builders"): kw["builders"] = max(1, int(w))
    if kw["add_mode"] == "expand": kw.setdefault("add_knear", 4); kw.setdefault("add_radius", 6)
    return kw


def policy_game_kwargs(name, n):
    """LikGame keyword arguments for the price-aware mode (the PPO policy in charge): the method's engine plus the learned
    proposers and the action set the policy was trained with (cascade actions, ranked slices of 16, expanding build)."""
    import os
    kw = game_kwargs(name, n); M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    kw.update(proposer=os.path.join(M, "proposer_r5_it1.pt"), rep_proposer=os.path.join(M, "rep_it0.pt"), k_spr=16, k_spr_frac=0.2, sprk_patience=2, rep_mass=0.98, k_rep_frac=1.0, add_mode="expand", add_knear=4, add_radius=6, force_add="ADD_4", spr_rank="proposer", rep_rank="proposer")
    return kw


def policy_file(name):
    import os
    p = VERSIONS[name].get("policy")
    if p is None: raise KeyError(f"method {name} has no price-aware policy; use v3.7 or later")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", p)
