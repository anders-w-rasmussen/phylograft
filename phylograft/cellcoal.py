"""CellCoal (Posada 2020) as an independent simulator: coalescent tree with exponential growth, ISM diploid mutations, per-cell
ADO, amplification error, overdispersed coverage, sequencing error, optional doublets; read counts + true genotypes + true tree
in its VCF. simulate() runs the binary, load() turns a run into the dataset dict the rest of the code uses (ref/alt counts,
sim.Tree with the outgroup removed, per-branch true mutation counts) and writes a VCF without the healthy outgroup for CellPhy."""
import os, re, re, subprocess, numpy as np
from .sim import Tree

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CELLCOAL = os.path.join(HERE, "ext", "CellCoal", "bin", "cellcoal-1.2.0")
SCENARIOS = {  # name -> extra flags. Shared: Ne 1e4, growth 1e-3, DNA alphabet, ISM diploid, coverage 10 (overdispersion 5), seq error 1%
    "base": ["-P0.2", "0.01", "-A0.01", "0.001", "0"],                                   # per-cell ADO ~ 0.2, 1% amplification error
    "noisy": ["-P0.25", "0.02", "-A0.02", "0.002", "0", "-B0.05", "0.0025", "-I0.5", "0.05"],   # + 5% doublets, allelic imbalance
    "cu03like": ["-P0.22", "0.01", "-A0.002", "0.001", "0"],
    "cu03star": ["-P0.22", "0.01", "-A0.002", "0.001", "0"],                              # same observation model on a STAR-LIKE genealogy (growth 0.1): masked carrier spectrum 1:15% 2:44% 3-5:29% 6-20:8% >20:5% = cu03's (17/45/29/7/<1)                              # SMART-PTA-like calls: ADO 0.22 (cu03 fit), amplification error 0.2% (clean calls); use with cov=15, seq_err=0.005 and a site_mask (make_site_mask: drop unseen sites + 85% of singletons)
}
# The CellPhy paper's simulation sets 4-6 (github amkozlov/cellphy-paper, scripts/01_sim_cellcoal/sim{4,5,6}.sh), verbatim flags:
# finite-sites GTnR (COSMIC signature 1 rate matrix) + Gamma, growth 1e-4, mutation rate 1e-6 per site (sites = genome length -l,
# SNVs arise from the process), depth 5x (overdispersion 5), ADO 0.10 (fixed), amplification error 0.05, sequencing error 0.01.
PAPER_COMMON = ["-e10000", "-g1.0e-04", "-k1.0e-02", "-i1.0", "-b1", "-u1e-06", "-m2", "-p1", "-f0.3", "0.2", "0.2", "0.3", "-a1.0", "-r0.00", "0.03", "0.12", "0.04", "0.11", "0.00", "0.02", "0.68", "0.68", "0.02", "0.00", "0.11", "0.04", "0.12", "0.03", "0.00", "-C5", "-V5", "-1", "-2", "-3", "-4", "-6", "-9", "-v", "-x", "-y1"]
PAPER = {"sim6": ["-D0.10", "-E0.01", "-A0.05", "0.01", "0"]}                               # sim4/sim5 grids: paper_flags(D=, E=, A=, B=)


def paper_flags(D=0.10, E=0.01, A=0.05, B=None):
    """Flags of a CellPhy-paper NGS scenario (sets 4-6) with ADO D, sequencing error E, amplification error A, doublet rate B."""
    return [f"-D{D:.2f}", f"-E{E:.2f}", f"-A{A:.2f}", "0.01", "0"] + ([f"-B{B:.2f}"] if B is not None else [])


SCENARIO_GROWTH = {"cu03star": 0.1}


def simulate(n, seed, out_dir, scenario="base", n_mut=None, cov=10, seq_err=0.01, sites=None, growth=None, ne=10000):
    """Run CellCoal: n cells, n_mut SNVs (default 32 per cell, i.e. ~2000 at 64 cells, like our own simulator), into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    if scenario in PAPER or scenario.startswith("paper:"):                                   # CellPhy-paper scenario: sites = genome length, SNVs from the mutation rate
        flags = PAPER[scenario] if scenario in PAPER else paper_flags(**{k: float(v) for k, v in (kv.split("=") for kv in scenario[6:].split(","))})
        cmd = [CELLCOAL, "-n1", f"-s{n}", f"-l{sites or 10000}"] + PAPER_COMMON + flags + [f"-#{seed}", "-oresults"]
    else:
        n_mut = n_mut or 32 * n; growth = SCENARIO_GROWTH.get(scenario, 1e-3) if growth is None else growth
        cmd = [CELLCOAL, "-n1", f"-s{n}", f"-l{n_mut}", f"-j{n_mut}", f"-e{ne}", f"-g{growth:g}", "-b1", f"-C{cov}", "-V5", f"-E{seq_err}", "-1", "-6", "-y1", f"-#{seed}", "-oresults"] + SCENARIOS[scenario]
    r = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True, errors="replace"); R = f"{out_dir}/results"
    for sub, name in (("vcf_dir", "vcf"), ("trees_dir", "trees")):                        # the paper's flag set writes per-replicate files into *_dir folders; expose them under the flat names load() expects
        if not os.path.exists(f"{R}/{name}") and os.path.isdir(f"{R}/{sub}"):
            fs = sorted(os.listdir(f"{R}/{sub}"))
            if fs: os.symlink(f"{sub}/{fs[0]}", f"{R}/{name}")
    if not os.path.exists(f"{R}/vcf"): raise RuntimeError(r.stdout[-1500:])
    ok = r.returncode == 0 and os.path.getsize(os.path.realpath(f"{R}/vcf")) > 0
    if ok:                                                                                 # a killed CellCoal (OOM) leaves a truncated VCF: require the header and a final newline
        with open(f"{R}/vcf", "rb") as fh: head = fh.read(1 << 20); fh.seek(-1, 2); last = fh.read(1)
        ok = b"#CHROM" in head and last == b"\n"
    if not ok:
        os.remove(f"{R}/vcf") if os.path.islink(f"{R}/vcf") else None
        raise RuntimeError(f"CellCoal failed or was killed (returncode {r.returncode}; truncated VCF): {r.stderr[-800:]} {r.stdout[-800:]}")
    return f"{out_dir}/results"


def _parse_newick(s):
    """Newick -> (children, name, length) nested tuples."""
    pos = [0]
    def node():
        kids = []
        if s[pos[0]] == "(":
            pos[0] += 1
            while True:
                kids.append(node())
                if s[pos[0]] == ",": pos[0] += 1; continue
                assert s[pos[0]] == ")"; pos[0] += 1; break
        m = re.match(r"[^:,();]*", s[pos[0]:]); name = m.group(0); pos[0] += len(name); length = 0.0
        if pos[0] < len(s) and s[pos[0]] == ":":
            m = re.match(r":([-\d.eE+]+)", s[pos[0]:]); length = float(m.group(1)); pos[0] += len(m.group(0))
        return (kids, name, length)
    return node()


def _to_tree(root, cell_ids):
    """Nested newick tuple (outgroup already removed) -> sim.Tree: leaves 0..n-1 by cell id, internals in postorder, root = 2n-2."""
    n = len(cell_ids); parent = np.full(2 * n - 1, -1); blen = np.zeros(2 * n - 1); nxt = [n]
    def rec(nd):
        kids, name, length = nd
        if not kids: v = cell_ids[re.sub(r"\D", "", name)]
        else:
            ch = [rec(k) for k in kids]
            while len(ch) > 2: a, b = ch.pop(), ch.pop(); w = nxt[0]; nxt[0] += 1; parent[a] = w; parent[b] = w; ch.append(w)   # binarise if needed
            v = nxt[0]; nxt[0] += 1
            for c in ch: parent[c] = v
        blen[v] = length; return v
    r = rec(root); assert r == 2 * n - 2, (r, n); return Tree(n=n, parent=parent, blen=blen)


def load(res_dir, drop_outgroup=True, variant_only=False):
    """Parse a CellCoal results folder -> ds dict (ref, alt (n, m) int32, tree, branch_mut, true_geno (n, m) 0/1, sites,
    cell_names) and write <res_dir>/tumor.vcf (CellCoal's VCF without the healthy cell) for CellPhy. Streams the VCF (the
    paper's 50k-site runs at 1,000 cells are 13 fields x 50M cell-sites: holding the parsed lines would take tens of GB)."""
    def records(path):
        with open(path, errors="replace") as fh:
            for l in fh:
                if l.startswith("#CHROM") or (l[:1].isdigit() and "\t" in l): yield l
    it = records(f"{res_dir}/vcf"); header = next(it).rstrip("\n").split("\t"); samples = header[9:]; keep = [i for i, s in enumerate(samples) if not s.startswith("healthy")]
    names = [samples[i] for i in keep]; cell_ids = {re.sub(r"\D", "", nm): i for i, nm in enumerate(names)}; n = len(names)   # keyed by the numeric id (VCF: tumcell0011, tree: cell0011)
    ref, alt, tg, g0s, g1s = [], [], [], [], []; BASES = "ACGT"; GEN = ["AA", "AC", "AG", "AT", "CC", "CG", "CT", "GG", "GT", "TT"]; kept_alt = []; kept_idx = []
    for li, l in enumerate(it):
        f = l.rstrip("\n").split("\t"); R = f[3]; fmt = f[8].split(":"); iRC = fmt.index("RC"); iTG = fmt.index("TG"); iG = fmt.index("G10") if "G10" in fmt else None
        cells = [f[9 + i].split(":") for i in keep]
        if variant_only:                                                                   # keep sites where some cell's CALLED (ML) genotype carries a non-ref allele -- what a caller would report
            iGT = fmt.index("GT")
            if not any(any(a not in ("0", ".") for a in re.split(r"[|/]", c[iGT])) for c in cells): continue
        rc = np.array([[int(x) for x in c[iRC].split(",")] for c in cells], np.int32)      # (n, 4)
        tot = rc.sum(0); tot[BASES.index(R)] = -1; A = BASES[int(np.argmax(tot))]          # called ALT = most-read non-ref base
        if iG is not None:   # CellCoal's own genotype log10-likelihoods for ref/ref and ref/alt (its ADO + amplification + sequencing error model)
            jR, jA = GEN.index("".join(sorted(R + R))), GEN.index("".join(sorted(R + A))); g0s.append(np.array([float(c[iG].split(",")[jR]) for c in cells], np.float32)); g1s.append(np.array([float(c[iG].split(",")[jA]) for c in cells], np.float32))
        ref.append(rc[:, BASES.index(R)]); alt.append(rc[:, BASES.index(A)]); tg.append(np.array([int(any(b != R for b in c[iTG].replace("|", "").replace("/", ""))) for c in cells], np.int8))
        kept_alt.append(A); kept_idx.append(li)
    ref = np.array(ref).T.astype(np.int32); alt = np.array(alt).T.astype(np.int32); true_geno = np.array(tg).T.astype(np.int8)
    nwk = [l.strip() for l in open(f"{res_dir}/trees") if l.strip().startswith("(")][0]; root = _parse_newick(nwk)
    if drop_outgroup:
        kids = [k for k in root[0] if k[1] != "outgcell"]; assert len(kids) == 1, "expected (tumor_mrca, outgcell)"; root = (kids[0][0], kids[0][1], 0.0)
    tree = _to_tree(root, cell_ids); below = tree.leaves_below(); clade = {frozenset(below[v]): v for v in range(2 * n - 1)}
    site_keep = None
    if os.path.exists(f"{res_dir}/site_mask.npy"):                                         # optional site filter (make_site_mask): the search, the truth sets and branch_mut all see the kept sites only
        site_keep = np.load(f"{res_dir}/site_mask.npy").astype(bool); assert site_keep.shape[0] == ref.shape[1], "site_mask.npy does not match the VCF"
        ref = np.ascontiguousarray(ref[:, site_keep]); alt = np.ascontiguousarray(alt[:, site_keep]); true_geno = np.ascontiguousarray(true_geno[:, site_keep])
        if g0s: g0s = [g for g, k in zip(g0s, site_keep) if k]; g1s = [g for g, k in zip(g1s, site_keep) if k]
    branch_mut = np.zeros(2 * n - 1, int); unmatched = 0
    for s in range(true_geno.shape[1]):
        mut = frozenset(np.flatnonzero(true_geno[:, s]).tolist())
        if mut in clade: branch_mut[clade[mut]] += 1
        else: unmatched += 1
    vcf = f"{res_dir}/tumor.vcf"; want = dict(zip(kept_idx, kept_alt)); li = -1
    with open(vcf, "w") as out, open(f"{res_dir}/vcf", errors="replace") as fh:
        for l in fh:
            if l.startswith("##"):
                if variant_only and l.startswith("##FORMAT") and not any(l.startswith(f"##FORMAT=<ID={k},") for k in ("GT", "DP", "RC", "G10")): continue
                out.write(l); continue
            if l.startswith("#CHROM"): f = l.rstrip("\n").split("\t"); out.write("\t".join(f[:9] + [f[9 + i] for i in keep]) + "\n"); continue
            if not (l[:1].isdigit() and "\t" in l): continue
            li += 1
            if variant_only and li not in want: continue
            f = l.rstrip("\n").split("\t")
            if not variant_only: out.write("\t".join(f[:9] + [f[9 + i] for i in keep]) + "\n"); continue
            # paper scenarios: CellCoal's raw VCF lists every non-ref base as ALT and 13 FORMAT fields, which CellPhy's reader chokes on;
            # write a biallelic record (ALT = called alt base, GT recoded 0/1, GT:DP:RC:G10 with the full 10-genotype G10 kept)
            fmt = f[8].split(":"); j = {k: fmt.index(k) for k in ("GT", "DP", "RC", "G10")}; A = want[li]; cells = []
            for i in keep:
                c = f[9 + i].split(":"); gt = c[j["GT"]].replace("|", "/"); gt = "./." if "." in gt else "/".join(sorted("0" if x == "0" else "1" for x in gt.split("/")))
                cells.append(":".join([gt, c[j["DP"]], c[j["RC"]], c[j["G10"]]]))
            out.write("\t".join(f[:4] + [A, f[5], f[6], f[7], "GT:DP:RC:G10"] + cells) + "\n")
    gl = (np.stack([np.array(g0s).T, np.array(g1s).T], -1).astype(np.float64) * np.log(10)) if g0s else None
    return dict(ref=ref, alt=alt, gl=gl, tree=tree, branch_mut=branch_mut, true_geno=true_geno, sites=(np.flatnonzero(site_keep) if site_keep is not None else np.arange(ref.shape[1])), cell_names=names, vcf=vcf, unmatched=unmatched, newick=nwk)


def make_site_mask(res_dir, keep_singletons=0.15, seed=0, min_alt=2, vaf=0.2):
    """Caller-like site filter for a simulated cohort: a site is kept if a caller would see it (>= 1 cell with min_alt alt reads
    at VAF >= vaf) and, when only ONE cell carries it, with probability keep_singletons (a classifier drops most singletons).
    Writes <res_dir>/site_mask.npy, which load() applies to every array. Returns the mask."""
    import os as _os
    if _os.path.exists(f"{res_dir}/site_mask.npy"): _os.remove(f"{res_dir}/site_mask.npy")
    ds = load(res_dir); ref, alt = ds["ref"], ds["alt"]; calls = (alt >= min_alt) & (alt >= vaf * np.maximum(ref + alt, 1)); k = calls.sum(0)
    rng = np.random.default_rng(seed); keep = k >= 2; single = k == 1; keep |= single & (rng.random(k.shape[0]) < keep_singletons)
    np.save(f"{res_dir}/site_mask.npy", keep); return keep
