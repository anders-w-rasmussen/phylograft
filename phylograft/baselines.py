"""Baselines on the same observed counts: neighbour joining on hard-call Hamming distances, and CellPhy (RAxML-NG CellPhy
branch) in GL mode (per-site genotype likelihoods from a naive binomial caller, model GT16+FO) and GT mode (hard calls, GT16+FO+E)."""
import numpy as np, os, subprocess, tempfile, time
from scipy.stats import binom
from .tree import UTree
from .quartet import call_genotypes, hamming_distances, ham_matrix, k_smallest_stable

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELLPHY = os.path.join(HERE, "bin", "raxml-ng-cellphy-linux")


def neighbour_joining(D):
    """Saitou–Nei NJ on a distance matrix; returns UTree with leaves 0..n-1."""
    n = D.shape[0]; D = D.astype(float).copy(); ids = list(range(n)); t = UTree(); t._next = n
    for v in ids: t.adj[v] = set()
    while len(ids) > 3:
        m = len(ids); sub = D[np.ix_(ids, ids)]; r = sub.sum(1)
        Q = (m - 2) * sub - r[:, None] - r[None, :]; np.fill_diagonal(Q, np.inf)
        i, j = np.unravel_index(np.argmin(Q), Q.shape); a, b = ids[i], ids[j]; u = t._next; t._next += 1
        t._add_edge(a, u); t._add_edge(b, u)
        d_new = np.array([(D[a, k] + D[b, k] - D[a, b]) / 2 for k in ids])
        D = np.pad(D, ((0, 1), (0, 1))); D[u, ids] = d_new; D[ids, u] = d_new
        ids = [k for k in ids if k not in (a, b)] + [u]
    u = t._next; t._next += 1
    for v in ids: t._add_edge(v, u)
    return t


def nj_tree(ref, alt):
    return neighbour_joining(hamming_distances(call_genotypes(ref, alt)))


def genotype_PL(ref, alt, err=0.01):
    """Naive per-site PLs for 0/0, 0/1, 1/1 from a binomial read model (no ADO term: that is what CellPhy's +E / GL mode is for)."""
    cov = ref + alt
    ll = np.stack([binom.logpmf(alt, cov, err), binom.logpmf(alt, cov, 0.5), binom.logpmf(alt, cov, 1 - err)], -1)
    pl = np.rint(-10 * (ll - ll.max(-1, keepdims=True)) / np.log(10)).astype(int)
    return np.minimum(pl, 255), cov


def write_vcf(ref, alt, path, err=0.01, names=None):
    """VCF with GT:AD:DP:PL for CellPhy. Every candidate site is ref A / alt C on chr1 at increasing positions. Sample names
    default to c0..c{n-1}; pass the dataset's cell names so trees written with those names evaluate against this VCF."""
    n, m = ref.shape; pl, cov = genotype_PL(ref, alt, err); gt_idx = pl.argmin(-1); GT = ["0/0", "0/1", "1/1"]; names = [f"c{i}" for i in range(n)] if names is None else list(names)
    with open(path, "w") as f:
        f.write("##fileformat=VCFv4.2\n##contig=<ID=1>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"g\">\n"
                "##FORMAT=<ID=AD,Number=R,Type=Integer,Description=\"ad\">\n##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"dp\">\n"
                "##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"pl\">\n")
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(names) + "\n")
        for s in range(m):
            cells = ["./.:.:0:." if cov[i, s] == 0 else f"{GT[gt_idx[i, s]]}:{ref[i, s]},{alt[i, s]}:{cov[i, s]}:{','.join(map(str, pl[i, s]))}"
                     for i in range(n)]
            f.write(f"1\t{s + 1}\t.\tA\tC\t.\t.\t.\tGT:AD:DP:PL\t" + "\t".join(cells) + "\n")


def cellphy_tree(ref, alt, mode="GL", threads=2, seed=1, workdir=None, extra=()):
    """Run CellPhy; returns (UTree, seconds). mode GL: --prob-msa on, GT16+FO; mode GT: hard calls, GT16+FO+E."""
    n = ref.shape[0]; wd = workdir or tempfile.mkdtemp(prefix="cellphy_"); os.makedirs(wd, exist_ok=True); vcf = os.path.join(wd, "in.vcf"); write_vcf(ref, alt, vcf)
    model = "GT16+FO" if mode == "GL" else "GT16+FO+E"; prob = "on" if mode == "GL" else "off"
    cmd = [CELLPHY, "--search", "--msa", vcf, "--model", model, "--msa-format", "vcf", "--prob-msa", prob, "--prefix",
           os.path.join(wd, mode), "--threads", str(threads), "--seed", str(seed), "--redo", *extra]
    t0 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(r.stdout[-2000:] + r.stderr[-500:])
    nwk = open(os.path.join(wd, f"{mode}.raxml.bestTree")).read().strip()
    return UTree.from_newick(nwk, {f"c{i}": i for i in range(n)}), time.time() - t0
