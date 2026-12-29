"""Variant-only input (`phylograft run --sites variant`): the genome sites that are NOT in the file are data too.

A caller writes a site to the VCF when at least one cell shows the variant. A likelihood summed over the written sites alone treats
them as if they were the whole genome: every site has a mutation, so branches come out far too long, repeated mutations become
cheap, and a true branch with few mutations can be traded for repeated ones elsewhere. This module supplies the missing part.

    G     genome sites that could have been called (`--genome-sites`, default 2.7e9)
    m     sites in the file
    L_s   likelihood of the reads at site s given the tree
    Q     probability, given the same tree, that a site is NOT written: no cell reaches k alternative reads

    log-likelihood of the whole genome  =  sum over the m written sites of log L_s  +  (G - m) log Q

All G - m unwritten sites have the same Q, so Q is computed once, as the likelihood of ONE extra site, and enters every sum with
weight G - m. At that extra site cell i contributes the pair (1 - c0_i, 1 - c1_i): the chance that it does not reach k
alternative reads if it carries the reference genotype (0) or the mutation (1), averaged over the cell's own read depths.

Three consequences, none of them a tuning choice:
  * The germline genotype is known at somatic sites, so it is a leaf of the tree with state 0 at every site (the `--outgroup` sample,
    or an added leaf). Without it "every cell mutated, dropout in a few" would compete with "a mutation on the trunk".
  * Branch lengths stay in mutations per WRITTEN site (the substitution rate is multiplied by m / G), so every length constant of the
    search keeps its meaning.
  * An error that makes a reference cell look mutated happens per genome site, like a mutation, so its rate is multiplied by the same m / G;
    an error that distorts a cell that does carry the mutation (allelic dropout, odd allele fraction) happens per mutation and is not.
    One fitted outlier fraction and one fitted amplification-error fraction serve both, as in the uncorrected model.

k is read off the file: the largest k for which at least 99% of the sites have a cell with k or more alternative reads."""
import numpy as np

GENOME_SITES = 2.7e9
KEEP_SHARE = 0.99


class Unseen:
    """The unwritten sites of one data set. Per cell, averaged over its read depths at the written sites: P(>= k alternative reads)
    when both alleles were read (`both`: allele fraction 1/2), when only the mutated one was (`single`: every read alternative), for an
    outlier (`outlier`: any allele fraction equally likely) and after an amplification error (`amplified`: allele fraction amp_f).
    root: index of the germline leaf. colonies: the samples are colonies, not single cells (see `Lik`)."""
    def __init__(self, ref, alt, genome=GENOME_SITES, root=None, amp_f=0.25, colonies=False):
        from scipy.stats import binom
        n, m = ref.shape; cells = np.arange(n) != (-1 if root is None else root); top = np.sort(alt[cells].max(0)); self.genome = float(genome); self.root = root
        k = int(top[int((1 - KEEP_SHARE) * m)])
        if k < 1: raise ValueError("more than 1% of the sites have no alternative read in any cell: this is not variant-only input (use --sites all)")
        if not self.genome > m: raise ValueError(f"--genome-sites {genome:g} must exceed the {m} sites in the file")
        self.k = k; dep = (ref + alt).astype(np.int64); D = np.arange(int(dep.max()) + 1); H = np.stack([np.bincount(x, minlength=len(D)) for x in dep]) / m
        ok = D >= k; f = lambda p: H @ np.where(ok, binom.sf(k - 1, D, p), 0.0)
        self.both = f(0.5); self.single = H @ ok.astype(float); self.outlier = H @ np.where(ok, (D - k + 1) / (D + 1.0), 0.0); self.amplified = f(amp_f); self.colonies = colonies

    def share(self, m): return m / self.genome

    def extend(self, E, lc, ado, rho, amp):
        """Leaf likelihoods E (n, m, 2) with the extra site appended and the germline leaf fixed at state 0; lc: their per-cell log scales.
        rho, amp: the fitted fractions (per written site); ado: dropout per cell."""
        n, m = E.shape[:2]; s = self.share(m); out = np.empty((n, m + 1, 2)); out[:, :m] = E; lc = lc.copy()
        hit = ((1 - ado) ** 2 * self.both + ado * (1 - ado) * self.single) / (1 - ado ** 2)                  # both alleles read, or one given allele dropped (the model of Lik._emission_np)
        out[:, m, 0] = 1 - ((1 - rho * s) * amp * s * self.amplified + rho * s * self.outlier)
        out[:, m, 1] = 1 - ((1 - rho) * hit + rho * self.outlier)
        if self.root is not None: out[self.root] = (2.0, 0.0); lc[self.root] = 0.0                                   # 1 / P(state 0) = 2: every likelihood is given the germline genotype
        return out, lc


def with_germline(ds, name="germline", genome=GENOME_SITES, colonies=False):
    """The data set with the germline leaf added as its last row, and its Unseen. The leaf's read counts (the mean depth, all
    reference) serve only the distance heuristics; its state is fixed by `Unseen.extend`."""
    if "gl" in ds: raise ValueError("--sites variant needs read counts (AD); genotype likelihoods (PL) do not say which sites would have been written")
    if name in ds["cell_names"]: raise ValueError(f"a cell is already named {name!r}")
    m = ds["ref"].shape[1]; depth = np.maximum(1, np.rint((ds["ref"] + ds["alt"]).mean(0))).astype(ds["ref"].dtype); out = dict(ds)
    out["ref"] = np.vstack([ds["ref"], depth[None]]); out["alt"] = np.vstack([ds["alt"], np.zeros((1, m), ds["alt"].dtype)]); out["cell_names"] = list(ds["cell_names"]) + [name]
    if ds.get("gt") is not None: out["gt"] = np.vstack([ds["gt"], np.zeros((1, m), ds["gt"].dtype)])
    return out, Unseen(out["ref"], out["alt"], genome=genome, root=len(ds["cell_names"]), colonies=colonies)


def load(vcf, outgroup=None, use_pl=False, sites="all", genome=None, samples="cells"):
    """(data set, Unseen or None) as the search sees it. sites="all": the file's sites are all there is, the outgroup is left out
    (v4.3). sites="variant": the germline leaf (named after the outgroup) is the last row."""
    from .vcfio import dataset_from_vcf
    ds = dataset_from_vcf(vcf, outgroup=outgroup, prefer_ad=not use_pl)
    return (ds, None) if sites == "all" else with_germline(ds, outgroup or "germline", genome or GENOME_SITES, samples == "colonies")
