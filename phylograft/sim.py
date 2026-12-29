"""Simulator: genealogy -> somatic mutations -> read counts. Three separable modules (blueprint §3).

Genealogy: forward birth process (Yule) with heritable lineage-specific birth rates (controls imbalance). Rooted binary tree over
n sampled cells; node ids 0..n-1 are leaves, n..2n-2 internal, root = 2n-2.
Evolution: finite sites. Each site starts 0/0; a mutation event on a branch toggles the lineage between 0/0 and 0/1 (so a second hit
on a mutant lineage is a loss). Per-site rates are Gamma-distributed. Only the leaf genotypes are observed, never this history.
Observation: per cell c and site s, coverage ~ Poisson(cov_c * f_s); if the cell is het, each allele drops out independently with
the cell's ADO probability (if both drop the site is missing); reads come from the surviving alleles with a per-read error that
turns ref->alt or alt->ref. Output is (ref, alt) counts; no coverage is a mask, never a reference call.
Candidate sites are selected from the NOISY observations (>= min_cells cells with >= min_alt alt reads), not from the truth.
"""
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Tree:
    """Rooted binary tree: parent[node] (-1 for root), blen[node] = length of the branch above node."""
    n: int
    parent: np.ndarray
    blen: np.ndarray

    @property
    def root(self): return 2 * self.n - 2

    def children(self):
        ch = [[] for _ in range(2 * self.n - 1)]
        for v, p in enumerate(self.parent):
            if p >= 0: ch[p].append(v)
        return ch

    def leaves_below(self):
        """set of leaves under each node (list indexed by node)."""
        ch = self.children(); out = [None] * (2 * self.n - 1)
        for v in range(2 * self.n - 1):             # leaves first, internals in creation order (children always have smaller ids)
            out[v] = {v} if v < self.n else set().union(*(out[c] for c in ch[v]))
        return out

    def newick(self, names=None):
        names = names or [f"c{i}" for i in range(self.n)]; ch = self.children()
        def rec(v):
            s = names[v] if v < self.n else "(" + ",".join(rec(c) for c in ch[v]) + ")"
            return f"{s}:{self.blen[v]:.6g}" if self.parent[v] >= 0 else s
        return rec(self.root) + ";"


def simulate_tree(n, rng, rate_sd=0.5):
    """Yule process with heritable log-normal birth-rate perturbations. Returns Tree with branch lengths in time units."""
    # active lineages: (node id, birth rate); we assign node ids so that children < parent (internal ids grow with time reversed)
    # simplest: simulate with temporary ids, then relabel so leaves are 0..n-1 and internal nodes n..2n-2 with root last.
    t = 0.0; active = {0: np.exp(rng.normal(0, rate_sd))}; birth = {0: 0.0}; par = {0: -1}; nxt = 1
    while len(active) < n:
        ids = list(active); rates = np.array([active[i] for i in ids]); tot = rates.sum()
        t += rng.exponential(1 / tot); i = ids[rng.choice(len(ids), p=rates / tot)]
        for _ in range(2):
            active[nxt] = active[i] * np.exp(rng.normal(0, rate_sd * 0.5)); birth[nxt] = t; par[nxt] = i; nxt += 1
        del active[i]
    t_end = t + rng.exponential(1 / sum(active.values()))           # sample all tips at a common time after the last split
    leaves = sorted(active); internal = sorted(set(par) - set(leaves), reverse=True)   # tmp root 0 comes last -> id 2n-2
    relabel = {v: k for k, v in enumerate(leaves)}; relabel.update({v: n + k for k, v in enumerate(internal)})
    split_time = {}                                                     # when each internal lineage split
    for v, p in par.items():
        if p >= 0: split_time[p] = birth[v]
    parent = np.full(2 * n - 1, -1); blen = np.zeros(2 * n - 1)
    for v, p in par.items():
        if p >= 0:
            parent[relabel[v]] = relabel[p]
            blen[relabel[v]] = (t_end if v in active else split_time[v]) - birth[v]
    return Tree(n, parent, blen)


def simulate_genotypes(tree, m_sites, rng, mut_rate=1.0, gamma_shape=1.0, return_nodes=False):
    """Finite-sites toggling mutations. mut_rate = expected mutations per site over the total tree length (scaled internally).
    Returns G (n x m, 0 = 0/0, 1 = 0/1) and n_events (m,); with return_nodes also the genotypes of every node (2n-1 x m)."""
    n = tree.n; total = tree.blen.sum(); site_rate = rng.gamma(gamma_shape, 1 / gamma_shape, m_sites) * mut_rate / total
    ch = tree.children(); G_node = np.zeros((2 * n - 1, m_sites), np.int8); n_events = np.zeros(m_sites, int)
    order = [tree.root]; i = 0
    while i < len(order): order += ch[order[i]]; i += 1
    for v in order:
        if v == tree.root: continue
        k = rng.poisson(site_rate * tree.blen[v]); n_events += k
        G_node[v] = (G_node[tree.parent[v]] + k) % 2
    return (G_node[:n], n_events, G_node) if return_nodes else (G_node[:n], n_events)


@dataclass
class ObsParams:
    cov_mean: float = 10.0          # mean per-cell coverage (cells vary log-normally around it)
    cov_cell_sd: float = 0.5        # log-sd of per-cell coverage
    cov_site_sd: float = 0.3        # log-sd of per-site coverage factor
    ado_mean: float = 0.2           # per-allele dropout, per cell (Beta around this)
    ado_conc: float = 20.0
    seq_err: float = 0.01           # per-read error (ref<->alt)
    min_alt: int = 2                # candidate-site ascertainment: >= min_cells cells with >= min_alt alt reads
    min_cells: int = 2


def simulate_observations(G, rng, p: ObsParams = ObsParams()):
    """Returns dict with ref, alt (n x m int32), cell_cov, cell_ado and the per-cell per-site truth of dropout (for diagnostics)."""
    n, m = G.shape
    cell_cov = p.cov_mean * np.exp(rng.normal(-p.cov_cell_sd ** 2 / 2, p.cov_cell_sd, n))
    site_f = np.exp(rng.normal(-p.cov_site_sd ** 2 / 2, p.cov_site_sd, m))
    cell_ado = rng.beta(p.ado_mean * p.ado_conc, (1 - p.ado_mean) * p.ado_conc, n)
    cov = rng.poisson(np.outer(cell_cov, site_f))
    drop_ref = rng.random((n, m)) < cell_ado[:, None]; drop_alt = rng.random((n, m)) < cell_ado[:, None]
    het = G == 1
    # allele fraction of alt among template molecules: het without dropout 0.5; alt-only 1; ref-only 0; hom-ref 0
    alt_frac = np.where(het, np.where(drop_ref & ~drop_alt, 1.0, np.where(drop_alt & ~drop_ref, 0.0, 0.5)), 0.0)
    both_dropped = het & drop_ref & drop_alt
    cov = np.where(both_dropped, 0, cov)
    p_alt = alt_frac * (1 - p.seq_err) + (1 - alt_frac) * p.seq_err
    alt = rng.binomial(cov, p_alt); ref = cov - alt
    return dict(ref=ref.astype(np.int32), alt=alt.astype(np.int32), cell_cov=cell_cov, cell_ado=cell_ado)


def ascertain_sites(alt, p: ObsParams = ObsParams()):
    """Candidate sites from noisy evidence only."""
    return np.flatnonzero(((alt >= p.min_alt).sum(0)) >= p.min_cells)


def simulate_dataset(n, m_sites, rng, mut_rate=None, obs: ObsParams = ObsParams(), rate_sd=0.5):
    """One complete dataset: tree, truth genotypes, observations restricted to ascertained candidate sites.
    mut_rate default 0.25 expected events per site over the tree: ~22% of sites mutate, ~10% of those more than once."""
    tree = simulate_tree(n, rng, rate_sd); n = tree.n
    G, n_ev, G_node = simulate_genotypes(tree, m_sites, rng, mut_rate=0.25 if mut_rate is None else mut_rate, return_nodes=True)
    ob = simulate_observations(G, rng, obs); keep = ascertain_sites(ob["alt"], obs)
    # per-branch count of ascertained-site mutations (branch above node v): a true split with 0 is unobservable
    branch_mut = np.array([((G_node[v, keep] != G_node[tree.parent[v], keep]).sum() if tree.parent[v] >= 0 else 0) for v in range(2 * n - 1)])
    return dict(tree=tree, G=G[:, keep], n_events=n_ev[keep], ref=ob["ref"][:, keep], alt=ob["alt"][:, keep],
                cell_cov=ob["cell_cov"], cell_ado=ob["cell_ado"], n_sites_total=m_sites, sites=keep, branch_mut=branch_mut)
