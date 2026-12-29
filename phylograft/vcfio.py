"""Standard VCF input for real data: per-cell genotype likelihoods (PL, Phred-scaled, GT10/GT3 order) or read counts (AD/DP) ->
the engine's inputs. Our model has two states per site, ref/ref (0) and mutated (1); a diploid caller's het and hom-alt
likelihoods are both evidence for state 1, so LE[., 1] = logsumexp(GL_het, GL_homalt) (the better of the two, in log space)."""
import gzip, numpy as np


def _open(p): return gzip.open(p, "rt") if p.endswith(".gz") else open(p)


_GT = {"0/0": 0, "0|0": 0, "0/1": 1, "1/0": 1, "0|1": 1, "1|0": 1, "1/1": 2, "1|1": 2}
_ORDER10 = ["AA", "AC", "AG", "AT", "CC", "CG", "CT", "GG", "GT", "TT"]


def _is_snv(line):
    f = line.split("\t", 5); return len(f) > 4 and len(f[3]) == 1 and len(f[4]) == 1


def read_vcf(path, drop=(), need_pl=None):
    """Parse a VCF (or a .npz written by `write_npz`) into dict(cells, sites (chrom, pos, ref, alt), gt (n, m) int8 or -1,
    pl (n, m, 3) float32 or None, ad (n, m, 2) int32 or None). Streaming, two passes, preallocated arrays, so a 1 GB VCF of
    1,000 cells x 300k sites fits in a few GB. PL with 3 values is taken as (0/0, 0/1, 1/1); 10-value GT10 PLs are mapped
    through REF/ALT to (RR, RA, AA). `need_pl=False` skips PL parsing (the default skips it when AD is present)."""
    if path.endswith(".npz"): return read_npz(path, drop)
    cells = None; m = 0; fmt0 = None
    for line in _open(path):                                                   # pass 1: header, FORMAT of the first record, site count
        if line.startswith("##"): continue
        if line.startswith("#"): cells_all = line.rstrip("\n").split("\t")[9:]; continue
        if not _is_snv(line): continue
        if fmt0 is None: fmt0 = line.split("\t", 9)[8]
        m += 1
    keep = [i for i, c in enumerate(cells_all) if c not in drop]; cells = [cells_all[i] for i in keep]; n = len(keep); fmt = (fmt0 or "GT").split(":")
    has_ad = "AD" in fmt; has_pl = "PL" in fmt
    if need_pl is None: need_pl = not has_ad
    gt = np.full((m, n), -1, np.int8); ad = np.zeros((m, n, 2), np.int32) if has_ad else None; pl = np.full((m, n, 3), np.nan, np.float32) if (has_pl and need_pl) else None; sites = []
    j = 0; fmt_s = None
    for line in _open(path):                                                   # pass 2: fill
        if line[0] == "#": continue
        f = line.rstrip("\n").split("\t")
        if len(f[3]) != 1 or len(f[4]) != 1: continue                            # biallelic SNVs only
        ref, alt = f[3], f[4]; sites.append((f[0], int(f[1]), ref, alt))
        if f[8] != fmt_s: fmt_s = f[8]; ff = fmt_s.split(":"); i_gt = ff.index("GT") if "GT" in ff else None; i_pl = ff.index("PL") if "PL" in ff else None; i_ad = ff.index("AD") if "AD" in ff else None
        rows = [f[9 + i].split(":") for i in keep]
        if i_gt is not None: gt[j] = [_GT.get(r[i_gt][:3], -1) if len(r) > i_gt else -1 for r in rows]
        if ad is not None and i_ad is not None:
            for k, r in enumerate(rows):
                if len(r) > i_ad and r[i_ad] not in (".", ""):
                    v = r[i_ad].split(",")
                    if len(v) >= 2 and v[0] != "." and v[1] != ".": ad[j, k, 0] = int(v[0]); ad[j, k, 1] = int(v[1])
        if pl is not None and i_pl is not None:
            for k, r in enumerate(rows):
                if len(r) > i_pl and r[i_pl] not in (".", ""):
                    v = r[i_pl].split(",")
                    if len(v) == 10: kk = lambda a, b: _ORDER10.index("".join(sorted(a + b))); pl[j, k] = (float(v[kk(ref, ref)]), float(v[kk(ref, alt)]), float(v[kk(alt, alt)]))
                    elif len(v) >= 3: pl[j, k] = (float(v[0]), float(v[1]), float(v[2]))
        j += 1
    gt = np.ascontiguousarray(gt[:j].T); ad = np.ascontiguousarray(ad[:j].transpose(1, 0, 2)) if ad is not None else None; pl = np.ascontiguousarray(pl[:j].transpose(1, 0, 2)) if pl is not None else None
    return dict(cells=cells, sites=sites, gt=gt, pl=None if (pl is None or np.isnan(pl).all()) else pl, ad=None if (ad is None or ad.sum() == 0) else ad)


def write_npz(v, path):
    """Compact cache of a parsed VCF (`phylograft convert`), loadable by every command in place of the VCF."""
    kw = dict(cells=np.array(v["cells"]), chrom=np.array([s[0] for s in v["sites"]]), pos=np.array([s[1] for s in v["sites"]], np.int64), ref=np.array([s[2] for s in v["sites"]]), alt=np.array([s[3] for s in v["sites"]]), gt=v["gt"])
    if v["ad"] is not None: kw["ad"] = v["ad"]
    if v["pl"] is not None: kw["pl"] = v["pl"]
    np.savez(path, **kw)


def read_npz(path, drop=()):
    z = np.load(path, allow_pickle=False); cells_all = [str(c) for c in z["cells"]]; keep = [i for i, c in enumerate(cells_all) if c not in drop]
    sites = list(zip([str(c) for c in z["chrom"]], [int(p) for p in z["pos"]], [str(r) for r in z["ref"]], [str(a) for a in z["alt"]]))
    sel = lambda a: a if len(keep) == len(cells_all) else np.ascontiguousarray(a[keep])
    return dict(cells=[cells_all[i] for i in keep], sites=sites, gt=sel(z["gt"]), pl=sel(z["pl"]) if "pl" in z else None, ad=sel(z["ad"]) if "ad" in z else None)


def gl_from_pl(pl):
    """(n, m, 3) Phred PLs -> (n, m, 2) natural-log likelihoods for (ref/ref, mutated); missing -> (0, 0)."""
    with np.errstate(invalid="ignore", divide="ignore"): L = -np.asarray(pl, float) / 10 * np.log(10); L1 = np.logaddexp(L[..., 1], L[..., 2]); LE = np.stack([L[..., 0], L1], -1)
    miss = np.isnan(LE).any(-1); LE[miss] = 0.0; return LE


def dataset_from_vcf(path, drop=(), outgroup=None, prefer_ad=True):
    """Dataset dict for the game: ref/alt counts if AD is present, else pseudo-counts from the hard calls (for the Hamming heuristics),
    plus 'gl' from PL for the emissions. `outgroup` cells are dropped from the inference (added back by rooting)."""
    v = read_vcf(path, drop=tuple(drop) + ((outgroup,) if outgroup else ()), need_pl=(None if prefer_ad else True)); n, m = v["gt"].shape
    if v["ad"] is not None: ref, alt = v["ad"][..., 0], v["ad"][..., 1]
    else:                                                                                   # hard calls as pseudo-reads: 0/0 -> 4 ref, 0/1 -> 2+2, 1/1 -> 4 alt, missing -> 0
        g = v["gt"]; ref = np.where(g == 0, 4, np.where(g == 1, 2, 0)); alt = np.where(g == 2, 4, np.where(g == 1, 2, 0)); ref[g < 0] = 0; alt[g < 0] = 0
    ds = dict(ref=ref.astype(np.int64), alt=alt.astype(np.int64), cell_names=v["cells"], sites=v["sites"], gt=v["gt"])
    if v["pl"] is not None and not (prefer_ad and v["ad"] is not None): ds["gl"] = gl_from_pl(v["pl"])   # read counts + our fitted emission model by default; PL only when AD is absent (or prefer_ad=False)
    return ds
