# phyloGRAFT

Maximum-likelihood single-cell phylogenies from a VCF.

## Install

Needs Python 3.10 or later and a Rust toolchain ([rustup.rs](https://rustup.rs)). Linux x86-64 with AVX2.

```
pip install git+https://github.com/anders-w-rasmussen/phylograft
```

## Use

```
phylograft check cells.vcf                                   # what the file contains
phylograft run   cells.vcf --out tree/ --outgroup NORMAL     # infer the tree
phylograft run   cells.vcf --out tree/ --bootstrap 100       # with bootstrap support
```

Input: one VCF with one column per cell and read counts (`AD`) or genotype likelihoods (`PL`).
Output in `tree/`: `tree.nwk`, `tree_rooted.nwk` (with `--outgroup`), `tree_support.nwk`, `report.json`.

For a VCF that holds variant sites only (add `--samples colonies` for single-cell-derived colonies sequenced in bulk):

```
phylograft run calls.vcf --out tree/ --method v4.4 --sites variant
```

`phylograft run --help` lists every option. A small example is in `phylograft/data/example.vcf`.

## License

MIT
