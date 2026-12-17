# hdWGCNA similarity audit

Evidence for the licence review, not a verdict. Bixverse is MIT; every reference below is GPL.

## Method

`similarity_audit.py` strips comments and whitespace, tokenises, and reports for each Rust file the longest run of identical tokens and the Jaccard index of 8-token n-grams against every source file of a reference tree. Two views: `raw` (identifiers as written) and `abstract` (identifiers and numbers collapsed, which still matches code that was only renamed). `test_similarity_audit.py` plants a 30-line span of `ModuleConnectivity.R` in a Rust file and checks it is found, also after renaming variables, and that unrelated code gives a short run.

Reproduce (from the repository root, with the references checked out as in `r-env/versions.tsv` and `provenance.md`):

```
for d in WGCNA dynamicTreeCut hdWGCNA py-hdWGCNA WGCNA_rs; do
  uv run --with click python dev/hdwgcna/similarity_audit.py --ref ../../references/hdwgcna/$d --top 2 \
    --rust crates/bixverse-methods/src/methods/{hdwgcna,dynamic_tree_cut,module_programmes}.rs \
    --rust crates/bixverse-sc/src/mc_generation/{hdwgcna_prep,hdwgcna_modules}.rs
done
```

Full rows: `similarity-audit.tsv` (top two reference files per Rust file, view and repository).

## Result (longest shared token run, 8-token seed)

| Reference | raw | abstract | Where |
|---|---|---|---|
| WGCNA 1.74 (R and C) | 12 | 18 | `dynamic_tree_cut.rs` vs `modulePreservation.R`; `hdwgcna.rs` vs `corFunctions-utils.c` |
| dynamicTreeCut 1.63-1 | 9 | 18 | `dynamic_tree_cut.rs` vs `treeCut.R` |
| hdWGCNA 0.4.13 | 0 | 14 | `hdwgcna.rs` vs `ConstructTFNetwork.R` |
| py-hdWGCNA | 0 | 24 | `dynamic_tree_cut.rs` vs `consensus.py` |
| WGCNA_rs 1.74.3 | 58 | 83 | `dynamic_tree_cut.rs` vs `wgcna-stats/src/dynamic_tree_cut.rs` |

Per Rust file, the maximum over all references (raw / abstract): `dynamic_tree_cut.rs` 58 / 83, `hdwgcna.rs` 18 / 64, `hdwgcna_prep.rs` 15 / 47, `module_programmes.rs` 14 / 29, `hdwgcna_modules.rs` 12 / 28. N-gram Jaccard never exceeds 0.09.

## The one hit that needs a reading

`TreeCutParams` against `WGCNA_rs`: the shared 58 tokens are the field list `max_core_scatter`, `min_gap`, `max_abs_core_scatter`, `min_abs_gap`, `min_split_height`, `min_abs_split_height` (all `Option<f64>`) plus `impl Default for`. Those names are the public parameters of `cutreeHybrid`, so any port exposes them. The run ends where logic would begin. The abstract run (83) is the same declaration plus the start of `default()`, in which identifiers and numbers are collapsed.

The tool keeps only the longest run per file pair, so it cannot show what follows the declaration. Other pairs for `dynamic_tree_cut.rs`: abstract 51 against `WGCNA_rs` `wgcna-preservation/src/permutation.rs` (not read; abstract runs are dominated by punctuation and collapsed identifiers, and the raw view for that pair is below 18), 24 against py-hdWGCNA `consensus.py`, at most 18 raw against anything else. A reviewer should still read the 83-token and 51-token spans side by side; the script prints the offsets (`rust_token_start`).

## What this does not show

- Token similarity cannot see a re-derivation that follows the same steps in different code. `provenance.md` records what each author read.
- The `WGCNA_rs` crate is itself a GPL port; a shared run with it would not clear a run with R.
- Binary and generated files, `.Rd`, vignettes and tests of the references were not scanned.
- Final licensing approval remains with the maintainer.
