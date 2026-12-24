# hdWGCNA parity fixtures

The R references behind the hdWGCNA tests in `bixverse-methods`: `methods::hdwgcna`,
`methods::dynamic_tree_cut` and `methods::module_programmes`.

| File | What it does |
|---|---|
| `r-env/` | pinned R oracle environment: `versions.tsv`, `install.R`, `check.R` |
| `regen_fixtures.sh` | regenerates every fixture and reports whether it is byte-identical to the committed file |
| `dtc_random_parity.R` | R labels for seeded random trees, read by the ignored test `tests/dtc_random_parity.rs` |
| `gen_dtc_early_exit_fixture.R` | the tree cut early-exit fixture |

The fixtures themselves are written by `dev/gen_*hdwgcna*.R`, `dev/gen_dynamictreecut_fixtures.R` and
`dev/gen_module_programmes_fixtures.R` into `crates/bixverse-methods/tests/*_fixtures/mod.rs`. Run
everything from the repository root with `R_LIBS` pointing at the library the environment was built
into (see `r-env/README.md`).
