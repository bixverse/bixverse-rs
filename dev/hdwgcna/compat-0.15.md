# Compatibility with the 0.15.0 upstream work

Question: do Phases 1, 2A and 2B survive #161 to #168 (`origin/review-0.15.0` at `37171e6c`, which contains #166 UCell and #167 metacell refactor)? Answered by running the suites on a merge, not by file overlap.

## Setup

Worktree `worktrees/bixverse-hdwgcna-on-0.15`, branch `feat/hdwgcna-on-0.15` (local only), created from `feat/hdwgcna` at `321d2cb1` and merged with `origin/review-0.15.0`: merge commit `0e24feb4`, no conflicts. After the review fixes `feat/hdwgcna` (`0103efa0`) was merged in again without conflicts (the interop test needed the new `Result` signatures, `659ba1ee`). Target directory checked first: `~/.cache/cargo/bixverse` (shared cache, sccache). On top of the merge: `8664ca66`, the AUCell/UCell interop test (not on `feat/hdwgcna`, because it needs the 0.15.0 API).

Rerun: `git worktree add -b <branch> ../<dir> feat/hdwgcna && cd ../<dir> && git merge origin/review-0.15.0`, then the commands below. Rerun immediately before any PR.

## Results (2026-12-16, first merge)

| Suite | Result |
|---|---|
| `cargo test -p bixverse-methods --features dge` | 379 passed, 0 failed (same count as `feat/hdwgcna`) |
| `cargo test -p bixverse-sc --features multi-modal,cnv` | 786 passed, 0 failed, before the interop test was added |
| `--test hdwgcna_aucell_interop --test hdwgcna_modules --test hdwgcna_prep --test hdwgcna_chain` | 1, 12, 7, 5 passed |
| `cargo check -p bixverse-methods --no-default-features --all-targets` | exit 0 |
| `cargo check -p bixverse-sc --no-default-features --all-targets` | exit 0 |
| clippy on the new test file | no diagnostics (`cargo clippy -p bixverse-sc --tests`, output filtered to that file; other files not examined) |

Why `bixverse-sc` has fewer tests on the merge than on `feat/hdwgcna` (808): the lib test lists differ by 51 removed and 30 added. 41 of the 51 are `mc_analysis::*` tests of the per-metacell drivers #167 deletes. None of the removed tests belongs to hdWGCNA or `module_programmes`.

## Results after the review fixes (branch head `659ba1ee`)

`cargo test -p bixverse-methods --features dge`: 381 passed. `cargo test -p bixverse-sc --features multi-modal,cnv`: 792 passed (includes the interop test). Both `cargo check --no-default-features --all-targets`: exit 0. Not rerun: clippy on the merge.

## Classification: none

No suite fails and no file conflicts: `none` (no change needed for 2A or 2B to coexist with #168). Not run: tests of the other crates, `bixverse-r`, GPU, mlx, large-test, Windows and macOS. Not checked: which of the merged PRs touched `bixverse-core` numerics the fixtures use; the parity tests passing is the only evidence.

## Stale reference found

`module_programmes.rs` cites `calculate_aucell_metacells`, removed by #167. A doc comment only; reworded on `feat/hdwgcna` so it is correct before and after #168.
