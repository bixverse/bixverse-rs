# hdWGCNA in bixverse-rs: development notes

Scope: a Rust port of the hdWGCNA network and module characterisation steps, in `bixverse-methods` (pure functions) and `bixverse-sc` (functions that read cells). No bindings, no scbix, no plots. All work is local on branch `feat/hdwgcna`.

| File | What it holds |
|---|---|
| `handoff.md` | where the work stands, how to run each suite, open decisions |
| `validation.md` | what is validated against R, with numbers, and what is pending |
| `coverage.md` | all 144 hdWGCNA exports and their status |
| `reuse-audit.md` | reuse of existing Bixverse code, duplication, programme contract, extraction map |
| `provenance.md`, `similarity-audit.md`, `similarity-audit.tsv`, `review.md` | licensing disclosure and evidence, independent review |
| `compat-0.15.md` | compatibility with the 0.15.0 upstream work |
| `benchmarks.md` | timings (rerun pending) |
| `r-env/` | pinned R oracle environment (`versions.tsv`, `install.R`, `check.R`) |
| `regen_fixtures.sh`, `regen_real_subsets.sh` | byte-identity checks of the fixtures and the real-subset inputs |
| `similarity_audit.py`, `test_similarity_audit.py`, `coverage_exports.R` | tools |

Generators for the committed fixtures are `dev/gen_*.R`; the real-subset scripts are `dev/hdwgcna_*.R`; throwaway experiments are in `dev/probes/`.

## Scope

Frozen on 2026-12-17. No new features.

In scope: soft power, TOM, dynamic tree cut, merge, module eigengenes with optional Harmony, kME, reassignment, hubs, AUCell / UCell interop.

Out of scope, not planned: the rest of the hdWGCNA ecosystem (plotting, module preservation, DME, projection, TF networks, compact).

Existing TODOs, not built and not validated:

- PAM stage (`pamStage = TRUE`) and linkages other than average.
- `vars.to.regress` in `ModuleEigengenes`.
- Gaussian kernel (Harmony).
- Grouping modules with extra passes over the cells when their PCs exceed `max_memory_bytes` (`shortcut:` comment in `single_cell_module_eigengenes`).
- Consensus networks and `TestSoftPowersConsensus`.
- WGCNA's `reassignThresholdPS` kME reassignment inside `blockwiseConsensusModules`.
