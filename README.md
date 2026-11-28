# FAIR-AL

**FAIR-AL: A reproducible active-learning framework for auditing demographic query drift in
feature-based ASD screening** — manuscript CMPB-D-26-04362 (revision 1), *Computer Methods and
Programs in Biomedicine*.

Reference implementation: acquisition rules, the strict paired-comparison core, and the table
builders. No participant-level data, no checkpoints, no per-run result records.

| | |
|---|---|
| Repository | `https://github.com/mindloop-lab/fair-al` (ID 1456286167) |
| Verified release | [`cmpb-rev1-v1.0.1`](https://github.com/mindloop-lab/fair-al/releases/tag/cmpb-rev1-v1.0.1) |
| Code archive | `fair-al-cmpb-26-04362-cmpb-rev1-v1.0.1.zip` (214 558 B, `aa49cc0a…7d27`) |
| Results archive | `fair-al-results-evidence-cmpb-rev1-v1.0.1.zip` (460 989 B, `3f81bacd…3ce0`) |
| Package version | 0.8.0 (`pyproject.toml`) |

`main` carries documentation and comment cleanup on top of that tag; the code path is identical.
Cite the release, not a moving branch.

## Second revision (release candidate, not yet published)

The second revision adds one acquisition rule and one sensitivity analysis, and ships the records behind
them. The tag, commit and asset hashes are fixed by the release receipt; nothing in this section should be
cited before the release is published.

- **Adaptive group-weighted uncertainty** (`src/baalexp/strategies.py`): entropy rescaled by each group's
  deficit in the queried cohort, `S(x) = H(x) * exp(kappa * clip(D_g, -1, 1))` with
  `D_g = (n + 1) * pi_g - n_g` and `kappa = log 2`, i.e. weights in `[0.5, 2]`. `kappa = 0` reduces the rule
  to uncertainty sampling. Candidate scope is `shortlist` (top-200 entropy) or `pool` (all unlabeled), and the
  default update uses the batch prior.
- **Full-pool candidate-scope sensitivity** (`results_pool/`, `scripts/analyze_pool_scope.py`).
- **Analysis and verification chain**: `scripts/analyze_matrix.py`, `gen_r2_tables.py`,
  `fig_r2_trajectories.py`, `make_tables.py`, `numbers_check.py`, `replay_and_timing.py`, `run_matrix.sh`,
  `run_pool_sensitivity.sh`, `tests/adaptive_checks.py`.
- **Acquisition-cost record**: `logs/replay_and_timing.log`, single-threaded, thirty repeats per cell.

Reproduce the analysis from the shipped records (no restricted data needed):

    python scripts/analyze_matrix.py
    python scripts/analyze_pool_scope.py
    python scripts/gen_r2_tables.py
    MPLBACKEND=Agg python scripts/fig_r2_trajectories.py
    python scripts/numbers_check.py                 # 65/65 quoted values reproduce
    PYTHONPATH=src python tests/adaptive_checks.py  # 9/9 synthetic checks

Re-running the training matrix needs legitimately obtained ABIDE-derived features
(`scripts/run_matrix.sh` and `scripts/run_pool_sensitivity.sh` take `R2_DATA`, `R2_SRC`, `R2_PY` and
`R2_OUT`); reproducing the analysis is not re-running the experiments.

`scripts/make_tables.py` compares this round against the archived first-round endpoint records, which are
not distributed. Without them it prints `reuse check skipped` and the reuse table is not written; the
comparison shipped as `results/REUSE_CHECK.csv` was produced with the archive present.

## Quick start (no restricted data)

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements-tested.txt
    export PYTHONPATH=src
    python tools/run_smoke_synthetic.py     # checks passed: 32/32
    python tests/run_tests.py               # passed=18 skipped=4 failed=0

The four skips are the data-dependent tests; a skip is not a pass.

## Data and results

| Artefact | Where | Licence |
|---|---|---|
| Code, scripts, tests, plan, documentation | this repository | Apache-2.0 |
| 14 aggregate result CSVs + schema/provenance | `fair-al-results-evidence-…-v1.0.1.zip` release asset | CC BY 4.0 |
| Second-revision per-run records: 20 CSVs in `results/`, 7 in `results_pool/`, one timing log | this repository | CC BY 4.0 |
| Per-run result records of the first revision | not distributed | — |
| ABIDE features, labels, split/selection indices, per-subject predictions | not distributed (ABIDE data-use terms) | — |
| Figure 1 source | not distributed | — |

See `DATA_ACCESS.md` for what a user must supply themselves.

## Reproduction scope

| Path | Needs | Establishes |
|---|---|---|
| **A. Synthetic smoke** | nothing | the acquisition machinery runs, its invariants hold; no reported number |
| **B. Re-run an experiment** | authorised ABIDE-derived feature files | capability on your own seeds; not the published numbers |
| **C. Rebuild the tables** | the per-run result records | the reported contrasts recomputed from stored endpoints |

The fourteen aggregate CSVs contain paired endpoint values and aggregate per-query trajectories.
They support independent recomputation of the released paired-comparison statistics and the
process-drift integrals; they do **not** replace the per-run input tree that `scripts/36` and
`scripts/37` expect, and downloading the repository does not reproduce the paper's results.

`REPRODUCIBILITY.md` states exactly what each path can and cannot establish; `ENVIRONMENTS.md`
records the submission-era, revision-era and tested environments.

## Re-running an experiment

    export FAIRAL_DATA_DIR=/path/to/abide-derived
    python -m baalexp.run_experiment --data-dir $FAIRAL_DATA_DIR --dataset ABIDE_A \
        --classifier lr --strategies uncertainty,baal,baal_weighted,baal_hard \
        --seeds 0,1,2,3,4,5,6,7,8,9 --budget 120 --batch-size 10 --initial-size 40 \
        --k-candidates 200 --lambda-weight 0.5 --epsilon 0.03 \
        --output results/ABIDE_A_lr_core.csv --save-history

ABIDE-B additionally needs `--sensitive-index 46` (zero-based). Columns 46 and 47 are exact
complements and define a binary proxy group whose clinical meaning is unverified; ABIDE-B results
are proxy-group analyses, not sex-specific clinical fairness evidence.

## Notes

- `scripts/26_make_revision_tables.py` is the legacy statistics path; use `36`/`37`.
- The `--fal-cur-cluster-drop-sensitive` switch backs the separately reported D4 exploratory
  analysis (off for the main comparisons, on for D4). D4 is outside the declared 514 comparison
  plan; its intervals are nominal and its Holm check across eight outcomes is exploratory.
- `scripts/33_make_framework_figure.py` draws an early alternative schematic, not the manuscript's
  Figure 1.
- `plan/comparisons_manifest.csv` is frozen; `FAL_CUR_NOTES.md` explains its vocabulary without
  changing it.

## Licence

Code, scripts, tests, configuration, plan and documentation: **Apache-2.0** — full text in
`LICENSE`, copyright statement in `NOTICE` (copyright 2026 Zongqing Chen, Chongqing Normal
University, Chongqing, China). The fourteen aggregate CSVs and their documentation: **CC BY 4.0**,
stated in `LICENCE_DATA.md` inside that asset. Neither licence extends to ABIDE or to any
ABIDE-derived feature table.

## Citation

Cite the archived software release at https://doi.org/10.5281/zenodo.24189798
(version cmpb-rev1-v1.0.1). This is the software DOI, not an article DOI. The associated
manuscript remains under review. `CITATION.cff` records the software and manuscript separately.
