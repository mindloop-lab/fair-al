# Release notes — cmpb-rev2-v1.0.2 (second revision)

Reference code and summary results for the second revision of *FAIR-AL: A reproducible active-learning
framework for auditing demographic query drift in feature-based ASD screening* (manuscript
CMPB-D-26-04362, revision 2).

**Status of this file: release candidate.** The tag, the commit and the assets named below are fixed by the
release receipt and only become downloadable after the corresponding author approves publication and the
release is published.

`cmpb-rev1-v1.0.1` and the Zenodo archive at https://doi.org/10.5281/zenodo.24189798 remain valid and keep
their first-revision meaning. **The Zenodo DOI does not cover this release**: it predates the adaptive
baseline and the full-pool sensitivity analysis added here.

## What this release adds

1. **Adaptive group-weighted uncertainty.** A multiplicative acquisition rule that rescales the entropy score
   of every candidate by its group's deficit in the queried cohort,
   `S(x) = H(x) * exp(kappa * clip(D_g, -1, 1))` with `D_g = (n + 1) * pi_g - n_g` and `kappa = log 2`
   (weights in `[0.5, 2]`). `kappa = 0` reduces it to uncertainty sampling. Candidate scope is selectable
   (`shortlist` or `pool`) and the default update is the batch-prior convention.
2. **Full-pool candidate-scope sensitivity.** Every rule re-run with the whole unlabeled pool as candidate
   set — six runs, ten seeds, three rules. 52 of 54 paired contrasts are exactly zero; the two that are not
   are the weighted rule's balanced accuracy under ABIDE-A/SVM (−0.0201, 95% CI −0.0495 to +0.0093) and
   ABIDE-B/SVM (−0.0109, 95% CI −0.0343 to +0.0124), both covering zero. Sixteen of eighteen setting-and-rule
   cells select the same 120 items under both scopes.
3. **Analysis chain and numeric recomputation.** `scripts/analyze_matrix.py`, `analyze_pool_scope.py`,
   `gen_r2_tables.py`, `fig_r2_trajectories.py`, `make_tables.py`, `numbers_check.py`,
   `replay_and_timing.py`, `run_matrix.sh`, `run_pool_sensitivity.sh`, plus the shipped per-run CSVs.
   `numbers_check.py` reproduces 65 quoted values; `tests/adaptive_checks.py` runs nine synthetic checks.
4. **Acquisition-cost record.** `logs/replay_and_timing.log`, measured with the numerical libraries pinned to
   one thread, thirty repeats; median and inter-quartile range per candidate-set size.

## What this release does not contain

- No participant-level data, no ABIDE feature matrices, no split or selection indices, no per-subject
  predictions. The CSVs are seed-and-round level aggregates and summary metrics.
- No trained model weights.
- The archived first-round endpoint records used by the reuse check; that comparison is documented in the
  manuscript and its output is shipped as `results/REUSE_CHECK.csv`.

## Reproducing the published numbers

    python scripts/analyze_matrix.py            # rebuilds endpoint and contrast tables from results/
    python scripts/analyze_pool_scope.py        # rebuilds the candidate-scope sensitivity table
    python scripts/gen_r2_tables.py             # LaTeX tables
    MPLBACKEND=Agg python scripts/fig_r2_trajectories.py
    python scripts/numbers_check.py             # 65/65 quoted values reproduce
    PYTHONPATH=src python tests/adaptive_checks.py

Re-running the training matrix itself needs legitimately obtained ABIDE-derived features; reproducing the
analysis is not the same as re-running the experiments, and this release does not claim the latter.

## Licence

Code, scripts, tests and documentation: Apache-2.0 (`LICENSE`, `NOTICE`). Summary CSVs and their
documentation: CC BY 4.0. Neither licence extends to ABIDE or to any ABIDE-derived feature table.
