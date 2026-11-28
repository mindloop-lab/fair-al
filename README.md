# FAIR-AL second-revision code and reproducibility materials

This package accompanies the second revision of CMPB-D-26-04362. It includes the adaptive group-weighted
uncertainty baseline, the second-revision run records, and scripts for regenerating
the reported analyses. The DOI https://doi.org/10.5281/zenodo.24189798 identifies
the first-revision archive. The adaptive baseline and the second-revision analyses
are supplied in this package.

## Reproduce tables and figures from the supplied result files

Use Python 3.12 with NumPy, pandas, SciPy, scikit-learn and matplotlib. The historical
training-environment evidence and its limits are documented in Supplementary Section S8.8. Run the following
from the unpacked package:

```sh
python scripts/analyze_matrix.py
python scripts/analyze_pool_scope.py
python scripts/gen_r2_tables.py
MPLBACKEND=Agg python scripts/fig_r2_trajectories.py
python scripts/numbers_check.py
PYTHONPATH=src python tests/adaptive_checks.py
```

The second command pairs each full-pool run with the top-200 run for the same rule,
setting and seed. It writes `results_pool/SENSITIVITY_S24.csv` and
`build/supplement/table_r2_sensitivity.tex`. It separately writes
`results_pool/POOL_CONTRASTS.csv` for BA at 120 queries, pairing full-pool
FAIR-AL variants with the adaptive or stratified reference within each setting.
Stratified uncertainty already searches the full pool in the core matrix.
Holm adjustment is over the testable members of each four-comparison family.
The other revision tables are written under `build/`. Figure 2 is written under `figures/`.

Process Q-Bias is the trapezoidal average of cumulative Q-Bias from the first
nonempty query set through query 120, evaluated from integer group counts. S19 and
S24 use paired t intervals for nonconstant seed-level differences. Constant
differences are shown descriptively with NA intervals. These records support
metric-level comparisons.

The numeric check records PASS, FAIL and SKIP individually. Historical
environment JSONs can be supplied through `R2_SUBMISSION_ENV` and
`R2_REVISION_ENV`. The historical JSONs are not bundled. The two historical
version checks report SKIP when their records are absent. The per-run environment
versions for the six full-pool runs could not be independently verified.
The environment used for v4.2 artifact verification is recorded separately in
`environment/verification.json`.
`logs/replay_and_timing.log` is the archived basis for the selection timings in S21.
`scripts/replay_and_timing.py` measures the same synthetic task on the local host.

## Rerun the experiments with the processed features

Use `bash scripts/run_matrix.sh` for the core R2 matrix and
`bash scripts/run_pool_sensitivity.sh` for the six full-pool settings
(three methods and ten seeds per setting). Both scripts accept `R2_PY`, `R2_SRC`,
`R2_DATA` and `R2_OUT`. They default to the local package source and a `data/` directory.
The default rerun output directories are `results_matrix/` and `results_pool_rerun/`.
Point `R2_SHORTLIST` and `R2_POOL` at the rerun CSV directories to analyze those runs.
The original result records remain in `results/` and `results_pool/`.

The feature matrices are governed by their source terms and are not redistributed
here. The loader in `src/baalexp/data.py` documents the expected ABIDE-A/B files.
Use authorized copies. See the manuscript data availability statement and
Supplementary Section S6 for provenance.


## Release and citation

Release tag: cmpb-rev2-v1.0.2. Cite the fixed GitHub release: <https://github.com/mindloop-lab/fair-al/releases/tag/cmpb-rev2-v1.0.2>.
The Zenodo DOI <https://doi.org/10.5281/zenodo.24189798> identifies the historical first-revision archive.

Code, scripts and documentation are distributed under Apache-2.0. See LICENSE and NOTICE.
The supplied summary result records are documented as CC BY 4.0. These terms do not cover ABIDE
or the ABIDE-derived feature matrices. See DATA_ACCESS.md and EXCLUDED.md for access and scope.

The DeepASD adapter files listed in EXCLUDED.md are outside this distribution.
The supplied shell drivers use the sklearn backend. Legacy R1 scripts and documentation are
retained for reference; use the commands above for the second-revision results.

The root SHA256SUMS verifies the exported files. To check the archive itself, use the SHA-256
published alongside the ZIP. Run the analysis in a writable copy because it regenerates results.
