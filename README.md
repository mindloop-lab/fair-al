# FAIR-AL · Third revision

This release supports the study of demographic query drift in feature-based ASD
screening (CMPB-D-26-04362). It contains the R2 reference implementation and
aggregate results through Section S8, plus the post hoc checks in Section S9
and the coded-label example in Section S10.1. No participant-level inputs are
included.

## Verify the reported summaries

**Standalone download.** Choose [FAIRAL_R3_S9_Code_v2_4_3.zip](https://github.com/mindloop-lab/fair-al/releases/download/cmpb-rev3-v1.0.3/FAIRAL_R3_S9_Code_v2_4_3.zip)
from [the tagged release](https://github.com/mindloop-lab/fair-al/releases/tag/cmpb-rev3-v1.0.3). Extract the ZIP and run this in the
directory containing `README.md` with Python 3.10 or later.

```sh
python verify_r3.py --compare
```

The last line should be `Expected output matched.` The other output is in
[EXPECTED_R3.txt](s9/EXPECTED_R3.txt). The checker uses the standard library
only and does not fit models, install packages or need a network connection.

**Repository or Zenodo source snapshot.** Open the extracted top-level
directory. The same ZIP is in [artifacts/](artifacts/FAIRAL_R3_S9_Code_v2_4_3.zip).
The [s9/](s9/) directory is an exact expansion of the ZIP. Run both commands
from the root of a fresh copy before running any of the optional R2 analyses.

```sh
python verify_release.py
python s9/verify_r3.py --compare
```

The first command checks the repository manifest and all 158 files in both
S9 copies. To compare a separate download, add `--s9-zip PATH_TO_ZIP` to
the first command. The SHA-256 of the standalone S9 ZIP is

```text
06ccbdccdba4966df90bcf9b2b77d3fb982161ae6fac453d0359dab3f873a06d
```

This digest identifies the inner S9 ZIP. GitHub and Zenodo can wrap the full
source tree in different outer archives. The version of the **repository**
is `cmpb-rev3-v1.0.3`. The S9 archive retains its own version 2.4.3 and
the reference Python package retains its earlier package version.

### Interpreting the checks

- [The stopping example](s9/STOPPING_EXAMPLE.csv) compares allocation at 20 and 120 queries.
- [The manuscript map](s9/MANUSCRIPT_MAP.md) links Tables S25 and S26, Propositions S4 and S5, and tie diagnostics to aggregate records.
- [The protocol](s9/REPRODUCIBILITY.md) distinguishes member and order comparisons from count comparisons. A fixed-state replacement bound does not extend to refitted trajectories.
- Aggregate records cannot recover participant identities or regenerate predictions. The coded class label does not establish clinical meaning. Model refitting needs separately authorized inputs.

## R2 reference analyses

The following instructions cover the R2 portion of the repository. The original
[R2 release](https://github.com/mindloop-lab/fair-al/releases/tag/cmpb-rev2-v1.0.2) is archived at
[10.5281/zenodo.24628009](https://doi.org/10.5281/zenodo.24628009).
Use a separate working copy for optional analyses that regenerate files.

### Reproduce tables and figures from the supplied result files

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


## Citation and scope

Cite the [version-specific R3 release](https://github.com/mindloop-lab/fair-al/releases/tag/cmpb-rev3-v1.0.3) using [CITATION.cff](CITATION.cff).
For the first revision, see [10.5281/zenodo.24189798](https://doi.org/10.5281/zenodo.24189798).

Software and documentation are licensed under Apache-2.0. The authors' original
aggregate result records are available under CC BY 4.0. These terms do not cover
ABIDE data or third-party processed features. See [LICENSE](LICENSE), [NOTICE](NOTICE),
[data access](DATA_ACCESS.md), [exclusions](EXCLUDED.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
The optional DeepASD adapters are excluded.
