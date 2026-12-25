# cmpb-rev3-v1.0.3

- Add a self-contained archive and browsable source under `s9/` for the stopping example, fixed-state replays, sequential updates, tie checks and coded-label example.
- Supply the identical archive under `artifacts/` and as a GitHub release asset.
- Preserve all R2 implementation files and numerical records. Separate the offline verification path from the optional processed-feature refits.

# cmpb-rev2-v1.0.2

Align the public R2 code and analysis records with submission package v4.2.2.

## 2026-11-28 — second revision, adaptive baseline and full-pool sensitivity (candidate: cmpb-rev2-v1.0.2)

Release candidate prepared for the second revision of CMPB-D-26-04362. Not published at the time of
writing; the section describes the proposed contents so that the tag can be created from a reviewed commit.

- Added `AdaptiveGroupWeightedStrategy`, a multiplicative group-weight rule
  (`S(x) = H(x) * exp(kappa * clip(D_g, -1, 1))`, `D_g = (n + 1) * pi_g - n_g`, `kappa = log 2`) with
  `candidate_scope` in `{shortlist, pool}` and batch-prior update by default. `kappa = 0` reproduces plain
  uncertainty sampling, and synthetic tests assert that limit.
- Added the full-pool candidate-scope sensitivity: six runs, ten seeds, three rules, all scoring the whole
  unlabeled pool. 52 of 54 paired contrasts are exactly zero; the two that are not have intervals covering
  zero. Per-run records are in `results_pool/`.
- Added the analysis chain `analyze_matrix.py`, `analyze_pool_scope.py`, `gen_r2_tables.py`,
  `fig_r2_trajectories.py`, `make_tables.py`, `numbers_check.py`, `replay_and_timing.py` and the two matrix
  drivers; `numbers_check.py` reproduces 65 quoted values from the shipped CSVs.
- Added `logs/replay_and_timing.log`, the record behind the acquisition-cost table, with the thread
  configuration of the measurement.
- No acquisition rule, endpoint definition, label array or statistical family from the first revision changed:
  the six archived method-and-setting combinations re-executed to identical endpoints (24 of 24 cells,
  maximum absolute difference zero).

# Changelog

All entries concern packaging and documentation unless stated. No reported number, seed,
split, budget or statistical family changed in any of these steps.

## 2026-11-13 — release-integrity correction (cmpb-rev1-v1.0.1)

- Added the missing LICENSE and NOTICE to the committed and packaged file sets.
- Added a repository-local LF policy; rebuilt file manifests and verified fresh checkouts.
- Removed contradictory current licence statements and distinguished the code tree,
  released summary data, and full per-run inputs.
- Clarified that released endpoint pairs and trajectories support independent statistical
  recomputation, while the full experiment/table-builder inputs are not included.
- No acquisition, statistical, or training implementation changed.

## 2026-11-13 — pre-publication preparation snapshot (historical)

- Documentation re-cut for public reading: exact manuscript title, the three reproduction
  paths separated, environment entry point made explicit (`requirements-tested.txt` first,
  `uv.lock` marked historical), `scripts/26` marked legacy.
- D4 wording corrected everywhere it survived from the reviewer pack: the switch neutralises
  the group-encoding columns in the distance computations used by the FAL-CUR rule — the fair
  clustering **and** the within-cluster representativeness term — with the predictor input,
  group penalty, splits, initial set, budget, batch size and seeds unchanged.
- Figure provenance stated: `scripts/33` is an early alternative schematic, not the figure in
  the manuscript.
- Added `CITATION.cff`, `REPRODUCIBILITY.md`, `RELEASE_IDENTITY.json`, `.gitignore`.
- In this preparation snapshot, `LICENSE_PENDING.md` was removed while the licence decision
  was still pending, and no licence text was shipped. This is historical information, not
  the current licence status: cmpb-rev1-v1.0.1 includes LICENSE and NOTICE. `CHANGES_V4.md`
  was superseded by this file.
- No source file changed.

## 2026-11-12 — reviewer candidate v4

- `scripts/36` is now reachable by the documented command: the declared plan travels in the
  archive as `plan/comparisons_manifest.csv` and is passed with `--plan`.
- Removed machine-specific absolute paths from `scripts/21`, `22`, `26`, `28`; they resolve
  `FAIRAL_CODE_ROOT` / `FAIRAL_PROJECT_ROOT` / `FAIRAL_FROZEN_DIR` and accept `--out`.
- `scripts/39` (packager) and other internal-only tools no longer ship.
- `ENVIRONMENTS.md` corrected: the submission-era set is numpy 2.3.5 / pandas 3.0.3 /
  scipy 1.17.1 / scikit-learn 1.9.0; the revision set is 2.5.4 / 3.1.0 / 1.18.1 / 1.9.1. An
  earlier version of the file labelled 2.5.4 as historical, which was wrong.
- D4 switch documentation corrected in the CLI help and module comments (the intervention
  also removes the columns from the representativeness term).
- Figure scripts: 10 pt base, 9 pt ticks, 8.5 pt legend, curve legends below the axes, so the
  figures stay at or above 8 pt at the insertion widths used in the manuscript.
- `requirements-tested.txt` gained `matplotlib==3.11.2`.

## 2026-11-10 — reviewer candidate v3

- First reviewer-facing archive: code, tests, tools, declared plan, environment notes.
- Withheld the DeepASD adapter modules and the FAL-CUR authors' script (licences unverified);
  `fal_cur.py` labelled an adapted reimplementation.
