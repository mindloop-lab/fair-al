# Exclusions

| withheld | reason |
|---|---|
| src/baalexp/deepasd_style.py | adapts DeepASD authors' code; licence unverified |
| src/baalexp/deepasd_original_adapter.py | same |
| src/baalexp/deepasd_static_sex_bias.py | same |
| src/baalexp/deepasd_uncertainty_sex_analysis.py | same |
| src/baalexp/enhanced_artifacts copy.py | duplicate working copy, not imported |
| participant data, private experiment directories, submission documents, individual predictions | restricted / not redistributable |
| internal review material, manuscript PDFs, virtualenvs, caches | not part of a code review |

`pyproject.toml` in this package no longer declares the `deepasd-*` console entry points
that pointed at the withheld modules.

The public result directories contain per-run, per-round and group summaries.
Files under `s9/reference/` retain their historical wording. The exclusions
above apply to the underlying private materials, not the included summaries.
