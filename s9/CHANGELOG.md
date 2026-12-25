# S9 archive changes

## Revision 3, v2.4.3

The same aggregate records now support three additional checks. The default checker derives the coded-label example from ten seed-level confusion tables. The S25 checker compares the direction of group preference with observed batch counts. The S26 checker separates replacements below the entropy cutoff from tied selections and links the distance comparison to front size and distinct vectors. The report, documentation and manifest have been updated. Historical data and scoring code are unchanged.

## Revision 3, v2.4.2

This package adds a read-only, standard-library verification path for the article's binary composition bounds, Tables S25 and S26, ranking and tie diagnostics, and the earlier planned contrasts and the balanced-target example in Table S20.

* The four rows in `STOPPING_EXAMPLE.csv` are derived from the original A/LR round records at budgets 20 and 120. The checker independently compares them with the stored refits.
* New entry point `verify_r3.py` and shared record reader `r3_records.py`. The entry point also works when the script directory is omitted from the import path in isolated mode.
* The seven topic checks are indexed in [MANUSCRIPT_MAP.md](MANUSCRIPT_MAP.md). [REPRODUCIBILITY.md](REPRODUCIBILITY.md) gives the assumptions and [EXPECTED_R3.txt](EXPECTED_R3.txt) shows the output.
* The root README and manifest describe this package. The earlier README and checksum list are preserved at `reference/README_S9_20261218.md` and `reference/S9_20261218.sha256`. The 141 listed historical contents are preserved, including the earlier README at its new location.
* All historical scoring code, aggregate results, training scripts, data-access rules and licence files are unchanged. The separate R2 release remains `cmpb-rev2-v1.0.2`. No new model was fit for this update.

The parent ZIP was `FAIRAL_R3_S9_Code_20261218.zip` with SHA-256 `cdb700c411c80a8bf4f9b9df05fbd08c47a105e023d378a30b72194e29da4a6a`. The current `MANIFEST.sha256` lists every distributed file except itself.
