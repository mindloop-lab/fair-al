# FAIR-AL reproducibility files for Supplementary Section S9

**Start here to check the tables.** Extract the complete ZIP and open a terminal in the folder that contains this file. Run the following command with Python 3.10 or later. The checks use only the standard library.

```sh
python verify_r3.py
```

Use `python3` if that is the Python 3 command on your system. The script reads the bundled files without downloading data or fitting models. It prints the results and returns zero on success. To compare the output with [the expected report](EXPECTED_R3.txt), run `python verify_r3.py --compare`.

## What can be checked

* **Choice of a rule.** The first block reanalyzes the 132 prespecified contrasts in Table S19 using the archived R2 data. It also shows process and terminal Q-Bias and balanced accuracy at the default targets across six settings. It derives the descriptive ABIDE-A logistic regression example from seed-level confusion counts. A separate line checks the balanced-target comparison in Table S20.
* **Timing and candidate access.** The next blocks compute the nearest feasible integer counts in Proposition S4 and rebuild Table S25. Both candidate scopes give 60/720 batch endpoints at the bound for batch-prior Weighted and 720/720 for sequential Weighted. These are observations at 12 stops within each of 60 runs. [The stopping example in Supplementary Section S5](STOPPING_EXAMPLE.csv) gives the counts and excess over the integer bound at 20 and 120 queries on ABIDE-A with logistic regression.
* **Pareto decisions.** The script checks the two inequalities in Proposition S5 at each of 476 tie-free states, then rebuilds Table S26 from all 720 states. It reports which changed batches contained a case below the original tenth entropy and how many distinct objective vectors occurred on overfull fronts. Changing membership relative to entropy alone and changing membership after removing distance ranking are separate comparisons.
* **Reproducibility limits.** The final blocks check the 30% target example and summarize differences between the original R2 results and the later refits. Set and order matches are aggregated from recorded comparisons. Participant identities and prediction-level AUC cannot be reconstructed from the package.

See [the manuscript map](MANUSCRIPT_MAP.md) for inputs and [the verification protocol](REPRODUCIBILITY.md) for assumptions, tolerances, expected results and optional checks. [The change log](CHANGELOG.md) describes the relationship to the earlier archive.

## Reanalysis and training

The optional scientific Python checks and feature-based refit procedures are documented in the [original technical instructions](reference/README_S9_20261218.md). Interpret paths and commands there relative to **this archive root**. The historical software lock is separate from the standard-library verification command above.

Training requires separately authorized inputs. Review [DATA_ACCESS.md](DATA_ACCESS.md), [source exclusions](reference/EXCLUDED.md), [LICENSE](LICENSE), [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md) before any such work. No participant-level feature files, individual predictions or selection indices are distributed here.
