# Verification protocol

## Minimal environment

Use a fresh extraction with Python 3.10 or later, including standard gzip support. The reviewer entry point was tested on macOS with CPython 3.12.13, 3.12.14 and 3.14.6. Run `python verify_r3.py --compare` from the archive root, or pass the full path to the script. No environment activation, command-line checksum utility, network access or data download is required for this path. The checker reads relative to its own location and writes results to standard output. The main command also supports an isolated interpreter, for example `python3 -I -B -S verify_r3.py --compare`. It loads the seven named checks and their shared reader by file path after validating both manifests. For an individual topic script, use the normal Python invocation so that it can import the shared reader.

The entry point first checks the SHA-256 digest of every listed file. It then verifies the historical S9 manifest against the preserved files, using the archived copy of the earlier README. It checks the expected manifest scope. Additional local files are ignored. A missing file, changed digest or failed numerical check produces a nonzero exit. Re-extract a fresh archive if the manifest fails. An individual module checks its topic without the full manifest step.

## Reading the output

The complete expected transcript is in [EXPECTED_R3.txt](EXPECTED_R3.txt). A successful comparison ends with `Expected output matched.`

1. R2 has 132 planned contrasts in 33 families. The minimum adjusted p among the 20 testable default-target balanced-accuracy contrasts is 0.3609. The other four contrasts have constant paired differences. Lack of a significant difference does not establish equivalence.
2. S4 is a mathematical claim about exact sequential TV minimization starting from no queries and with a minimizing group available. The finite grid exercises both ways of resolving ties. The recorded attainment of Weighted is a separate observation. The two targets are 101/609 and 103/664. The audit excludes the 40 initial labels. In Supplementary Section S5, at 20 queries on A/LR, the nearest integer count is 3. Weighted selects 10. Its excess is |10/20 − 101/609| − |3/20 − 101/609| = 0.318309 to six decimal places. Both rules reach the nearest count of 20 at 120 queries.
3. The process integral uses trapezoids at budgets 10, 20, ... , 120 divided by 110. The zero-query convention point is excluded. At each candidate scope, the sequential protocol updates counts and rescales scores together. The comparison does not isolate either operation.
4. S5 applies to one fixed state with distinct entropies. The empirical check joins all 720 states before testing the 476 without ties. For all states, membership changed in 181 comparisons with entropy alone and six after distance ranking was removed. The changes in Q-Bias count all 720 states. The mean change was unfavorable in both SVM settings.
5. With common tie priority, ordered S/W agreement is 720/720 at the default targets. In A/LR and A/SVM it is 16/240 at a 0.30 target and 240/240 after the diagnostic tie correction. The correction is confined to that historical diagnostic. The primary software and results are unchanged.

## Numerical details

* The checker derives balanced accuracy from aggregate confusion counts. It reconstructs cumulative TV from the group count and target. The routine tolerance is 1e-10, allowing for the stored target rescaling. Exact arithmetic is used for nearest counts and the S5 inequality. S26 classifies absolute Q-Bias differences at or below 1e-12 as unchanged.
* The 10 paired seed differences give 9 degrees of freedom. Differences with range at most 1e-9 are reported with undefined intervals and p values. On the remaining pairs the script recomputes two-sided paired t probabilities and nominal 95% intervals, then applies Holm within each setting and metric. It evaluates the t tail by integrating the eighth power of sine after the substitution t = 3 cot(u). The small-angle branch uses a positive power series. The p-value comparison uses relative tolerance 1e-7 and absolute tolerance 1e-19.
* Printed S25 cells are compared at their displayed precision. In the 0.30 diagnostic the raw double-precision gaps are checked to 1e-16 and scaled gaps to 1e-10. Refits and archived summaries are compared at 1e-10 for individual metrics and 1e-9 for contrasts.
* The checker tests stored set and order indicators and recomputes their sums. It cannot reconstruct individual selections, verify clinical codes or rule out upstream preprocessing leakage. Archived AUC values can be compared but cannot be recomputed from predictions here. The finite checks complement the proofs in S9.4.

## Optional original checks

The original `verify.py` and `followup/verify_extra.py` require scientific Python packages. Use a disposable extraction and a compatible environment as described in [the historical instructions](reference/README_S9_20261218.md). Some legacy commands write summaries. The new one-command audit needs none of those packages or steps. Full model refits have separate input and access requirements described in [DATA_ACCESS.md](DATA_ACCESS.md).

## Additional descriptive checks

The coded-label example uses the sum over groups within a seed and then the unweighted mean of the ten ratios. It has no verified clinical polarity. The group preference check uses exact fractions for the two nominal targets, at the start of each default batch. It checks the observed count increments without assuming that either score enforces a quota.

For the entropy comparison, the archived strict cutoff is computed before approximation with the tenth highest entropy on the same ranking. The 1e-12 tolerance is used to assess recorded mean entropies and Q-Bias differences, never to define whether a case fell below the cutoff. The separate distance comparison retains the priority of the front and the completion rule. The archived state summaries support classifications and counts. They do not contain all candidate objectives or permit attribution of individual swaps to a particular floating-point operation.
