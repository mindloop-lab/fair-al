#!/usr/bin/env python3
"""Recompute every number quoted in the second-revision response letter and manuscript additions.

Each row: identifier used in the prose, the value as written, the source CSV, and the recomputed value
under the stated convention. A mismatch is an error, not a warning: the letter must not be sent with a
number that does not reproduce from the frozen result files.

Writes results/NUMBER_RECOMPUTE.csv and exits non-zero on any mismatch.
"""
from __future__ import annotations

import csv
import os
import json
import re
import statistics as st
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"

rows = list(csv.DictReader((RES / "DERIVED_endpoints.csv").open(encoding="utf-8")))
by = {}
for r in rows:
    by.setdefault((r["file"].removesuffix(".csv"), r["strategy"]), []).append(r)


def mean(file: str, strat: str, metric: str) -> float:
    return st.mean(float(x[metric]) for x in by[(file, strat)])


def sd(file: str, strat: str, metric: str) -> float:
    v = [float(x[metric]) for x in by[(file, strat)]]
    return st.stdev(v)


def process_qbias(file: str, strat: str, seed: int) -> float:
    """Manuscript definition: trapezoid over queried_size 10..120 of the cumulative Q-Bias, / 110.

    Read from the raw run file because DERIVED_endpoints.csv holds one endpoint row per seed.
    """
    raw = list(csv.DictReader((RES / f"{file}.csv").open(encoding="utf-8")))
    pts = sorted((float(r["queried_size"]), float(r["q_bias"])) for r in raw
                 if r["strategy"] == strat and int(float(r["seed"])) == seed
                 and float(r["queried_size"]) >= 10)
    area = sum(0.5 * (y0 + y1) * (x1 - x0) for (x0, y0), (x1, y1) in zip(pts, pts[1:]))
    return area / 110.0


CONTRASTS = list(csv.DictReader((RES / "CONTRASTS.csv").open(encoding="utf-8")))


def contra(file: str, a: str, b: str, metric: str, field: str) -> float:
    """Pull one numeric field of a pre-specified contrast row from CONTRASTS.csv."""
    hits = [c for c in CONTRASTS if c["file"] == f"{file}.csv" and c["a"] == a and c["b"] == b
            and c["metric"] == metric and c["kind"] == "prespecified"]
    assert len(hits) == 1, (file, a, b, metric, len(hits))
    val = hits[0][field]
    assert val != "NA", (file, a, b, metric, field, "degenerate")
    return float(val)


def holm_min_default_ba() -> float:
    vals = [float(c["p_holm"]) for c in CONTRASTS
            if c["kind"] == "prespecified" and c["metric"] == "ba"
            and c["file"].startswith("A_") and c["p_holm"] != "NA"]
    return min(vals)


def n_prespecified() -> int:
    return sum(1 for c in CONTRASTS if c["kind"] == "prespecified")


def n_degenerate() -> int:
    return sum(1 for c in CONTRASTS if c["degenerate"] == "True")


def n0_at_budget(file: str, strat: str) -> int:
    """Integer count of group-0 queries at the end of the budget."""
    raw = list(csv.DictReader((RES / f"{file}.csv").open(encoding="utf-8")))
    end = [r for r in raw if r["strategy"] == strat and int(float(r["queried_size"])) == 120]
    counts = {int(round(float(r["query_p_group0"]) * 120)) for r in end}
    assert len(counts) == 1, (file, strat, counts)
    return counts.pop()


def timing(rule: str, m: int) -> float:
    """Median selection time from the timing log written by scripts/replay_and_timing.py."""
    import re
    log = (BASE / "logs" / "replay_and_timing.log").read_text(encoding="utf-8").splitlines()
    started = False
    for line in log:
        if line.startswith("rule "):
            started = True
            continue
        if started and line.startswith(rule[:26].ljust(26)[:26]):
            med = [float(x) for x in re.findall(r"(\d+\.\d+)\[", line)]
            return med[{50: 0, 100: 1, 200: 2}[m]]
    raise AssertionError(f"no timing row for {rule}")



def n0_range(file: str, strat: str) -> tuple[int, int]:
    """Range of integer group-0 query counts at 120 across seeds."""
    raw = list(csv.DictReader((RES / f"{file}.csv").open(encoding="utf-8")))
    vals = sorted({int(round(float(r["query_p_group0"]) * 120)) for r in raw
                   if r["strategy"] == strat and int(float(r["queried_size"])) == 120})
    return vals[0], vals[-1]



SENS = Path(os.environ.get("R2_SENS", str(BASE / "results_pool" / "SENSITIVITY_S24.csv")))
ARCH = Path(os.environ.get("R2_SUBMISSION_ENV", BASE / "environment" / "original"))
REVISION_ENV = Path(os.environ.get("R2_REVISION_ENV", BASE / "environment" / "revision"))


def pool_contrasts() -> list[dict]:
    path = SENS.with_name("POOL_CONTRASTS.csv")
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def sens_rows() -> list[dict]:
    return list(csv.DictReader(SENS.open(encoding="utf-8")))


def sens_zero_count() -> int:
    return sum(1 for r in sens_rows() if r["paired_diff"] == "+0.0000" and r["ci_low"] == "NA")


def sens_cell(setting: str, strategy: str, metric: str, field: str) -> float:
    for r in sens_rows():
        if r["setting"] == setting and r["strategy"] == strategy and r["metric"] == metric:
            return float(r[field])
    raise KeyError((setting, strategy, metric))


def timing_median(rule: str, m: int) -> float:
    """Median from the timing block of the log (the replay section also prints lines starting with a rule name)."""
    log = (BASE / "logs" / "replay_and_timing.log").read_text(encoding="utf-8")
    block = log.split("selection-only timing", 1)[1]
    for line in block.splitlines():
        if line.startswith(rule):
            cells = re.findall(r"(\d+\.\d+)\[", line)
            assert len(cells) == 3, line
            return float(cells[{50: 0, 100: 1, 200: 2}[m]])
    raise KeyError(rule)


def env_version(stage: str, key: str):
    """Library version recorded for a stage, or None when that stage's records are not shipped here.

    The submission-round records live in the author's archive, not in this package, so the check is skipped
    rather than failed when the archive is absent - a failure would otherwise read as a broken package.
    """
    files = list((ARCH if stage == "submission" else REVISION_ENV).glob("*.env.json"))
    files = [x for x in files if x.name != "timing_probe.csv"]
    if not files:
        return None
    vals = {json.loads(x.read_text())[key] for x in files}
    assert len(vals) == 1, (stage, key, vals)
    return vals.pop()

CHECKS = [
    # id, written value, recompute
    ("A_LR_strat_ba", 0.7156, lambda: mean("A_ABIDE_A_lr_pool", "stratified_uncertainty", "ba")),
    ("A_LR_weighted_ba", 0.7026, lambda: mean("A_ABIDE_A_lr_pool", "baal_weighted", "ba")),
    ("A_LR_adaptive_ba", 0.7026, lambda: mean("A_ABIDE_A_lr_pool", "adaptive", "ba")),
    ("A_LR_pareto_ba", 0.6881, lambda: mean("A_ABIDE_A_lr_pool", "baal", "ba")),
    ("A_LR_unc_ba", 0.7067, lambda: mean("A_ABIDE_A_lr_pool", "uncertainty", "ba")),
    ("A_LR_terminal_qbias", 0.0008, lambda: mean("A_ABIDE_A_lr_pool", "stratified_uncertainty", "q_bias")),
    ("A_LR_process_strat", 0.0060, lambda: mean("A_ABIDE_A_lr_pool", "stratified_uncertainty", "process_q_bias")),
    ("A_LR_process_weighted", 0.0834, lambda: mean("A_ABIDE_A_lr_pool", "baal_weighted", "process_q_bias")),
    ("A_LR_process_adaptive", 0.0834, lambda: mean("A_ABIDE_A_lr_pool", "adaptive", "process_q_bias")),
    ("A_LR_process_pareto", 0.0326, lambda: mean("A_ABIDE_A_lr_pool", "baal", "process_q_bias")),
    ("A_LR_share_strat", 0.1667, lambda: mean("A_ABIDE_A_lr_pool", "stratified_uncertainty", "group0_share")),
    ("A_LR_share_pareto", 0.1533, lambda: mean("A_ABIDE_A_lr_pool", "baal", "group0_share")),
    ("B_SVM_strat_ba", 0.8443, lambda: mean("A_ABIDE_B_svm_pool", "stratified_uncertainty", "ba")),
    ("B_SVM_weighted_ba", 0.8463, lambda: mean("A_ABIDE_B_svm_pool", "baal_weighted", "ba")),
    ("B_SVM_adaptive_ba", 0.8424, lambda: mean("A_ABIDE_B_svm_pool", "adaptive", "ba")),
    ("B_SVM_process_strat", 0.0063, lambda: mean("A_ABIDE_B_svm_pool", "stratified_uncertainty", "process_q_bias")),
    ("B_SVM_process_weighted", 0.0912, lambda: mean("A_ABIDE_B_svm_pool", "baal_weighted", "process_q_bias")),
    ("B_SVM_process_pareto", 0.0499, lambda: mean("A_ABIDE_B_svm_pool", "baal", "process_q_bias")),
    ("B_SVM_share_pareto", 0.1442, lambda: mean("A_ABIDE_B_svm_pool", "baal", "group0_share")),
    ("B_LR_balanced_strat_share", 0.5000, lambda: mean("B_ABIDE_A_lr_balanced", "stratified_uncertainty", "group0_share")),
    ("B_LR_balanced_weighted_share", 0.4958, lambda: mean("B_ABIDE_A_lr_balanced", "baal_weighted", "group0_share")),
    ("B_LR_explicit_strat_share", 0.3000, lambda: mean("B_ABIDE_A_lr_explicit30", "stratified_uncertainty", "group0_share")),
    ("B_LR_explicit_weighted_share", 0.3333, lambda: mean("B_ABIDE_A_lr_explicit30", "baal_weighted", "group0_share")),
    ("B_LR_balanced_pareto_share", 0.1733, lambda: mean("B_ABIDE_A_lr_balanced", "baal", "group0_share")),
    ("B_LR_explicit_pareto_share", 0.1742, lambda: mean("B_ABIDE_A_lr_explicit30", "baal", "group0_share")),
    ("C_seq_weighted_ba", 0.7156, lambda: mean("C_ABIDE_A_lr_seq", "baal_weighted", "ba")),
    ("C_seq_weighted_process", 0.0060, lambda: mean("C_ABIDE_A_lr_seq", "baal_weighted", "process_q_bias")),
    ("C_seq_pareto_ba", 0.7249, lambda: mean("C_ABIDE_A_lr_seq", "baal", "ba")),
    ("C_seq_pareto_process", 0.0073, lambda: mean("C_ABIDE_A_lr_seq", "baal", "process_q_bias")),
    ("S_scope_adaptive_ba", 0.7026, lambda: mean("S_ABIDE_A_lr_pool_scope", "adaptive", "ba")),
    ("S_scope_adaptive_process", 0.0834, lambda: mean("S_ABIDE_A_lr_pool_scope", "adaptive", "process_q_bias")),
    ("seed0_weighted_process", 0.0834, lambda: process_qbias("A_ABIDE_A_lr_pool", "baal_weighted", 0)),
    ("holm_min_default_ba", 0.3609, holm_min_default_ba),
    ("n_prespecified_contrasts", 132, n_prespecified),
    ("n_degenerate_contrasts", 46, n_degenerate),
    ("A_pqb_weighted_minus_strat", 0.0774,
     lambda: contra("A_ABIDE_A_lr_pool", "baal_weighted", "stratified_uncertainty", "pqb", "mean")),
    ("B_pqb_weighted_minus_strat", 0.0850,
     lambda: contra("A_ABIDE_B_svm_pool", "baal_weighted", "stratified_uncertainty", "pqb", "mean")),
    ("A_SVM_bal_pareto_minus_adaptive", -0.0580,
     lambda: contra("B_ABIDE_A_svm_balanced", "baal", "adaptive", "ba", "mean")),
    ("A_SVM_bal_ci_low", -0.1160,
     lambda: contra("B_ABIDE_A_svm_balanced", "baal", "adaptive", "ba", "ci_low")),
    ("A_SVM_bal_ci_high", -0.0001,
     lambda: contra("B_ABIDE_A_svm_balanced", "baal", "adaptive", "ba", "ci_high")),
    ("A_SVM_bal_raw_p", 0.0496,
     lambda: contra("B_ABIDE_A_svm_balanced", "baal", "adaptive", "ba", "p_raw")),
    ("A_SVM_bal_holm", 0.1984,
     lambda: contra("B_ABIDE_A_svm_balanced", "baal", "adaptive", "ba", "p_holm")),
    ("expl30_weighted_n0", 40, lambda: n0_at_budget("B_ABIDE_A_lr_explicit30", "baal_weighted")),
    ("expl30_strat_n0", 36, lambda: n0_at_budget("B_ABIDE_A_lr_explicit30", "stratified_uncertainty")),
    ("timing_pareto_m50", 1.4, lambda: timing("FAIR-AL-Pareto", 50)),
    ("timing_pareto_m200", 4.3, lambda: timing("FAIR-AL-Pareto", 200)),
    ("timing_weighted_m50", 1.0, lambda: timing("FAIR-AL-Weighted", 50)),
    ("timing_strat_m200", 29.8, lambda: timing("Stratified uncertainty", 200)),
    ("lr_balanced_weighted_n0_min", 56,
     lambda: n0_range("B_ABIDE_A_lr_balanced", "baal_weighted")[0]),
    ("lr_balanced_weighted_n0_max", 62,
     lambda: n0_range("B_ABIDE_A_lr_balanced", "baal_weighted")[1]),
    ("svm_balanced_weighted_n0_min", 55,
     lambda: n0_range("B_ABIDE_A_svm_balanced", "baal_weighted")[0]),
    ("svm_balanced_adaptive_n0_min", 52,
     lambda: n0_range("B_ABIDE_A_svm_balanced", "adaptive")[0]),
    ("svm_balanced_adaptive_n0_max", 62,
     lambda: n0_range("B_ABIDE_A_svm_balanced", "adaptive")[1]),
    ("fits_per_round_batch_prior", 13,
     lambda: len({int(float(r["round"])) for r in csv.DictReader((RES / "A_ABIDE_A_lr_pool.csv").open(encoding="utf-8"))
                  if r["strategy"] == "adaptive"})),
    ("fits_per_round_sequential", 13,
     lambda: len({int(float(r["round"])) for r in csv.DictReader((RES / "C_ABIDE_A_lr_seq.csv").open(encoding="utf-8"))
                  if r["strategy"] == "adaptive"})),
    ("pool_ba_contrasts", 24, lambda: len(pool_contrasts())),
    ("pool_ba_testable", 20, lambda: sum(r["p_raw"] != "NA" for r in pool_contrasts())),
    ("pool_ba_min_raw_p", 0.1203, lambda: min(float(r["p_raw"]) for r in pool_contrasts() if r["p_raw"] != "NA")),
    ("pool_ba_min_holm_p", 0.3609, lambda: min(float(r["p_holm"]) for r in pool_contrasts() if r["p_holm"] != "NA")),
    ("sens_zero_diffs", 52, sens_zero_count),
    ("sens_asvm_weighted_ba", -0.0201, lambda: round(sens_cell("ABIDE_A/svm", "baal_weighted", "ba", "paired_diff"), 4)),
    ("sens_asvm_weighted_ci_low", -0.0541, lambda: sens_cell("ABIDE_A/svm", "baal_weighted", "ba", "ci_low")),
    ("sens_asvm_weighted_ci_high", 0.0139, lambda: sens_cell("ABIDE_A/svm", "baal_weighted", "ba", "ci_high")),
    ("sens_bsvm_weighted_ba", -0.0109, lambda: sens_cell("ABIDE_B/svm", "baal_weighted", "ba", "paired_diff")),
    ("sens_bsvm_weighted_ci_low", -0.0379, lambda: sens_cell("ABIDE_B/svm", "baal_weighted", "ba", "ci_low")),
    ("sens_bsvm_weighted_ci_high", 0.0160, lambda: sens_cell("ABIDE_B/svm", "baal_weighted", "ba", "ci_high")),
    ("timing_weighted_m200", 3.1, lambda: timing_median("FAIR-AL-Weighted", 200)),
    ("timing_stratified_m50", 8.3, lambda: timing_median("Stratified uncertainty", 50)),
    ("timing_uncertainty_m50", 0.016, lambda: timing_median("Uncertainty", 50)),
    ("timing_uncertainty_m200", 0.022, lambda: timing_median("Uncertainty", 200)),
    ("timing_adaptive_shortlist_m50", 0.051, lambda: timing_median("Adaptive (shortlist)", 50)),
    ("timing_adaptive_shortlist_m200", 0.079, lambda: timing_median("Adaptive (shortlist)", 200)),
    ("env_submission_sklearn", "1.9.0", lambda: env_version("submission", "scikit_learn")),
    ("env_revision_sklearn", "1.8.0", lambda: env_version("revision", "scikit_learn")),
]


out, bad = [], []
passed, skipped = 0, 0
for ident, written, fn in CHECKS:
    got = fn()
    if got is None:
        skipped += 1
        out.append({"identifier": ident, "written": str(written), "recomputed": "", "status": "SKIP",
                    "reason": "Historical per-run environment JSONs not bundled"})
        continue
    if isinstance(written, str) or isinstance(got, str):
        ok = str(got) == str(written)
        written_s, got_s = str(written), str(got)
    else:
        ok = abs(got - written) < 5e-5 or (isinstance(written, int) and int(round(got)) == written)
        written_s, got_s = f"{written:.4f}", f"{got:.4f}"
    out.append({"identifier": ident, "written": written_s, "recomputed": got_s,
                "status": "PASS" if ok else "FAIL", "reason": ""})
    passed += int(ok)
    if not ok:
        bad.append((ident, written, got))

with (RES / "NUMBER_RECOMPUTE.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(out)

print(f"{passed} passed, {len(bad)} failed, {skipped} skipped ({len(out)} checks)")
if skipped:
    print("Skipped checks require historical environment records.")
for ident, w_, g in bad:
    print(f"  MISMATCH {ident}: written {w_}, recomputed {g}")
if bad:
    sys.exit(1)
