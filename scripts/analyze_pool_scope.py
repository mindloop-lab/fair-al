#!/usr/bin/env python3
"""Candidate-scope sensitivity for the second revision (v4), Table S22.

Compares each acquisition rule run with the top-200 entropy shortlist (the main matrix) against the same
rule with the whole unlabeled pool as candidate set. Partitions, classifiers, seeds, budget, batch size and
target are identical; only the candidate scope changes. Endpoints are computed with the same definitions as
the main matrix: terminal values at 120 queries, and process Q-Bias as the trapezoidal integral of the
cumulative Q-Bias over the queried fraction, evaluated from integer query counts.

Outputs results_pool/SENSITIVITY_S22.csv and build/supplement/table_r2_sensitivity.tex. Every number in the
table comes from those CSVs; nothing is transcribed by hand.
"""
from __future__ import annotations

import csv
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
REPO = BASE.parents[1]
# default layout of the working tree; every path can be redirected so the script also runs inside the
# reviewer code package, where the results are shipped next to the scripts
SHORT = Path(os.environ.get("R2_SHORTLIST", BASE / "results"))       # main-matrix results
POOL = Path(os.environ.get("R2_POOL", BASE / "results_pool"))         # full-pool runs
SUPP = Path(os.environ.get("R2_SUPP", BASE / "build" / "supplement"))  # LaTeX output, optional
LABEL = {"baal": "FAIR-AL-Pareto", "baal_weighted": "FAIR-AL-Weighted",
         "adaptive": "Adaptive group-weighted"}
SETTINGS = [("ABIDE_A", "lr"), ("ABIDE_A", "svm"), ("ABIDE_A", "mlp"),
            ("ABIDE_B", "lr"), ("ABIDE_B", "svm"), ("ABIDE_B", "mlp")]


def qbias(n: int, n0: int, pi0: float) -> float:
    return abs(n0 / n - pi0) if n else 0.0


def series(path: Path, strategy: str) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = defaultdict(list)
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if r["strategy"] != strategy:
            continue
        out[int(r["seed"])].append(r)
    for seed in out:
        out[seed].sort(key=lambda r: int(float(r["queried_size"])))
    return out


def endpoints(run: list[dict]) -> tuple[float, float, float]:
    """balanced accuracy, terminal Q-Bias, process Q-Bias for one seed."""
    last = run[-1]
    ba = float(last["balanced_accuracy"])
    pi0 = float(last["target_p_group0"])
    pts = []
    for r in run:
        n = int(round(float(r["queried_size"])))
        if n == 0:
            continue
        n0 = int(round(float(r["query_p_group0"]) * n))
        pts.append((n, qbias(n, n0, pi0)))
    terminal = pts[-1][1]
    area = 0.0
    for (n1, q1), (n2, q2) in zip(pts, pts[1:]):
        area += 0.5 * (q1 + q2) * (n2 - n1)
    process = area / (pts[-1][0] - pts[0][0]) if pts[-1][0] > pts[0][0] else 0.0
    return ba, terminal, process


def paired(a: list[float], b: list[float]) -> tuple[float, float, float]:
    d = [x - y for x, y in zip(a, b)]
    m = st.mean(d)
    sd = st.stdev(d) if len(d) > 1 else 0.0
    half = 1.96 * sd / (len(d) ** 0.5) if sd else 0.0
    return m, m - half, m + half


def main() -> None:
    rows = []
    checks = []
    for ds, clf in SETTINGS:
        short_file = SHORT / f"A_{ds}_{clf}_pool.csv"
        pool_file = POOL / f"P_{ds}_{clf}_poolscope.csv"
        assert short_file.exists() and pool_file.exists(), (short_file, pool_file)
        for strat in ("baal", "baal_weighted", "adaptive"):
            s_short = series(short_file, strat)
            s_pool = series(pool_file, strat)
            seeds = sorted(set(s_short) & set(s_pool))
            assert len(seeds) == 10, (ds, clf, strat, len(seeds))
            sm = {k: [] for k in ("ba", "qb", "pqb")}
            pm = {k: [] for k in ("ba", "qb", "pqb")}
            for seed in seeds:
                ba, qb, pqb = endpoints(s_short[seed])
                sm["ba"].append(ba); sm["qb"].append(qb); sm["pqb"].append(pqb)
                ba, qb, pqb = endpoints(s_pool[seed])
                pm["ba"].append(ba); pm["qb"].append(qb); pm["pqb"].append(pqb)
            for metric in ("ba", "qb", "pqb"):
                m, lo, hi = paired(pm[metric], sm[metric])
                rows.append({
                    "setting": f"{ds}/{clf}", "strategy": strat, "metric": metric,
                    "shortlist_mean": f"{st.mean(sm[metric]):.4f}",
                    "pool_mean": f"{st.mean(pm[metric]):.4f}",
                    "paired_diff": f"{m:+.4f}", "ci_low": f"{lo:+.4f}", "ci_high": f"{hi:+.4f}",
                    "n_seeds": len(seeds),
                })
                checks.append((ds, clf, strat, metric, m, lo, hi))
    out = POOL / "SENSITIVITY_S22.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    # LaTeX table: one block per setting, three rules, three metrics of the paired difference
    lines = [r"\begin{table}[htbp]\centering\scriptsize",
             r"\caption{Candidate-scope sensitivity: each rule run with the whole unlabeled pool instead of "
             r"the top-200 entropy shortlist, paired by seed (0--9). Entries are the paired mean difference "
             r"(pool minus shortlist) with its 95\% confidence interval over ten seeds, for balanced accuracy, "
             r"terminal Q-Bias and process Q-Bias. Partitions, classifiers, initial labeled sets, budgets, "
             r"batch sizes and targets are unchanged; only the candidate set differs. An interval that covers "
             r"zero is not evidence of an effect, and none of these intervals excludes an effect of practical "
             r"size.}",
             r"\label{tab:r2_sensitivity}",
             r"\begin{adjustbox}{max width=\textwidth}",
             r"\begin{tabular}{@{}lrrrrrrrrr@{}}",
             r"\toprule",
             r"Rule & \multicolumn{3}{c}{$\Delta$ balanced accuracy} & "
             r"\multicolumn{3}{c}{$\Delta$ terminal Q-Bias} & \multicolumn{3}{c}{$\Delta$ process Q-Bias}\\",
             r" & mean & CI low & CI high & mean & CI low & CI high & mean & CI low & CI high \\",
             r"\midrule"]
    for ds, clf in SETTINGS:
        block = [r for r in rows if r["setting"] == f"{ds}/{clf}"]
        if not block:
            continue
        label = f"{ds}/{clf}".replace("_", r"\_")
        lines.append(rf"\addlinespace[2pt]\multicolumn{{10}}{{@{{}}l}}{{\itshape {label}}}\\")
        for strat in ("baal", "baal_weighted", "adaptive"):
            by = {r["metric"]: r for r in block if r["strategy"] == strat}
            cells = []
            for metric in ("ba", "qb", "pqb"):
                cells += [by[metric]["paired_diff"], by[metric]["ci_low"], by[metric]["ci_high"]]
            lines.append(f"{LABEL[strat]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    if SUPP.exists():
        target = SUPP / "table_r2_sensitivity.tex"
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {target}")
    else:
        print("no build directory: skipped the LaTeX rendering")

    # headline checks: how many of the 54 contrasts cross zero, and the largest shift
    cross = [c for c in checks if c[5] <= 0 <= c[6]]
    print(f"contrasts whose CI covers zero: {len(cross)} of {len(checks)}")
    big = sorted(checks, key=lambda c: -abs(c[4]))[:3]
    print("largest |paired difference|:", [(f"{c[0]}/{c[1]}", c[2], c[3], f"{c[4]:+.4f}") for c in big])


if __name__ == "__main__":
    main()
