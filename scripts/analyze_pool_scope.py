#!/usr/bin/env python3
"""Candidate-scope sensitivity for the second revision (v4.2), Table S24 and full-pool BA contrasts.

Compares each acquisition rule run with the top-200 entropy shortlist (the main matrix) against the same
rule with the whole unlabeled pool as candidate set. Partitions, classifiers, seeds, budget, batch size and
target are identical; only the candidate scope changes. Endpoints are computed with the same definitions as
the main matrix: terminal values at 120 queries, and process Q-Bias as the trapezoidal integral of the
cumulative Q-Bias over the queried fraction, evaluated from integer query counts.

Writes SENSITIVITY_S24.csv and POOL_CONTRASTS.csv to results_pool/, and the S24 TeX file to
build/supplement/. Within-rule scope sensitivity and between-rule BA contrasts are separate.
"""
from __future__ import annotations

import csv
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

from scipy.stats import t

from analyze_matrix import PRESPEC, contrast, holm

BASE = Path(__file__).resolve().parents[1]
SHORT = Path(os.environ.get("R2_SHORTLIST", BASE / "results"))
POOL = Path(os.environ.get("R2_POOL", BASE / "results_pool"))
SUPP = Path(os.environ.get("R2_SUPP", BASE / "build" / "supplement"))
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


def paired(a: list[float], b: list[float]) -> tuple[float, float | None, float | None]:
    differences = [x - y for x, y in zip(a, b, strict=True)]
    mean = st.mean(differences)
    # Match the paired contrast convention used for Table S19.
    if max(differences) - min(differences) < 1e-9:
        return mean, None, None
    half_width = t.ppf(0.975, len(differences) - 1) * st.stdev(differences) / len(differences) ** 0.5
    return mean, mean - half_width, mean + half_width


def main() -> None:
    rows = []
    checks = []
    pool_contrasts = []
    for ds, clf in SETTINGS:
        short_file = SHORT / f"A_{ds}_{clf}_pool.csv"
        pool_file = POOL / f"P_{ds}_{clf}_poolscope.csv"
        assert short_file.exists() and pool_file.exists(), (short_file, pool_file)
        data = {}
        sources = {}
        target_by_seed = {}
        for strat in dict.fromkeys(name for pair in PRESPEC for name in pair):
            path = short_file if strat == "stratified_uncertainty" else pool_file
            # Stratified uncertainty already uses the full pool in the reference runs.
            sources[strat] = path.name
            runs = series(path, strat)
            assert sorted(runs) == list(range(10)), (ds, clf, strat)
            for seed, run in runs.items():
                assert [int(r["queried_size"]) for r in run] == list(range(0, 121, 10))
                assert all(r["target_distribution_mode"] == "pool" for r in run)
                target = float(run[-1]["target_p_group0"])
                assert target_by_seed.setdefault(seed, target) == target, (ds, clf, seed)
                data[(strat, seed)] = {"ba": endpoints(run)[0]}
        family = [contrast(data, a, b, "ba") for a, b in PRESPEC]
        assert all(c is not None and c["n"] == 10 for c in family)
        adjusted = holm([c["p_raw"] for c in family])
        testable = sum(p is not None for p in adjusted)
        for c, p_holm in zip(family, adjusted, strict=True):
            pool_contrasts.append({
                "setting": f"{ds}/{clf}", "strategy": c["a"], "comparator": c["b"],
                "endpoint": "balanced_accuracy_at_120", "n_seeds": c["n"], "seeds": c["seeds"],
                "paired_diff": c["mean"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                "p_raw": c["p_raw"], "p_holm": p_holm, "family_size": len(family),
                "family_testable": testable, "constant_difference": c["degenerate"],
                "strategy_run": sources[c["a"]], "comparator_run": sources[c["b"]],
            })
        for strat in ("baal", "baal_weighted", "adaptive"):
            s_short = series(short_file, strat)
            s_pool = series(pool_file, strat)
            seeds = list(range(10))
            assert sorted(s_short) == sorted(s_pool) == seeds, (ds, clf, strat)
            for seed in seeds:
                for rows_by_seed in (s_short, s_pool):
                    assert [int(r["queried_size"]) for r in rows_by_seed[seed]] == list(range(0, 121, 10))
                assert [r["target_p_group0"] for r in s_short[seed]] == [
                    r["target_p_group0"] for r in s_pool[seed]
                ], (ds, clf, strat, seed)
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
                    "paired_diff": f"{m:+.4f}", "ci_low": f"{lo:+.4f}" if lo is not None else "NA",
                    "ci_high": f"{hi:+.4f}" if hi is not None else "NA",
                    "n_seeds": len(seeds),
                })
                checks.append((ds, clf, strat, metric, m, lo, hi))
    out = POOL / "SENSITIVITY_S24.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    contrast_output = POOL / "POOL_CONTRASTS.csv"
    with contrast_output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(pool_contrasts[0]))
        writer.writeheader()
        writer.writerows({k: "NA" if v is None else v for k, v in c.items()} for c in pool_contrasts)
    print(f"wrote {contrast_output} ({len(pool_contrasts)} rows)")

    # LaTeX table: one block per setting, three rules, three metrics of the paired difference
    lines = [r"\begin{table}[htbp]\centering\scriptsize",
             r"\caption{Candidate-scope sensitivity: each rule run with the whole unlabeled pool instead of "
             r"the top-200 entropy shortlist, paired by seed (0--9). Entries are the paired mean difference "
             r"(pool minus shortlist) with its 95\% confidence interval over ten seeds, for balanced accuracy, "
             r"terminal Q-Bias and process Q-Bias. Intervals use Student's $t$ distribution "
             r"with nine degrees of freedom. NA indicates a constant paired difference across seeds, "
             r"reported descriptively. Partitions, classifiers, initial labeled sets, budgets, "
             r"batch sizes, and targets are shared between the paired runs.}",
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
        label = f"{ds.replace('_', '-')}/{clf.upper()}"
        lines.append(rf"\addlinespace[2pt]\multicolumn{{10}}{{@{{}}l}}{{\itshape {label}}}\\")
        for strat in ("baal", "baal_weighted", "adaptive"):
            by = {r["metric"]: r for r in block if r["strategy"] == strat}
            cells = []
            for metric in ("ba", "qb", "pqb"):
                cells += [by[metric]["paired_diff"], by[metric]["ci_low"], by[metric]["ci_high"]]
            lines.append(f"{LABEL[strat]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    SUPP.mkdir(parents=True, exist_ok=True)
    target = SUPP / "table_r2_sensitivity.tex"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {target}")

    constant = [c for c in checks if c[5] is None]
    cross = [c for c in checks if c[5] is not None and c[5] <= 0 <= c[6]]
    print(f"constant seed-level contrasts: {len(constant)} of {len(checks)}")
    print(f"nonconstant contrasts whose interval includes zero: {len(cross)} of {len(checks) - len(constant)}")
    big = sorted(checks, key=lambda c: -abs(c[4]))[:3]
    print("largest |paired difference|:", [(f"{c[0]}/{c[1]}", c[2], c[3], f"{c[4]:+.4f}") for c in big])


if __name__ == "__main__":
    main()
