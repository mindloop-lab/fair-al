#!/usr/bin/env python3
"""Generate every R2 LaTeX table from the result CSVs.

No number is typed by hand: the manuscript tables are rendered from
results/DERIVED_endpoints.csv and results/CONTRASTS.csv, and the timing table adds the selection
benchmark measured by scripts/replay_and_timing.py (hard-coded below only for the 50/100/200 medians,
which are also printed by that script for audit).
"""
from __future__ import annotations

import csv
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
MAIN = BASE / "build" / "main"
SUPP = BASE / "build" / "supplement"
MAIN.mkdir(parents=True, exist_ok=True)
SUPP.mkdir(parents=True, exist_ok=True)

LBL = {"uncertainty": "Uncertainty", "stratified_uncertainty": "Stratified uncertainty",
       "adaptive": "Adaptive group-weighted", "baal_weighted": "FAIR-AL-Weighted",
       "baal": "FAIR-AL-Pareto"}
ORDER = ["uncertainty", "stratified_uncertainty", "adaptive", "baal_weighted", "baal"]
SETTINGS = [("A_ABIDE_A_lr_pool", "ABIDE-A/LR"), ("A_ABIDE_A_svm_pool", "ABIDE-A/SVM"),
            ("A_ABIDE_A_mlp_pool", "ABIDE-A/MLP"), ("A_ABIDE_B_lr_pool", "ABIDE-B/LR"),
            ("A_ABIDE_B_svm_pool", "ABIDE-B/SVM"), ("A_ABIDE_B_mlp_pool", "ABIDE-B/MLP")]

rows = list(csv.DictReader((RES / "DERIVED_endpoints.csv").open(encoding="utf-8")))
by = defaultdict(list)
for r in rows:
    by[(r["file"].removesuffix(".csv"), r["strategy"])].append(r)
contrasts = list(csv.DictReader((RES / "CONTRASTS.csv").open(encoding="utf-8")))


def ms(file: str, strat: str, metric: str) -> tuple[float, float]:
    vals = [float(x[metric]) for x in by[(file, strat)]]
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def f4(x: float) -> str:
    return f"{x:.4f}"


def fmt_p(v: str) -> str:
    """p values below 1e-3 in scientific notation, never as 0.000."""
    if v == "NA":
        return "NA"
    x = float(v)
    if x < 1e-3:
        mant, exp = f"{x:.1e}".split("e")
        return rf"${mant}\times10^{{{int(exp)}}}$"
    return f"{x:.3f}"


def sgn(x: float) -> str:
    return f"${x:+.4f}$"


def endpoint_table(files: list[tuple[str, str]], caption: str, label: str, size: str) -> str:
    lines = [r"\begin{table}[htbp]\centering" + ("\\small" if size == "small" else ""),
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\begin{adjustbox}{max width=\textwidth}",
             r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Setting & Strategy & Bal.~Acc. & Q-Bias $\downarrow$ & Process Q-Bias $\downarrow$ & Group-0 share \\",
             r"\midrule"]
    for file, name in files:
        for i, strat in enumerate(ORDER):
            ba, bas = ms(file, strat, "ba")
            qb, qbs = ms(file, strat, "q_bias")
            pq, _ = ms(file, strat, "process_q_bias")
            sh, _ = ms(file, strat, "group0_share")
            head = name if i == 0 else ""
            lines.append(f"{head} & {LBL[strat]} & {ba:.4f} $\\pm$ {bas:.4f} & {qb:.4f} $\\pm$ {qbs:.4f} & "
                         f"{pq:.4f} & {sh:.4f} \\\\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    return "\n".join(lines)


def contrast_table() -> str:
    """Table S19 as a longtable, grouped by setting and metric.

    The table carries 132 comparison rows; a float is silently cut at the page boundary, so it is set as a
    longtable that breaks, repeats its header and keeps every row. Each group of four rows is preceded by
    a header line naming the setting and the metric, which keeps six columns inside the text block. Every
    numeric cell comes from CONTRASTS.csv. A degenerate contrast (constant paired difference) prints the
    difference and NA for the two interval bounds, the raw p and the adjusted p; the family size in force
    is printed per row.
    """
    short = {"uncertainty": "Uncertainty", "stratified_uncertainty": "Stratified",
             "adaptive": "Adaptive", "baal_weighted": "Weighted", "baal": "Pareto"}
    label = {"A_ABIDE_A_lr_pool": "ABIDE-A/LR", "A_ABIDE_A_svm_pool": "ABIDE-A/SVM",
             "A_ABIDE_A_mlp_pool": "ABIDE-A/MLP", "A_ABIDE_B_lr_pool": "ABIDE-B/LR",
             "A_ABIDE_B_svm_pool": "ABIDE-B/SVM", "A_ABIDE_B_mlp_pool": "ABIDE-B/MLP",
             "B_ABIDE_A_lr_balanced": "ABIDE-A/LR, balanced target",
             "B_ABIDE_A_lr_explicit30": "ABIDE-A/LR, $\\pi_0=0.30$",
             "B_ABIDE_A_svm_balanced": "ABIDE-A/SVM, balanced target",
             "B_ABIDE_A_svm_explicit30": "ABIDE-A/SVM, $\\pi_0=0.30$",
             "C_ABIDE_A_lr_seq": "ABIDE-A/LR, sequential updates"}
    metric_lbl = {"ba": "balanced accuracy", "qb": "terminal Q-Bias", "pqb": "process Q-Bias"}
    head = (r"{\scriptsize\setlength{\tabcolsep}{2.5pt}%",
            r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{108pt} r r r r r@{}}",
            r"\caption{Pre-specified paired contrasts of the second revision (seeds 0--9), all 11 settings "
            r"and three metrics, grouped by setting and metric. Holm adjustment is applied within each "
            r"setting--metric family and the family size in force is printed per row. A contrast whose "
            r"paired difference is identical on every seed has no standard error and therefore no test "
            r"statistic: the difference is printed and both interval bounds, the raw $p$ and the adjusted "
            r"$p$ are reported as NA; a constant zero difference is treated the same way. $p$ values below "
            r"$10^{-3}$ are given in scientific notation. Comparisons are Pareto (FAIR-AL-Pareto), Weighted "
            r"(FAIR-AL-Weighted), Stratified (stratified uncertainty), Adaptive (adaptive group-weighted "
            r"uncertainty) and Uncertainty (plain uncertainty sampling). }\label{tab:r2_contrasts}\\",
            r"\toprule",
            r"Comparison & $\Delta$ & 95\%~CI low & 95\%~CI high & raw $p$ & Holm ($m$) \\",
            r"\midrule",
            r"\endfirsthead",
            r"\multicolumn{6}{@{}l}{\itshape Table S19 (continued)}\\",
            r"\toprule",
            r"Comparison & $\Delta$ & 95\%~CI low & 95\%~CI high & raw $p$ & Holm ($m$) \\",
            r"\midrule",
            r"\endhead",
            r"\midrule",
            r"\multicolumn{6}{r@{}}{\itshape continued on the next page}\\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot")
    lines = list(head)
    n_rows = 0
    for name_file in list(label):
        for metric in ("ba", "qb", "pqb"):
            fam = [c for c in contrasts if c["file"] == name_file + ".csv"
                   and c["metric"] == metric and c["kind"] == "prespecified"]
            if not fam:
                continue
            # \\* keeps the group header on the same page as its first rows instead of stranding it
            lines.append(rf"\addlinespace[3pt]\multicolumn{{6}}{{@{{}}l}}{{\itshape "
                         rf"{label[name_file]} --- {metric_lbl[metric]}}}\\*")
            for c in fam:
                ptxt = fmt_p(c["p_raw"])
                htxt = fmt_p(c["p_holm"])
                if c["ci_low"] == "NA":
                    lo_txt, hi_txt = "NA", "NA"
                else:
                    lo_txt = f"{float(c['ci_low']):+.4f}"
                    hi_txt = f"{float(c['ci_high']):+.4f}"
                lines.append(rf"{short[c['a']]} $-$ {short[c['b']]} & {sgn(float(c['mean']))} & "
                             f"{lo_txt} & {hi_txt} & {ptxt} & {htxt} ({c['family_m']}) \\\\")
                n_rows += 1
    lines += [r"\end{longtable}}"]
    expected = sum(1 for c in contrasts if c["kind"] == "prespecified")
    assert n_rows == expected == 132, (n_rows, expected)
    return "\n".join(lines)


def target_table() -> str:
    files = [("B_ABIDE_A_lr_balanced", "LR, balanced"), ("B_ABIDE_A_lr_explicit30", "LR, $\\pi_0=0.30$"),
             ("B_ABIDE_A_svm_balanced", "SVM, balanced"), ("B_ABIDE_A_svm_explicit30", "SVM, $\\pi_0=0.30$")]
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Target sensitivity of the second revision on ABIDE-A. The realised group-0 share is the "
             r"cumulative queried share at 120 queries, and Q-Bias is evaluated against the target of the same row.}",
             r"\label{tab:r2_targets}",
             r"\begin{adjustbox}{max width=\textwidth}",
             r"\begin{tabular}{llrrr}", r"\toprule",
             r"Setting & Strategy & Target & Realised & Q-Bias \\", r"\midrule"]
    for file, name in files:
        for i, strat in enumerate(ORDER):
            tg, _ = ms(file, strat, "target_group0_share")
            sh, _ = ms(file, strat, "group0_share")
            qb, _ = ms(file, strat, "q_bias")
            head = name if i == 0 else ""
            lines.append(f"{head} & {LBL[strat]} & {tg:.4f} & {sh:.4f} & {qb:.4f} \\\\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    return "\n".join(lines)


def parse_timing() -> dict[str, list[tuple[float, float, float]]]:
    """Median and inter-quartile range of the selection time per rule, read from the timing log.

    Hard-coding these numbers in the table generator is how a stale benchmark survives a fix; the log is
    the source and the table is rendered from it. Each row of the log reads ``name  med[q1-q3] ...``.
    """
    log = BASE / "logs" / "replay_and_timing.log"
    assert log.exists(), f"run scripts/replay_and_timing.py first: {log} missing"
    out: dict[str, list[tuple[float, float, float]]] = {}
    in_block = False
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("thread configuration"):
            print("  timing log:", line.strip())
            continue
        if line.startswith("rule "):
            in_block = True
            continue
        if in_block:
            if not line.strip() or line.startswith("note:") or line.startswith("measured"):
                break
            name = line[:26].strip()
            cells = re.findall(r"(\d+\.\d+)\[\s*(\d+\.\d+)\s*-\s*(\d+\.\d+)\s*\]", line)
            assert len(cells) == 3, line
            out[name] = [(float(a), float(b), float(c)) for a, b, c in cells]
    for key in ("FAIR-AL-Pareto", "FAIR-AL-Weighted", "Stratified uncertainty", "Uncertainty",
                "Adaptive (shortlist)", "Adaptive (pool)"):
        assert key in out, f"{key} missing from {log}"
    out["Adaptive group-weighted"] = out.pop("Adaptive (shortlist)")
    return out


def fitting_rows() -> list[tuple[str, float, int]]:
    """Mean fitting time per round for each setting, from the run records themselves."""
    rows = []
    for file, name in SETTINGS:
        ts = [float(r["train_seconds"]) for r in csv.DictReader((RES / f"{file}.csv").open(encoding="utf-8"))
              if r.get("train_seconds") not in (None, "")]
        rows.append((name, st.mean(ts) * 1e3, len(ts)))
    return rows


def timing_table() -> str:
    sel = parse_timing()
    order = ["FAIR-AL-Pareto", "FAIR-AL-Weighted", "Stratified uncertainty", "Uncertainty",
             "Adaptive group-weighted"]
    fit = fitting_rows()
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Acquisition cost. Panel A: selection time of the acquisition rule alone, measured on "
             r"a synthetic state with a fixed posterior and a query history disjoint from the candidates, "
             r"median with inter-quartile range over 30 repeats per cell, numerical libraries pinned to one "
             r"thread. Panel B: mean classifier fitting time per evaluation round in the actual second-revision "
             r"runs (13 rounds per run, every policy fitting once per round). The two panels come from "
             r"different sources and are not summed into an end-to-end figure.}",
             r"\label{tab:r2_timing}",
             r"\begin{adjustbox}{max width=\textwidth}",
             r"\begin{tabular}{lrrr}",
             r"\toprule",
             r"\multicolumn{4}{@{}l}{\itshape Panel A --- selection time (ms per call), median [IQR]}\\",
             r"Rule & $m=50$ & $m=100$ & $m=200$ \\",
             r"\midrule"]
    for name in order:
        def fmt(v: float) -> str:
            # a cell rounded to 0.0 ms would read as "too fast to measure"; small values keep three decimals
            return f"{v:.3f}" if v < 0.1 else f"{v:.1f}"
        cells = "".join(f" & {fmt(med)} [{fmt(q1)}--{fmt(q3)}]" for med, q1, q3 in sel[name])
        lines.append(f"{name}{cells} \\\\")
    lines += [r"\midrule",
              r"\multicolumn{4}{@{}l}{\itshape Panel B --- classifier fitting time (ms per round), mean over "
              r"runs}\\",
              r"Setting & mean (ms) & fits & \\",
              r"\midrule"]
    for name, v, n in fit:
        lines.append(f"{name} & {v:.1f} & {n} & \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    return "\n".join(lines)


(MAIN / "table_r2_endpoints_main.tex").write_text(endpoint_table(
    [("A_ABIDE_A_lr_pool", "ABIDE-A/LR"), ("A_ABIDE_B_svm_pool", "ABIDE-B/SVM")],
    "Second-revision endpoint comparison of the two representative settings (means over seeds 0--9; "
    "Q-Bias and balanced accuracy are given with the standard deviation). Adaptive group-weighted "
    "uncertainty is the simple baseline requested in review; process Q-Bias is the budget-integrated "
    "Q-Bias defined in the text. ABIDE-B is a secondary proxy-group analysis.",
    "tab:r2_endpoints", "small"), encoding="utf-8")

(SUPP / "table_r2_endpoints_full.tex").write_text(endpoint_table(
    SETTINGS,
    "Second-revision endpoint comparison for all six dataset--classifier settings (means over seeds "
    "0--9). Process Q-Bias is the trapezoidal integral of cumulative Q-Bias over the 120-query budget "
    "divided by 110.",
    "tab:r2_endpoints_full", "small"), encoding="utf-8")

(SUPP / "table_r2_contrasts.tex").write_text(contrast_table(), encoding="utf-8")
(SUPP / "table_r2_targets.tex").write_text(target_table(), encoding="utf-8")
(SUPP / "table_r2_timing.tex").write_text(timing_table(), encoding="utf-8")
print("wrote 5 LaTeX tables")
for p in sorted(MAIN.glob("table_r2*.tex")) + sorted(SUPP.glob("table_r2*.tex")):
    print(" ", p.name, p.stat().st_size, "bytes")
