#!/usr/bin/env python3
"""Figure 2 for the second revision: three trajectories against the query budget.

Panels: (a) balanced accuracy, (b) cumulative Q-Bias (Total Variation), (c) realised group-0 share of
the queried cohort with the target as a dashed line. Five rules, mean over seeds 0-9 with one-standard-
deviation bands. Source of every plotted number: results/A_ABIDE_A_lr_pool.csv (written to
results/FIG2_PLOTTED_VALUES.csv alongside the PDF).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)

# strategy, legend label, colour, line style, marker, line width, marker size
# The weighted and adaptive rules coincide on this setting; they are separated by style *and* marker so the
# overlap stays visible in greyscale and so neither curve hides the other.
ORDER = [
    ("uncertainty", "Uncertainty", "#909090", ":", "x", 1.0, 3.0),
    ("stratified_uncertainty", "Stratified uncertainty", "#1b7f4b", "-", None, 1.5, 0),
    ("baal_weighted", "FAIR-AL-Weighted", "#1f4e9c", "--", "s", 2.4, 3.0),
    ("adaptive", "Adaptive group-weighted", "#b3541e", "-", "o", 0.9, 3.4),
    ("baal", "FAIR-AL-Pareto", "#7b3fa0", "-.", "^", 1.4, 3.0),
]

rows = list(csv.DictReader((RES / "A_ABIDE_A_lr_pool.csv").open(encoding="utf-8")))
by = defaultdict(lambda: defaultdict(list))
def num(r, field):
    v = r.get(field, "")
    return float(v) if v not in ("", None) else None


for r in rows:
    key = (r["strategy"], int(float(r["queried_size"])))
    for field, short in (("balanced_accuracy", "ba"), ("q_bias", "qb"),
                         ("query_p_group0", "g0"), ("target_p_group0", "t0")):
        v = num(r, field)
        if v is not None:
            by[key][short].append(v)

csv_out = []
fig, axes = plt.subplots(3, 1, figsize=(6.6, 6.0), sharex=True)
for strat, label, colour, style, marker, lw, ms in ORDER:
    xs = sorted({q for (s, q) in by if s == strat})
    for metric, axis in zip(("ba", "qb", "g0"), axes):
        xs_m = [x for x in xs if by[(strat, x)][metric]]
        mean = np.array([np.mean(by[(strat, x)][metric]) for x in xs_m])
        sd = np.array([np.std(by[(strat, x)][metric], ddof=1) for x in xs_m])
        axis.plot(xs_m, mean, style, color=colour, lw=lw, label=label, marker=marker,
                  markersize=ms + 0.6, markevery=(2, 4) if strat == "adaptive" else 4, markerfacecolor="none", markeredgewidth=0.7)
        axis.fill_between(xs_m, mean - sd, mean + sd, color=colour, alpha=0.12, lw=0)
        for x, m, s in zip(xs_m, mean, sd):
            csv_out.append({"strategy": strat, "queried_size": x, "metric": metric,
                            "mean": m, "sd": s, "n_seeds": len(by[(strat, x)][metric])})
target = float(np.mean(by[("uncertainty", 120)]["t0"]))
axes[2].axhline(target, ls="--", color="k", lw=1.0)
axes[2].annotate(f"target {target:.3f}", xy=(120, target), xytext=(-4, 6),
                 textcoords="offset points", ha="right", fontsize=8.0)

axes[0].set_ylabel("Balanced accuracy", fontsize=9.5)
axes[1].set_ylabel("Cumulative Q-Bias (TV)", fontsize=9.5)
axes[2].set_ylabel("Realised group-0 share", fontsize=9.5)
axes[2].set_xlabel("Cumulative queried samples", fontsize=9.5)
for ax in axes:
    ax.tick_params(labelsize=8.5, length=2)
    ax.grid(alpha=0.25, lw=0.4)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(fontsize=8.1, frameon=False, loc="lower right", ncol=2, columnspacing=1.1)
fig.tight_layout(pad=0.4)

pdf = OUT / "fig_r2_trajectories_ABIDE_A_lr.pdf"
fig.savefig(pdf, bbox_inches="tight")
print("wrote", pdf, pdf.stat().st_size, "bytes")

with (RES / "FIG2_PLOTTED_VALUES.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(csv_out[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(csv_out)
print("plotted value rows:", len(csv_out), "target:", target)
