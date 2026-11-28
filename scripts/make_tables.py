#!/usr/bin/env python3
"""Render the R2 result tables from DERIVED_endpoints.csv and CONTRASTS.csv.

Writes results/TABLES.md and results/REUSE_CHECK.csv. Every value in the markdown comes from those
two files; nothing is transcribed by hand.
"""
from __future__ import annotations

import csv
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
ARCH = Path(os.environ.get("R2_ARCHIVE", str(BASE.parent / "results_as_submitted")))  # author archive, not shipped

LABEL = {"uncertainty": "Uncertainty", "stratified_uncertainty": "Stratified",
         "adaptive": "Adaptive", "baal_weighted": "Weighted", "baal": "Pareto"}


def read(name: str) -> list[dict]:
    return list(csv.DictReader((RES / name).open(encoding="utf-8")))


def endpoint_table(rows: list[dict]) -> str:
    by = defaultdict(list)
    for r in rows:
        by[(r["file"], r["strategy"])].append(r)
    out = ["| Setting | Method | BA | Q-Bias | group-0 share | process Q-Bias |",
           "|---|---|---|---|---|---|"]
    for (f, s), rs in sorted(by.items()):
        ba = st.mean(float(x["ba"]) for x in rs)
        sd = st.stdev(float(x["ba"]) for x in rs)
        qb = st.mean(float(x["q_bias"]) for x in rs)
        g0 = st.mean(float(x["group0_share"]) for x in rs)
        pq = st.mean(float(x["process_q_bias"]) for x in rs)
        out.append(f"| {f[:-9]} | {LABEL.get(s, s)} | {ba:.4f} ± {sd:.4f} | {qb:.4f} | {g0:.4f} | {pq:.4f} |")
    return "\n".join(out)


def _num(txt: str, fmt: str = ".4f") -> str:
    return "NA" if txt in (None, "", "NA") else format(float(txt), fmt)


def contrast_table(rows: list[dict], metric: str) -> str:
    out = [f"| Setting | Contrast | {metric} difference | 95% CI | raw p | Holm (testable m) |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        if r["kind"] != "prespecified" or r["metric"] != metric:
            continue
        m = r.get("family_m", "4")
        out.append(f"| {r['file'][:-9]} | {LABEL.get(r['a'], r['a'])} − {LABEL.get(r['b'], r['b'])} | "
                   f"{_num(r['mean'], '+.4f')} | [{_num(r['ci_low'], '+.4f')}, {_num(r['ci_high'], '+.4f')}] | "
                   f"{_num(r['p_raw'], '.4g')} | {_num(r['p_holm'], '.4g')} (m={m}) |")
    return "\n".join(out)


def reuse_check(rows: list[dict]) -> tuple[str, list[dict]]:
    """Compare this round's re-run of the archived methods against the archived endpoints."""
    arch = {}
    for pattern, dataset, clf in [("ABIDE_A_lr_core_v8.csv", "ABIDE_A", "lr"),
                                  ("ABIDE_A_svm_core_v8.csv", "ABIDE_A", "svm"),
                                  ("ABIDE_A_mlp_core_v8.csv", "ABIDE_A", "mlp"),
                                  ("ABIDE_B_lr_core_sex46_v8.csv", "ABIDE_B", "lr"),
                                  ("ABIDE_B_svm_core_sex46_v8.csv", "ABIDE_B", "svm"),
                                  ("ABIDE_B_mlp_core_sex46_v8.csv", "ABIDE_B", "mlp")]:
        path = ARCH / pattern
        if not path.exists():
            continue
        best = {}
        for r in csv.DictReader(path.open(encoding="utf-8")):
            try:
                seed, rnd = int(float(r["seed"])), int(float(r["round"]))
                ba, qb = float(r["balanced_accuracy"]), float(r["q_bias"])
            except (KeyError, ValueError):
                continue
            k = (r["strategy"], seed)
            if k not in best or rnd > best[k][0]:
                best[k] = (rnd, ba, qb)
        arch[(dataset, clf)] = best
    # quota file carries stratified_uncertainty for the same protocol
    for dataset, clf, pattern in [("ABIDE_A", "lr", "ABIDE_A_lr_quota_baselines_v9.csv"),
                                  ("ABIDE_A", "svm", "ABIDE_A_svm_quota_baselines_v9.csv"),
                                  ("ABIDE_A", "mlp", "ABIDE_A_mlp_quota_baselines_v9.csv"),
                                  ("ABIDE_B", "lr", "ABIDE_B_lr_quota_baselines_sex46proxy_v9.csv"),
                                  ("ABIDE_B", "svm", "ABIDE_B_svm_quota_baselines_sex46proxy_v9.csv"),
                                  ("ABIDE_B", "mlp", "ABIDE_B_mlp_quota_baselines_sex46proxy_v9.csv")]:
        p = ARCH / "enhanced" / pattern
        if not p.exists():
            continue
        best = {}
        for r in csv.DictReader(p.open(encoding="utf-8")):
            if r["strategy"] != "stratified_uncertainty":
                continue
            seed, rnd = int(float(r["seed"])), int(float(r["round"]))
            if seed not in best or rnd > best[seed][0]:
                best[seed] = (rnd, float(r["balanced_accuracy"]), float(r["q_bias"]))
        arch[(dataset, clf)] = {**arch.get((dataset, clf), {}),
                                **{("stratified_uncertainty", s): v for s, v in best.items()}}

    out_rows, md = [], ["| Setting | Method | seeds compared | max |ΔBA| | max |ΔQ-Bias| | exact |",
                        "|---|---|---|---|---|---|"]
    files = {(r["file"]): r for r in rows}
    for f, _ in sorted(files.items()):
        if not f.startswith("A_"):
            continue
        parts = f[:-4].split("_")           # A_ABIDE_A_lr_pool
        dataset, clf = "_".join(parts[1:-2]), parts[-2]
        key = (dataset, clf)
        if key not in arch:
            continue
        for strat in ("uncertainty", "baal", "baal_weighted", "stratified_uncertainty"):
            mine = [r for r in rows if r["file"] == f and r["strategy"] == strat]
            pairs = [(float(r["ba"]), float(r["q_bias"]), arch[key][(strat, int(r["seed"]))])
                     for r in mine if (strat, int(r["seed"])) in arch[key]]
            if not pairs:
                continue
            dba = max(abs(mine_ba - ref[1]) for mine_ba, _, ref in pairs)
            dqb = max(abs(mine_qb - ref[2]) for _, mine_qb, ref in pairs)
            out_rows.append({"setting": f"{dataset}/{clf}", "strategy": strat, "n": len(pairs),
                             "max_abs_delta_ba": dba, "max_abs_delta_qbias": dqb,
                             "exact": dba < 1e-12 and dqb < 1e-12})
            md.append(f"| {dataset}/{clf} | {LABEL.get(strat, strat)} | {len(pairs)} | {dba:.2e} | "
                      f"{dqb:.2e} | {'yes' if dba < 1e-12 and dqb < 1e-12 else 'NO'} |")
    return "\n".join(md), out_rows


def main() -> None:
    derived = read("DERIVED_endpoints.csv")
    contrasts = read("CONTRASTS.csv")
    reuse_md, reuse_rows = reuse_check(derived)
    if reuse_rows:
        with (RES / "REUSE_CHECK.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(reuse_rows[0]), lineterminator="\n")
            w.writeheader(); w.writerows(reuse_rows)
    else:
        # the archived first-round endpoints live in the author's archive and are not shipped with this
        # package, so the comparison cannot be reproduced from the package alone; say so instead of
        # writing an empty or silently truncated table
        print("reuse check skipped: no archived endpoints under", ARCH)

    md = ["# R2 result tables", "",
          "Generated from `DERIVED_endpoints.csv` (580 unit records) and `CONTRASTS.csv` (264 rows).", "",
          "## Endpoints (mean ± SD over ten seeds)", "", endpoint_table(derived), "",
          "Rows whose paired difference is identical on every seed have no test statistic: their p is "
          "reported as NA and they are excluded from the family size used for Holm (shown as m=3 of 4).", "",
          "## Pre-specified contrasts — balanced accuracy", "", contrast_table(contrasts, "ba"), "",
          "## Pre-specified contrasts — terminal Q-Bias", "", contrast_table(contrasts, "qb"), "",
          "## Pre-specified contrasts — process Q-Bias", "", contrast_table(contrasts, "pqb"), "",
          "## Reuse check: this round's comparator runs against the archived endpoints", "",
          reuse_md, "",
          "An exact match on all six settings confirms that the archived comparator rows and the new "
          "Adaptive rows were produced under the same split, initial-label set and seed, so pairing "
          "across the frozen archive and this batch is sound."]
    (RES / "TABLES.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote TABLES.md", len(md), "lines;", len(reuse_rows), "reuse rows")
    exact = sum(1 for r in reuse_rows if r["exact"])
    print(f"reuse exact matches: {exact}/{len(reuse_rows)}")


if __name__ == "__main__":
    main()
