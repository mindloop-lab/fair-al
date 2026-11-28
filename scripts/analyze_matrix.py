#!/usr/bin/env python3
"""Paired contrasts and validation for the R2 matrix.

Reads the CSVs produced by `run_matrix.sh` and writes:
  results/DERIVED_endpoints.csv     one row per (file, method, seed): endpoint BA, AUC, Q-Bias,
                                    process Q-Bias, realised group-0 share
  results/CONTRASTS.csv             the four pre-specified contrasts per setting and metric,
                                    with paired 95 % intervals, raw p and Holm within the family
  results/VALIDATION.csv            per-file structural checks (budget, batch, uniqueness,
                                    count consistency, endpoint recomputation from the curve)

Statistics: paired t on seed-matched differences, as in revision 1. Family = all four pre-specified
contrasts for one setting and one metric (m = 4). Context contrasts (each rule against uncertainty)
are reported separately and are not part of that family.
"""
from __future__ import annotations

import csv
import glob
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
MAIN = ["uncertainty", "stratified_uncertainty", "adaptive", "baal_weighted", "baal"]
DEGENERATE_TOL = 1e-9
PRESPEC = [("baal_weighted", "stratified_uncertainty"), ("baal_weighted", "adaptive"),
           ("baal", "stratified_uncertainty"), ("baal", "adaptive")]


def process_qbias(rows: list[dict]) -> float:
    """Process drift exactly as defined in the manuscript (Eq. process drift).

    I = (u_e - u_s)^{-1} * integral Q du by the trapezoidal rule, u the queried fraction, u_s the FIRST
    NONEMPTY query set; the artificial zero-query convention point is excluded.

    The term is evaluated from integer query counts (n queried, n0 of them from group 0) rather than from
    the reported float shares, so two runs that select the same counts produce bit-identical values. This
    matters for the paired contrasts: with float shares the differences of identical paths differ in the
    last two digits and a zero-variance comparison stops being recognisable as degenerate.
    """
    pts: list[tuple[float, float]] = []
    for r in rows:
        n = int(round(float(r["queried_size"])))
        if n <= 0:
            continue
        share = float(r["query_p_group0"])
        n0 = int(round(share * n))
        assert abs(share * n - n0) < 1e-6, (share, n)
        tgt = float(r["target_p_group0"])
        pts.append((float(n), abs(n0 / n - tgt)))
    pts.sort()
    if len(pts) < 2:
        return float("nan")
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        area += 0.5 * (y0 + y1) * (x1 - x0)
    span = pts[-1][0] - pts[0][0]
    return area / span if span > 0 else float("nan")


def load(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        try:
            per[r["strategy"]][int(float(r["seed"]))].append(r)
        except (KeyError, ValueError):
            continue
    out = {}
    for strat, seeds in per.items():
        for seed, rs in seeds.items():
            end = max(rs, key=lambda r: int(float(r["round"])))
            out[(strat, seed)] = {
                "ba": float(end["balanced_accuracy"]),
                "auc": float(end["auc"]) if end.get("auc") else float("nan"),
                "qb": float(end["q_bias"]),
                "pqb": process_qbias(rs),
                "g0": float(end["query_p_group0"]),
                "rows": rs,
            }
    return out


def holm(pvals: list[float | None]) -> list[float | None]:
    """Holm step-down over the testable members of a family.

    Members with an undefined statistic (degenerate, zero standard error) stay None and are excluded
    from the family size, which is reported separately so the adjustment stays auditable.
    """
    idx = [i for i, p in enumerate(pvals) if p is not None]
    m = len(idx)
    adj: list[float | None] = [None] * len(pvals)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda j: pvals[j]), start=1):
        running = max(running, min(1.0, (m - rank + 1) * pvals[i]))
        adj[i] = running
    return adj


def contrast(data: dict, a: str, b: str, metric: str) -> dict | None:
    """Paired contrast over seeds.

    A comparison whose paired difference is constant across seeds has no standard error, hence no test
    statistic: p, the interval and the adjusted p are reported as NA, and the constant difference is
    stated in the table note. The tolerance is on the spread of the differences, so a constant non-zero
    difference and a constant zero difference are handled the same way.
    """
    seeds = sorted({s for (m, s) in data if m == a} & {s for (m, s) in data if m == b})
    diffs = [data[(a, s)][metric] - data[(b, s)][metric] for s in seeds]
    if len(diffs) < 3:
        return None
    n = len(diffs)
    mean = float(np.mean(diffs))
    spread = float(max(diffs) - min(diffs))
    sd = float(np.std(diffs, ddof=1))
    se = sd / math.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    if spread > DEGENERATE_TOL:
        p = float(2 * stats.t.sf(abs(mean / se), n - 1))
        ci = (mean - tcrit * se, mean + tcrit * se)
        degenerate = False
    else:
        p = None
        ci = (None, None)
        degenerate = True
    return {"a": a, "b": b, "metric": metric, "n": n, "mean": mean, "sd": sd,
            "ci_low": ci[0], "ci_high": ci[1], "p_raw": p,
            "degenerate": degenerate, "diff_spread": spread, "seeds": ",".join(map(str, seeds))}


def main() -> None:
    derived, contrasts, validation = [], [], []
    for path in sorted(RES.glob("*.csv")):
        if path.name.startswith(("DERIVED", "CONTRASTS", "VALIDATION")):
            continue
        setting = path.stem
        data = load(path)

        # structural validation
        for strat, seed in sorted(data, key=lambda k: (k[1], k[0])):
            rec = data[(strat, seed)]
            rows = rec["rows"]
            qs = sorted({int(float(r["queried_size"])) for r in rows})
            steps = list(np.diff(qs))
            end = max(rows, key=lambda r: int(float(r["round"])))
            tgt0 = float(end["target_p_group0"])
            qb_end = float(end["query_p_group0"])
            validation.append({
                "file": path.name, "strategy": strat, "seed": seed,
                "n_rows": len(rows),
                "max_queried": max(qs),
                "checkpoints": ",".join(map(str, qs)),
                "max_step": int(max(steps)) if steps else 0,
                "budget_ok": max(qs) == 120,
                "batch_ok": (max(steps) if steps else 0) <= 10,
                "checkpoint_ok": qs == list(range(0, 121, 10)),
                "endpoint_round_ok": int(float(end["round"])) == 12,
                "counts_ok": abs(qb_end * float(end["queried_size"]) -
                                 round(qb_end * float(end["queried_size"]))) < 1e-6,
                "qb_recompute_ok": abs(float(end["q_bias"]) - abs(qb_end - tgt0)) < 1e-9,
            })
            derived.append({"file": path.name, "strategy": strat, "seed": seed,
                            "ba": rec["ba"], "auc": rec["auc"], "q_bias": rec["qb"],
                            "process_q_bias": rec["pqb"], "group0_share": rec["g0"],
                            "target_group0_share": tgt0})

        # pre-specified family: four contrasts per metric
        for metric in ("ba", "qb", "pqb"):
            fam = []
            for a, b in PRESPEC:
                c = contrast(data, a, b, metric)
                if c:
                    c.update({"file": path.name, "family": f"{setting}|{metric}", "kind": "prespecified"})
                    fam.append(c)
            if fam:
                adj = holm([c["p_raw"] for c in fam])
                m_testable = sum(1 for a_ in adj if a_ is not None)
                for c, a_ in zip(fam, adj):
                    c["p_holm"] = a_
                    c["family_m"] = m_testable
                    c["family_size"] = len(fam)
                contrasts.extend(fam)
            # context: each rule against uncertainty
            for a in ("stratified_uncertainty", "adaptive", "baal_weighted", "baal"):
                c = contrast(data, a, "uncertainty", metric)
                if c:
                    c.update({"file": path.name, "family": f"{setting}|{metric}", "kind": "context",
                              "p_holm": None, "family_m": None, "family_size": None})
                    contrasts.append(c)

    with (RES / "DERIVED_endpoints.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(derived[0]), lineterminator="\n")
        w.writeheader(); w.writerows(derived)
    def clean(row: dict) -> dict:
        out = {}
        for k, v in row.items():
            if v is None:
                out[k] = "NA"
            elif isinstance(v, float) and math.isnan(v):
                out[k] = "NA"
            else:
                out[k] = v
        return out

    with (RES / "CONTRASTS.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(contrasts[0]), lineterminator="\n")
        w.writeheader(); w.writerows([clean(c) for c in contrasts])
    with (RES / "VALIDATION.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(validation[0]), lineterminator="\n")
        w.writeheader(); w.writerows(validation)

    print(f"files {len(glob.glob(str(RES / '*.csv')))} derived {len(derived)} "
          f"contrasts {len(contrasts)} validation {len(validation)}")
    keys = ("budget_ok", "batch_ok", "checkpoint_ok", "endpoint_round_ok", "counts_ok", "qb_recompute_ok")
    bad = [v for v in validation if not all(v[k] for k in keys)]
    print("validation problems:", len(bad))
    for k in keys:
        print(f"  {k}: {sum(1 for v in validation if v[k])}/{len(validation)} pass")
    print("\npre-specified contrasts outside the balanced-accuracy family:")
    for c in contrasts:
        if c["kind"] == "prespecified" and c["metric"] == "pqb" and c["degenerate"]:
            print(f"  {c['file']:28s} {c['a']} - {c['b']}: {c['mean']:+.4f} on every paired seed "
                  f"(n={c['n']}), p NA")
    print("\npre-specified contrasts (balanced accuracy, Holm within the testable members):")
    for c in contrasts:
        if c["kind"] == "prespecified" and c["metric"] == "ba":
            ptxt = "NA" if c["p_raw"] is None else f"{c['p_raw']:.4f}"
            htxt = "NA" if c["p_holm"] is None else f"{c['p_holm']:.4f}"
            citxt = ("[NA, NA]" if c["ci_low"] is None else
                     f"[{c['ci_low']:+.4f},{c['ci_high']:+.4f}]")
            print(f"  {c['file']:28s} {c['a']:>20s} - {c['b']:>22s} "
                  f"{c['mean']:+.4f} {citxt} "
                  f"p={ptxt} holm={htxt} (m={c['family_m']})")


if __name__ == "__main__":
    main()
