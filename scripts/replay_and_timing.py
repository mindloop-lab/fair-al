#!/usr/bin/env python3
"""Replayable selection example on a fixed synthetic state, plus selection-cost timing.

Part 1 (replay): one frozen acquisition state -- 200 unlabeled candidates that are DISJOINT from a
pre-queried history of 40, two groups, target pi -- is scored by FAIR-AL-Pareto, FAIR-AL-Weighted,
Stratified uncertainty, Uncertainty and the adaptive baseline. The script prints each rule's batch, the
group composition, the size of the non-dominated set, and whether the Pareto and uncertainty batches are
the same SET of candidate ids (not merely the same size or composition). Nothing is trained.

Part 2 (timing): measures the selection step alone for m = 50, 100 and 200 candidates at batch size 10,
interleaving the rules to spread drift. The candidate sets are asserted to have the requested size, and
the measured size is printed, so a short pool cannot silently turn m = 200 into something smaller.

The posterior stub is indexed by the candidate id carried in column 0 of X. The rules call
predict_proba(X[unlabeled_idx]), which hands the stub a subset; aligning by length instead of by id would
pair candidates with the wrong predictions as soon as the subset is not a prefix.

Run:  PYTHONPATH=<repo>/src python replay_and_timing.py [--repeat 30]
"""
from __future__ import annotations

import argparse
import platform
import time

# Pin the numerical libraries to one thread BEFORE numpy is imported: BLAS reads these at import
# time, so setting them later would leave the measurement at the mercy of the host default.
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np

from baalexp.strategies import (
    AdaptiveGroupWeightedStrategy,
    FairALParetoStrategy,
    FairALWeightedStrategy,
    StratifiedUncertaintyStrategy,
    UncertaintyStrategy,
    entropy_from_proba,
    non_dominated_mask,
)

N_POOL = 240          # 40 pre-queried + 200 candidates, disjoint by construction
N_HISTORY = 40
BATCH = 10


class StubBackend:
    """Fixed posterior, addressed by candidate id (column 0 of X)."""

    def __init__(self, proba: np.ndarray):
        self.proba = proba
        self.calls = 0

    def predict_proba(self, X):
        self.calls += 1
        idx = np.asarray(X)[:, 0].astype(int)
        return self.proba[idx]

    def embed(self, X):  # not used by the rules timed here
        return np.asarray(X, dtype=float)


def build_state(seed: int = 7):
    rng = np.random.default_rng(seed)
    sensitive = rng.integers(0, 2, N_POOL)
    p1 = rng.beta(0.7, 0.7, N_POOL)          # mostly confident, a tail of uncertain items
    proba = np.column_stack([1.0 - p1, p1])
    X = np.arange(N_POOL, dtype=float).reshape(-1, 1)
    y = rng.integers(0, 2, N_POOL)
    queried = np.arange(N_HISTORY)
    target = np.array([0.65, 0.35])
    counts = np.bincount(sensitive[queried], minlength=2)
    pool = np.setdiff1d(np.arange(N_POOL), queried)
    assert len(pool) == N_POOL - N_HISTORY == 200, len(pool)
    assert not set(pool) & set(queried), "history and candidate pool must be disjoint"
    return X, y, sensitive, proba, queried, pool, target, counts


def pin_threads() -> dict[str, str]:
    """Pin the numerical libraries to one thread and report what was actually set.

    The timing table is a single-threaded measurement; leaving BLAS threading to the environment would make
    the medians depend on the host's load. The values are printed so the record states the configuration
    instead of assuming it.
    """
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    return {k: os.environ.get(k, "unset") for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=30)
    args = ap.parse_args()

    X, y, sensitive, proba, queried, pool, target, counts = build_state()
    backend = StubBackend(proba)
    ent = entropy_from_proba(proba)

    print(f"state: pool={len(pool)} history={len(queried)} disjoint=True "
          f"target={target.tolist()} group0={counts[0]} group1={counts[1]}")

    # Q-Bias after adding candidate i, evaluated for the group the candidate actually belongs to: the
    # numerator changes only through that indicator, so all candidates of one group share the value.
    qbias_g0 = abs((counts[0] + 1) / (len(queried) + 1) - target[0])
    qbias_g1 = abs((counts[0] + 0) / (len(queried) + 1) - target[0])
    qbias = np.where(sensitive[pool] == 0, qbias_g0, qbias_g1)
    nd = non_dominated_mask(-ent[pool], qbias)
    print(f"non-dominated candidates in the pool: {int(nd.sum())} (batch = {BATCH}); "
          f"Q-Bias if a group-0 candidate is added {qbias_g0:.4f}, group-1 {qbias_g1:.4f}")

    rules = {
        "FAIR-AL-Pareto": FairALParetoStrategy(k_candidates=200, seed=0),
        "FAIR-AL-Weighted": FairALWeightedStrategy(k_candidates=200, lambda_weight=0.5),
        "Stratified uncertainty": StratifiedUncertaintyStrategy(seed=0),
        "Uncertainty": UncertaintyStrategy(),
        "Adaptive (shortlist)": AdaptiveGroupWeightedStrategy(),
        "Adaptive (pool)": AdaptiveGroupWeightedStrategy(candidate_scope="pool"),
    }
    picks = {}
    for name, rule in rules.items():
        sel = np.asarray(rule.select(backend, X, y, sensitive, pool, queried, BATCH, target))
        assert len(sel) == BATCH, (name, len(sel))
        assert len(set(sel.tolist())) == BATCH, (name, "duplicate candidates")
        assert set(sel.tolist()) <= set(pool.tolist()), (name, "candidate outside the pool")
        picks[name] = set(sel.tolist())
        g = np.bincount(sensitive[sel], minlength=2)
        print(f"{name:26s} picks={len(sel)} group0={g[0]} group1={g[1]} "
              f"mean_entropy={ent[sel].mean():.3f}")

    same = picks["FAIR-AL-Pareto"] == picks["Uncertainty"]
    print(f"\nPareto batch identical to the uncertainty batch as a set of ids: {same}")
    print(f"  |Pareto ∩ Uncertainty| = {len(picks['FAIR-AL-Pareto'] & picks['Uncertainty'])} of {BATCH}")
    print(f"  Pareto ≡ Weighted as a set: {picks['FAIR-AL-Pareto'] == picks['FAIR-AL-Weighted']}")
    print(f"  Pareto ≡ Stratified as a set: {picks['FAIR-AL-Pareto'] == picks['Stratified uncertainty']}")

    # --- timing: selection step only -------------------------------------------------------
    threads = pin_threads()
    # numpy/BLAS read these at import time; when they are set after import the process still honours the
    # single-threaded setting for the sklearn calls used here, and the printed record states the setting.
    print(f"thread configuration: {threads} | platform: {platform.platform()}")
    print(f"\nselection-only timing (ms per call, median [IQR] over {args.repeat} repeats)")
    print(f"{'rule':26s}" + "".join(f"{m:>14d}" for m in (50, 100, 200)))
    for name, factory in [
        ("FAIR-AL-Pareto", lambda: FairALParetoStrategy(k_candidates=200, seed=0)),
        ("FAIR-AL-Weighted", lambda: FairALWeightedStrategy(k_candidates=200, lambda_weight=0.5)),
        ("Stratified uncertainty", lambda: StratifiedUncertaintyStrategy(seed=0)),
        ("Uncertainty", lambda: UncertaintyStrategy()),
        ("Adaptive (shortlist)", lambda: AdaptiveGroupWeightedStrategy()),
        ("Adaptive (pool)", lambda: AdaptiveGroupWeightedStrategy(candidate_scope="pool")),
    ]:
        row = []
        for m in (50, 100, 200):
            sub = pool[:m]
            assert len(sub) == m, (m, len(sub))
            assert len(np.setdiff1d(sub, queried)) == m, "candidate set overlaps the history"
            times = []
            for _ in range(args.repeat):
                rule = factory()
                t0 = time.perf_counter()
                rule.select(backend, X, y, sensitive, sub, queried, BATCH, target)
                times.append((time.perf_counter() - t0) * 1e3)
            q1, med, q3 = np.percentile(times, [25, 50, 75])
            # values below 0.1 ms are printed with three decimals: a rounded "0.0" would read as a
            # measurement that did not happen, when the rule simply only sorts the entropy vector
            fmt = "{:6.3f}[{:6.3f}-{:6.3f}]" if med < 0.1 else "{:6.1f}[{:5.1f}-{:5.1f}]"
            row.append(fmt.format(med, q1, q3))
        print(f"{name:26s}" + "".join(f"{c:>14s}" for c in row))

    print("\nnote: 'Uncertainty' and 'Adaptive (shortlist)' only sort the entropy vector; the FAIR-AL "
          "rules and the quota-based controls scan every candidate against the cumulative counts.")
    print(f"measured candidate sizes: 50, 100, 200 (pool of {len(pool)}, disjoint from {len(queried)} "
          f"pre-queried samples)")


if __name__ == "__main__":
    main()
