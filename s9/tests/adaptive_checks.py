#!/usr/bin/env python3
"""Synthetic verification of the Adaptive group-weighted uncertainty baseline.

Every check is deterministic and uses a stub backend, so it runs without data or training. It
verifies the properties the execution plan requires: deficit direction, within-group entropy
ordering, the kappa = 0 reduction to uncertainty sampling, single-group candidate sets, tie
handling, no duplicate selection, count/pool decrement, and the difference between the
batch-prior and sequential update conventions.

Run:  PYTHONPATH=<repo>/src python adaptive_checks.py
Exit code 0 means every assertion passed.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo src on path when run in place
from baalexp.strategies import (  # noqa: E402
    AdaptiveGroupWeightedStrategy,
    UncertaintyStrategy,
    entropy_from_proba,
)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"PASS  {name}")
    else:
        print(f"FAIL  {name}  {detail}")
        FAILURES.append(name)


class StubBackend:
    """Returns a fixed probability matrix for the rows it is asked about."""

    def __init__(self, proba: np.ndarray):
        self.proba = proba

    def predict_proba(self, X):
        return self.proba[: len(X)]


def make_case(n_per_group: int = 6, p0: float = 0.9, p1: float = 0.1, seed: int = 0):
    """Two groups, interleaved, with a controlled entropy spread."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    sensitive = np.array([0] * n_per_group + [1] * n_per_group)
    # group 0 rows mostly p0, group 1 rows mostly p1, each with a small jitter
    probs = np.zeros((n, 2))
    probs[:n_per_group, 1] = np.clip(p0 + rng.uniform(-0.1, 0.1, n_per_group), 0.01, 0.99)
    probs[n_per_group:, 1] = np.clip(p1 + rng.uniform(-0.1, 0.1, n_per_group), 0.01, 0.99)
    probs[:, 0] = 1.0 - probs[:, 1]
    X = np.zeros((n, 1))
    y = np.zeros(n, dtype=int)
    return X, y, sensitive, StubBackend(probs)


def main() -> None:
    X, y, sensitive, backend = make_case()
    n = len(sensitive)
    pool = np.arange(n)
    target = np.array([0.5, 0.5])

    # 1. at equal target and empty history both groups carry the same weight, so the ranking is
    #    decided by entropy.  D_g = (n+1)*pi_g - n_g = 0.5 at n = 0, hence exp(kappa*0.5) for both.
    st = AdaptiveGroupWeightedStrategy(kappa=math.log(2.0))
    st.select(backend, X, y, sensitive, pool, np.array([], dtype=int), 2, target)
    w0, w1 = st.last_call_stats["weight_group0"], st.last_call_stats["weight_group1"]
    check("equal target, empty history: equal weights for both groups",
          abs(w0 - w1) < 1e-12 and abs(w0 - math.exp(math.log(2.0) * 0.5)) < 1e-12,
          f"w0={w0:.4f} w1={w1:.4f}")

    # 2. a group behind its target is up-weighted: group 0 over-queried -> weight < 1
    queried = np.array([0, 1, 2, 3])  # four group-0 samples, target share 0.5
    st.select(backend, X, y, sensitive, np.setdiff1d(pool, queried), queried, 2, target)
    check("group 0 ahead of target is down-weighted",
          st.last_call_stats["weight_group0"] < 1.0,
          f"deficit={st.last_call_stats['deficit_group0']:.3f} weight={st.last_call_stats['weight_group0']:.3f}")

    # 3. within-group ordering is by entropy when the deficit is shared
    ent = entropy_from_proba(backend.proba)
    g0 = np.where(sensitive == 0)[0]
    picked = st.select(backend, X, y, sensitive, np.setdiff1d(pool, queried), queried, 3, target)
    picked_g0 = [i for i in picked if sensitive[i] == 0]
    if len(picked_g0) >= 2:
        order_ok = np.all(np.diff([ent[i] for i in picked_g0]) <= 1e-12)
    else:
        order_ok = True
    check("picks inside a group follow entropy order", bool(order_ok))

    # 4. kappa = 0 reduces to uncertainty sampling (same shortlist scope)
    plain = UncertaintyStrategy().select(backend, X, y, sensitive, pool, np.array([], dtype=int), 5, target)
    zero = AdaptiveGroupWeightedStrategy(kappa=0.0, candidate_scope="pool").select(
        backend, X, y, sensitive, pool, np.array([], dtype=int), 5, target)
    check("kappa=0 matches uncertainty sampling", set(map(int, plain)) == set(map(int, zero)),
          f"{sorted(plain)} vs {sorted(zero)}")

    # 5. single-group candidate set: the rule still fills the batch without duplicates
    only0 = np.where(sensitive == 0)[0]
    sel = AdaptiveGroupWeightedStrategy().select(backend, X, y, sensitive, only0,
                                                 np.array([], dtype=int), 4, target)
    check("single-group candidates: 4 unique picks", len(sel) == 4 and len(set(map(int, sel))) == 4, str(sel))

    # 6. ties are deterministic and unique
    flat = StubBackend(np.full((n, 2), 0.5))
    a = AdaptiveGroupWeightedStrategy().select(flat, X, y, sensitive, pool, np.array([], dtype=int), 4, target)
    b = AdaptiveGroupWeightedStrategy().select(flat, X, y, sensitive, pool, np.array([], dtype=int), 4, target)
    check("ties: identical picks on repetition and no duplicates",
          list(map(int, a)) == list(map(int, b)) and len(set(map(int, a))) == len(a), f"{a} vs {b}")

    # 7. batch-prior vs sequential differ when the deficit flips inside the batch
    pre = np.array([0, 1, 2])           # three group-0 queries, target 0.5 -> group 1 behind
    bp = AdaptiveGroupWeightedStrategy(intra_batch=False).select(
        backend, X, y, sensitive, np.setdiff1d(pool, pre), pre, 6, target)
    sq = AdaptiveGroupWeightedStrategy(intra_batch=True).select(
        backend, X, y, sensitive, np.setdiff1d(pool, pre), pre, 6, target)
    check("batch-prior and sequential differ on a deficit flip", list(map(int, bp)) != list(map(int, sq)),
          f"{sorted(bp)} vs {sorted(sq)}")

    # 8. counts decrement: a second call never re-picks the first batch
    first = AdaptiveGroupWeightedStrategy().select(backend, X, y, sensitive, pool, np.array([], dtype=int), 4, target)
    rest = np.setdiff1d(pool, first)
    second = AdaptiveGroupWeightedStrategy().select(backend, X, y, sensitive, rest, first, 4, target)
    check("no re-selection across rounds", not set(map(int, first)) & set(map(int, second)),
          f"{sorted(first)} vs {sorted(second)}")

    # 9. weights stay inside [0.5, 2] for kappa = log 2
    outs = []
    for k in range(0, 8):
        q = np.arange(k) if k else np.array([], dtype=int)
        st.select(backend, X, y, sensitive, np.setdiff1d(pool, q), q, 1, target)
        outs.append(st.last_call_stats["weight_group0"])
    check("weight range stays inside [0.5, 2]",
          all(0.5 - 1e-9 <= w <= 2.0 + 1e-9 for w in outs), str([round(w, 3) for w in outs]))

    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {FAILURES}")
        raise SystemExit(1)
    print("all synthetic checks passed")


if __name__ == "__main__":
    main()
