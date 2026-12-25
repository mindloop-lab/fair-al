"""Recompute the p=0.30 tie mechanism without changing the historical scoring code."""
from r3_records import (FOLLOW, SEEDS, SETTINGS, STOPS, close, flag, indexed,
                        require, rows)

SUBSET = ("ABIDE_A/lr", "ABIDE_A/svm")
EPS = 1e-12


def cost(count, n):
    # Binary 0.5*L1 after the reference code divides the target by sum+EPS.
    return 0.5*(abs(count/n - 0.3/(1+EPS)) + abs((n-count)/n - 0.7/(1+EPS)))


def verify():
    events = {(n, k) for n in range(1, 121) for k in range(n)
              if abs(10*(k+1)-3*n) == abs(10*k-3*n)}
    require(events == {(n, (3*n-5)//10) for n in range(5, 121, 10)}, "Exact TV ties")
    require(not any(n % 10 == 1 for n, k in events), "Batch-prior tie")
    gaps = {}
    for n, k in events:
        raw = cost(k+1, n)-cost(k, n)
        normalized = abs(raw)/(abs(raw)+EPS)
        require(-4.01e-13 < raw < -3.99e-13 and 0.285 < normalized < 0.287,
                f"Numerical tie at pick {n}")
        gaps[n, k] = (raw, normalized)
    event_rows = indexed(rows(FOLLOW/"precision_events.csv"),
                         lambda r: (r["setting"], int(r["seed"]), r["arm"],
                                    int(r["n"]), int(r["k0_before"])), "precision_events",
                         {(s, i, arm, n, k) for s in SUBSET for i in SEEDS
                          for arm in ("S", "W", "exactW") for n, k in events})
    for key, row in event_rows.items():
        raw, normalized = gaps[key[-2:]]
        close(row["cost_diff"], raw, f"TV gap {key}", 1e-16)
        close(row["scaled_gap"], normalized, f"Normalized gap {key}", 1e-10)
    print(f"S9.3: {len(events)} possible exact ties at picks 5,15,...,115. "
          f"Checked {len(event_rows)} events across three arms.")
    print("Rescaled target: absolute gap about 4e-13, normalized gap about 0.286.")
    pairs = indexed((r for r in rows(FOLLOW/"target_agreement.csv")
                     if r["priority"] == "common" and r["pair"] == "SW"),
                    lambda r: (r["target"], r["setting"], int(r["seed"]), int(r["n"])),
                    "common-priority S/W", {(p, s, i, n) for p in ("pool", "balanced", "explicit")
                                            for s in (SETTINGS if p == "pool" else SUBSET)
                                            for i in SEEDS for n in STOPS})
    for p, expected in (("pool", 720), ("balanced", 240), ("explicit", 16)):
        items = [v for k, v in pairs.items() if k[0] == p]
        matches = sum(flag(v, "same_order") for v in items)
        require(matches == expected and all(flag(v, "same_count") for v in items),
                f"Common priority, {p}")
        print(f"Common priority S/W, {p}: {matches}/{len(items)} ordered matches, "
              "all endpoint counts matched.")
    diagnostic = indexed(rows(FOLLOW/"precision_pairs.csv"),
                         lambda r: (r["setting"], int(r["seed"]), r["arm"]),
                         "precision_pairs", {(s, i, a) for s in SUBSET for i in SEEDS
                                             for a in ("W", "exactW")})
    for (s, i, arm), r in diagnostic.items():
        for a, b in (("same_order", "same_order"), ("same_sets", "same_set")):
            want = (12 if arm == "exactW" else
                    sum(flag(pairs["explicit", s, i, n], b) for n in STOPS))
            require(int(r[a]) == want, f"Precision arm {arm} {s} {i} {a}")
        close(r["max_abs_q_bias"], 0, "Batch-end Q-Bias")
    matched = sum(int(r["same_order"]) for k, r in diagnostic.items() if k[2] == "exactW")
    require(matched == 240, "Exact-tie diagnostic")
    print("Restoring exact ties in the diagnostic only: 240/240 ordered matches (A/LR and A/SVM).")


if __name__ == "__main__":
    verify()
