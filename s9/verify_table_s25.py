"""Regenerate both panels of Table S25 from the round records, including BA."""
from statistics import mean, stdev
from math import sqrt
from fractions import Fraction
from r3_records import R2, ROOT, close, target
from r3_records import (AUDIT, KEYS, SETTINGS, SEEDS, STOPS, RULES, S, W, D, P, ba,
                        indexed, expected_file, path, process, require, rows)

# Printed precision is part of the paper-to-archive check.
PANEL_B = {
    "ABIDE_A/lr":  "0.006008 0.006008 0.007258 0.7156 0.7156 0.7156 0.7249",
    "ABIDE_A/svm": "0.006008 0.006008 0.006008 0.5974 0.6229 0.6094 0.6213",
    "ABIDE_A/mlp": "0.006008 0.006008 0.006008 0.5600 0.5600 0.5600 0.5600",
    "ABIDE_B/lr":  "0.006261 0.006267 0.008927 0.8554 0.8554 0.8571 0.8696",
    "ABIDE_B/svm": "0.006261 0.006261 0.006284 0.8443 0.8403 0.8307 0.8384",
    "ABIDE_B/mlp": "0.006261 0.006261 0.006282 0.7648 0.7648 0.7648 0.7666",
}


def integral(series, s, seed):
    return process([float(series[s, seed, n]["q_bias"]) for n in STOPS])


def agreement(proto, other):
    records = indexed((r for r in rows(AUDIT/"paired_membership.csv")
                       if r["file"].startswith(proto+"_") and r["a"] == W and r["b"] == other),
                      lambda r: r["file"], "paired_membership",
                      {expected_file(proto, s) for s in SETTINGS})
    a, b = path(proto, W), path(proto, other)
    counts = {}
    for s in SETTINGS:
        row = records[expected_file(proto, s)]
        v = tuple(int(row[c]) for c in ("n_batches", "equal_cumcount",
                                        "equal_batch_members", "equal_order"))
        require(v[0] == 120 and 0 <= v[1] <= 120 and 0 <= v[3] <= v[2] <= 120,
                f"Agreement range {proto} {s}")
        matches = sum(a[k]["k0"] == b[k]["k0"] for k in KEYS if k[0] == s)
        require(matches == v[1], f"Count match {proto} {s}")
        counts[s] = v
    return counts


def verify():
    print("S25(a) Weighted: scope, update, I(A), I(B), count matches with stratified")
    strat = path("A", S)
    for proto, scope, when in (("A", "top-200", "prior"), ("P", "full", "prior"),
                               ("CT", "top-200", "sequential"), ("Z", "full", "sequential")):
        w = path(proto, W)
        matches = sum(w[k]["k0"] == strat[k]["k0"] for k in KEYS)
        other = path("A" if when == "prior" else "CT", W)
        require(all(w[k]["k0"] == other[k]["k0"] for k in KEYS), f"Scope {proto}")
        values = []
        for d in ("ABIDE_A/", "ABIDE_B/"):
            v = [integral(w, s, i) for s in SETTINGS if s.startswith(d) for i in SEEDS]
            require(len(v) == 30 and max(v)-min(v) < 1e-12, f"Variable path area {proto} {d}")
            values.append(f"{mean(v):.6f}")
        expected = (["0.083432", "0.091232"], 60) if when == "prior" else (
            ["0.006008", "0.006261"], 720)
        require((values, matches) == expected, f"S25(a) {proto}")
        print(scope, when, *values, f"{matches}/720")

    print("S25(b) full sequential: setting, I(S=W), I(D), I(P), BA(S), BA(W), BA(D), BA(P)")
    full = {m: path("Z", m) for m in RULES}
    require(all(full[W][k]["k0"] == full[S][k]["k0"] for k in KEYS), "S/W counts")
    for s in SETTINGS:
        areas = [mean(integral(full[m], s, i) for i in SEEDS) for m in (S, D, P)]
        by_seed = {m: [ba(full[m][s, i, 120]) for i in SEEDS] for m in RULES}
        num = [f"{x:.6f}" for x in areas] + [f"{mean(by_seed[m]):.4f}" for m in RULES]
        require(" ".join(num) == PANEL_B[s], f"S25(b) {s} {num}")
        print(s, *num)
        delta = [x-y for x, y in zip(by_seed[W], by_seed[S])]
        if s.endswith("/svm"):
            half = 2.2621571628540993*stdev(delta)/sqrt(10)  # t(9), 97.5th percentile
            vals = tuple(f"{x:.4f}" for x in (mean(delta), mean(delta)-half, mean(delta)+half))
            expected = (("0.0255", "-0.0241", "0.0751") if s.startswith("ABIDE_A/")
                        else ("-0.0040", "-0.0241", "0.0161"))
            require(vals == expected, f"S25 interval {s}")
        else:
            require(all(abs(x) < 1e-12 for x in delta), f"W-S BA {s}")

    for rule in (W, D):
        series = path("A", rule)
        require(all(int(series[s, i, n]["k0"]) == 10*(int(n>=20)+int(n>=80))
                    for s, i, n in KEYS), f"Group-0 allocations {rule}")
        favored_zero = set()
        for s, i, after in sorted(KEYS):
            n = after-10
            k = int(series[s, i, n]["k0"]) if n else 0
            p = target(s)
            d0, d1 = (n+1)*p-k, (n+1)*(1-p)-(n-k)
            cost0, cost1 = abs(1-d0)/(n+1), abs(d0)/(n+1)
            require(d0+d1 == 1 and cost0 != cost1, f"Default cost levels {s} {i} {n}")
            clip = lambda d: max(-1, min(1, d))
            zero = cost0 < cost1
            require(zero == (d0 > Fraction(1, 2)) == (clip(d0) > clip(d1))
                    and clip(d0) != clip(d1), f"Deficit direction {s} {i} {n}")
            require(int(series[s, i, after]["k0"])-k == 10*int(zero),
                    f"Observed allocation {s} {i} {after} {rule}")
            if zero:
                favored_zero.add(after//10)
        require(favored_zero == {2, 8}, f"Favored group {rule}")
        print(f"{rule}: all 720 default batches drew ten from the lower-TV group. "
              "Group 0 in batches 2 and 8 only.")
    for n, expected in ((20, 3), (120, 20)):
        require(all(int(strat["ABIDE_A/lr", i, n]["k0"]) == expected for i in SEEDS),
                f"Early stop {n}")
    for proto, other, expected in (("A", D, (720, 720, 489, 483)),
                                    ("Z", S, (720, 720, 484, 481))):
        sets = agreement(proto, other)
        totals = tuple(map(sum, zip(*sets.values())))
        require(totals == expected, f"{proto} agreement")
        if proto == "A":
            require([sets[s][2] for s in SETTINGS] == [120, 4, 120, 120, 5, 120],
                    "W/D membership by setting")
        print(f"{proto} W vs {other}: counts, sets, order", *totals[1:])
    stopping_example()


def stopping_example():
    """Compare R2 and S9, then subtract the integer minimum at each stop."""
    dataset = "ABIDE_A/lr"
    p = target(dataset)
    table = indexed(rows(ROOT/"STOPPING_EXAMPLE.csv"),
                    lambda r: (r["rule"], int(r["queries"])), "stopping example",
                    {(m, n) for m in (S, W) for n in (20, 120)})
    group = indexed((r for r in rows(R2/"A_ABIDE_A_lr_pool.csv")
                     if r["strategy"] in (S, W) and int(r["queried_size"]) in (20, 120)),
                    lambda r: (r["strategy"], int(r["queried_size"]), int(r["seed"])),
                    "archive stops", {(m, n, i) for m, n in table for i in SEEDS})
    print("A/LR default target 101/609: queries, rule, group-0 count, Q-Bias, bound, excess")
    for (m, n), record in sorted(table.items(), key=lambda item: (item[0][1], item[0][0] == W)):
        require((record["setting"], record["target"], int(record["seeds"])) ==
                (dataset, str(p), len(SEEDS)), "Stopping example header")
        k = int(record["group0"])
        value = abs(Fraction(k, n)-p)
        bound = abs(round(n*p)-n*p)/n
        for i in SEEDS:
            old = group[m, n, i]
            close(k/n, old["query_p_group0"], "R2 share at stop")
            close(value, old["q_bias"], "R2 Q-Bias at stop")
            require(int(path("A", m)[dataset, i, n]["k0"]) == k, "S9 count at stop")
        for key, number in (("q_bias", value), ("integer_bound", bound), ("excess", value-bound)):
            close(number, record[key], key, 1e-12)
        print(n, "S" if m == S else "W", k,
              *[f"{float(x):.6f}" for x in (value, bound, value-bound)])


if __name__ == "__main__":
    verify()
