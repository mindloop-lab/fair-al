"""Regenerate S26 with both contrasts matched on setting, seed and decision."""
from statistics import mean
from r3_records import AUDIT, FILES, RUNS, SETTINGS, flag, indexed, replay, require, rows

PUBLISHED = (
    (11, 11, 109, 0, 0), (73, 45, 54, 21, 3), (12, 12, 108, 0, 0),
    (21, 21, 99, 0, 0), (53, 36, 70, 14, 3), (11, 11, 109, 0, 0),
)


def cutoff_and_distance(k, o):
    """Check two separate ablations at the same 720 states."""
    histogram = {}
    changes = {0: [0, 0, 0], 1: [0, 0, 0]}
    for key, r in k.items():
        front, pairs = int(r["front"]), int(r["objective_pairs"])
        tied = flag(r, "any_entropy_tie")
        require(1 <= pairs <= min(front, 2), f"Front vectors {key}")
        ordered = flag(r, "vs_no_knee_order_changed")
        replaced = int(r["vs_no_knee_replaced"]) > 0
        if replaced:
            require(front > 10 and pairs == 2 and key[0].endswith("/svm") and tied,
                    f"Distance membership {key}")
        cell = pairs, front > 10, bool(ordered), replaced
        histogram[cell] = histogram.get(cell, 0)+1
        other = o[key]
        below = int(r["strictly_below_cutoff"])
        changed = int(other["changed"])
        require(0 <= below <= min(1, changed), f"Cutoff count {key}")
        if not changed:
            continue
        diff = float(other["q_p"]) - float(other["q_u"])
        sign = 0 if diff < -1e-12 else 2 if diff > 1e-12 else 1
        changes[below][sign] += 1
        if below == 0:
            require(tied and key[0].endswith("/svm")
                    and abs(float(other["mean_h_p"])-float(other["mean_h_u"])) <= 1e-12,
                    f"Cutoff tie {key}")
    require(changes == {0: [56, 10, 35], 1: [80, 0, 0]}, "Cutoff split")
    require(histogram == {(1, False, False, False): 377, (1, True, False, False): 57,
                          (2, False, True, False): 273, (2, False, False, False): 7,
                          (2, True, True, True): 6}, "Vector counts by distance effect")
    print("Pareto vs entropy, changed sets (lower/equal/higher Q-Bias):")
    print("  One case below the tenth entropy: 80/0/0. None below: 56/10/35 "
          "(101 tied SVM states, mean entropies agree within 1e-12).")
    print("One/two front vectors: 434/286. Order differed in 279 of 286 two-vector states.")
    print("Overfull, one vector: 0/57 sets changed. Two vectors: 6/6, all tied SVM.")


def verify():
    k, o = replay()
    print("S26: setting, changed vs entropy, lower, equal, higher, changed vs no distance")
    totals = []
    for s, printed in zip(SETTINGS, PUBLISHED):
        ids = [key for key in k if key[0] == s]
        delta = [float(o[i]["q_p"]) - float(o[i]["q_u"]) for i in ids]
        row = (sum(int(o[i]["changed"]) > 0 for i in ids),
               sum(x < -1e-12 for x in delta), sum(abs(x) <= 1e-12 for x in delta),
               sum(x > 1e-12 for x in delta),
               sum(int(k[i]["vs_no_knee_replaced"]) > 0 for i in ids))
        require(len(ids) == 120 and row == printed, f"S26 {s} {row}")
        if s.endswith("/svm"):
            require(f"{mean(delta):.5f}" == ("0.00214" if s.startswith("ABIDE_A/") else "0.00311"),
                    f"Mean SVM change {s}")
        totals.append(row)
        print(s, *row)
    total = tuple(map(sum, zip(*totals)))
    require(total == (181, 136, 549, 35, 6), "S26 grand total")
    print("Total", *total)
    filled = shortages = over = distance = reordered = unchanged = 0
    for key, r in k.items():
        front, fill = int(r["front"]), int(r["shortfall"])
        require(fill == max(0, 10-front), f"Completion {key}")
        filled += fill
        shortages += int(fill > 0)
        over += int(front > 10)
        removed = int(r["vs_no_knee_replaced"])
        order_diff = flag(r, "vs_no_knee_order_changed")
        require(0 <= removed <= 10 and (removed == 0 or (front > 10 and order_diff)),
                f"Distance ranking {key}")
        distance += removed > 0
        reordered += bool(order_diff and removed == 0)
        unchanged += not order_diff
    require((filled, shortages, over, distance, reordered, unchanged)
            == (5119, 650, 63, 6, 273, 441), "S26 completion or distance totals")
    require(sum(int(v["changed"]) > 0 and v["k_p"] == v["k_u"] for v in o.values()) == 10,
            "Replacements with preserved counts")
    for s, expected in (("ABIDE_A/svm", 38), ("ABIDE_B/svm", 25)):
        require(sum(int(v["front"]) > 10 for key, v in k.items() if key[0] == s) == expected,
                f"Overfull fronts {s}")
    print(f"Entropy completion: {filled}/7200 positions in {shortages} batches.")
    print(f"Distance removed: {distance}/{over} overfull fronts, 0/657 others. "
          f"Order only: {reordered}. Identical orders: {unchanged}.")
    cutoff_and_distance(k, o)
    for name, expected in (("no_knee", 31), ("canonical", 54)):
        data = indexed(rows(AUDIT/(name+".csv")), lambda r: (FILES[r["file"]], int(r["seed"])),
                       name, RUNS)
        final = sum(flag(v, "equal_final") for v in data.values())
        require(final == expected, f"Final agreement {name}")
        print(f"Separate refits, {name}: {final}/60 final sets matched.")


if __name__ == "__main__":
    verify()
