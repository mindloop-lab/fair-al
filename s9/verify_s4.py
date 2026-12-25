"""Check Proposition S4 on the archive and a finite grid, with exact integers."""
from r3_records import KEYS, RULES, S, W, path, require, target


def minimizers(n, a, b):
    """Every integer count achieving min |b*j - n*a|. Both ties included."""
    losses = [abs(b*j - n*a) for j in range(n+1)]
    low = min(losses)
    return {j for j, val in enumerate(losses) if val == low}


def verify():
    # Check the induction step for every reachable tie branch on a finite grid.
    tests, ties = 0, 0
    for b in range(1, 21):
        for a in range(b+1):
            reachable = {0}
            for n in range(1, 121):
                best = minimizers(n, a, b)
                next_counts = set()
                for prior in reachable:
                    options = {prior, prior+1}
                    local = min(abs(b*j-n*a) for j in options)
                    picks = {j for j in options if abs(b*j-n*a) == local}
                    require(picks <= best, f"Induction step p={a}/{b}, n={n}")
                    next_counts.update(picks)
                reachable = next_counts
                tests += 1
                ties += len(best) == 2
    require((tests, ties) == (27600, 1484), "S4 finite-grid totals")
    print(f"S4 grid: {tests} budget/target checks, {ties} two-way ties (unreduced fractions).")
    allowed = {}
    for setting, _, n in KEYS:
        p = target(setting)
        allowed[setting, n] = minimizers(n, p.numerator, p.denominator)
        require(len(allowed[setting, n]) == 1, f"Unexpected default tie {setting}, n={n}")

    def hits(series):
        return {key for key, r in series.items()
                if int(r["k0"]) in allowed[key[0], key[2]]}

    strat = path("A", S)
    require(hits(strat) == KEYS, "Stratified counts at the default targets")
    for proto, label in (("A", "top-200 prior"), ("P", "full prior"),
                         ("CT", "top-200 sequential"), ("Z", "full sequential")):
        w = path(proto, W)
        attained = hits(w)
        agree = {k for k in KEYS if int(w[k]["k0"]) == int(strat[k]["k0"])}
        require(agree == attained, f"S4 vs observed count agreement {proto}")
        expected = KEYS if proto in ("CT", "Z") else {
            k for k in KEYS if k[0].startswith("ABIDE_A/") and k[2] in (60, 120)}
        require(attained == expected, f"Weighted attainment {proto}")
        print(f"S4 Weighted {label}: {len(attained)}/720 endpoints at the bound.")
    count = tuple(len(hits(path("Z", rule))) for rule in RULES)
    require(count == (720, 720, 717, 659), "Full sequential counts at the bound")
    print("S4 full sequential hits S/W/D/P:", *count)
    print("Each 720 represents 60 runs with 12 repeated stops. Attainment by W is empirical.")


if __name__ == "__main__":
    verify()
