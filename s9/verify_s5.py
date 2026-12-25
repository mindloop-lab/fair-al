"""Check the S5 one-batch bound on matched replay states with no entropy ties."""
from fractions import Fraction
from r3_records import flag, require, replay, target


def verify():
    k, o = replay()
    no_tie = single = meets = tied_changes = over_two = 0
    for key, v in k.items():
        s, _, n = key  # CSV n is the post-batch count. In S5 this is n+b.
        front = int(v["front"])
        pairs = int(v["objective_pairs"])
        require(1 <= pairs <= min(front, 2) and front <= 200, f"Front {key}")
        if front > 2:
            over_two += 1
            require(s.endswith("/svm"), f"Large front outside SVM {key}")
        t = o[key]
        changes = int(t["changed"])
        if flag(v, "any_entropy_tie"):
            tied_changes += int(changes > 0)
            continue
        no_tie += 1
        require(front == pairs and changes <= 1, f"S5 membership {key}")
        prior = int(t["k0_before"])
        q_p, q_u = (abs(Fraction(prior + int(t[field]), n)-target(s))
                    for field in ("k_p", "k_u"))
        gap = abs(q_p-q_u)
        require(gap <= Fraction(1, n), f"S5 Q-Bias {key}")
        meets += gap == Fraction(1, n)
        single += changes
    require((no_tie, single, meets, tied_changes, over_two) == (476, 58, 58, 123, 163),
            "S5 totals")
    print(f"S5: {no_tie}/476 tie-free states met both bounds, {single} single replacements, "
          f"{no_tie-single} unchanged sets.")
    print(f"S5: {tied_changes} changes in 244 tied states outside the assumptions of S5. "
          f"{over_two} fronts had more than two cases. At most two distinct front vectors.")


if __name__ == "__main__":
    verify()
