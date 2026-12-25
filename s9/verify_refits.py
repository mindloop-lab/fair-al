"""Check S9.3 differences. Compare historical summaries, never retrain a model."""
from collections import Counter
from r3_records import ROOT, AUDIT, R2, ba, close, indexed, require, rows


def verify():
    def refit_key(v):
        return v["file"], v["strategy"], int(v["seed"]), int(v["round"])

    refitted = indexed((x for x in rows(AUDIT/"refit_rounds.csv.gz")
                        if not x["file"].startswith(("T_", "Z_"))),
                       refit_key, "historical subset")
    remaining = set(refitted)
    require(len(remaining) == 9880, "Historical subset size")
    diffs = Counter()
    ends = Counter()
    max_auc = 0
    for f in sorted((ROOT/"reference").glob("results*/*_ABIDE_*.csv")):
        for a in rows(f):
            key = (f.stem, a["strategy"], int(a["seed"]), int(a["round"]))
            require(key in remaining, f"Unpaired record {key}")
            remaining.remove(key)
            r = refitted[key]
            close(ba(r), r["balanced_accuracy"], f"Refit BA {key}")
            for field in ("balanced_accuracy", "eod_abs", "q_bias", "auc"):
                change = abs(float(a[field])-float(r[field]))
                require(0 <= change <= 1, f"Invalid {field} {key}")
                if field == "auc":
                    max_auc = max(max_auc, change)
                if change > 1e-10:
                    diffs[field] += 1
                    ends[field] += key[-1] == 12
                    if field in ("balanced_accuracy", "eod_abs"):
                        require(key[-1] == 9, f"Unexpected difference outside 90 queries {key}")
    require(not remaining, "Unmatched historical records")
    require(sum(k[-1] == 12 for k in refitted) == 760, "Endpoint count")
    require(diffs == Counter(balanced_accuracy=7, eod_abs=7, auc=20)
            and ends["auc"] == 2 and sum(ends.values()) == 2
            and max_auc <= 0.000132, "S9.3 mismatch summary")
    print("S9.3 archive/refit check: 9880 paired evaluations, 760 endpoints.")
    print(f"At 1e-10: BA and absolute EOD each differed in 7 rows at query 90. "
          f"AUC differed in 20 rows (2 endpoints, largest absolute gap {max_auc:.9f}).")

    paired = indexed(rows(AUDIT/"paired.csv"),
                     lambda r: (r["file"], r["a"], r["b"], r["metric"]), "Paired refits")

    def compare(key, historical, mu, size):
        other = paired[key]
        require(int(historical[size]) == int(other["m"]), f"Family size {key}")
        for field in ("mean", "p_raw", "p_holm", "ci_low", "ci_high"):
            x, y = historical[mu if field == "mean" else field], other[field]
            if x == "NA":
                require(y == "", f"Undefined value {key} {field}")
            else:
                close(x, y, f"{key} {field}", 1e-9)

    planned, pool = set(), set()
    for r in rows(R2/"CONTRASTS.csv"):
        if r["kind"] == "prespecified":
            key = (r["file"][:-4], r["a"], r["b"], r["metric"])
            planned.add(key)
            compare(key, r, "mean", "family_m")
    for r in rows(ROOT/"reference/results_pool/POOL_CONTRASTS.csv"):
        key = (r["strategy_run"][:-4], r["strategy"], r["comparator"], "ba")
        pool.add(key)
        compare(key, r, "paired_diff", "family_testable")
    require((len(planned), len(pool)) == (132, 24), "Planned and full-pool contrasts")
    print("132 planned and 24 full-pool BA contrasts agreed with the stored refit summaries at 1e-9.")


if __name__ == "__main__":
    verify()
