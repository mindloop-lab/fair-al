"""Cross-check the original 132 planned S19 contrasts using R2 records only."""
import math
from statistics import mean, stdev
from r3_records import R2, FILES, SEEDS, STOPS, S, W, D, P, RULES, ba, close, indexed, process, require, rows

FILES_11 = set(FILES) | {"C_ABIDE_A_lr_seq"} | {
    f"B_ABIDE_A_{m}_{p}" for m in ("lr", "svm") for p in ("balanced", "explicit30")}
PAIRS = ((W, S), (W, D), (P, S), (P, D))
METRICS = ("ba", "qb", "pqb")
TCRIT = 2.2621571628540993  # 0.975 quantile of Student's t with nine degrees of freedom


def two_sided_t9(t):
    """t=3*cot(u) gives a tail integral of sin(u)^8. Use a positive series near 0."""
    angle = math.atan2(3, abs(t))
    z = math.sin(angle)
    if angle <= math.pi/4:
        # v=sin(u), integrate v^8/sqrt(1-v^2) term by term.
        terms = []
        power = z**9
        for k in range(80):
            terms.append(power/(9+2*k))
            power *= z*z*(2*k+1)/(2*k+2)
        area = math.fsum(terms)
    else:
        area = angle
        for k in (2, 4, 6, 8):
            area = ((k-1)*area - z**(k-1)*math.cos(angle))/k
    return area/(35*math.pi/256)


def estimates():
    out = {}
    rules = (*RULES, "uncertainty")
    keys = {(m, i, n) for m in rules for i in SEEDS for n in (0,)+STOPS}
    for f in sorted(FILES_11):
        records = indexed(rows(R2/(f+".csv")),
                          lambda r: (r["strategy"], int(r["seed"]), int(r["queried_size"])), f, keys)
        for m in rules:
            for i in SEEDS:
                last = records[m, i, 120]
                prevalence = float(last["target_p_group0"])
                history = []
                previous = 0
                for n in STOPS:
                    r = records[m, i, n]
                    require(int(r["round"])*10 == n, f"R2 budget check {f} {i} {n}")
                    k = round(float(r["query_p_group0"])*n)
                    close(k/n, r["query_p_group0"], "R2 share")
                    require(0 <= k-previous <= 10, f"R2 path {f} {i} {n}")
                    previous = k
                    close(prevalence, r["target_p_group0"], "R2 target")
                    value = abs(k/n-prevalence)
                    close(r["q_bias"], value, "R2 TV")
                    history.append(value)
                value = ba(last)
                close(value, last["balanced_accuracy"], "R2 BA")
                out[f, m, i] = dict(ba=value, qb=float(last["q_bias"]), pqb=process(history))
    return out


def reported_example():
    """A/LR Weighted. Average per-seed measures with numeric class 1 positive."""
    data = indexed((r for r in rows(R2/"A_ABIDE_A_lr_pool.csv")
                    if r["strategy"] == W and int(r["queried_size"]) == 120),
                   lambda r: int(r["seed"]), "A/LR example", set(SEEDS))
    values = []
    for seed in SEEDS:
        row = data[seed]
        tp, tn, fp, fn = (sum(int(row[g+"_"+name]) for g in ("group0", "group1"))
                          for name in ("tp", "tn", "fp", "fn"))
        require(min(tp+fp, tp+fn, tn+fp) > 0, f"Undefined endpoint {seed}")
        rates = tp/(tp+fp), tp/(tp+fn), tn/(tn+fp), ba(row)
        for name, v in zip(("precision", "sensitivity", "specificity", "balanced_accuracy"), rates):
            close(v, row[name], f"{name} at seed {seed}")
        values.append(rates)
    means = tuple(f"{mean(col):.4f}" for col in zip(*values))
    require(means == ("0.7118", "0.7681", "0.6370", "0.7026"), "A/LR Weighted endpoint")
    print("A/LR Weighted at 120 queries, label 1, 10 seed means (precision, sensitivity, "
          "specificity, BA):", *means)


def verify():
    reported_example()
    close(two_sided_t9(TCRIT), 0.05, "t9 inversion", 1e-10)
    a = estimates()
    keys = {(f, m, p, q) for f in FILES_11 for m in METRICS for p, q in PAIRS}
    history = indexed((v for v in rows(R2/"CONTRASTS.csv") if v["kind"] == "prespecified"),
                      lambda r: (r["file"][:-4], r["metric"], r["a"], r["b"]),
                      "R2 prespecified list", keys)
    default_p, intervals, families, constants = [], 0, 0, 0
    for f in sorted(FILES_11):
        for metric in METRICS:
            testable = []
            for p, q in PAIRS:
                label = f, metric, p, q
                entry = history[label]
                require(entry["seeds"] == ",".join(map(str, SEEDS)) and entry["n"] == "10",
                        f"Unmatched seeds {label}")
                diff = [a[f, p, i][metric] - a[f, q, i][metric] for i in SEEDS]
                mu, sd = mean(diff), stdev(diff)
                close(mu, entry["mean"], label)
                close(sd, entry["sd"], label)
                flat = max(diff)-min(diff) <= 1e-9
                require(entry["degenerate"] == str(flat), f"Degeneracy {label}")
                if flat:
                    constants += 1
                    require(all(entry[x] == "NA" for x in ("p_raw", "p_holm", "ci_low", "ci_high")),
                            f"Constant contrast {label}")
                    continue
                se = sd/math.sqrt(len(diff))
                low, high = mu-TCRIT*se, mu+TCRIT*se
                close(low, entry["ci_low"], label)
                close(high, entry["ci_high"], label)
                raw = two_sided_t9(mu/se)
                require(math.isclose(raw, float(entry["p_raw"]), rel_tol=1e-7, abs_tol=1e-19),
                        f"Paired t {label}, {raw} vs {entry['p_raw']}")
                testable.append((raw, p, q))
                if f in FILES and metric == "ba" and q == S and low <= 0 <= high:
                    intervals += 1
            size = len(testable)
            for p, q in PAIRS:
                r = history[f, metric, p, q]
                require(int(r["family_size"]) == 4 and int(r["family_m"]) == size,
                        f"Holm family size {f} {metric}")
            previous = 0.
            for j, (pv, p, q) in enumerate(sorted(testable)):
                adjusted = min(1., max(previous, (size-j)*pv))
                previous = adjusted
                archived = float(history[f, metric, p, q]["p_holm"])
                require(math.isclose(adjusted, archived, rel_tol=1e-7, abs_tol=1e-19),
                        f"Adjusted p {f} {metric} {p} {q}")
                if f in FILES and metric == "ba":
                    default_p.append(adjusted)
            families += 1
    require((families, len(history), constants, len(default_p), intervals) == (33, 132, 46, 20, 12),
            "Prespecified comparison totals")
    require(f"{min(default_p):.4f}" == "0.3609", "Default minimum Holm p")
    print("R2 S19: 132 contrasts, 33 Holm families, 46 constant differences excluded from testing.")
    print(f"Default BA: {len(default_p)} testable of 24, minimum adjusted p={min(default_p):.4f}. "
          f"All {intervals} nominal 95% intervals vs stratified include zero.")
    other = [mean(a["B_ABIDE_A_svm_balanced", rule, i]["qb"] for i in SEEDS)
             for rule in (W, D)]
    printed = tuple(f"{x:.4f}" for x in other)
    require(printed == ("0.0242", "0.0175"), "S20 balanced SVM terminal Q-Bias")
    print("S20 A/SVM at a 50% target, mean terminal Q-Bias W/D:", *printed)
    print("R2 default means: setting, process Q-Bias S/W/D/P, terminal Q-Bias S/W/D/P, BA S/W/D/P")
    for f, s in sorted(FILES.items()):
        means = {k: [mean(a[f, m, i][k] for i in SEEDS) for m in RULES] for k in METRICS}
        proc, terminal = means["pqb"], means["qb"]
        require(proc[0] < min(proc[1:]) and terminal[0] < terminal[3], f"Stratified {s}")
        for j in (1, 2):
            if s.startswith("ABIDE_A/"):
                close(terminal[j], terminal[0], f"Terminal tie {s}")
            else:
                require(terminal[0] < terminal[j], f"Terminal B {s}")
        for v in (proc, terminal):
            close(v[1], v[2], f"W/D {s}")
        if s in ("ABIDE_A/svm", "ABIDE_A/lr"):
            expect = (("0.6270", "0.5974") if s.endswith("svm") else ("0.6881", "0.7156"))
            require(tuple(f"{means['ba'][j]:.4f}" for j in (3, 0)) == expect, s)
        print(s, *[f"{x:.4f}" for x in proc + terminal + means["ba"]])


if __name__ == "__main__":
    verify()
