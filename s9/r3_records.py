"""Shared, read-only access to FAIR-AL aggregate evidence. Python standard library."""
import csv
import gzip
import math
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "results" / "audit"
FOLLOW = ROOT / "followup" / "results"
R2 = ROOT / "reference" / "results"
SEEDS = tuple(range(10))
STOPS = tuple(range(10, 121, 10))
TARGET = {"A": Fraction(101, 609), "B": Fraction(103, 664)}
SETTINGS = tuple("ABIDE_" + d + "/" + m for d in TARGET for m in ("lr", "svm", "mlp"))
S, W, D, P = "stratified_uncertainty", "baal_weighted", "adaptive", "baal"
RULES = (S, W, D, P)
RUNS = {(s, i) for s in SETTINGS for i in SEEDS}
KEYS = {(s, i, n) for s, i in RUNS for n in STOPS}
FILES = {"A_" + s.replace("/", "_") + "_pool": s for s in SETTINGS}


class CheckError(ValueError):
    """A named evidence check failed."""


def require(condition, message):
    if not condition:
        raise CheckError(str(message))


def close(x, y, label, tol=1e-10):
    x, y = float(x), float(y)
    require(math.isfinite(x) and math.isfinite(y) and abs(x-y) <= tol,
            f"{label}: {x:.15g} versus {y:.15g}, tolerance {tol:g}")


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                f"{path.name}: invalid header")
        for r in reader:
            require(None not in r and None not in r.values(),
                    f"{path.name}: malformed row {reader.line_num}")
            yield r


def indexed(records, make_key, label, expected=None):
    out = {}
    for r in records:
        key = make_key(r)
        require(key not in out, f"{label}: duplicate key {key}")
        out[key] = r
    if expected is not None:
        exact_keys(out, expected, label)
    return out


def exact_keys(mapping, expected, label):
    got = set(mapping)
    want = set(expected)
    if got != want:
        raise CheckError(f"{label}: {len(want-got)} missing, {len(got-want)} unexpected keys")


def flag(r, name):
    require(r[name] in ("0", "1"), f"Invalid flag {name}={r[name]}")
    return int(r[name])


def target(setting):
    require(setting in SETTINGS, f"Unknown setting {setting}")
    return TARGET[setting.split("/")[0][-1]]


def process(curve):
    """Budget-normalized trapezoid on n=10,20,...,120. Exclude n=0."""
    require(len(curve) == len(STOPS), "Expected 12 ordered stopping points")
    return (curve[0] + 2*sum(curve[1:-1]) + curve[-1]) / 22


def ba(r):
    """Balanced accuracy from pooled group-wise confusion counts."""
    cnt = {}
    for cell in ("tp", "tn", "fp", "fn"):
        groups = [int(r[g+"_"+cell]) for g in ("group0", "group1")]
        require(min(groups) >= 0, "Negative confusion count")
        cnt[cell] = sum(groups)
    pos = cnt["tp"] + cnt["fn"]
    neg = cnt["tn"] + cnt["fp"]
    require(min(pos, neg) > 0, "Undefined class recall")
    return (cnt["tp"]/pos + cnt["tn"]/neg)/2


def expected_file(protocol, setting):
    name = setting.replace("/", "_")
    if protocol == "CT":
        return ("C_" if setting == "ABIDE_A/lr" else "T_") + name + "_seq"
    return protocol + "_" + name + "_" + {"A": "pool", "P": "poolscope", "Z": "fullseq"}[protocol]


def endpoint_key(r):
    return (r["dataset"] + "/" + r["classifier"], int(r["seed"]), int(r["queried_size"]))


@lru_cache(maxsize=1)
def refits():
    """Key records by protocol and rule, then setting, seed and query count."""
    strata = defaultdict(dict)
    seen = set()
    for r in rows(AUDIT/"refit_rounds.csv.gz"):
        full = (r["file"], r["strategy"], int(r["seed"]), int(r["round"]))
        require(full not in seen, f"Duplicate refit row {full}")
        seen.add(full)
        s, i, n = endpoint_key(r)
        require(i in SEEDS and n == 10*full[-1] and n in (0,)+STOPS
                and int(r["labeled_size"]) == 40+n, f"Budget mismatch {full}")
        proto = r["file"].split("_")[0]
        if proto not in ("A", "P", "C", "T", "Z") or n == 0:
            continue
        if proto in ("C", "T"):
            proto = "CT"
        require(r["file"] == expected_file(proto, s), f"Unexpected refit setting {full}")
        key = s, i, n
        tag = proto, r["strategy"]
        require(key not in strata[tag], f"Duplicate {tag} {key}")
        k = int(r["k0"])
        require(0 <= k <= n, f"Group count {key}")
        close(r["target_p_group0"], target(s), f"Target {key}", 1e-12)
        close(r["query_p_group0"], k/n, f"Share {key}")
        close(r["q_bias"], abs(Fraction(k, n)-target(s)), f"Q-Bias {key}")
        close(r["balanced_accuracy"], ba(r), f"BA {key}")
        strata[tag][key] = r
    require(len(seen) == 14950, "Refit record count")
    return dict(strata)


def path(protocol, rule):
    series = refits()[protocol, rule]
    exact_keys(series, KEYS, f"{protocol}/{rule}")
    for s, i in RUNS:
        previous = 0
        for n in STOPS:
            k = int(series[s, i, n]["k0"])
            require(0 <= k-previous <= 10, f"Non-feasible counts in {protocol} {rule} {s} {i} {n}")
            previous = k
    return series


@lru_cache(maxsize=1)
def replay():
    k = indexed(rows(AUDIT/"knee_control.csv"),
                lambda r: (FILES[r["file"]], int(r["seed"]), int(r["n"])),
                "knee_control", KEYS)
    o = indexed(rows(FOLLOW/"one_step.csv"),
                lambda r: (r["setting"], int(r["seed"]), int(r["n"])),
                "one_step", KEYS)
    actual = path("A", P)
    for key in sorted(KEYS):
        s, i, n = key
        v, t = k[key], o[key]
        pre = int(t["k0_before"])
        expected = 0 if n == 10 else int(actual[s, i, n-10]["k0"])
        require(pre == expected and pre+int(t["k_p"]) == int(actual[key]["k0"]),
                f"Replay history disagrees at {key}")
        close(t["pi0"], target(s), f"Replay target {key}", 1e-12)
        for arm in ("p", "u"):
            picked = int(t["k_"+arm])
            require(0 <= picked <= 10, f"Batch count {key}")
            dev = abs(Fraction(pre+picked, n)-target(s))
            close(t["q_"+arm], dev, f"Replay Q-Bias {arm} {key}", 1e-12)
        changes = int(t["changed"])
        require(changes == int(v["vs_entropy_replaced"]) and 0 <= changes <= 10
                and abs(int(t["k_p"])-int(t["k_u"])) <= changes, f"Replacements {key}")
    return k, o
