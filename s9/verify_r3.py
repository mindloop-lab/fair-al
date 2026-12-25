#!/usr/bin/env python3
"""Read-only aggregate evidence checks for FAIR-AL. No package installation required."""
import argparse
import hashlib
import importlib.util
import io
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
HIST = ROOT/"reference"/"S9_20261218.sha256"
JOBS = ("verify_default", "verify_s4", "verify_table_s25", "verify_s5",
        "verify_table_s26", "verify_numerical_ties", "verify_refits")


def verify_manifest(path, original=False):
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if (not re.fullmatch("[0-9a-f]{64}", digest) or not name or name in seen or
                any(part in ("", ".", "..") for part in name.split("/")) or "\\" in name):
            raise ValueError(f"Invalid checksum entry: {name}")
        seen.add(name)
        relative = ("reference/README_S9_20261218.md" if original and name == "README.md"
                    else name)
        p = ROOT / relative
        if p.resolve() != p or ROOT not in p.parents or not p.is_file():
            raise ValueError(f"Missing or redirected file: {relative}")
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {relative}")
    return seen


def load_checked(name):
    """Load the specified local file even when Python omits the script directory."""
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load local module {name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run():
    listed = verify_manifest(ROOT/"MANIFEST.sha256")
    former = verify_manifest(HIST, original=True)
    required = (former | {v+".py" for v in JOBS} |
                {"verify_r3.py", "r3_records.py", "STOPPING_EXAMPLE.csv", "EXPECTED_R3.txt", "MANUSCRIPT_MAP.md",
                 "CHANGELOG.md", "REPRODUCIBILITY.md", "reference/README_S9_20261218.md",
                 "reference/S9_20261218.sha256"})
    if len(former) != 141 or listed != required:
        raise ValueError(f"Unexpected manifest scope: {len(listed)} items")
    print(f"Verified {len(listed)} listed files, including all {len(former)} historical contents.")
    print("S = stratified uncertainty, W = Weighted, D = Adaptive, P = Pareto.")
    sys.modules["r3_records"] = load_checked("r3_records")
    for name in JOBS:
        print("\n[" + name + "]")
        load_checked(name).verify()
    print("\nPASS: aggregate evidence only. No participant records, network access or model fitting.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true",
                        help="also compare the report line by line with EXPECTED_R3.txt")
    args = parser.parse_args()
    try:
        if args.compare:
            result = io.StringIO()
            with redirect_stdout(result):
                run()
            actual = result.getvalue()
            print(actual, end="")
            if actual != (ROOT/"EXPECTED_R3.txt").read_text(encoding="utf-8"):
                raise ValueError("Output differs from EXPECTED_R3.txt")
            print("Expected output matched.")
        else:
            run()
    except (OSError, ValueError, KeyError, ArithmeticError, ImportError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
