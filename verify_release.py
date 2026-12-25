"""Verify the source snapshot and the S9 replication ZIP without external packages."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent
S9 = "FAIRAL_R3_S9_Code_v2_4_3.zip"
EXPECTED_S9 = "06ccbdccdba4966df90bcf9b2b77d3fb982161ae6fac453d0359dab3f873a06d"
EXPECTED_TAG = "cmpb-rev3-v1.0.3"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative(name):
    p = PurePosixPath(name)
    require(bool(p.parts) and not p.is_absolute() and ".." not in p.parts
            and "\\" not in name and str(p) == name, f"Invalid path {name!r}")
    return name


def checksums(data):
    result = {}
    for line in data.decode("utf-8").splitlines():
        h, name = line.split("  ", 1)
        require(len(h) == 64 and name not in result, "Invalid checksum entry")
        result[relative(name)] = h
    return result


def verify(package=None):
    root = checksums((BASE / "SHA256SUMS").read_bytes())
    for name, h in root.items():
        file = BASE / name
        require(file.resolve().is_relative_to(BASE) and not file.is_symlink(), name)
        require(digest(file.read_bytes()) == h, f"Incorrect checksum for {name}")
    table = list(csv.DictReader(io.StringIO((BASE / "MANIFEST.csv").read_text(encoding="utf-8"))))
    require(len(table) == len(root) - 1, "Manifest size mismatch")
    require({r["path"] for r in table} == set(root) - {"MANIFEST.csv"}, "Manifest path mismatch")
    for row in table:
        name = row["path"]
        require(root[name] == row["sha256"] and (BASE / name).stat().st_size == int(row["bytes"]), name)
    identity = json.loads((BASE / "RELEASE_IDENTITY.json").read_text(encoding="utf-8"))
    require(identity["release_tag"] == EXPECTED_TAG, "Incorrect release")
    require(identity["s9_sha256"] == EXPECTED_S9 == root["artifacts/" + S9], "S9 metadata mismatch")
    archive = Path(package) if package else BASE / "artifacts" / S9
    require(digest(archive.read_bytes()) == EXPECTED_S9, "S9 ZIP checksum mismatch")
    with ZipFile(archive) as z:
        files = z.namelist()
        require(len(files) == len(set(files)) == 158, "ZIP member count mismatch")
        require({"s9/" + relative(n) for n in files} == {k for k in root if k.startswith("s9/")},
                "Embedded and expanded S9 paths differ")
        manifest = checksums(z.read("MANIFEST.sha256"))
        require(set(files) == set(manifest) | {"MANIFEST.sha256"} and len(manifest) == 157,
                "S9 manifest mismatch")
        for name in files:
            data = z.read(name)
            require(data == (BASE / "s9" / name).read_bytes(), f"S9 source mismatch for {name}")
            if name in manifest:
                require(digest(data) == manifest[name], f"S9 digest mismatch for {name}")
    print(f"{len(root)} release checksums verified.")
    print(f"All 158 S9 files match {S9}.")
    print(f"S9 archive SHA-256 {EXPECTED_S9}")
    print("To check the numerical summaries, run python s9/verify_r3.py --compare.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s9-zip", help="Also compare the separately downloaded ZIP with the source copy")
    args = parser.parse_args()
    try:
        verify(args.s9_zip)
    except Exception as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        sys.exit(1)

