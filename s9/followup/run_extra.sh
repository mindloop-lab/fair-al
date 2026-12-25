#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0 PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
out="${1:-runs/extra_$(date -u +%Y%m%dT%H%M%SZ)}"
n="${WORKERS:-5}"
if [[ -e "$out" ]]; then echo "Choose a new output directory" >&2; exit 1; fi
python prepare.py
python followup/additional.py "$out" "$n"
python followup/one_step.py "$out" "$n"
python followup/precision.py "$out" "$n"
python followup/verify_extra.py "$out"
