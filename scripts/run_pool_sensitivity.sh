#!/usr/bin/env bash
# Full-pool candidate-scope sensitivity for the second revision (v4).
#
# Question answered: are the FAIR-AL versus simple-baseline observations sensitive to truncating the
# candidate set to the 200 highest-entropy unlabeled samples? Every strategy here scores the whole
# unlabeled pool: Pareto and Weighted because k_candidates exceeds the pool size (the implementation takes
# min(k, |U|)), Adaptive because its scope is set to "pool". Partitions, classifiers, seeds, budget, batch
# size and target are identical to the main matrix, so the only changed factor is the candidate scope.
#
# 2 datasets x 3 classifiers x 10 seeds, three acquisition rules per run = 6 runs, 60 seed-level cells.
set -euo pipefail

# Paths come from the caller so the script carries no host-specific prefix. BASE defaults to the
# repository root (this file lives in scripts/); R2_PY, R2_SRC and R2_DATA can be overridden.
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${R2_PY:-python3}"
SRC="${R2_SRC:-$BASE/src}"
DATA="${R2_DATA:-$BASE/data}"
OUT="${R2_OUT:-$BASE/results_pool}"
LOG="$OUT/pool_run.log"
mkdir -p "$OUT"
if [ ! -d "$SRC/baalexp" ]; then echo "error: no source package at $SRC (set R2_SRC)" >&2; exit 2; fi
if [ ! -d "$DATA" ]; then echo "error: no data directory at $DATA (set R2_DATA; see the README)" >&2; exit 2; fi
export PYTHONPATH="$SRC"
mkdir -p "$OUT"

run() {
  local name="$1"; shift
  if [ -f "$OUT/$name.csv" ]; then echo "SKIP $name"; return 0; fi
  echo "=== $(date -Is) START $name"
  env -u PYTHONPATH PYTHONPATH="$SRC" "$PY" -m baalexp.run_experiment \
    --data-dir "$DATA" --backend sklearn --threshold-mode fixed --save-history \
    --strategies baal,baal_weighted,adaptive --adaptive-scope pool --k-candidates 5000 \
    --seeds 0,1,2,3,4,5,6,7,8,9 --initial-size 40 --budget 120 --batch-size 10 \
    --target-distribution pool --output "$OUT/$name.csv" "$@" >> "$LOG" 2>&1
  echo "=== $(date -Is) DONE  $name"
}

for clf in lr svm mlp; do
  run "P_ABIDE_A_${clf}_poolscope" --dataset ABIDE_A --classifier "$clf"
done
for clf in lr svm mlp; do
  run "P_ABIDE_B_${clf}_poolscope" --dataset ABIDE_B --classifier "$clf" --sensitive-index 46
done

echo "=== $(date -Is) ALL DONE"
