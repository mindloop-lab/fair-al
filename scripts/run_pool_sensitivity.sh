#!/usr/bin/env bash
# Full-pool candidate-scope sensitivity for the second revision (v4).
#
# Question answered: are the FAIR-AL versus simple-baseline observations sensitive to truncating the
# candidate set to the 200 highest-entropy unlabeled samples? Every strategy here scores the whole
# unlabeled pool: Pareto and Weighted because k_candidates exceeds the pool size (the implementation takes
# min(k, |U|)), Adaptive because its scope is set to "pool". Partitions, classifiers, seeds, budget, batch
# size and target are identical to the main matrix, so the only changed factor is the candidate scope.
#
# 2 datasets x 3 classifiers x 10 seeds, three acquisition rules per run = 6 runs and 180 method–seed cells.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$(cd "$HERE/.." && pwd)"
PY="${R2_PY:-python3}"
SRC="${R2_SRC:-$PKG/src}"
DATA="${R2_DATA:-$PKG/data}"
OUT="${R2_OUT:-$PKG/results_pool_rerun}"
LOG="$OUT/pool_run.log"

if [ ! -d "$SRC/baalexp" ] || [ ! -d "$DATA" ]; then
  echo "error: expected baalexp sources under $SRC and feature matrices under $DATA (see README)" >&2
  exit 2
fi
"$PY" -c 'import numpy, pandas, scipy, sklearn'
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
