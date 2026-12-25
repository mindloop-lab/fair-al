#!/usr/bin/env bash
# R2 matrix: A (default target), B (target sensitivity), C (sequential updates), plus the
# candidate-scope and kappa-sensitivity cells. Every invocation writes its own CSV, so a failed cell can
# be re-run alone; existing outputs are never overwritten.
#
# Paths resolve in this order: environment variable, then a default relative to the package root.
#   R2_PY    interpreter that has numpy, pandas, scipy and scikit-learn  (default: python3)
#   R2_SRC   directory containing the baalexp package                     (default: <package>/src)
#   R2_DATA  data directory with the ABIDE_A / ABIDE_B feature matrices   (default: <package>/data)
#   R2_OUT   output directory for the result CSVs                         (default: <package>/results_matrix)
#
# The matrix needs the preprocessed ABIDE-A and ABIDE-B matrices described in the README; nothing is
# downloaded. Run from anywhere:  bash scripts/run_matrix.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$(cd "$HERE/.." && pwd)"
OUT="${R2_OUT:-$PKG/results_matrix}"
PY="${R2_PY:-python3}"
SRC="${R2_SRC:-$PKG/src}"
DATA="${R2_DATA:-$PKG/data}"

if [ ! -d "$SRC/baalexp" ]; then
  echo "error: no baalexp package under $SRC (set R2_SRC, or unpack this package's src/)" >&2
  exit 2
fi
if [ ! -d "$DATA" ]; then
  echo "error: no data directory at $DATA (set R2_DATA; see the README for the expected files)" >&2
  exit 2
fi
"$PY" - <<'PYEOF'
import importlib.util, sys
missing = [m for m in ("numpy", "pandas", "scipy", "sklearn")
           if importlib.util.find_spec(m) is None]
if missing:
    sys.exit("error: missing python packages: " + ", ".join(missing) +
             " (point R2_PY at an interpreter that has them)")
PYEOF

mkdir -p "$OUT"

run() {  # run <output-name> <args...>
  local name="$1"; shift
  if [ -f "$OUT/$name.csv" ]; then echo "SKIP $name (exists)"; return 0; fi
  echo "RUN  $name"
  env -u PYTHONPATH PYTHONPATH="$SRC" "$PY" -m baalexp.run_experiment \
    --data-dir "$DATA" --backend sklearn --initial-size 40 --budget 120 --batch-size 10 \
    --k-candidates 200 --threshold-mode fixed --save-history \
    --output "$OUT/$name.csv" "$@" >> "$OUT/run.log" 2>&1
}

MAIN=uncertainty,stratified_uncertainty,baal,baal_weighted,adaptive

# A. default target, six settings
for ds in ABIDE_A ABIDE_B; do
  for clf in lr svm mlp; do
    extra=()
    [ "$ds" = "ABIDE_B" ] && extra=(--sensitive-index 46)
    run "A_${ds}_${clf}_pool" --dataset "$ds" --classifier "$clf" --strategies "$MAIN" \
        --seeds 0,1,2,3,4,5,6,7,8,9 --target-distribution pool "${extra[@]}"
  done
done

# B. target sensitivity, ABIDE-A, LR and SVM
for clf in lr svm; do
  run "B_ABIDE_A_${clf}_balanced" --dataset ABIDE_A --classifier "$clf" --strategies "$MAIN" \
      --seeds 0,1,2,3,4,5,6,7,8,9 --target-distribution balanced
  run "B_ABIDE_A_${clf}_explicit30" --dataset ABIDE_A --classifier "$clf" --strategies "$MAIN" \
      --seeds 0,1,2,3,4,5,6,7,8,9 --target-distribution explicit --target-pi 0.3,0.7
done

# C. sequential (within-batch) updates, ABIDE-A/LR
run "C_ABIDE_A_lr_seq" --dataset ABIDE_A --classifier lr --strategies "$MAIN" \
    --seeds 0,1,2,3,4,5,6,7,8,9 --target-distribution pool --intra-batch

# Candidate-scope control: Adaptive seeing the full pool instead of the 200 shortlist
run "S_ABIDE_A_lr_pool_scope" --dataset ABIDE_A --classifier lr --strategies adaptive \
    --seeds 0,1,2,3,4,5,6,7,8,9 --target-distribution pool --adaptive-scope pool

# kappa sensitivity (Adaptive only), two extra points on ABIDE-A/LR
for k in "0.34657359027997264:sqrt2" "1.3862943611198906:log4"; do
  kappa="${k%%:*}"; tag="${k##*:}"
  run "K_ABIDE_A_lr_kappa_${tag}" --dataset ABIDE_A --classifier lr --strategies adaptive \
      --seeds 0,1,2,3,4,5,6,7,8,9 --target-distribution pool --adaptive-kappa "$kappa"
done

echo "matrix complete: $(ls -1 "$OUT"/*.csv | wc -l) result files in $OUT"
