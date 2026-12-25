#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0 PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
out="${1:-runs/$(date -u +%Y%m%dT%H%M%SZ)}"
n="${WORKERS:-6}"
if [[ -e "$out" ]]; then echo "Choose a new output directory" >&2; exit 1; fi
python prepare.py
mkdir -p "$out/tests"
python tests/run_tests.py | tee "$out/tests/suite.log"
python tests/adaptive_checks.py | tee "$out/tests/adaptive.log"
FAIRAL_DATA_DIR="$PWD/data" PYTHONPATH="src:tests" python - <<'PY' | tee "$out/tests/data.log"
import test_rev1 as t
for fun in [t.test_drop_sensitive_keeps_split_and_attribute,t.test_delayed_control_wiring,t.test_intra_batch_runs_and_differs]:
    fun()
    print(fun.__name__,'PASS')
PY
python check_fast.py | tee "$out/tests/fast_idle.log"
python experiment.py --out "$out/r2" --workers "$n" --mode r2 | tee "$out/train_r2.log"
python experiment.py --out "$out/ext" --workers "$n" --mode extension | tee "$out/train_ext.log"
python experiment.py --out "$out/fast" --workers "$n" --mode all --fast | tee "$out/train_fast.log"
python summarize.py "$out" | tee "$out/summary.log"
python tie_control.py "$out" | tee "$out/ties.log"
python knee_control.py "$out" | tee "$out/knee.log"
python no_knee.py "$out" | tee "$out/no_knee.log"
python canonical.py "$out" "$n" | tee "$out/canonical.log"
python export.py "$out" | tee "$out/export.log"
python verify.py "$out" | tee "$out/verify.log"
