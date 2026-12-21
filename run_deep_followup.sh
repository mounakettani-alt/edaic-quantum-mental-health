#!/usr/bin/env bash
# Pre-registered follow-up (PREREGISTRATION_deep_vqc.md): tuned deep VQC, deep ZZ kernels and the optimizer ablation.
#   bash run_deep_followup.sh /path/to/detailed_lables.csv [workers]
# Needs the licensed E-DAIC label file and the DASS-42 data (downloaded if missing). Resumable: rerunning skips finished
# tasks (results_edaic/deep_tasks/*.json). 104 tasks; several CPU-hours in total, wall time scales with workers.
set -euo pipefail
cd "$(dirname "$0")"
export EDAIC_DATA="${1:-data/detailed_lables.csv}"
WORKERS="${2:-4}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
CFG=config/config_edaic.json
OUT="${EDAIC_OUT:-results_edaic}"
[ -f "$EDAIC_DATA" ] || { echo "E-DAIC label file not found: $EDAIC_DATA (see README Section 1)"; exit 1; }
mkdir -p "$OUT/deep"
[ -f data/dass/data.csv ] || bash scripts/download_dass42.sh
python src/dass_data.py > /dev/null

echo "[1/5] Self-test: circuits vs Qiskit ZZFeatureMap / Statevector, gradients vs finite differences"
python src/deep_vqc.py --selftest | tee "$OUT/deep/selftest.json"
grep -q '"PASS": true' "$OUT/deep/selftest.json" || { echo "self-test failed"; exit 1; }

echo "[2/5] Deep VQC / deep kernel / optimizer tasks (104; resumable)"
stuck=0
while true; do
  python src/deep_vqc.py --config "$CFG" --budget 3600 --workers "$WORKERS" | tee -a "$OUT/deep_vqc.log"
  last=$(tail -n 1 "$OUT/deep_vqc.log")
  echo "$last" | grep -q "remaining 0 of" && break
  if echo "$last" | grep -qE "^finished 0[ ;]"; then stuck=$((stuck + 1)); else stuck=0; fi
  if [ "$stuck" -ge 2 ]; then echo "  STOPPED: no task finished in two passes; the FAILED lines above show the error."; exit 1; fi
  echo "  ...resuming"
done

echo "[3/5] Gradient-variance (barren-plateau) diagnostic"
[ -f "$OUT/deep/gradient_variance.csv" ] || python src/deep_vqc.py --config "$CFG" --diag

echo "[4/5] Statistics: corrected t-tests, Holm, equivalence, optimizer ablation"
python src/deep_vqc_aggregate.py --config "$CFG"

echo "[5/5] Table 5 of the article and check of every printed follow-up number"
python src/deep_vqc_article_table.py "$OUT" paper/article/tab5.tex
python src/verify_deep_claims.py "$OUT" || echo "  NOTE: some printed follow-up numbers differ in this rerun; continuing."
