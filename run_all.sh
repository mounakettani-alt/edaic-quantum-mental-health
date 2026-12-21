#!/usr/bin/env bash
# Reproduce every number, table and figure of the article (and of the classical companion analysis) from the licensed E-DAIC label file.
#   bash run_all.sh /path/to/detailed_lables.csv [workers]
# Resumable: rerunning skips finished tasks (results_edaic/tasks/*.json). Total CPU time is a few hours
# single-core (RFECV with 100 trees and step 1 is refitted in every training fold); wall time scales with workers.
set -euo pipefail
cd "$(dirname "$0")"
export EDAIC_DATA="${1:-data/detailed_lables.csv}"
WORKERS="${2:-4}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1    # single-threaded BLAS: deterministic and comparable timings
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8                           # UTF-8 files and console on Windows (default code page cp1252 cannot write e.g. the minus sign U+2212)
CFG=config/config_edaic.json
OUT="${EDAIC_OUT:-results_edaic}"
[ -f "$EDAIC_DATA" ] || { echo "E-DAIC label file not found: $EDAIC_DATA"; echo "Request it from USC ICT (https://dcapswoz.ict.usc.edu/) and see README Section 1. All steps, including the DASS-42 ones, need it (README Section 10)."; exit 1; }
mkdir -p "$OUT/tasks" outputs outputs/circuits paper/analysis paper/article   # PNG previews and generated figures/tables

# Resume a resumable engine until all its tasks are done; stop (instead of looping forever) if two
# consecutive passes finish no task, which means some task fails every time (see the FAILED lines).
resume_loop() {
  local name="$1"; shift; local stuck=0 last
  while true; do
    "$@" | tee -a "$OUT/$name.log"
    last=$(tail -n 1 "$OUT/$name.log")
    echo "$last" | grep -q "remaining 0 of" && break
    if echo "$last" | grep -qE "^finished 0[ ;]"; then stuck=$((stuck + 1)); else stuck=0; fi
    if [ "$stuck" -ge 2 ]; then echo "  STOPPED: no task finished in two passes; the FAILED lines above show the error."; exit 1; fi
    echo "  ...resuming"
  done
}

echo "[1/11] Data checks (paper Sect. 2.1: prevalence, DSM-IV rule; companion label checks)"
python src/data_checks.py "$CFG" > "$OUT/data_checks.log"

echo "[2/11] Classical companion engine (held-out, leakage-prone 'original' pipeline used in paper Sect. 2.3, factorial, repeated CV)"
# 340 tasks. The engine stops after --budget seconds; loop until nothing is left.
resume_loop engine python src/experiment_engine.py --config "$CFG" --budget 3600 --workers "$WORKERS"

echo "[3/11] Aggregate companion tables"
python src/classical_aggregate.py "$CFG"

echo "[4/11] Companion training-time benchmark (run on an otherwise idle machine)"
for t in corpus_dep corpus_ptsd; do   # each timing file is skipped if it already exists (rerun: delete $OUT/timing/)
  [ -f "$OUT/timing/${t}_rfecv.json" ] || python src/classical_timing.py --config "$CFG" --target "$t" --part rfecv  > /dev/null
  [ -f "$OUT/timing/${t}_final.json" ] || python src/classical_timing.py --config "$CFG" --target "$t" --part final  > /dev/null
  for m in LR RF SVM MLP; do
    [ -f "$OUT/timing/${t}_search_${m}.json" ] || python src/classical_timing.py --config "$CFG" --target "$t" --part search --models "$m" > /dev/null
  done
done
python src/classical_timing_table.py

echo "[5/11] Companion figures (paper/fig_*.pdf) and extra numbers"
python src/classical_paper_figures.py
python src/classical_leakage_figure.py

echo "[6/11] Verify the companion analysis against its reference values"
python src/verify_classical_results.py "$OUT" || echo "  NOTE: some companion values differ from the reference (see $OUT/classical_verification_report.md); continuing."

echo "[7/11] Classical-vs-quantum benchmark with Qiskit (208 tasks, exact statevector; see README for measured run times)"
resume_loop quantum_engine python src/quantum_kernel_engine.py --config "$CFG" --budget 3600 --workers "$WORKERS"

echo "[8/11] Quantum aggregation, shot-noise analysis, figures and LaTeX tables"
python src/quantum_kernel_aggregate.py --config "$CFG"
[ -f "$OUT/quantum/shot_noise_summary.csv" ] || python src/shot_noise_analysis.py --config "$CFG"   # skipped if already done (rerun: delete the file)
python src/quantum_kernel_figures.py --config "$CFG" --paper paper/analysis --png outputs

echo "[9/11] Circuit-design study (10 quantum kernels x encoding/entanglement/interference + SVM-RBF/LR; 52 tasks)"
# (No PYTHONPATH needed: each script imports its sibling modules from src/ itself. A ":src" entry is an
#  invalid path on Windows, where Python separates PYTHONPATH entries with ";", and broke package-metadata scans.)
resume_loop circuit_study python src/circuit_study.py --config "$CFG" --budget 3600 --workers "$WORKERS"
python src/circuit_study_aggregate.py --config "$CFG"
python src/circuit_diagrams.py --paper paper/analysis --png outputs/circuits
python src/circuit_study_figures.py --config "$CFG" --paper paper/analysis --png outputs

echo "[10/11] QML / QDL / hybrid benchmark on E-DAIC + external DASS-42 (156 tasks incl. 52 for the balanced sensitivity sample; needs data/dass/data.csv)"
python src/statevector_simulator.py > "$OUT/qnn_sim_selftest.json"
[ -f data/dass/data.csv ] || bash scripts/download_dass42.sh
python src/dass_data.py
resume_loop qdl_benchmark python src/qnn_hybrid_benchmark.py --config "$CFG" --budget 3600 --workers "$WORKERS"
python src/qubit_scaling.py
python src/qnn_hybrid_aggregate.py --config "$CFG"
PAPER_DIR=paper/analysis OUT_PNG=outputs python src/qnn_hybrid_circuit_diagrams.py
python src/dass_balanced_sensitivity.py
python src/learning_curve.py --workers "$WORKERS" --budget 40000   # DASS-42 learning curve (n = 1,000 / 2,000 / 5,000 / 21,881)
python src/learning_curve_retuning_check.py --workers 2 --budget 40000   # re-tuned robustness check of the quantum-favouring LC cells (25 tasks; ~1.1 GB per worker)
python src/learning_curve_nystrom.py --workers 2                        # quantum kernels with m = 2,000 Nystrom reference samples, n = 5,000 and 21,881 (30 tasks)
PAPER_DIR=paper/analysis OUT_PNG=outputs python src/learning_curve_aggregate.py
PAPER_DIR=paper/analysis python src/learning_curve_table.py               # tab_learning_curve.tex and tab_learning_curve_nystrom.tex
PAPER_DIR=paper/analysis OUT_PNG=outputs python src/qnn_hybrid_figures.py

echo "[11/11] Verify the quantum, circuit-study, QNN/hybrid and learning-curve numbers of the paper (EXACT / SIMILAR / FAIL)"
python src/verify_quantum_results.py "$OUT" || echo "  NOTE: some values are outside the SIMILAR band (see the report above); continuing."
python src/verify_article_claims.py "$OUT/quantum_values.json" "$OUT/data_checks.json" || echo "  NOTE: some printed numbers differ in this rerun (see $OUT/article_claims_report.md); continuing."   # every number printed in the manuscript
python src/article_figures_tables.py "$OUT/quantum_values.json" paper/article   # the article's Figs. 1-4 and Tables 1-3 from this rerun
python src/equivalence_tests.py "$OUT/quantum_values.json" paper/article   # Table 4: equivalence tests (TOST) from this rerun
python src/verify_learning_curve_claims.py paper/analysis "$OUT"            # text-matching claim check (skipped: manuscript source not distributed)
python src/audit_manuscript_numbers.py                         # prose traceability screen (skipped: manuscript source not distributed)
