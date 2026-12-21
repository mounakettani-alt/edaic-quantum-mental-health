# Quantum machine learning for cross-disorder prediction of depression, PTSD and anxiety: reproduction code

Code for the article *"Quantum machine learning for cross-disorder prediction of depression, PTSD and anxiety: a leakage-controlled benchmark against tuned classical models"* (M. Kettani, F. Abbou, F. Abdi; submitted to the *Journal of Healthcare Informatics Research*).

All quantum circuits are simulated exactly (statevectors) with Qiskit 1.2.4 on a CPU. No IBM account, API token or quantum hardware is needed.

- **Licence:** MIT for the code (see `LICENSE`).
- **Data:** the E-DAIC data stay under the USC ICT End User License Agreement and are **not** part of this repository. DASS-42 is open data and is downloaded by a script.
- **No participant-level data** are committed: `data/` and `results*/` are git-ignored, and the reference results contain aggregate statistics only.

## Quick start

```bash
git clone https://github.com/<your-github-username>/edaic-quantum-mental-health.git
cd edaic-quantum-mental-health
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the licensed E-DAIC label file at data/detailed_lables.csv (Section 1); DASS-42 is downloaded automatically
bash run_all.sh data/detailed_lables.csv 4     # 4 = parallel worker processes; long, see Section 6
python src/verify_quantum_results.py results_edaic     # compare the rerun with the paper: EXACT / SIMILAR / FAIL per value
python src/verify_article_claims.py         # every number in the manuscript vs the frozen reference (no data needed)
python src/article_figures_tables.py               # the article's figures and Tables 1-3 from the frozen reference (no data needed)
python src/equivalence_tests.py                # Table 4: equivalence tests from the frozen reference (no data needed)
```

The notebook `reproduce_paper.ipynb` contains the same pipeline cell by cell, together with byte-identical copies of all modules in `src/`. With `RUN_FULL = False` (the default) it only runs the verification steps.

## 1. Data (not included)

**E-DAIC.** E-DAIC is distributed by USC ICT under a signed End User License Agreement (https://dcapswoz.ict.usc.edu/). The analysis needs one file, `detailed_lables.csv` (275 participants; the file name is spelled as distributed). It contains `Participant`, the eight `PHQ8_*` items, `Depression_severity`, the seventeen `PCL-C_*` items, `PTSD_severity`, `gender`, `age`, `Depression_label`, `PTSD_label` and `split`. Place it at `data/detailed_lables.csv` or pass its path to `run_all.sh`. Column names are set in `config/config_edaic.json`.

**DASS-42.** `bash scripts/download_dass42.sh` downloads `DASS_data_21.02.19.zip` from the Open-Source Psychometrics Project and checks the SHA-256 of the archive and of `data.csv`. `src/dass_data.py` applies the pre-specified filters (none of the fake vocabulary words VCL6/9/12 endorsed, age 18–80, gender 1/2, all 42 items answered, `uniquenetworklocation == 1`; 39,775 → 21,881 respondents) and draws the primary subsample of n = 400 (RandomState 42). It writes the row indices of that subsample and of the joint-severity-balanced sensitivity sample to `data/dass/` (local only; no data are distributed) and checks them against the SHA-256 fingerprints of the paper's samples, printing "identical to the paper's sample" for each.

## 2. Environment

The paper's results were produced with Python 3.10.12, NumPy 1.26.4, SciPy 1.14.1, scikit-learn 1.5.2, imbalanced-learn 0.12.4, Qiskit 1.2.4 and qiskit-machine-learning 0.8.2 (pinned in `requirements.txt`). Other scikit-learn versions can change tie-breaking in the hyperparameter search and therefore the selected models.

On Windows, run the pipeline from Git Bash (or MSYS2/WSL); `run_all.sh` sets `PYTHONUTF8=1` so that result files containing symbols such as the minus sign (U+2212) are written in UTF-8 rather than the cp1252 code page. When running single scripts by hand on Windows, set it yourself (`export PYTHONUTF8=1` in Git Bash, `set PYTHONUTF8=1` in Command Prompt).

Keep BLAS single-threaded (`run_all.sh` sets `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`). This keeps results deterministic and timings comparable; with many visible cores but a small CPU quota, multithreaded BLAS can also stall.

## 3. Where each result in the paper comes from

Output paths are relative to `results_edaic/` unless they start with `paper/`. Section numbers refer to the submitted manuscript.

| Paper element | Produced by | Output |
|---|---|---|
| Sect. 2.1: sample size, prevalence (66/275, 87/275), DSM-IV rule reproduces the PTSD label (κ = 1.00) | `data_checks.py` | `data_checks.json` |
| Sect. 2.1: DASS-42 filters (21,881 respondents), n = 400 subsample, prevalences | `dass_data.py` | printed counts; SHA-256 check of both samples |
| Sect. 2.3: leakage-prone vs leakage-free depression F1 (0.890–0.959 vs 0.746–0.801) | `experiment_engine.py` (tasks `orig__*`, `inner__*__H__*`), `classical_aggregate.py` — **classical companion pipeline** (Section 7: LR, random forest, SVM, MLP with RFECV) | `classical_leakage_prone_pipeline.csv`, `classical_heldout_inner_cv_f1.json` |
| Sect. 2.4: simulator agreement with Qiskit and adjoint-gradient check | `statevector_simulator.py` (self-test) | `qnn_sim_selftest.json`, `qdl/simulator_selftest.json` |
| Table 1, Fig. 2 (circuit-design study, 0/80 comparisons) | `circuit_study.py` → `circuit_study_aggregate.py` → `circuit_study_figures.py` | `circuit/cv_summary.csv`, `circuit/cv_paired.csv`, `paper/analysis/tab_circuit_study_cv.tex`, `paper/analysis/fig_circuit_study_advantage.pdf` |
| Sect. 3.1: circuit identities (to 1e-10), kernel concentration, geometric difference g at b = 0.1, mean F1 of entangling vs non-entangling kernels, factor contrasts, held-out F1 | `circuit_study_aggregate.py` | `circuit/circuit_summary.json`, `circuit/diagnostics.csv`, `circuit/factor_contrasts.csv`, `circuit/selected_params.csv`, `circuit/heldout_mcnemar.csv` |
| Fig. 1 (ZZFeatureMap circuit) | `circuit_diagrams.py` | `paper/analysis/fig_circuit_e.pdf` |
| Table 2, Fig. 3 (benchmark, 0/108 comparisons) | `quantum_kernel_engine.py` (QSVC-ZZ, QSVC-Z, VQC and the matched LR/SVM-RBF/MLP on E-DAIC) and `qnn_hybrid_benchmark.py` (QNN-RU, QCNN, HYB-DQC, CL-TWIN, HYB-KER, LR-full, MLP-full; all DASS-42 models) → `qnn_hybrid_aggregate.py` → `qnn_hybrid_figures.py` | `qdl/cv_summary.csv`, `qdl/paired.csv`, `qdl/qdl_summary.json`, `paper/analysis/tab_qnn_hybrid_cv.tex`, `paper/analysis/fig_qnn_hybrid_forest.pdf` |
| Table 3 (feature reduction and qubit count: QSVC-ZZ vs SVM-RBF, LR, MLP at k = 4, 6, 8; ZZ-kernel concentration) | `quantum_kernel_engine.py` → `quantum_kernel_aggregate.py` | `quantum/` summaries (`cv/…/k4`, `k6`, `k8` and `kernel/…` entries of `reference_results/quantum_reference_values.json`) |
| Sect. 3.2: joint-severity-balanced DASS-42 sensitivity sample (0/52) | `qnn_hybrid_benchmark.py` (targets `dassbal_*`), `dass_balanced_sensitivity.py` | `qdl/sensitivity_balanced.csv`, `qdl/sensitivity_paired.csv`, `qdl/sensitivity_summary.json` |
| Fig. 4, Sect. 3.3 (learning curve, 6 and 7 of 414 comparisons; re-tuned cells; fit times) | `learning_curve.py`, `learning_curve_retuning_check.py` → `learning_curve_aggregate.py` | `qdl_lc/lc_summary.csv`, `qdl_lc/lc_paired.csv`, `qdl_lc/lc_tuned_check.csv`, `qdl_lc/lc_time_slopes.csv`, `paper/analysis/fig_learning_curve.pdf` |
| Sect. 3.3: Nyström quantum kernels (m = 2,000), agreement with exact kernels, matched family (8 of 72 favourable, 12 unfavourable) | `learning_curve_nystrom.py` → `learning_curve_aggregate.py`, `learning_curve_table.py` | `qdl_lc/lc_nystrom_*.csv`, `paper/analysis/tab_learning_curve_nystrom.tex` |
| Sect. 4.3: finite-shot emulation (F1 .733 exact → .675 at 128 shots) | `shot_noise_analysis.py` | `quantum/shot_noise_summary.csv`, `quantum/sampler_check.json` |
| Table 4 and Sect. 3.4 (equivalence tests, TOST within ±0.05 and ±0.02) | `equivalence_tests.py` | `paper/article/tab4.tex`, `paper/article/equivalence.csv`, `paper/article/equivalence_summary.json` |
| Table 5 (overview of all design choices) and Sect. 4.2 (why no advantage) | compiled from the rows above | no new computation |
| Figs. 1–4 and Tables 1–3 exactly as printed in the article | `article_figures_tables.py` (reads `quantum_reference_values.json`, or the `quantum_values.json` of a rerun) | `paper/article/Fig1.pdf`–`Fig4.pdf`, `paper/article/tab1.tex`–`tab3.tex` |
| Every number printed in the manuscript | `verify_article_claims.py` | `article_claims_report.md` (250 checks on the reference results: 250 PASS) |

`reference_results/quantum_reference_values.json` holds the 5,438 values from the run reported in the paper (5,197 graded, 241 timing values reported as INFO).

## 4. Reproduce everything

```bash
bash run_all.sh /path/to/detailed_lables.csv 4
```

`run_all.sh` runs eleven resumable steps; outputs go to `results_edaic/` (override with `EDAIC_OUT=...`), generated figures and LaTeX tables to `paper/`, and PNG previews to `outputs/`.

- Steps 1–6: data checks and the classical companion analysis (Section 7). Step 2 provides the leakage comparison quoted in Sect. 2.3.
- Steps 7–8: matched classical-vs-quantum kernel benchmark on E-DAIC (QSVC-ZZ, QSVC-Z, VQC, LR, SVM-RBF, MLP), shot-noise emulation.
- Step 9: circuit-design study (10 quantum kernels vs SVM-RBF and LR).
- Step 10: quantum neural network / hybrid benchmark on E-DAIC and DASS-42, sensitivity sample, learning curve and Nyström kernels.
- Step 11: verification.

Every engine is resumable: interrupting and rerunning skips finished tasks (one JSON per task).

## 5. Verification

```bash
python src/verify_quantum_results.py results_edaic
```

compares a rerun with `reference_results/quantum_reference_values.json` and grades every value:

- **EXACT**: equal at the printed precision (3 decimals; integers exactly);
- **SIMILAR**: within a tolerance band (held-out metrics ±0.05 and confusion counts ±2 on n = 55; CV means and SDs ±0.02; kernel statistics ±0.01; shot-noise means ±0.03; p-values on the same side of .05), which is expected when CPUs, BLAS builds or library versions differ;
- **FAIL**: outside the band. The script exits with status 1 if any value fails.

Timing values are reported as INFO only. The analytic identities of the circuit study (invariance to a CNOT ladder after the data, closed-form angle kernel, K ≡ 1 without Hadamards, reduced density matrices vs `qiskit.quantum_info.partial_trace`) must hold to 1e-10.

`src/verify_article_claims.py` recomputes every number printed in the manuscript (table cells, counts, ranges, Holm-adjusted p-values, confidence-interval half-widths, fit times) from the reference file, or from the `quantum_values.json` that `verify_quantum_results.py` writes for a rerun, and compares it with the printed value at the paper's precision (250 checks; every number printed in the manuscript is covered).

`src/verify_classical_results.py` does the same for the classical companion analysis (284 checks). `src/verify_learning_curve_claims.py` and `src/audit_manuscript_numbers.py` compare result files with the manuscript prose; the manuscript source is not distributed here, so they print a notice and skip.

Without the licensed E-DAIC file, a clone can still run the manuscript-claims check (`python src/verify_article_claims.py`), the DASS-42 download and filtering (`bash scripts/download_dass42.sh && python src/dass_data.py`, which confirms both samples against the paper's fingerprints), the simulator self-test against Qiskit (`python src/statevector_simulator.py`) and the smoke test (Section 8), but not the full pipeline (Section 10).

## 6. Determinism and compute

All randomness is seeded: split 42; CV 2026 + repeat index; SMOTE 7; model initialisation, COBYLA initial point and Nyström reference samples 13; inner hyperparameter search 99; bootstrap and shot noise `RandomState(0)`. With the pinned versions, rerunning a task on the same machine reproduced predictions, scores and selected hyperparameters bit for bit. On other CPUs, floating-point differences can occasionally flip a tie in model selection, which is why `verify_quantum_results.py` has a SIMILAR band.

Indicative run times on one AMD EPYC 9R14 core: about 170 s per E-DAIC and 240 s per DASS-42 task in step 10, 200–260 s per circuit-study task, 25–100 s per kernel/VQC task. The learning curve and Nyström steps need about 1.1–1.3 GB of memory per worker (use at most 2 workers with 4 GB).

## 7. Analyses in this repository that are not reported in the paper

- **Classical companion analysis** (steps 1–6; `experiment_engine.py`, `classical_aggregate.py`, `classical_timing.py`, `classical_paper_figures.py`), published as Kettani, Samine and Abbou, *Cross-disorder prediction of depression and PTSD using machine learning: a comparative study with statistical robustness analysis*, Proc. CAISN 2026 (accepted, in press): LR, random forest, SVM and MLP with RFECV feature selection, a held-out split, a factorial leakage ablation, repeated 5×5 CV, label-definition sensitivity and training times. Only its leakage comparison is quoted in the paper (Sect. 2.3). Feature definitions: depression target = PCL-C items, age, gender, DSM-IV cluster sums (B 1–5, C-avoidance 6–7, C-numbing 8–12, D 13–17), numbing/arousal ratio, item variance and total (26 candidates); PTSD target = PHQ-8 items, age, gender, five cluster sums, cognitive/somatic ratio and item variance (17 candidates). In its repeated CV, RFECV is fitted on each outer training fold but not refitted inside each inner fold. The quantum benchmark does **not** use RFECV: its input is SMOTE → standardisation → PCA(6) → min–max to [0, π], refitted inside every inner and outer fold.
- **Qubit count:** the matched kernel benchmark (`quantum_kernel_engine.py`) was also run with k = 4 and k = 8 PCA components/qubits; the paper reports k = 6.
- **Shot noise** at 1,024 and 8,192 shots, and a resource-scaling study of the QNN circuits (`qubit_scaling.py`).
- **Supplementary statistics written to `results_edaic/` but not used in the paper:** the bandwidth selected in each inner-CV fold and the kernel diagnostics at those bandwidths (`circuit/selected_params.csv`, `circuit/diagnostics.csv`), the Spearman association between g and ΔF1, exact McNemar tests on the held-out predictions (`*/heldout_mcnemar.csv`), Friedman ranks with Nemenyi critical differences (`qdl/friedman.csv`), and the Nyström comparisons against every classical model. `run_all.sh` also regenerates the corresponding extra figure and tables (`fig_circuit_study_geometry.pdf`, `tab_circuit_study_diagnostics.tex`, `tab_qnn_hybrid_heldout.tex`), which are not part of the article and are not shipped in `paper/`.

## 8. Smoke test without the licensed data

```bash
python src/classical_pipeline_analysis.py --config config/config_synthetic_smoke.json --synthetic --quick
```

This runs the earlier single-script version on synthetic data. Its outputs are meaningless and only show that the code runs. Its helper functions (features, labels, Wilson intervals, exact McNemar, corrected t-test) are imported by the main pipeline.

## 9. Layout

```
run_all.sh                          one-command reproduction of the article (11 resumable steps)
run_deep_followup.sh                pre-registered follow-up: deep circuits and optimizers (Section 11)
reproduce_paper.ipynb               the same pipeline as a notebook (module sources embedded)
PREREGISTRATION_deep_vqc.md         pre-registration of the follow-up
config/config_edaic.json            E-DAIC columns, seeds and CV sizes used for the paper
config/config_edaic_template.json   template for other E-DAIC column names (classical pipeline)
config/config_synthetic_smoke.json  synthetic-data smoke test (Section 8)
scripts/download_dass42.sh          DASS-42 download with SHA-256 checks

Data and shared code
  src/data_checks.py                 E-DAIC label checks
  src/dass_data.py                   DASS-42 filters, targets and subsamples
  src/experiment_engine.py           configuration, seeds, folds and classical tasks (used by every engine)
  src/statevector_simulator.py       batched statevector simulator with adjoint gradients (+ Qiskit self-test)
Quantum kernels and VQC (RQ1)
  src/quantum_kernel_engine.py       matched kernel benchmark (QSVC-ZZ, QSVC-Z, VQC vs LR, SVM-RBF, MLP)
  src/quantum_kernel_aggregate.py, quantum_kernel_figures.py, shot_noise_analysis.py
  src/circuit_study.py               circuit-design study (10 quantum kernels)
  src/circuit_study_aggregate.py, circuit_study_figures.py, circuit_diagrams.py
Trainable quantum and hybrid models (RQ2)
  src/qnn_hybrid_benchmark.py        QNN-RU, QCNN, HYB-DQC, CL-TWIN, HYB-KER, LR-full, MLP-full
  src/qnn_hybrid_aggregate.py, qnn_hybrid_figures.py, qnn_hybrid_circuit_diagrams.py
  src/qubit_scaling.py, dass_balanced_sensitivity.py
Learning curve (RQ3)
  src/learning_curve.py, learning_curve_retuning_check.py, learning_curve_nystrom.py
  src/learning_curve_aggregate.py, learning_curve_table.py, verify_learning_curve_claims.py
Article figures, tables and checks
  src/article_figures_tables.py      Figs. 1-4 and Tables 1-3 from the results file
  src/equivalence_tests.py           Table 4: equivalence tests (TOST)
  src/deep_vqc_article_table.py      Table 5: pre-registered follow-up
  src/verify_article_claims.py       every number printed in the article (250 checks)
  src/verify_deep_claims.py          every number of the follow-up section (81 checks)
  src/verify_quantum_results.py      rerun-vs-paper comparison of the quantum results
Pre-registered follow-up
  src/deep_vqc.py, deep_vqc_aggregate.py
Classical companion analysis
  src/classical_pipeline_analysis.py, classical_aggregate.py, classical_paper_figures.py, classical_leakage_figure.py,
  src/classical_timing.py, classical_timing_table.py, verify_classical_results.py, audit_manuscript_numbers.py
reference_results/                  results of the run reported in the paper (aggregate values; no participant data)
reference_results/deep_followup_dass/   follow-up results on DASS-42 (open data), with the pre-registration record
paper/article/                      Figs. 1-4 and Tables 1-5 exactly as used in the article
paper/analysis/                     all other generated figures and tables (see paper/README.md)
```

## 10. Known limitations of the code

- Without the E-DAIC file the engines start in DASS-42-only mode (E-DAIC tasks then fail); `run_all.sh` and `run_deep_followup.sh` still expect the file. For the DASS-42 part of the follow-up alone: `python src/deep_vqc.py --only deep__dass --workers 2`.
- Learning-curve hyperparameters beyond n = 400 are fixed at each model's modal selection at n = 400; only favourable significant cells are re-tuned (see the paper, Sect. 2.4 and Limitations).

## 11. Pre-registered follow-up: tuned deep VQC, deep ZZ kernels and optimizers

The article's VQC was untuned (COBYLA, 80 iterations). `PREREGISTRATION_deep_vqc.md` fixes, before any result is
computed, a follow-up that gives the quantum side its best chance:

- **VQC-T**: ZZ feature map + 1–6 trainable layers with linear, circular or all-to-all CNOT entanglement, trained with
  Adam from a small-angle initialisation; depth, entanglement and input scaling tuned by the article's inner CV.
- **QSVC-DEEP**: ZZ fidelity kernels with 1–4 repetitions and linear, circular or all-to-all entanglement (192 settings).
- **Optimizer ablation**: the selected VQC-T retrained with Adam, SGD with momentum, L-BFGS-B, COBYLA (1,000 evaluations)
  and SPSA (Qiskit defaults with calibration and blocking).
- **Barren-plateau diagnostic**: gradient variance over 50 initialisations for 1–12 layers.

Same folds, inputs, tuning protocol, matched classical references (LR, SVM-RBF, MLP) and statistics as the article
(corrected t-tests, Holm, equivalence within ±0.05). The circuits are written in the repository's simulator and checked
against Qiskit (`python src/deep_vqc.py --selftest`: states, kernels and trained circuits agree to 1e-14; gradients
match finite differences).

```bash
bash run_deep_followup.sh /path/to/detailed_lables.csv 4     # 104 resumable tasks, about 16 CPU-hours
```

Results go to `results_edaic/deep/` (`summary.json`, `paired.csv`, `cv_summary.csv`, `selected_params.csv`,
`optimizers.csv`, `optimizers_paired.csv`, `gradient_variance.csv`, `heldout.csv`). The DASS-42 results are reported in the article (Sect. 3.5); the E-DAIC half has not been run.

The article reports this follow-up for DASS-42 in Sect. 3.5 and Table 5 (`src/deep_vqc_article_table.py` writes the table;
`src/verify_deep_claims.py` recomputes the 81 numbers printed in that section from the result files: 81 PASS).

The DASS-42 half was run on the real data (archive SHA-256 verified; the paper's 21,881-respondent pool and both n = 400
samples reproduced exactly) and its results (aggregate files and a fold-level summary; no respondent-level data) are in `reference_results/deep_followup_dass/`, with
`preregistration_record.json` (SHA-256 of the pre-registration, code and data, recorded before the run). The matched LR,
SVM-RBF and MLP reproduced the article's DASS-42 values in Table 2 to three decimals. The E-DAIC half needs the licensed file.

## Citation

If you use this code, please cite the article and this software (see `CITATION.cff`); for the classical analysis, also cite the CAISN 2026 companion paper (Section 7). Please also cite the data sources: Gratch et al., *The Distress Analysis Interview Corpus of human and computer interviews*, LREC 2014, pp. 3123–3128; Ringeval et al., *AVEC 2019 Workshop and Challenge*, Proc. AVEC '19, ACM, pp. 3–12, doi:10.1145/3347320.3357688; Lovibond & Lovibond (1995), *Behav. Res. Ther.* 33(3), 335–343, for the DASS-42; and the Open-Source Psychometrics Project for the DASS-42 responses.
