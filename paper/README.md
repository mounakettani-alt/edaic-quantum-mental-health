# Generated figures and tables

Everything here is written by the analysis scripts (main README, Section 3). The manuscript source is not distributed.

## `article/`: exactly as used in the submitted article

| File | Content | Written by |
|---|---|---|
| `Fig1.pdf`–`Fig4.pdf` | Figures 1–4 (journal file names) | `src/article_figures_tables.py` |
| `tab1.tex`–`tab3.tex` | Tables 1–3 | `src/article_figures_tables.py` |
| `tab4.tex`, `equivalence.csv`, `equivalence_summary.json` | Table 4, equivalence tests | `src/equivalence_tests.py` |
| `tab5.tex` | Table 5, pre-registered follow-up | `src/deep_vqc_article_table.py` |

## `analysis/`: all other outputs (supplementary; not in the article)

| Prefix | Content |
|---|---|
| `fig_circuit_a.pdf`–`fig_circuit_h.pdf`, `fig_circuit_qnn.pdf`, `fig_circuit_qcnn.pdf`, `fig_circuit_dqc.pdf` | circuit diagrams |
| `fig_circuit_study_*`, `tab_circuit_study_*` | circuit-design study |
| `fig_quantum_kernel_*`, `tab_quantum_kernel_*` | quantum-kernel benchmark |
| `fig_qnn_hybrid_*`, `tab_qnn_hybrid_*` | QNN, QCNN and hybrid benchmark |
| `fig_learning_curve.pdf`, `tab_learning_curve*.tex` | DASS-42 learning curve |
| `fig_qubit_scaling.pdf` | simulation cost vs number of qubits |
| `fig_classical_*` | classical companion analysis |

Running `run_all.sh` also writes `fig_circuit_study_geometry.pdf`, `tab_circuit_study_diagnostics.tex` and
`tab_qnn_hybrid_heldout.tex`, exploratory statistics that the article does not use.
