# Manuscript claims vs reference_results/quantum_reference_values.json

250 PASS, 0 FAIL

| Section | Claim | Recomputed | Paper | |
|---|---|---|---|---|
| 2.1 | N | 275 | 275 | PASS |
| 2.1 | depression positives | 66 | 66 | PASS |
| 2.1 | PTSD positives | 87 | 87 | PASS |
| 2.1 | DSM-IV rule kappa | 1.0 | 1.0 | PASS |
| 2.1 | DASS filtered n | 21881 | 21881 | PASS |
| 2.1 | prevalence Depression (DASS-42) | 0.655 | 0.655 | PASS |
| 2.1 | prevalence Anxiety (DASS-42) | 0.63 | 0.63 | PASS |
| Table 1 | angle depression F1 | 0.7196 | 0.72 | PASS |
| Table 1 | angle PTSD F1 | 0.7475 | 0.748 | PASS |
| Table 1 | angle_cx_after depression F1 | 0.7196 | 0.72 | PASS |
| Table 1 | angle_cx_after PTSD F1 | 0.7475 | 0.748 | PASS |
| Table 1 | reupload_lin depression F1 | 0.7232 | 0.723 | PASS |
| Table 1 | reupload_lin PTSD F1 | 0.758 | 0.758 | PASS |
| Table 1 | z2 depression F1 | 0.7126 | 0.713 | PASS |
| Table 1 | z2 PTSD F1 | 0.7752 | 0.775 | PASS |
| Table 1 | zz_lin2 depression F1 | 0.6953 | 0.695 | PASS |
| Table 1 | zz_lin2 PTSD F1 | 0.7295 | 0.73 | PASS |
| Table 1 | zz_circ2 depression F1 | 0.7017 | 0.702 | PASS |
| Table 1 | zz_circ2 PTSD F1 | 0.7392 | 0.739 | PASS |
| Table 1 | zz_full1 depression F1 | 0.6978 | 0.698 | PASS |
| Table 1 | zz_full1 PTSD F1 | 0.7573 | 0.757 | PASS |
| Table 1 | zz_full2 depression F1 | 0.7061 | 0.706 | PASS |
| Table 1 | zz_full2 PTSD F1 | 0.7597 | 0.76 | PASS |
| Table 1 | amp3 depression F1 | 0.7214 | 0.721 | PASS |
| Table 1 | amp3 PTSD F1 | 0.756 | 0.756 | PASS |
| Table 1 | pqk_zz_full2 depression F1 | 0.6917 | 0.692 | PASS |
| Table 1 | pqk_zz_full2 PTSD F1 | 0.7411 | 0.741 | PASS |
| Table 1 | SVM-RBF depression F1 | 0.7071 | 0.707 | PASS |
| Table 1 | SVM-RBF PTSD F1 | 0.759 | 0.759 | PASS |
| Table 1 | LR depression F1 | 0.7262 | 0.726 | PASS |
| Table 1 | LR PTSD F1 | 0.771 | 0.771 | PASS |
| 3.1 | circuit comparisons | 80 | 80 | PASS |
| 3.1 | circuit advantages | 0 | 0 | PASS |
| 3.1 | min Holm p | 1.0 | 1.0 | PASS |
| 3.1 | identity checks pass | 8 | 8 | PASS |
| 3.1 | ZZ off-diagonal at b=0.25 (max over 4) | 0.1093 | (0, 0.11) | PASS |
| 3.1 | product kernels off-diagonal at b=0.25 (min) | 0.727 | (0.72, 1) | PASS |
| 3.1 | PTSD ZZ g at b=0.1 (min) | 50.9232 | 51 | PASS |
| 3.1 | PTSD ZZ g at b=0.1 (max) | 120.4612 | 120 | PASS |
| 3.1 | ZZ full r=2 minus ZFeatureMap Depression | -0.0065 | -0.006 | PASS |
| 3.1 | ZZ full r=2 minus ZFeatureMap PTSD | -0.0154 | -0.015 | PASS |
| 3.1 | projected minus fidelity Depression | -0.0145 | -0.014 | PASS |
| 3.1 | projected minus fidelity PTSD | -0.0186 | -0.019 | PASS |
| 3.1 | non-entangling g at b=0.1 (min) | 1.0021 | 1.0 | PASS |
| 3.1 | non-entangling g at b=0.1 (max) | 3.8092 | 3.8 | PASS |
| 3.1 | ZZ g depression at b=0.1 (min) | 2.8391 | 2.8 | PASS |
| 3.1 | ZZ g depression at b=0.1 (max) | 12.9744 | 13.0 | PASS |
| 3.1 | mean F1 entangling ZZ Depression | 0.7002 | 0.7 | PASS |
| 3.1 | mean F1 non-entangling Depression | 0.7179 | 0.718 | PASS |
| 3.1 | mean F1 entangling ZZ PTSD | 0.7464 | 0.746 | PASS |
| 3.1 | mean F1 non-entangling PTSD | 0.7596 | 0.76 | PASS |
| 3.1 | CNOT after data: identical CV F1 | 1 | 1 | PASS |
| 3.1 | CNOT after data: AUC equal to 3 decimals | 1 | 1 | PASS |
| 4.2 | ZZ off-diagonal k=6 b=0.1 | 0.2222 | 0.222 | PASS |
| 4.2 | ZZ off-diagonal k=6 b=1 | 0.0198 | 0.02 | PASS |
| 3.1 | held-out ZZ circular PTSD F1 | 0.8889 | 0.889 | PASS |
| 3.1 | held-out LR PTSD F1 | 0.8571 | 0.857 | PASS |
| Limitations | CI half-width min | 0.0332 | 0.033 | PASS |
| Limitations | CI half-width max | 0.1092 | 0.109 | PASS |
| Table 2 | QNN-RU Depression (E-DAIC) F1_mean | 0.7215 | 0.721 | PASS |
| Table 2 | QNN-RU Depression (E-DAIC) AUC_mean | 0.9229 | 0.923 | PASS |
| Table 2 | QNN-RU PTSD (E-DAIC) F1_mean | 0.7756 | 0.776 | PASS |
| Table 2 | QNN-RU PTSD (E-DAIC) AUC_mean | 0.918 | 0.918 | PASS |
| Table 2 | QNN-RU Depression (DASS-42) F1_mean | 0.8388 | 0.839 | PASS |
| Table 2 | QNN-RU Depression (DASS-42) AUC_mean | 0.8823 | 0.882 | PASS |
| Table 2 | QNN-RU Anxiety (DASS-42) F1_mean | 0.8367 | 0.837 | PASS |
| Table 2 | QNN-RU Anxiety (DASS-42) AUC_mean | 0.8865 | 0.886 | PASS |
| Table 2 | QCNN Depression (E-DAIC) F1_mean | 0.7282 | 0.728 | PASS |
| Table 2 | QCNN Depression (E-DAIC) AUC_mean | 0.9274 | 0.927 | PASS |
| Table 2 | QCNN PTSD (E-DAIC) F1_mean | 0.7764 | 0.776 | PASS |
| Table 2 | QCNN PTSD (E-DAIC) AUC_mean | 0.9248 | 0.925 | PASS |
| Table 2 | QCNN Depression (DASS-42) F1_mean | 0.8348 | 0.835 | PASS |
| Table 2 | QCNN Depression (DASS-42) AUC_mean | 0.8886 | 0.889 | PASS |
| Table 2 | QCNN Anxiety (DASS-42) F1_mean | 0.8408 | 0.841 | PASS |
| Table 2 | QCNN Anxiety (DASS-42) AUC_mean | 0.8975 | 0.898 | PASS |
| Table 2 | HYB-DQC Depression (E-DAIC) F1_mean | 0.712 | 0.712 | PASS |
| Table 2 | HYB-DQC Depression (E-DAIC) AUC_mean | 0.9093 | 0.909 | PASS |
| Table 2 | HYB-DQC PTSD (E-DAIC) F1_mean | 0.7935 | 0.794 | PASS |
| Table 2 | HYB-DQC PTSD (E-DAIC) AUC_mean | 0.9278 | 0.928 | PASS |
| Table 2 | HYB-DQC Depression (DASS-42) F1_mean | 0.8321 | 0.832 | PASS |
| Table 2 | HYB-DQC Depression (DASS-42) AUC_mean | 0.8739 | 0.874 | PASS |
| Table 2 | HYB-DQC Anxiety (DASS-42) F1_mean | 0.8346 | 0.835 | PASS |
| Table 2 | HYB-DQC Anxiety (DASS-42) AUC_mean | 0.8857 | 0.886 | PASS |
| Table 2 | HYB-KER Depression (E-DAIC) F1_mean | 0.7133 | 0.713 | PASS |
| Table 2 | HYB-KER Depression (E-DAIC) AUC_mean | 0.917 | 0.917 | PASS |
| Table 2 | HYB-KER PTSD (E-DAIC) F1_mean | 0.7379 | 0.738 | PASS |
| Table 2 | HYB-KER PTSD (E-DAIC) AUC_mean | 0.9121 | 0.912 | PASS |
| Table 2 | HYB-KER Depression (DASS-42) F1_mean | 0.8569 | 0.857 | PASS |
| Table 2 | HYB-KER Depression (DASS-42) AUC_mean | 0.8802 | 0.88 | PASS |
| Table 2 | HYB-KER Anxiety (DASS-42) F1_mean | 0.8412 | 0.841 | PASS |
| Table 2 | HYB-KER Anxiety (DASS-42) AUC_mean | 0.8779 | 0.878 | PASS |
| Table 2 | QSVC-ZZ Depression (E-DAIC) F1_mean | 0.7061 | 0.706 | PASS |
| Table 2 | QSVC-ZZ Depression (E-DAIC) AUC_mean | 0.8882 | 0.888 | PASS |
| Table 2 | QSVC-ZZ PTSD (E-DAIC) F1_mean | 0.7597 | 0.76 | PASS |
| Table 2 | QSVC-ZZ PTSD (E-DAIC) AUC_mean | 0.9054 | 0.905 | PASS |
| Table 2 | QSVC-ZZ Depression (DASS-42) F1_mean | 0.8352 | 0.835 | PASS |
| Table 2 | QSVC-ZZ Depression (DASS-42) AUC_mean | 0.8525 | 0.852 | PASS |
| Table 2 | QSVC-ZZ Anxiety (DASS-42) F1_mean | 0.8252 | 0.825 | PASS |
| Table 2 | QSVC-ZZ Anxiety (DASS-42) AUC_mean | 0.8578 | 0.858 | PASS |
| Table 2 | QSVC-Z Depression (E-DAIC) F1_mean | 0.7126 | 0.713 | PASS |
| Table 2 | QSVC-Z Depression (E-DAIC) AUC_mean | 0.9184 | 0.918 | PASS |
| Table 2 | QSVC-Z PTSD (E-DAIC) F1_mean | 0.7752 | 0.775 | PASS |
| Table 2 | QSVC-Z PTSD (E-DAIC) AUC_mean | 0.9155 | 0.916 | PASS |
| Table 2 | QSVC-Z Depression (DASS-42) F1_mean | 0.8434 | 0.843 | PASS |
| Table 2 | QSVC-Z Depression (DASS-42) AUC_mean | 0.8852 | 0.885 | PASS |
| Table 2 | QSVC-Z Anxiety (DASS-42) F1_mean | 0.842 | 0.842 | PASS |
| Table 2 | QSVC-Z Anxiety (DASS-42) AUC_mean | 0.894 | 0.894 | PASS |
| Table 2 | VQC Depression (E-DAIC) F1_mean | 0.4258 | 0.426 | PASS |
| Table 2 | VQC Depression (E-DAIC) AUC_mean | 0.6272 | 0.627 | PASS |
| Table 2 | VQC PTSD (E-DAIC) F1_mean | 0.4752 | 0.475 | PASS |
| Table 2 | VQC PTSD (E-DAIC) AUC_mean | 0.632 | 0.632 | PASS |
| Table 2 | CL-TWIN Depression (E-DAIC) F1_mean | 0.6978 | 0.698 | PASS |
| Table 2 | CL-TWIN Depression (E-DAIC) AUC_mean | 0.9218 | 0.922 | PASS |
| Table 2 | CL-TWIN PTSD (E-DAIC) F1_mean | 0.7574 | 0.757 | PASS |
| Table 2 | CL-TWIN PTSD (E-DAIC) AUC_mean | 0.9074 | 0.907 | PASS |
| Table 2 | CL-TWIN Depression (DASS-42) F1_mean | 0.8274 | 0.827 | PASS |
| Table 2 | CL-TWIN Depression (DASS-42) AUC_mean | 0.8787 | 0.879 | PASS |
| Table 2 | CL-TWIN Anxiety (DASS-42) F1_mean | 0.8476 | 0.848 | PASS |
| Table 2 | CL-TWIN Anxiety (DASS-42) AUC_mean | 0.8977 | 0.898 | PASS |
| Table 2 | LR-full Depression (E-DAIC) F1_mean | 0.7144 | 0.714 | PASS |
| Table 2 | LR-full Depression (E-DAIC) AUC_mean | 0.9252 | 0.925 | PASS |
| Table 2 | LR-full PTSD (E-DAIC) F1_mean | 0.7738 | 0.774 | PASS |
| Table 2 | LR-full PTSD (E-DAIC) AUC_mean | 0.9134 | 0.913 | PASS |
| Table 2 | LR-full Depression (DASS-42) F1_mean | 0.8291 | 0.829 | PASS |
| Table 2 | LR-full Depression (DASS-42) AUC_mean | 0.8788 | 0.879 | PASS |
| Table 2 | LR-full Anxiety (DASS-42) F1_mean | 0.8408 | 0.841 | PASS |
| Table 2 | LR-full Anxiety (DASS-42) AUC_mean | 0.9046 | 0.905 | PASS |
| Table 2 | MLP-full Depression (E-DAIC) F1_mean | 0.7093 | 0.709 | PASS |
| Table 2 | MLP-full Depression (E-DAIC) AUC_mean | 0.9117 | 0.912 | PASS |
| Table 2 | MLP-full PTSD (E-DAIC) F1_mean | 0.7599 | 0.76 | PASS |
| Table 2 | MLP-full PTSD (E-DAIC) AUC_mean | 0.9118 | 0.912 | PASS |
| Table 2 | MLP-full Depression (DASS-42) F1_mean | 0.8355 | 0.835 | PASS |
| Table 2 | MLP-full Depression (DASS-42) AUC_mean | 0.8684 | 0.868 | PASS |
| Table 2 | MLP-full Anxiety (DASS-42) F1_mean | 0.8409 | 0.841 | PASS |
| Table 2 | MLP-full Anxiety (DASS-42) AUC_mean | 0.8977 | 0.898 | PASS |
| Table 2 | LR Depression (E-DAIC) F1_mean | 0.7262 | 0.726 | PASS |
| Table 2 | LR Depression (E-DAIC) AUC_mean | 0.9289 | 0.929 | PASS |
| Table 2 | LR PTSD (E-DAIC) F1_mean | 0.771 | 0.771 | PASS |
| Table 2 | LR PTSD (E-DAIC) AUC_mean | 0.9195 | 0.919 | PASS |
| Table 2 | LR Depression (DASS-42) F1_mean | 0.8376 | 0.838 | PASS |
| Table 2 | LR Depression (DASS-42) AUC_mean | 0.8932 | 0.893 | PASS |
| Table 2 | LR Anxiety (DASS-42) F1_mean | 0.8448 | 0.845 | PASS |
| Table 2 | LR Anxiety (DASS-42) AUC_mean | 0.8975 | 0.897 | PASS |
| Table 2 | SVM-RBF Depression (E-DAIC) F1_mean | 0.7071 | 0.707 | PASS |
| Table 2 | SVM-RBF Depression (E-DAIC) AUC_mean | 0.9202 | 0.92 | PASS |
| Table 2 | SVM-RBF PTSD (E-DAIC) F1_mean | 0.759 | 0.759 | PASS |
| Table 2 | SVM-RBF PTSD (E-DAIC) AUC_mean | 0.9189 | 0.919 | PASS |
| Table 2 | SVM-RBF Depression (DASS-42) F1_mean | 0.8516 | 0.852 | PASS |
| Table 2 | SVM-RBF Depression (DASS-42) AUC_mean | 0.8748 | 0.875 | PASS |
| Table 2 | SVM-RBF Anxiety (DASS-42) F1_mean | 0.8388 | 0.839 | PASS |
| Table 2 | SVM-RBF Anxiety (DASS-42) AUC_mean | 0.8896 | 0.89 | PASS |
| Table 2 | MLP Depression (E-DAIC) F1_mean | 0.7272 | 0.727 | PASS |
| Table 2 | MLP Depression (E-DAIC) AUC_mean | 0.9274 | 0.927 | PASS |
| Table 2 | MLP PTSD (E-DAIC) F1_mean | 0.7801 | 0.78 | PASS |
| Table 2 | MLP PTSD (E-DAIC) AUC_mean | 0.9166 | 0.917 | PASS |
| Table 2 | MLP Depression (DASS-42) F1_mean | 0.8399 | 0.84 | PASS |
| Table 2 | MLP Depression (DASS-42) AUC_mean | 0.8924 | 0.892 | PASS |
| Table 2 | MLP Anxiety (DASS-42) F1_mean | 0.8392 | 0.839 | PASS |
| Table 2 | MLP Anxiety (DASS-42) AUC_mean | 0.8939 | 0.894 | PASS |
| Table 2 | all-positive F1 Depression (E-DAIC) | 0.387 | 0.387 | PASS |
| Table 2 | all-positive F1 PTSD (E-DAIC) | 0.4806 | 0.481 | PASS |
| Table 2 | all-positive F1 Depression (DASS-42) | 0.7915 | 0.792 | PASS |
| Table 2 | all-positive F1 Anxiety (DASS-42) | 0.773 | 0.773 | PASS |
| 3.2 | quantum-vs-classical comparisons | 108 | 108 | PASS |
| 3.2 | favourable significant | 0 | 0 | PASS |
| 3.2 | max |best Q - best C| F1 | 0.0134 | 0.013 | PASS |
| 3.2 | HYB-DQC - CL-TWIN PTSD (E-DAIC) | 0.0361 | 0.036 | PASS |
| Table 3 | ZZ off-diagonal b=0.1 k=4 | 0.5142 | 0.514 | PASS |
| Table 3 | Depression k=4 QSVC-ZZ | 0.6924 | 0.692 | PASS |
| Table 3 | Depression k=4 SVM-RBF | 0.7103 | 0.71 | PASS |
| Table 3 | Depression k=4 LR | 0.7272 | 0.727 | PASS |
| Table 3 | Depression k=4 MLP | 0.7164 | 0.716 | PASS |
| Table 3 | PTSD k=4 QSVC-ZZ | 0.7639 | 0.764 | PASS |
| Table 3 | PTSD k=4 SVM-RBF | 0.7681 | 0.768 | PASS |
| Table 3 | PTSD k=4 LR | 0.7718 | 0.772 | PASS |
| Table 3 | PTSD k=4 MLP | 0.7527 | 0.753 | PASS |
| Table 3 | ZZ off-diagonal b=0.1 k=6 | 0.2222 | 0.222 | PASS |
| Table 3 | Depression k=6 QSVC-ZZ | 0.7061 | 0.706 | PASS |
| Table 3 | Depression k=6 SVM-RBF | 0.7071 | 0.707 | PASS |
| Table 3 | Depression k=6 LR | 0.7262 | 0.726 | PASS |
| Table 3 | Depression k=6 MLP | 0.7272 | 0.727 | PASS |
| Table 3 | PTSD k=6 QSVC-ZZ | 0.7597 | 0.76 | PASS |
| Table 3 | PTSD k=6 SVM-RBF | 0.759 | 0.759 | PASS |
| Table 3 | PTSD k=6 LR | 0.771 | 0.771 | PASS |
| Table 3 | PTSD k=6 MLP | 0.7801 | 0.78 | PASS |
| Table 3 | ZZ off-diagonal b=0.1 k=8 | 0.0967 | 0.097 | PASS |
| Table 3 | Depression k=8 QSVC-ZZ | 0.6393 | 0.639 | PASS |
| Table 3 | Depression k=8 SVM-RBF | 0.7029 | 0.703 | PASS |
| Table 3 | Depression k=8 LR | 0.7246 | 0.725 | PASS |
| Table 3 | Depression k=8 MLP | 0.7137 | 0.714 | PASS |
| Table 3 | PTSD k=8 QSVC-ZZ | 0.7352 | 0.735 | PASS |
| Table 3 | PTSD k=8 SVM-RBF | 0.7503 | 0.75 | PASS |
| Table 3 | PTSD k=8 LR | 0.775 | 0.775 | PASS |
| Table 3 | PTSD k=8 MLP | 0.7579 | 0.758 | PASS |
| Table 3 | QSVC-ZZ vs classical comparisons | 36 | 36 | PASS |
| Table 3 | min Holm p (k = 4, 8) | 0.7492 | 0.749 | PASS |
| 3.2 | balanced profiles kept | 79 | 79 | PASS |
| 3.2 | profiles observed | 124 | 124 | PASS |
| 3.2 | balanced pool | 3950 | 3950 | PASS |
| 3.2 | sensitivity comparisons | 52 | 52 | PASS |
| 3.2 | sensitivity favourable | 0 | 0 | PASS |
| 3.2 | ZZ specificity (depression) | 0.1842 | 0.18 | PASS |
| 3.2 | LR specificity | 0.625 | 0.63 | PASS |
| 3.2 | ZZ AUC (depression) | 0.5565 | 0.556 | PASS |
| 3.2 | Holm p ZZ vs LR AUC (anxiety) | 0.0119 | 0.012 | PASS |
| 3.2 | Holm p ZZ vs SVM-RBF AUC (anxiety) | 0.0418 | 0.042 | PASS |
| 3.3 | learning-curve comparisons | 414 | 414 | PASS |
| 3.3 | favourable | 6 | 6 | PASS |
| 3.3 | unfavourable | 7 | 7 | PASS |
| 3.3 | favourable after re-tuning | 3 | 3 | PASS |
| 3.3 | smallest re-tuned gain | 0.0119 | 0.012 | PASS |
| 3.3 | largest re-tuned gain | 0.0146 | 0.015 | PASS |
| 3.3 | reversed after re-tuning | -0.0023 | -0.002 | PASS |
| 3.3 | reversed Holm p | 0.018 | 0.018 | PASS |
| 3.3 | Nystrom HYB-KER max mean |dAUC| | 0.0043 | 0.0043 | PASS |
| 3.3 | Nystrom QSVC agreement (min) | 0.9977 | (0.997, 1) | PASS |
| 3.3 | Nystrom HYB-KER agreement (min) | 0.9688 | 0.969 | PASS |
| 3.3 | matched Nystrom family size | 72 | 72 | PASS |
| 3.3 | matched favourable | 8 | 8 | PASS |
| 3.3 | matched unfavourable | 12 | 12 | PASS |
| 3.3 | full-pool Nystrom F1 min dass_dep | 0.8449 | 0.845 | PASS |
| 3.3 | full-pool Nystrom F1 max dass_dep | 0.8501 | 0.85 | PASS |
| 3.3 | MLP-full full pool dass_dep | 0.8578 | 0.858 | PASS |
| 3.3 | full-pool Nystrom F1 min dass_anx | 0.8612 | 0.861 | PASS |
| 3.3 | full-pool Nystrom F1 max dass_anx | 0.8663 | 0.866 | PASS |
| 3.3 | MLP-full full pool dass_anx | 0.869 | 0.869 | PASS |
| 3.3 | Nystrom quantum fit time min (s) | 108.6759 | 109 | PASS |
| 3.3 | Nystrom quantum fit time max (s) | 376.5921 | 377 | PASS |
| 3.3 | QNN fit time min (s) | 154.2191 | 154 | PASS |
| 3.3 | QNN fit time max (s) | 267.2426 | 267 | PASS |
| 3.3 | largest |best Q/H - best classical| over sizes (F1, AUC, BAcc) | 0.0074 | 0.007 | PASS |
| 4.3 | held-out ZZ depression F1 exact | 0.7333 | 0.733 | PASS |
| 4.3 | F1 at 128 shots | 0.6748 | 0.675 | PASS |
| 4.3 | quantum fit time min at n<=400 (s) | 0.8656 | 1 | PASS |
| 4.3 | quantum fit time max at n<=400 (s) | 93.3426 | 93 | PASS |
| 3.4 | DASS-42 F1 equivalent (0.05) | 24 | 24 | PASS |
| 3.4 | DASS-42 AUC equivalent (0.05) | 18 | 18 | PASS |
| 3.4 | E-DAIC benchmark F1 equivalent (0.05) | 0 | 0 | PASS |
| 3.4 | E-DAIC benchmark AUC equivalent (0.05) | 17 | 17 | PASS |
| 3.4 | circuit F1 equivalent (0.05) | 0 | 0 | PASS |
| 3.4 | circuit AUC equivalent (0.05) | 19 | 19 | PASS |
| 3.4 | F1 equivalent (0.02), all | 0 | 0 | PASS |
| 3.4 | AUC equivalent (0.02), all | 2 | 2 | PASS |
| 3.4 | E-DAIC median smallest F1 margin (min) | 0.0569 | 0.057 | PASS |
| 3.4 | E-DAIC median smallest F1 margin (max) | 0.0689 | 0.069 | PASS |
| 3.4 | exception ZZ vs SVM-RBF margin | 0.0483 | 0.048 | PASS |
| 3.4 | exception ZZ vs LR margin | 0.0517 | 0.052 | PASS |
| 3.4 | number of non-equivalent DASS-42 F1 comparisons | 2 | 2 | PASS |
| 2.5 | largest classical F1 spread | 0.0294 | 0.029 | PASS |
| 2.5 | margin / spread | 1.7005 | 1.7 | PASS |

Every number printed in the manuscript is recomputed above from the reference file.
