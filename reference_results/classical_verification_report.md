# Verification of the revised paper against this rerun

Results directory: `reference_results`. **284 PASS, 0 FAIL**, 16 INFO (timing; hardware-dependent).

| Location in paper | Quantity | Rerun | Paper | Status |
|---|---|---|---|---|
| Sect. 2.1 | n | 275 | 275 | PASS |
| Sect. 2.1 | depression_positives | 66 | 66 | PASS |
| Sect. 2.1 | ptsd_positives | 87 | 87 | PASS |
| Sect. 2.1 | missing_items | 0 | 0 | PASS |
| Sect. 2.1 | dep_negatives_with_phq8_10_16 | 20 | 20 | PASS |
| Sect. 2.1 | pcl44_negatives_at_or_above | 12 | 12 | PASS |
| Sect. 2.1 | pcl44_positives_below | 8 | 8 | PASS |
| Sect. 2.1 | gender male/female/unknown | [169, 105, 1] | [169, 105, 1] | PASS |
| Sect. 2.1 | PCL-C total missing (participants) | 2 | 2 | PASS |
| Sect. 2.1 | best single PCL-C cut-off (cutoff, errors) | [43, 17] | [43, 17] | PASS |
| Sect. 2.1 | DSM-IV rule reproduces PTSD label (agreement) | 1.0 | 1.0 | PASS |
| Sect. 3.4 | PHQ-8>=10 positives | 86 | 86 | PASS |
| Sect. 3.4 | PHQ-8>=10 agreement | 0.9273 | 0.927 | PASS |
| Sect. 3.4 | PHQ-8>=10 kappa | 0.8194 | 0.82 | PASS |
| Sect. 3.4 | PCL-C>=44 positives | 91 | 91 | PASS |
| Sect. 3.4 | PCL-C>=44 agreement | 0.9273 | 0.927 | PASS |
| Sect. 3.4 | PCL-C>=44 kappa | 0.8339 | 0.83 | PASS |
| Limitation 6 | duplicate groups (sizes) | [2, 2] | [2, 2] | PASS |
| Limitation 6 | seed-42: all duplicates in train (both targets) | True | True | PASS |
| Limitation 6 | straddle rate (depression), paper 'about 54%' | 0.547 | 0.547 | PASS |
| Limitation 6 | straddle rate (ptsd), paper 'about 54%' | 0.542 | 0.542 | PASS |
| Table 1 | Depression LR TN/FP/FN/TP | 34/8/1/12 | 34/8/1/12 | PASS |
| Table 1 | Depression LR Acc | 0.836 | 0.836 | PASS |
| Table 1 | Depression LR Acc lo | 0.717 | 0.717 | PASS |
| Table 1 | Depression LR Acc hi | 0.911 | 0.911 | PASS |
| Table 1 | Depression LR Prec | 0.6 | 0.6 | PASS |
| Table 1 | Depression LR Prec lo | 0.387 | 0.387 | PASS |
| Table 1 | Depression LR Prec hi | 0.781 | 0.781 | PASS |
| Table 1 | Depression LR Rec | 0.923 | 0.923 | PASS |
| Table 1 | Depression LR Rec lo | 0.667 | 0.667 | PASS |
| Table 1 | Depression LR Rec hi | 0.986 | 0.986 | PASS |
| Table 1 | Depression LR F1 | 0.727 | 0.727 | PASS |
| Table 1 | Depression LR F1 lo | 0.522 | 0.522 | PASS |
| Table 1 | Depression LR F1 hi | 0.875 | 0.875 | PASS |
| Table 1 | Depression LR AUC | 0.927 | 0.927 | PASS |
| Table 1 | Depression LR AUC lo | 0.84 | 0.84 | PASS |
| Table 1 | Depression LR AUC hi | 0.986 | 0.986 | PASS |
| Table 1 | Depression RF TN/FP/FN/TP | 35/7/3/10 | 35/7/3/10 | PASS |
| Table 1 | Depression RF Acc | 0.818 | 0.818 | PASS |
| Table 1 | Depression RF Acc lo | 0.697 | 0.697 | PASS |
| Table 1 | Depression RF Acc hi | 0.898 | 0.898 | PASS |
| Table 1 | Depression RF Prec | 0.588 | 0.588 | PASS |
| Table 1 | Depression RF Prec lo | 0.36 | 0.36 | PASS |
| Table 1 | Depression RF Prec hi | 0.784 | 0.784 | PASS |
| Table 1 | Depression RF Rec | 0.769 | 0.769 | PASS |
| Table 1 | Depression RF Rec lo | 0.497 | 0.497 | PASS |
| Table 1 | Depression RF Rec hi | 0.918 | 0.918 | PASS |
| Table 1 | Depression RF F1 | 0.667 | 0.667 | PASS |
| Table 1 | Depression RF F1 lo | 0.435 | 0.435 | PASS |
| Table 1 | Depression RF F1 hi | 0.839 | 0.839 | PASS |
| Table 1 | Depression RF AUC | 0.923 | 0.923 | PASS |
| Table 1 | Depression RF AUC lo | 0.843 | 0.843 | PASS |
| Table 1 | Depression RF AUC hi | 0.981 | 0.981 | PASS |
| Table 1 | Depression SVM TN/FP/FN/TP | 38/4/2/11 | 38/4/2/11 | PASS |
| Table 1 | Depression SVM Acc | 0.891 | 0.891 | PASS |
| Table 1 | Depression SVM Acc lo | 0.782 | 0.782 | PASS |
| Table 1 | Depression SVM Acc hi | 0.949 | 0.949 | PASS |
| Table 1 | Depression SVM Prec | 0.733 | 0.733 | PASS |
| Table 1 | Depression SVM Prec lo | 0.48 | 0.48 | PASS |
| Table 1 | Depression SVM Prec hi | 0.891 | 0.891 | PASS |
| Table 1 | Depression SVM Rec | 0.846 | 0.846 | PASS |
| Table 1 | Depression SVM Rec lo | 0.578 | 0.578 | PASS |
| Table 1 | Depression SVM Rec hi | 0.957 | 0.957 | PASS |
| Table 1 | Depression SVM F1 | 0.786 | 0.786 | PASS |
| Table 1 | Depression SVM F1 lo | 0.571 | 0.571 | PASS |
| Table 1 | Depression SVM F1 hi | 0.933 | 0.933 | PASS |
| Table 1 | Depression SVM AUC | 0.929 | 0.929 | PASS |
| Table 1 | Depression SVM AUC lo | 0.851 | 0.851 | PASS |
| Table 1 | Depression SVM AUC hi | 0.989 | 0.989 | PASS |
| Table 1 | Depression MLP TN/FP/FN/TP | 38/4/4/9 | 38/4/4/9 | PASS |
| Table 1 | Depression MLP Acc | 0.855 | 0.855 | PASS |
| Table 1 | Depression MLP Acc lo | 0.738 | 0.738 | PASS |
| Table 1 | Depression MLP Acc hi | 0.924 | 0.924 | PASS |
| Table 1 | Depression MLP Prec | 0.692 | 0.692 | PASS |
| Table 1 | Depression MLP Prec lo | 0.424 | 0.424 | PASS |
| Table 1 | Depression MLP Prec hi | 0.873 | 0.873 | PASS |
| Table 1 | Depression MLP Rec | 0.692 | 0.692 | PASS |
| Table 1 | Depression MLP Rec lo | 0.424 | 0.424 | PASS |
| Table 1 | Depression MLP Rec hi | 0.873 | 0.873 | PASS |
| Table 1 | Depression MLP F1 | 0.692 | 0.692 | PASS |
| Table 1 | Depression MLP F1 lo | 0.444 | 0.444 | PASS |
| Table 1 | Depression MLP F1 hi | 0.87 | 0.87 | PASS |
| Table 1 | Depression MLP AUC | 0.925 | 0.925 | PASS |
| Table 1 | Depression MLP AUC lo | 0.845 | 0.845 | PASS |
| Table 1 | Depression MLP AUC hi | 0.983 | 0.983 | PASS |
| Table 1 | PTSD LR TN/FP/FN/TP | 34/4/2/15 | 34/4/2/15 | PASS |
| Table 1 | PTSD LR Acc | 0.891 | 0.891 | PASS |
| Table 1 | PTSD LR Acc lo | 0.782 | 0.782 | PASS |
| Table 1 | PTSD LR Acc hi | 0.949 | 0.949 | PASS |
| Table 1 | PTSD LR Prec | 0.789 | 0.789 | PASS |
| Table 1 | PTSD LR Prec lo | 0.567 | 0.567 | PASS |
| Table 1 | PTSD LR Prec hi | 0.915 | 0.915 | PASS |
| Table 1 | PTSD LR Rec | 0.882 | 0.882 | PASS |
| Table 1 | PTSD LR Rec lo | 0.657 | 0.657 | PASS |
| Table 1 | PTSD LR Rec hi | 0.967 | 0.967 | PASS |
| Table 1 | PTSD LR F1 | 0.833 | 0.833 | PASS |
| Table 1 | PTSD LR F1 lo | 0.667 | 0.667 | PASS |
| Table 1 | PTSD LR F1 hi | 0.947 | 0.947 | PASS |
| Table 1 | PTSD LR AUC | 0.944 | 0.944 | PASS |
| Table 1 | PTSD LR AUC lo | 0.846 | 0.846 | PASS |
| Table 1 | PTSD LR AUC hi | 1.0 | 1.0 | PASS |
| Table 1 | PTSD RF TN/FP/FN/TP | 35/3/2/15 | 35/3/2/15 | PASS |
| Table 1 | PTSD RF Acc | 0.909 | 0.909 | PASS |
| Table 1 | PTSD RF Acc lo | 0.804 | 0.804 | PASS |
| Table 1 | PTSD RF Acc hi | 0.961 | 0.961 | PASS |
| Table 1 | PTSD RF Prec | 0.833 | 0.833 | PASS |
| Table 1 | PTSD RF Prec lo | 0.608 | 0.608 | PASS |
| Table 1 | PTSD RF Prec hi | 0.942 | 0.942 | PASS |
| Table 1 | PTSD RF Rec | 0.882 | 0.882 | PASS |
| Table 1 | PTSD RF Rec lo | 0.657 | 0.657 | PASS |
| Table 1 | PTSD RF Rec hi | 0.967 | 0.967 | PASS |
| Table 1 | PTSD RF F1 | 0.857 | 0.857 | PASS |
| Table 1 | PTSD RF F1 lo | 0.71 | 0.71 | PASS |
| Table 1 | PTSD RF F1 hi | 0.968 | 0.968 | PASS |
| Table 1 | PTSD RF AUC | 0.942 | 0.942 | PASS |
| Table 1 | PTSD RF AUC lo | 0.825 | 0.825 | PASS |
| Table 1 | PTSD RF AUC hi | 1.0 | 1.0 | PASS |
| Table 1 | PTSD SVM TN/FP/FN/TP | 34/4/2/15 | 34/4/2/15 | PASS |
| Table 1 | PTSD SVM Acc | 0.891 | 0.891 | PASS |
| Table 1 | PTSD SVM Acc lo | 0.782 | 0.782 | PASS |
| Table 1 | PTSD SVM Acc hi | 0.949 | 0.949 | PASS |
| Table 1 | PTSD SVM Prec | 0.789 | 0.789 | PASS |
| Table 1 | PTSD SVM Prec lo | 0.567 | 0.567 | PASS |
| Table 1 | PTSD SVM Prec hi | 0.915 | 0.915 | PASS |
| Table 1 | PTSD SVM Rec | 0.882 | 0.882 | PASS |
| Table 1 | PTSD SVM Rec lo | 0.657 | 0.657 | PASS |
| Table 1 | PTSD SVM Rec hi | 0.967 | 0.967 | PASS |
| Table 1 | PTSD SVM F1 | 0.833 | 0.833 | PASS |
| Table 1 | PTSD SVM F1 lo | 0.667 | 0.667 | PASS |
| Table 1 | PTSD SVM F1 hi | 0.947 | 0.947 | PASS |
| Table 1 | PTSD SVM AUC | 0.943 | 0.943 | PASS |
| Table 1 | PTSD SVM AUC lo | 0.844 | 0.844 | PASS |
| Table 1 | PTSD SVM AUC hi | 1.0 | 1.0 | PASS |
| Table 1 | PTSD MLP TN/FP/FN/TP | 34/4/1/16 | 34/4/1/16 | PASS |
| Table 1 | PTSD MLP Acc | 0.909 | 0.909 | PASS |
| Table 1 | PTSD MLP Acc lo | 0.804 | 0.804 | PASS |
| Table 1 | PTSD MLP Acc hi | 0.961 | 0.961 | PASS |
| Table 1 | PTSD MLP Prec | 0.8 | 0.8 | PASS |
| Table 1 | PTSD MLP Prec lo | 0.584 | 0.584 | PASS |
| Table 1 | PTSD MLP Prec hi | 0.919 | 0.919 | PASS |
| Table 1 | PTSD MLP Rec | 0.941 | 0.941 | PASS |
| Table 1 | PTSD MLP Rec lo | 0.73 | 0.73 | PASS |
| Table 1 | PTSD MLP Rec hi | 0.99 | 0.99 | PASS |
| Table 1 | PTSD MLP F1 | 0.865 | 0.865 | PASS |
| Table 1 | PTSD MLP F1 lo | 0.722 | 0.722 | PASS |
| Table 1 | PTSD MLP F1 hi | 0.97 | 0.97 | PASS |
| Table 1 | PTSD MLP AUC | 0.949 | 0.949 | PASS |
| Table 1 | PTSD MLP AUC lo | 0.867 | 0.867 | PASS |
| Table 1 | PTSD MLP AUC hi | 0.997 | 0.997 | PASS |
| Sect. 3.1 | smallest McNemar p | 0.219 | 0.219 | PASS |
| Sect. 3.1 | PTSD McNemar p all 1.00 | True | True | PASS |
| Sect. 3.1 | max discordant cases | 10 | 10 | PASS |
| Sect. 3.2 | Depression original CV F1 min | 0.89 | 0.89 | PASS |
| Sect. 3.2 | Depression original CV F1 max | 0.959 | 0.959 | PASS |
| Sect. 3.2 | Depression original test F1 min | 0.692 | 0.692 | PASS |
| Sect. 3.2 | Depression original test F1 max | 0.786 | 0.786 | PASS |
| Sect. 3.2 | PTSD original CV F1 min | 0.878 | 0.878 | PASS |
| Sect. 3.2 | PTSD original CV F1 max | 0.899 | 0.899 | PASS |
| Sect. 3.2 | PTSD original test F1 min | 0.821 | 0.821 | PASS |
| Sect. 3.2 | PTSD original test F1 max | 0.914 | 0.914 | PASS |
| Sect. 3.2 | Depression leakage-free CV F1 min | 0.7463 | 0.746 | PASS |
| Sect. 3.2 | Depression leakage-free CV F1 max | 0.8009 | 0.801 | PASS |
| Sect. 3.2 | PTSD leakage-free CV F1 min | 0.7578 | 0.758 | PASS |
| Sect. 3.2 | PTSD leakage-free CV F1 max | 0.7917 | 0.792 | PASS |
| Abstract/Sect. 3.2 | depression CV overstatement min (0.14) | 0.14 | 0.14 | PASS |
| Abstract/Sect. 3.2 | depression CV overstatement max (0.19) | 0.19 | 0.19 | PASS |
| Table 2 | sel=in smote=in F1 lf | 0.715 | 0.715 | PASS |
| Table 2 | sel=in smote=in SD lf | 0.094 | 0.094 | PASS |
| Table 2 | sel=in smote=in F1obs lf | 0.716 | 0.716 | PASS |
| Table 2 | sel=in smote=in F1 orig-hp | 0.255 | 0.255 | PASS |
| Table 2 | sel=in smote=in SD orig-hp | 0.234 | 0.234 | PASS |
| Table 2 | sel=in smote=in F1obs orig-hp | 0.255 | 0.255 | PASS |
| Table 2 | sel=out smote=in F1 lf | 0.722 | 0.722 | PASS |
| Table 2 | sel=out smote=in SD lf | 0.094 | 0.094 | PASS |
| Table 2 | sel=out smote=in F1obs lf | 0.722 | 0.722 | PASS |
| Table 2 | sel=out smote=in F1 orig-hp | 0.106 | 0.106 | PASS |
| Table 2 | sel=out smote=in SD orig-hp | 0.121 | 0.121 | PASS |
| Table 2 | sel=out smote=in F1obs orig-hp | 0.106 | 0.106 | PASS |
| Table 2 | sel=in smote=out_orig F1 lf | 0.856 | 0.856 | PASS |
| Table 2 | sel=in smote=out_orig SD lf | 0.064 | 0.064 | PASS |
| Table 2 | sel=in smote=out_orig F1obs lf | 0.856 | 0.856 | PASS |
| Table 2 | sel=in smote=out_orig F1 orig-hp | 0.849 | 0.849 | PASS |
| Table 2 | sel=in smote=out_orig SD orig-hp | 0.07 | 0.07 | PASS |
| Table 2 | sel=in smote=out_orig F1obs orig-hp | 0.85 | 0.85 | PASS |
| Table 2 | sel=out smote=out_orig F1 lf | 0.866 | 0.866 | PASS |
| Table 2 | sel=out smote=out_orig SD lf | 0.061 | 0.061 | PASS |
| Table 2 | sel=out smote=out_orig F1obs lf | 0.866 | 0.866 | PASS |
| Table 2 | sel=out smote=out_orig F1 orig-hp | 0.829 | 0.829 | PASS |
| Table 2 | sel=out smote=out_orig SD orig-hp | 0.102 | 0.102 | PASS |
| Table 2 | sel=out smote=out_orig F1obs orig-hp | 0.829 | 0.829 | PASS |
| Table 2 | sel=in smote=out_all F1 lf | 0.947 | 0.947 | PASS |
| Table 2 | sel=in smote=out_all SD lf | 0.025 | 0.025 | PASS |
| Table 2 | sel=in smote=out_all F1obs lf | 0.873 | 0.873 | PASS |
| Table 2 | sel=in smote=out_all F1 orig-hp | 0.924 | 0.924 | PASS |
| Table 2 | sel=in smote=out_all SD orig-hp | 0.031 | 0.031 | PASS |
| Table 2 | sel=in smote=out_all F1obs orig-hp | 0.903 | 0.903 | PASS |
| Table 2 | sel=out smote=out_all F1 lf | 0.954 | 0.954 | PASS |
| Table 2 | sel=out smote=out_all SD lf | 0.02 | 0.02 | PASS |
| Table 2 | sel=out smote=out_all F1obs lf | 0.884 | 0.884 | PASS |
| Table 2 | sel=out smote=out_all F1 orig-hp | 0.912 | 0.912 | PASS |
| Table 2 | sel=out smote=out_all SD orig-hp | 0.037 | 0.037 | PASS |
| Table 2 | sel=out smote=out_all F1obs orig-hp | 0.906 | 0.906 | PASS |
| Table 2 | validation prevalence (real rows) | 0.241 | 0.241 | PASS |
| Sect. 3.2 | C=1000/gamma=1 SVM tuning-CV F1 (original pipeline) | 0.9097 | 0.91 | PASS |
| Sect. 3.2 | C=1000/gamma=1 SVM test F1 | 0.0 | 0.0 | PASS |
| Sect. 3.2 | C=1000/gamma=1 SVM test AUC | 0.9194 | 0.919 | PASS |
| Table 3 | corpus_dep LR F1 | 0.724 | 0.724 | PASS |
| Table 3 | corpus_dep LR F1 SD | 0.068 | 0.068 | PASS |
| Table 3 | corpus_dep LR AUC | 0.927 | 0.927 | PASS |
| Table 3 | corpus_dep LR AUC SD | 0.036 | 0.036 | PASS |
| Table 3 | corpus_dep RF F1 | 0.706 | 0.706 | PASS |
| Table 3 | corpus_dep RF F1 SD | 0.08 | 0.08 | PASS |
| Table 3 | corpus_dep RF AUC | 0.925 | 0.925 | PASS |
| Table 3 | corpus_dep RF AUC SD | 0.033 | 0.033 | PASS |
| Table 3 | corpus_dep SVM F1 | 0.721 | 0.721 | PASS |
| Table 3 | corpus_dep SVM F1 SD | 0.068 | 0.068 | PASS |
| Table 3 | corpus_dep SVM AUC | 0.922 | 0.922 | PASS |
| Table 3 | corpus_dep SVM AUC SD | 0.041 | 0.041 | PASS |
| Table 3 | corpus_dep MLP F1 | 0.736 | 0.736 | PASS |
| Table 3 | corpus_dep MLP F1 SD | 0.086 | 0.086 | PASS |
| Table 3 | corpus_dep MLP AUC | 0.921 | 0.921 | PASS |
| Table 3 | corpus_dep MLP AUC SD | 0.04 | 0.04 | PASS |
| Table 3 | corpus_dep_abl RF F1 | 0.683 | 0.683 | PASS |
| Table 3 | corpus_dep_abl RF F1 SD | 0.094 | 0.094 | PASS |
| Table 3 | corpus_dep_abl RF AUC | 0.903 | 0.903 | PASS |
| Table 3 | corpus_dep_abl RF AUC SD | 0.039 | 0.039 | PASS |
| Table 3 | corpus_ptsd LR F1 | 0.772 | 0.772 | PASS |
| Table 3 | corpus_ptsd LR F1 SD | 0.079 | 0.079 | PASS |
| Table 3 | corpus_ptsd LR AUC | 0.916 | 0.916 | PASS |
| Table 3 | corpus_ptsd LR AUC SD | 0.032 | 0.032 | PASS |
| Table 3 | corpus_ptsd RF F1 | 0.787 | 0.787 | PASS |
| Table 3 | corpus_ptsd RF F1 SD | 0.072 | 0.072 | PASS |
| Table 3 | corpus_ptsd RF AUC | 0.924 | 0.924 | PASS |
| Table 3 | corpus_ptsd RF AUC SD | 0.032 | 0.032 | PASS |
| Table 3 | corpus_ptsd SVM F1 | 0.764 | 0.764 | PASS |
| Table 3 | corpus_ptsd SVM F1 SD | 0.074 | 0.074 | PASS |
| Table 3 | corpus_ptsd SVM AUC | 0.914 | 0.914 | PASS |
| Table 3 | corpus_ptsd SVM AUC SD | 0.037 | 0.037 | PASS |
| Table 3 | corpus_ptsd MLP F1 | 0.747 | 0.747 | PASS |
| Table 3 | corpus_ptsd MLP F1 SD | 0.044 | 0.044 | PASS |
| Table 3 | corpus_ptsd MLP AUC | 0.901 | 0.901 | PASS |
| Table 3 | corpus_ptsd MLP AUC SD | 0.031 | 0.031 | PASS |
| Table 3 | corpus_ptsd_abl RF F1 | 0.726 | 0.726 | PASS |
| Table 3 | corpus_ptsd_abl RF F1 SD | 0.088 | 0.088 | PASS |
| Table 3 | corpus_ptsd_abl RF AUC | 0.901 | 0.901 | PASS |
| Table 3 | corpus_ptsd_abl RF AUC SD | 0.041 | 0.041 | PASS |
| Table 4 | cutoff_dep LR F1 | 0.769 | 0.769 | PASS |
| Table 4 | cutoff_dep LR AUC | 0.929 | 0.929 | PASS |
| Table 4 | cutoff_dep RF F1 | 0.776 | 0.776 | PASS |
| Table 4 | cutoff_dep RF AUC | 0.929 | 0.929 | PASS |
| Table 4 | cutoff_dep SVM F1 | 0.763 | 0.763 | PASS |
| Table 4 | cutoff_dep SVM AUC | 0.926 | 0.926 | PASS |
| Table 4 | cutoff_dep MLP F1 | 0.76 | 0.76 | PASS |
| Table 4 | cutoff_dep MLP AUC | 0.917 | 0.917 | PASS |
| Table 4 | cutoff_ptsd LR F1 | 0.744 | 0.744 | PASS |
| Table 4 | cutoff_ptsd LR AUC | 0.911 | 0.911 | PASS |
| Table 4 | cutoff_ptsd RF F1 | 0.74 | 0.74 | PASS |
| Table 4 | cutoff_ptsd RF AUC | 0.904 | 0.904 | PASS |
| Table 4 | cutoff_ptsd SVM F1 | 0.747 | 0.747 | PASS |
| Table 4 | cutoff_ptsd SVM AUC | 0.899 | 0.899 | PASS |
| Table 4 | cutoff_ptsd MLP F1 | 0.738 | 0.738 | PASS |
| Table 4 | cutoff_ptsd MLP AUC | 0.892 | 0.892 | PASS |
| Table 4 | DSM-IV rule == corpus PTSD (LR F1) | 0.772 | 0.772 | PASS |
| Table 4 | DSM-IV rule == corpus PTSD (RF F1) | 0.787 | 0.787 | PASS |
| Table 4 | DSM-IV rule == corpus PTSD (SVM F1) | 0.764 | 0.764 | PASS |
| Table 4 | DSM-IV rule == corpus PTSD (MLP F1) | 0.747 | 0.747 | PASS |
| Table 3 | corpus_dep ablation delta F1 | -0.0234 | -0.023 | PASS |
| Table 3 | corpus_dep ablation corrected-t p F1 | 0.5861 | 0.59 | PASS |
| Table 3 | corpus_dep ablation folds lower F1 | 16/25 | 16/25 | PASS |
| Table 3 | corpus_dep ablation delta AUC | -0.0223 | -0.022 | PASS |
| Table 3 | corpus_dep ablation corrected-t p AUC | 0.1307 | 0.13 | PASS |
| Table 3 | corpus_ptsd ablation delta F1 | -0.0611 | -0.061 | PASS |
| Table 3 | corpus_ptsd ablation corrected-t p F1 | 0.0766 | 0.077 | PASS |
| Table 3 | corpus_ptsd ablation folds lower F1 | 20/25 | 20/25 | PASS |
| Table 3 | corpus_ptsd ablation delta AUC | -0.0231 | -0.023 | PASS |
| Table 3 | corpus_ptsd ablation corrected-t p AUC | 0.11 | 0.11 | PASS |
| Sect. 3.3 | ablation Wilcoxon p (dep F1) | 0.14 | 0.14 | PASS |
| Sect. 3.3 | ablation Wilcoxon p (PTSD F1) < 0.001 | True | True | PASS |
| Sect. 3.3 | smallest model-pair corrected p, F1 (0.35) | 0.35 | 0.35 | PASS |
| Sect. 3.3 | smallest model-pair corrected p, AUC (0.17) | 0.17 | 0.17 | PASS |
| Sect. 3.4 | cut-off labels: all corrected p >= 0.30 | True | True | PASS |
| Sect. 3.3 | depression per-fold winners | {'LR': 10, 'MLP': 9, 'RF': 4, 'SVM': 2} | {'LR': 10, 'MLP': 9, 'RF': 4, 'SVM': 2} | PASS |
| Sect. 3.3 | PTSD per-fold winners | {'RF': 10, 'SVM': 7, 'LR': 5, 'MLP': 3} | {'RF': 10, 'SVM': 7, 'LR': 5, 'MLP': 3} | PASS |
| Table 5 | Depression LR final fit ms (paper 1.2) | 1.2 | 1.2 | INFO |
| Table 5 | Depression LR search s (paper 0.18) | 0.18 | 0.18 | INFO |
| Table 5 | Depression RF final fit ms (paper 83.1) | 83.1 | 83.1 | INFO |
| Table 5 | Depression RF search s (paper 8.94) | 8.94 | 8.94 | INFO |
| Table 5 | Depression SVM final fit ms (paper 1.7) | 1.7 | 1.7 | INFO |
| Table 5 | Depression SVM search s (paper 0.73) | 0.73 | 0.73 | INFO |
| Table 5 | Depression MLP final fit ms (paper 149.9) | 149.9 | 149.9 | INFO |
| Table 5 | Depression MLP search s (paper 19.81) | 19.81 | 19.81 | INFO |
| Table 5 | PTSD LR final fit ms (paper 1.1) | 1.1 | 1.1 | INFO |
| Table 5 | PTSD LR search s (paper 0.13) | 0.13 | 0.13 | INFO |
| Table 5 | PTSD RF final fit ms (paper 72.1) | 72.1 | 72.1 | INFO |
| Table 5 | PTSD RF search s (paper 7.48) | 7.48 | 7.48 | INFO |
| Table 5 | PTSD SVM final fit ms (paper 1.0) | 1.0 | 1.0 | INFO |
| Table 5 | PTSD SVM search s (paper 0.63) | 0.63 | 0.63 | INFO |
| Table 5 | PTSD MLP final fit ms (paper 354.5) | 354.5 | 354.5 | INFO |
| Table 5 | PTSD MLP search s (paper 30.32) | 30.32 | 30.32 | INFO |
| Table 5 | selected features depression / PTSD | [23, 16] | [23, 16] | PASS |
