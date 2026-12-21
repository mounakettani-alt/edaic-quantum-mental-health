"""LaTeX tables for the DASS-42 learning curve (Sect. qdllc), generated only from verified outputs in <out>/qdl_lc/.
tab_learning_curve.tex   : per target and n, best quantum/hybrid vs best classical (AUC, F1, BAcc), Holm-significant counts, fit time
tab_learning_curve_nystrom.tex: Nystrom quantum kernels (m = 2,000 reference samples) at n = 5,000 (vs exact) and n = 21,881
Usage: PAPER_DIR=paper/analysis python src/learning_curve_table.py"""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G
G.init("config/config_edaic.json"); D = os.path.join(G.OUT, "qdl_lc"); PD = os.environ.get("PAPER_DIR", "paper/analysis")
S = pd.read_csv(os.path.join(D, "lc_summary.csv")); J = json.load(open(os.path.join(D, "lc_summary.json")))
TN = {"dass_dep": "Depression", "dass_anx": "Anxiety"}
rows = []
for t in ("dass_dep", "dass_anx"):
    for c in [c for c in J["per_n"] if c["target"] == t]:
        g = S[(S.target == t) & (S.n_num == c["n"])]; q = g[g.family != "classical"]; k = g[g.family == "classical"]
        bq, bc = q.loc[q.AUC_mean.idxmax()], k.loc[k.AUC_mean.idxmax()]
        tq = q.time_mean_s.max(); tc = k.time_mean_s.max()
        rows.append(f"{TN[t]} & {c['n']:,} & {int(g.k_folds.max())} & {bq.model} {bq.AUC_mean:.3f} & {bc.model} {bc.AUC_mean:.3f} & "
                    f"{c['best_quantum_F1'][1]:.3f} / {c['best_classical_F1'][1]:.3f} & {c['best_quantum_BAcc'][1]:.3f} / {c['best_classical_BAcc'][1]:.3f} & "
                    f"{c['n_quantum_better']} / {c['n_quantum_worse']} of {c['n_comparisons']} & {tq:.1f} / {tc:.1f} \\\\".replace(",", "{,}"))
    rows.append("\\midrule")
rows = rows[:-1]
tex = ["\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
       "\\caption{DASS-42 learning curve (fixed hyperparameters from the $n=400$ inner CV; test folds exclude the 400 primary respondents). "
       "Best quantum/hybrid and best classical model by mean AUC; best F1 and balanced accuracy (BAcc) of each family; number of Holm-significant "
       "comparisons in favour of / against the quantum or hybrid model (F1, AUC, BAcc; corrected resampled $t$-test); longest mean fit time per fold (s) "
       "in each family. $k$: number of test folds.}\\label{tab:qdllc}",
       "\\begin{tabular}{llrllcccc}\\toprule",
       "Target & $n$ & $k$ & Best quantum (AUC) & Best classical (AUC) & F1 q / c & BAcc q / c & Sig.\\ better / worse & Fit s q / c\\\\\\midrule"]
tex += rows + ["\\bottomrule\\end{tabular}\\end{table}"]
open(os.path.join(PD, "tab_learning_curve.tex"), "w").write("\n".join(tex) + "\n")
ns_ = os.path.join(D, "lc_nystrom_summary.csv")
if os.path.exists(ns_):
    N = pd.read_csv(ns_); A = pd.read_csv(os.path.join(D, "lc_nystrom_vs_exact.csv")); NP = pd.read_csv(os.path.join(D, "lc_nystrom_paired.csv"))
    r2 = []
    for t in ("dass_dep", "dass_anx"):
        for m in ("QSVC-ZZ", "QSVC-Z", "HYB-KER", "SVM-RBF"):
            a = A[(A.target == t) & (A.model == m)].iloc[0]; s5 = N[(N.target == t) & (N.n == "5000") & (N.model == m + "-NY")].iloc[0]
            sf = N[(N.target == t) & (N.n == "full") & (N.model == m + "-NY")].iloc[0]
            ex = S[(S.target == t) & (S.n_num == 5000) & (S.model == m)].iloc[0]
            sig = NP[(NP.target == t) & (NP.n == 21881) & (NP.model == m + "-NY") & NP.significant] if m != "SVM-RBF" else NP.iloc[0:0]
            sg = "; ".join(f"{x.metric} vs {x.reference.replace('-NY', '')} ${x.mean_diff:+.3f}$" for x in sig.itertuples()) or "--"
            r2.append(f"{TN[t]} & {m} & {ex.AUC_mean:.3f} & {s5.AUC_mean:.3f} & {a.pred_agreement:.3f} & {sf.AUC_mean:.3f} & {sf.F1_mean:.3f} & {sf.BAcc_mean:.3f} & {sf.time_mean_s:.1f} & {sg} \\\\")
        r2.append("\\midrule")
    r2 = r2[:-1]
    t2 = ["\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
          "\\caption{Quantum kernels with a fixed reference set (Nystr\\\"{o}m approximation, $m=2{,}000$ landmarks from the SMOTE-balanced training fold) and the matched classical "
          "RBF control. Columns 3--5: $n=5{,}000$, exact kernel AUC, Nystr\\\"{o}m AUC and test-prediction agreement on identical folds. Columns 6--9: full pool ($n=21{,}881$, 5 folds). "
          "Last column: Holm-significant paired differences of the quantum kernel at $n=21{,}881$ against the Nystr\\\"{o}m RBF and LR (F1, AUC, BAcc).}\\label{tab:qdllcny}",
          "\\begin{tabular}{llccccccc@{\\hspace{4pt}}>{\\raggedright\\arraybackslash}p{3.4cm}}\\toprule",
          " & & \\multicolumn{3}{c}{$n=5{,}000$} & \\multicolumn{4}{c}{$n=21{,}881$} & \\\\\\cmidrule(lr){3-5}\\cmidrule(lr){6-9}",
          "Target & Kernel & AUC exact & AUC Nys. & Agree & AUC & F1 & BAcc & Fit s & Significant vs classical ($n=21{,}881$)\\\\\\midrule"]
    t2 += r2 + ["\\bottomrule\\end{tabular}\\end{table}"]
    open(os.path.join(PD, "tab_learning_curve_nystrom.tex"), "w").write("\n".join(t2) + "\n")
print("tables written to", PD)
