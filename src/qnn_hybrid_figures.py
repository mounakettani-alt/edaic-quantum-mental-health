"""Figures and LaTeX tables for the QML / QDL / hybrid benchmark.
Inputs: <out>/qdl/*.csv (qnn_hybrid_aggregate.py, qubit_scaling.py); self-test of qnn_sim.
Outputs: paper/analysis/{fig_qnn_hybrid_benchmark,fig_qnn_hybrid_forest,fig_qubit_scaling}.pdf, tab_qnn_hybrid_{cv,paired,heldout,verify}.tex,
outputs/qdl_benchmark.png, outputs/qdl_forest.png, outputs/qdl_scaling.png, <out>/qdl/text_numbers.json"""
import json, os, sys
os.makedirs(os.environ.get("OUT_PNG", "outputs"), exist_ok=True)
import numpy as np, pandas as pd
def fit(T):
    x = "\n".join(T); return x.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import engine as G, qnn_sim as S
PJ = os.environ.get("PAPER_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "analysis")); PO = os.environ.get("OUT_PNG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs"))
G.init("config/config_edaic.json"); D = os.path.join(G.OUT, "qdl")
cv = pd.read_csv(f"{D}/cv_summary.csv"); pr = pd.read_csv(f"{D}/paired.csv"); fr = pd.read_csv(f"{D}/friedman.csv")
ho = pd.read_csv(f"{D}/heldout.csv"); mc = pd.read_csv(f"{D}/heldout_mcnemar.csv"); sc = pd.read_csv(f"{D}/scaling.csv")
DSL = list(dict.fromkeys(cv.dataset)); QCOL, CCOL = "#7b3294", "#008837"
ORDER = ["QNN-RU", "QCNN", "HYB-DQC", "HYB-KER", "QSVC-ZZ", "QSVC-Z", "VQC", "CL-TWIN", "LR-full", "MLP-full", "LR", "SVM-RBF", "MLP"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# ---- Fig 1: F1 / AUC by model and data set
fig, ax = plt.subplots(2, len(DSL), figsize=(3.6 * len(DSL), 7.2), sharey="row")
for j, ds in enumerate(DSL):
    d = cv[cv.dataset == ds].set_index("model").reindex([m for m in ORDER if m in set(cv[cv.dataset == ds].model)])
    for i, met in enumerate(("F1", "AUC")):
        a = ax[i, j]; y = np.array([len(ORDER) - 1 - ORDER.index(m) for m in d.index]); col = [QCOL if f == "quantum/hybrid" else CCOL for f in d.family]
        a.barh(y, d[f"{met}_mean"], xerr=d[f"{met}_sd"], color=col, alpha=.85, capsize=2)
        best_c = d[d.family == "classical"][f"{met}_mean"].max(); a.axvline(best_c, ls="--", c="k", lw=.8)
        a.set_yticks(np.arange(len(ORDER))[::-1]); a.set_yticklabels(ORDER); a.set_xlim(max(0, d[f"{met}_mean"].min() - .15), 1.0)
        a.set_title(f"{ds}: {met} (5x5 CV)", fontsize=9); a.set_xlabel(f"mean {met} ± SD")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=QCOL), plt.Rectangle((0, 0), 1, 1, color=CCOL), plt.Line2D([0], [0], ls="--", c="k")],
           labels=["quantum / hybrid", "classical", "best classical mean"], loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(f"{PJ}/fig_qnn_hybrid_benchmark.pdf"); fig.savefig(f"{PO}/qdl_benchmark.png", dpi=150); plt.close(fig)

# ---- Fig 2: forest plot of paired differences (F1 and AUC)
fig, ax = plt.subplots(1, 2 * len(DSL), figsize=(2.3 * 2 * len(DSL), 6.2), sharey=True)
pairs = list(dict.fromkeys(zip(pr.model, pr.reference))); lab = [f"{q} − {c}" for q, c in pairs]; yy = np.arange(len(pairs))[::-1]
for j, ds in enumerate(DSL):
    for i, met in enumerate(("F1", "AUC")):
        a = ax[2 * j + i]; d = pr[(pr.dataset == ds) & (pr.metric == met)].set_index(["model", "reference"])
        for y_, pq in zip(yy, pairs):
            if pq not in d.index: continue
            r = d.loc[pq]; c = ("#d7191c" if r.mean_diff < 0 else "#2c7bb6") if r.significant else "0.45"
            a.errorbar(r.mean_diff, y_, xerr=[[r.mean_diff - r.ci_lo], [r.ci_hi - r.mean_diff]], fmt="o" if r.significant else "o", mfc=c if r.significant else "white", c=c, ms=5, capsize=2)
        a.axvline(0, c="k", lw=.8); a.set_title(f"{ds}\nΔ{met} (95% corrected CI)", fontsize=8.5); a.set_xlabel(f"Δ{met}")
ax[0].set_yticks(yy); ax[0].set_yticklabels(lab)
fig.text(.5, .005, "filled = Holm-adjusted corrected-t p < .05 (red: quantum/hybrid worse, blue: better); open = not significant", ha="center", fontsize=8)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(f"{PJ}/fig_qnn_hybrid_forest.pdf"); fig.savefig(f"{PO}/qdl_forest.png", dpi=150); plt.close(fig)

# ---- Fig 3: scaling
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
ax[0].semilogy(sc.qubits, sc.qnn_epoch_s, "o-", label="QNN-RU epoch (L=2)"); ax[0].semilogy(sc.qubits, sc.dqc_epoch_s, "s-", label="HYB-DQC quantum layer epoch (L=2)")
ax[0].semilogy(sc.qubits, sc.zz_gram_s, "^-", label="ZZ Gram matrix (N=300)"); ax[0].set_xlabel("qubits"); ax[0].set_ylabel("seconds (single thread)"); ax[0].legend(fontsize=7)
ax[0].set_title("Exact-simulation cost")
ax[1].plot(sc.qubits, sc.qnn_params, "o-", label="QNN-RU parameters"); ax[1].plot(sc.qubits, sc.qnn_cnot, "s-", label="QNN-RU CNOTs"); ax[1].plot(sc.qubits, sc.qnn_depth, "^-", label="QNN-RU depth")
ax[1].set_xlabel("qubits"); ax[1].legend(fontsize=7); ax[1].set_title("Circuit resources (linear in qubits)")
fig.tight_layout(); fig.savefig(f"{PJ}/fig_qubit_scaling.pdf"); fig.savefig(f"{PO}/qdl_scaling.png", dpi=150); plt.close(fig)

# ---- tables
f3 = lambda v: f"{v:.3f}".replace("0.", ".", 1) if np.isfinite(v) else "--"
def pv(p): return "$<$.001" if p < .001 else f"{p:.3f}".replace("0.", ".", 1)
short = {"Depression (E-DAIC)": "E-DAIC dep.", "PTSD (E-DAIC)": "E-DAIC PTSD", "Depression (DASS-42)": "DASS dep.", "Anxiety (DASS-42)": "DASS anx."}
rows = []
for m in ORDER:
    cells = []
    for ds in DSL:
        r = cv[(cv.dataset == ds) & (cv.model == m)]
        cells += [f"{f3(r.F1_mean.iloc[0])} $\\pm$ {f3(r.F1_sd.iloc[0])}", f3(r.AUC_mean.iloc[0]), f3(r.bacc_mean.iloc[0]), f3(r.spec_mean.iloc[0])] if len(r) else ["--"] * 4
    fam = cv[cv.model == m].family.iloc[0] if (cv.model == m).any() else ""
    rk = [fr[(fr.dataset == ds) & (fr.metric == "F1") & (fr.model == m)].mean_rank_noVQC for ds in DSL]
    rows.append(f"{m} & {'Q/H' if fam == 'quantum/hybrid' else 'C'} & " + " & ".join(cells) + " & " + " & ".join(f"{x.iloc[0]:.1f}" if len(x) and np.isfinite(x.iloc[0]) else "--" for x in rk) + r" \\")
fz = [fr[(fr.dataset == ds) & (fr.metric == "F1")].iloc[0] for ds in DSL]
allpos = "; ".join(f"{short[ds]} {f3(cv[cv.dataset == ds].F1_all_positive.iloc[0])}" for ds in DSL)
cap = ("Benchmark of quantum, hybrid and classical models (5$\\times$5 repeated CV; mean $\\pm$ SD F1, mean AUC, mean balanced accuracy (BAcc), mean specificity (Spec), mean Friedman rank on F1, 1 = best; threshold 0.5). "
       "F1 of a trivial classifier that labels every test case positive: " + allpos + ". "
       "Q/H = quantum or hybrid, C = classical. Ranks and Friedman tests on F1 exclude the VQC (last in every fold, rank 13). Friedman tests without VQC: " + "; ".join(f"{short[ds]} $\\chi^2_{{{int(z.k_models_noVQC) - 1}}}$ = {z.friedman_chi2_noVQC:.1f}, $p$ = {pv(z.friedman_p_noVQC)}, Nemenyi CD = {z.nemenyi_cd_noVQC:.2f}" for ds, z in zip(DSL, fz)) +
       ". The Qiskit VQC was run on E-DAIC only.")
hdr = " & ".join(f"\\multicolumn{{4}}{{c}}{{{short[ds]}}}" for ds in DSL)
T = ["\\begin{sidewaystable}\\centering\\caption{" + cap + "}\\label{tab:qdlcv}\\scriptsize\\setlength{\\tabcolsep}{3pt}",
     "\\begin{tabular}{ll" + "cccc" * len(DSL) + "c" * len(DSL) + "}\\toprule", f"Model & & {hdr} & \\multicolumn{{{len(DSL)}}}{{c}}{{Mean rank (F1)}}\\\\",
     " & & " + " & ".join(["F1", "AUC", "BAcc", "Spec"] * len(DSL)) + " & " + " & ".join(short[d] for d in DSL) + r"\\\midrule"] + rows + ["\\bottomrule\\end{tabular}\\end{sidewaystable}"]
open(f"{PJ}/tab_qnn_hybrid_cv.tex", "w").write(fit(T) + "\n")
rows = []
for (q, c) in pairs:
    cells = []
    for ds in DSL:
        r = pr[(pr.dataset == ds) & (pr.metric == "F1") & (pr.model == q) & (pr.reference == c)]
        if not len(r): cells += ["--", "--", "--"]; continue
        r = r.iloc[0]; b = (lambda s: f"\\textbf{{{s}}}") if r.significant else (lambda s: s)
        cells += [b(f"{r.mean_diff:+.3f}"), b(pv(r.p_holm)), f"{int(r.wins)}/{int(r.losses)}"]
    rows.append(f"{q} vs {c} & " + " & ".join(cells) + r" \\")
hdr = " & ".join(f"\\multicolumn{{3}}{{c}}{{{short[ds]}}}" for ds in DSL)
T = ["\\begin{table}[t]\\centering\\caption{Paired 5$\\times$5-CV comparisons on F1: mean difference (quantum/hybrid minus reference), Holm-adjusted corrected resampled $t$-test $p$ (family of comparisons within data set), and folds won/lost. Bold = Holm $p<.05$. AUC comparisons are in the supplementary CSV and Fig.~\\ref{fig:qdlforest}.}\\label{tab:qdlpaired}\\scriptsize\\setlength{\\tabcolsep}{3pt}",
     "\\begin{tabular}{l" + "rrc" * len(DSL) + "}\\toprule", f"Comparison & {hdr}\\\\", " & " + " & ".join(["$\\Delta$F1", "$p_{\\mathrm{Holm}}$", "W/L"] * len(DSL)) + r"\\\midrule"] + rows + ["\\bottomrule\\end{tabular}\\end{table}"]
open(f"{PJ}/tab_qnn_hybrid_paired.tex", "w").write(fit(T) + "\n")
rows = []
for m in ORDER:
    cells = []
    for ds in DSL:
        r = ho[(ho.dataset == ds) & (ho.model == m)]
        cells += [f"{f3(r.F1.iloc[0])} [{f3(r.F1_lo.iloc[0])}, {f3(r.F1_hi.iloc[0])}]", f3(r.AUC.iloc[0])] if len(r) else ["--", "--"]
    rows.append(f"{m} & " + " & ".join(cells) + r" \\")
mm = mc.sort_values("p").groupby("dataset").head(1)
cap = ("Held-out test set (seed-42 80/20 split): F1 with 95\\% bootstrap interval and AUC. Smallest exact McNemar $p$ per data set (pre-specified pairs): " +
       "; ".join(f"{short[r.dataset]} {r.model} vs {r.reference} $p$ {pv(r.p) if r.p < .001 else '= ' + pv(r.p)} (Holm {pv(r.p_holm)})" for r in mm.itertuples()) + ".")
hdr = " & ".join(f"\\multicolumn{{2}}{{c}}{{{short[ds]}}}" for ds in DSL)
T = ["\\begin{table}[t]\\centering\\caption{" + cap + "}\\label{tab:qdlheld}\\scriptsize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{l" + "cc" * len(DSL) + "}\\toprule",
     f"Model & {hdr}\\\\", " & " + " & ".join(["F1 [95\\% CI]", "AUC"] * len(DSL)) + r"\\\midrule"] + rows + ["\\bottomrule\\end{tabular}\\end{table}"]
open(f"{PJ}/tab_qnn_hybrid_heldout.tex", "w").write(fit(T) + "\n")
st = S.self_test(); json.dump(st, open(f"{D}/simulator_selftest.json", "w"), indent=1)
rows = [f"{k.replace('_', ' ')} & {v['n_params']} & {v['n_cnot']} & {v['depth_qiskit']} & {v['max_abs_statevector_err']:.1e} & {v['max_abs_expZ_err']:.1e} & {v['max_abs_grad_w_err']:.1e} & {v['max_abs_grad_x_err']:.1e}\\\\" for k, v in st.items()]
qe = ho.dropna(subset=["qiskit_err"]).groupby("model").qiskit_err.max()
T = ["\\begin{table}[t]\\centering\\caption{Verification of the exact simulator against Qiskit 1.2.4 (random angles, 5 inputs) and of adjoint gradients against central finite differences ($h=10^{-6}$). After training, the held-out models re-simulated in Qiskit differed by at most " +
     ", ".join(f"{m} {v:.1e}" for m, v in qe.items()) + ".}\\label{tab:qdlverify}\\scriptsize",
     "\\begin{tabular}{lrrrcccc}\\toprule Circuit & params & CNOT & depth & $|\\psi-\\psi_{\\mathrm{Qiskit}}|_\\infty$ & $|\\langle Z\\rangle$ err$|$ & $\\nabla_w$ err & $\\nabla_x$ err\\\\\\midrule"] + rows + ["\\bottomrule\\end{tabular}\\end{table}"]
open(f"{PJ}/tab_qnn_hybrid_verify.tex", "w").write("\n".join(T) + "\n")
TN = {"cv": cv.round(4).to_dict("records"), "paired_sig": pr[pr.significant].round(4).to_dict("records"), "n_pairs": int(len(pr)), "n_sig": int(pr.significant.sum()),
      "n_sig_better": int((pr.significant & (pr.mean_diff > 0)).sum()), "friedman": fr.drop_duplicates(["dataset", "metric"])[["dataset", "metric", "friedman_chi2", "friedman_p", "nemenyi_cd", "k_models", "friedman_chi2_noVQC", "friedman_p_noVQC", "nemenyi_cd_noVQC", "k_models_noVQC"]].round(4).to_dict("records"),
      "scaling": sc.round(4).to_dict("records")}
json.dump(TN, open(f"{D}/text_numbers.json", "w"), indent=1, default=float); print(json.dumps({k: TN[k] for k in ("n_pairs", "n_sig", "n_sig_better", "friedman")}, indent=1, default=float))
