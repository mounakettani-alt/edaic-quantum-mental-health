"""Figures and LaTeX table fragments for the classical-vs-quantum comparison, generated from the CSVs written by
quantum_kernel_aggregate.py and shot_noise_analysis.py (no hand transcription).
Usage: python src/quantum_kernel_figures.py --config config/config_edaic.json --paper paper/analysis --png outputs"""
import argparse, json, os, sys
os.makedirs(os.environ.get("OUT_PNG", "outputs"), exist_ok=True)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G

COL = {"SVM-RBF": "#0072B2", "LR": "#009E73", "MLP": "#CC79A7", "QSVC-ZZ": "#D55E00", "QSVC-Z": "#E69F00", "VQC": "#000000"}
MK = {"SVM-RBF": "o", "LR": "s", "MLP": "^", "QSVC-ZZ": "D", "QSVC-Z": "v", "VQC": "X"}
ORDER = ["SVM-RBF", "LR", "MLP", "QSVC-ZZ", "QSVC-Z", "VQC"]
f3 = lambda x: f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else f"$-${abs(x):.3f}".replace("0.", ".", 1)
def fp(p): return "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")

def panels(axs, CV, KC, SN):
    for ax, task in zip(axs[:2], ["Depression", "PTSD"]):
        d = CV[CV.task == task]
        for i, m in enumerate(ORDER):
            e = d[d.model == m].sort_values("k")
            if not len(e): continue
            x = e.k.values + (i - 2.5) * 0.09
            ax.errorbar(x, e.F1_mean, yerr=e.F1_sd / np.sqrt(e.n_folds), color=COL[m], marker=MK[m], ms=5, lw=1.2, capsize=2, label=m, ls="-" if len(e) > 1 else "none")
        ax.set_xticks([4, 6, 8]); ax.set_xlabel("PCA components = qubits (k)"); ax.set_ylabel("Repeated-CV F1 (mean $\\pm$ SE, 25 folds)")
        ax.set_title(f"{task}"); ax.grid(alpha=.3)
    axs[0].legend(fontsize=7, ncol=2, loc="lower right")
    ax = axs[2]; d = KC[KC.task == "Depression"]
    for (fm, k), e in d.groupby(["feature_map", "k"]):
        e = e.sort_values("bandwidth"); ax.plot(e.bandwidth, e.offdiag_mean, marker="o", ms=4, label=f"{fm}FeatureMap, k={k}", ls="-" if fm == "ZZ" else "--")
    ax.set_xscale("log"); ax.set_xlabel("Kernel bandwidth (input scaling)"); ax.set_ylabel("Mean off-diagonal kernel value"); ax.set_title("Kernel concentration (depression, training split)")
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    ax = axs[3]
    for task, c in (("Depression", "#0072B2"), ("PTSD", "#D55E00")):
        e = SN[(SN.task == task) & (SN.shots != "exact")].copy(); e["shots"] = e.shots.astype(int); g = e.groupby("shots").F1.agg(["mean", "std"]).reset_index()
        ax.errorbar(g.shots, g["mean"], yerr=g["std"], marker="o", color=c, capsize=3, label=f"{task}, finite shots (20 seeds)")
        ex = SN[(SN.task == task) & (SN.shots == "exact")].F1.iloc[0]; ax.axhline(ex, color=c, ls=":", label=f"{task}, exact statevector")
    ax.set_xscale("log"); ax.set_xlabel("Shots per kernel entry"); ax.set_ylabel("Held-out F1 of QSVC-ZZ (k=6)"); ax.set_title("Shot-noise sensitivity"); ax.legend(fontsize=7); ax.grid(alpha=.3)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); ap.add_argument("--paper", default="paper"); ap.add_argument("--png", default="")
    a = ap.parse_args(); G.init(a.config); od = os.path.join(G.OUT, "quantum")
    H = pd.read_csv(os.path.join(od, "heldout.csv")); CV = pd.read_csv(os.path.join(od, "cv_summary.csv")); PR = pd.read_csv(os.path.join(od, "cv_paired.csv"))
    KC = pd.read_csv(os.path.join(od, "kernel_concentration.csv")); SN = pd.read_csv(os.path.join(od, "shot_noise_runs.csv"), dtype={"shots": str})
    MC = pd.read_csv(os.path.join(od, "heldout_mcnemar.csv")); VQ = pd.read_csv(os.path.join(od, "vqc_training.csv"))
    plt.rcParams.update({"font.size": 8})
    # paper figure A: CV vs k ; paper figure B: diagnostics
    figA, aA = plt.subplots(1, 2, figsize=(7.2, 3.0)); figB, aB = plt.subplots(1, 2, figsize=(7.2, 2.9))
    panels([aA[0], aA[1], aB[0], aB[1]], CV, KC, SN)
    figA.tight_layout(); figB.tight_layout()
    figA.savefig(os.path.join(a.paper, "fig_quantum_kernel_cv.pdf")); figB.savefig(os.path.join(a.paper, "fig_quantum_kernel_diagnostics.pdf"))
    if a.png:
        figC, aC = plt.subplots(2, 2, figsize=(10, 7.6)); panels(list(aC.ravel()), CV, KC, SN); figC.tight_layout()
        figC.savefig(os.path.join(a.png, "quantum_vs_classical.png"), dpi=200)
    # ---- LaTeX: held-out table (k = 6)
    L = ["\\begin{tabular}{llcccccc}", "\\toprule", "Target & Model & TN/FP/FN/TP & Recall [95\\% CI] & F1 [95\\% CI] & AUC [95\\% CI] & Inner-CV F1 & Selected\\\\", "\\midrule"]
    for task in ["Depression", "PTSD"]:
        d = H[(H.task == task) & (H.k == 6)].set_index("model")
        for i, m in enumerate([x for x in ORDER if x in d.index]):
            r = d.loc[m]; p = json.loads(r.params)
            sel = {"SVM-RBF": lambda p: f"$C$={p['C']:g}, $\\gamma$={p['gamma'] if isinstance(p['gamma'], str) else format(p['gamma'], 'g')}", "LR": lambda p: f"$C$={p['C']:.3g}",
                   "MLP": lambda p: f"({p['hidden_layer_sizes'][0]}), $\\alpha$={p['alpha']:g}", "QSVC-ZZ": lambda p: f"$b$={p['bandwidth']:g}, $C$={p['C']:g}",
                   "QSVC-Z": lambda p: f"$b$={p['bandwidth']:g}, $C$={p['C']:g}", "VQC": lambda p: "fixed (untuned)"}[m](p)
            inner = f3(r.inner_cv_f1) if not np.isnan(r.inner_cv_f1) else "--"
            L.append(f"{task if i == 0 else ''} & {m} & {r.TN}/{r.FP}/{r.FN}/{r.TP} & {f3(r.recall)} [{f3(r.rec_lo)}, {f3(r.rec_hi)}] & {f3(r.F1)} [{f3(r.F1_lo)}, {f3(r.F1_hi)}] & {f3(r.AUC)} [{f3(r.AUC_lo)}, {f3(r.AUC_hi)}] & {inner} & {sel}\\\\")
        if task == "Depression": L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]; open(os.path.join(a.paper, "tab_quantum_kernel_heldout.tex"), "w").write("\n".join(L) + "\n")
    # ---- LaTeX: repeated-CV table
    L = ["\\begin{tabular}{llccccc}", "\\toprule", " & & \\multicolumn{3}{c}{F1, mean $\\pm$ SD} & AUC & Fit time\\\\ \\cmidrule(lr){3-5}",
         "Target & Model & $k=4$ & $k=6$ & $k=8$ & $k=6$ & $k=6$ (s)\\\\", "\\midrule"]
    for task in ["Depression", "PTSD"]:
        d = CV[CV.task == task]
        for i, m in enumerate([x for x in ORDER if x in set(d.model)]):
            cells = []
            for k in (4, 6, 8):
                e = d[(d.model == m) & (d.k == k)]
                cells.append(f"{f3(e.F1_mean.iloc[0])} $\\pm$ {f3(e.F1_sd.iloc[0])}" if len(e) else "--")
            e6 = d[(d.model == m) & (d.k == 6)]
            L.append(f"{task if i == 0 else ''} & {m} & " + " & ".join(cells) + f" & {f3(e6.AUC_mean.iloc[0])} $\\pm$ {f3(e6.AUC_sd.iloc[0])} & {e6.fit_s_median.iloc[0]:.3g}\\\\")
        if task == "Depression": L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]; open(os.path.join(a.paper, "tab_quantum_kernel_cv.tex"), "w").write("\n".join(L) + "\n")
    # ---- LaTeX: paired tests
    L = ["\\begin{tabular}{lllccccc}", "\\toprule", "Target & $k$ & Comparison (A vs B) & $\\Delta$F1 & $p_{\\text{corr}}$ & $p_{\\text{Holm}}$ & $p_{\\text{Wilcoxon}}$ & A/B wins\\\\", "\\midrule"]
    keep = [("QSVC-ZZ", "SVM-RBF"), ("QSVC-ZZ", "LR"), ("QSVC-ZZ", "MLP"), ("QSVC-ZZ", "QSVC-Z"), ("VQC", "MLP")]
    for task in ["Depression", "PTSD"]:
        d = PR[(PR.task == task) & (PR.metric == "F1")]; first = True
        for k in (4, 6, 8):
            for A, B in keep:
                e = d[(d.k == k) & (d.A == A) & (d.B == B)]
                if not len(e): continue
                r = e.iloc[0]
                L.append(f"{task if first else ''} & {k} & {A} vs {B} & {f3(r.mean_diff)} & {fp(r.p_corr)} & {fp(r.p_corr_holm)} & {fp(r.p_wilcoxon)} & {r.A_wins}/{r.B_wins}\\\\"); first = False
        if task == "Depression": L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]; open(os.path.join(a.paper, "tab_quantum_kernel_paired.tex"), "w").write("\n".join(L) + "\n")
    # numbers quoted in the text
    sn = SN[SN.shots != "exact"].copy(); sn["shots"] = sn.shots.astype(int)
    T = {"mcnemar": MC.to_dict("records"), "vqc_train": VQ.groupby("task").agg(train_acc_mean=("train_acc", "mean"), loss_first=("loss_first", "mean"), loss_last=("loss_last", "mean"),
                                                                             F1_mean=("F1", "mean"), fit_s_median=("fit_s", "median")).reset_index().to_dict("records"),
         "shots": sn.groupby(["task", "shots"]).agg(F1_mean=("F1", "mean"), F1_sd=("F1", "std"), AUC_mean=("AUC", "mean"), agree=("agree", "mean")).reset_index().to_dict("records")}
    json.dump(T, open(os.path.join(od, "text_numbers.json"), "w"), indent=1, default=float); print("written")

if __name__ == "__main__": main()
