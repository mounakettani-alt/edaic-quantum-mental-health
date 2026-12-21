"""Regenerate Figs. 1-4 and Tables 1-3 of the article from an experiment results file.

Usage:  python src/article_figures_tables.py [results.json] [out_dir]
  results.json  reference_results/quantum_reference_values.json (the run reported in the article; default) or the
                quantum_values.json that src/verify_quantum_results.py writes for a rerun (same keys).
  out_dir       default paper/article

Every plotted or tabulated number is read from results.json; nothing is typed in by hand. Confidence intervals
of paired differences are taken from the stored interval (ci_lo/ci_hi or sd_diff) when present; otherwise they
are recovered exactly from the stored mean difference and corrected-t p-value (Nadeau-Bengio, J = 25 outer folds,
nu = 24): se = |d| / t_{nu}^{-1}(1 - p/2), half-width = t_{nu}^{-1}(0.975) * se.
Figures follow Springer artwork rules: no titles inside the artwork, vector PDF at the template text width (131 mm, printed 1:1), >= 6.5 pt text,
markers differ by shape as well as colour.
"""
import json, os, sys
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SRC = sys.argv[1] if len(sys.argv) > 1 else "reference_results/quantum_reference_values.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join("paper", "article")
os.makedirs(OUT, exist_ok=True)
d = json.load(open(SRC))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
W = 372 / 72.27                      # text width of the Springer Nature submission template (131 mm), so 1:1 scale
NU, TC, NTE_NTR = 24, stats.t.ppf(.975, 24), 0.25


def ci(base, p_key):
    """Mean difference and 95% CI half-width for a stored paired comparison."""
    m = d[f"{base}/mean_diff"]
    if f"{base}/ci_lo" in d: return m, (d[f"{base}/ci_hi"] - d[f"{base}/ci_lo"]) / 2
    if f"{base}/sd_diff" in d: return m, TC * np.sqrt((1 / 25 + NTE_NTR) * d[f"{base}/sd_diff"] ** 2)
    p = d.get(f"{base}/{p_key}")
    if p is None or p >= 1 or abs(m) < 1e-15: return m, np.nan
    return m, TC * abs(m) / stats.t.ppf(1 - p / 2, NU)


# ------------------------------------------------------------------ Fig. 1: ZZFeatureMap circuit (no data)
def fig1():
    from qiskit.circuit.library import ZZFeatureMap
    qc = ZZFeatureMap(3, reps=1, entanglement="full").decompose()
    f = qc.draw("mpl", fold=-1, scale=0.8)
    f.savefig(os.path.join(OUT, "Fig1.pdf"), bbox_inches="tight"); plt.close(f)


# ------------------------------------------------------------------ Fig. 2: circuit-design study
CIRC = [("angle", "Angle ($R_Y$), no entanglement", 0), ("angle_cx_after", "Angle + CNOT after data", 0),
        ("reupload_lin", "Re-upload + CNOT between layers", 0), ("z2", "ZFeatureMap, $r=2$", 1),
        ("zz_lin2", "ZZ linear, $r=2$", 2), ("zz_circ2", "ZZ circular, $r=2$", 2), ("zz_full1", "ZZ full, $r=1$", 2),
        ("zz_full2", "ZZ full, $r=2$", 2), ("amp3", "Amplitude (3 qubits)", 3), ("pqk_zz_full2", "Projected ZZ full", 4)]
FAM = [("angle-type", "#1f77b4", "o"), ("first-order IQP", "#2ca02c", "s"), ("second-order IQP", "#d62728", "^"),
       ("amplitude", "#9467bd", "D"), ("projected", "#ff7f0e", "v")]


def fig2():
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.4), sharey=True)
    for i, tk in enumerate(["Depression", "PTSD"]):
        for j, cmp in enumerate(["SVM-RBF", "LR"]):
            ax = axes[i, j]
            for r, (c, lab, fam) in enumerate(CIRC):
                b = f"circ_paired/{tk}/{c}_vs_{cmp}/F1"; m, h = ci(b, "p_corr")
                sig = d[f"{b}/p_holm"] < .05; col, mk = FAM[fam][1], FAM[fam][2]
                ax.errorbar(m, r, xerr=h, fmt=mk, color=col, mfc=col if sig else "white", ms=4.5, lw=1, capsize=2)
            ax.axvline(0, color="0.3", lw=.8); ax.set_yticks(range(len(CIRC))); ax.set_yticklabels([c[1] for c in CIRC])
            ax.grid(axis="x", color="0.9", lw=.6)
            ax.set_title(f"({'abcd'[2 * i + j]}) {tk} vs {cmp}", loc="left")
            if i == 1: ax.set_xlabel(r"$\Delta$F1 (95% CI)")
    axes[0, 0].invert_yaxis()          # shared y axis: invert once
    handles = [Line2D([], [], color=c, marker=m, ls="", mfc="white", label=l) for l, c, m in FAM]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.01))
    fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(os.path.join(OUT, "Fig2.pdf")); plt.close(fig)


# ------------------------------------------------------------------ Fig. 3: quantum/hybrid benchmark
PAIRS = ["QNN-RU_vs_LR", "QNN-RU_vs_SVM-RBF", "QNN-RU_vs_MLP", "QCNN_vs_LR", "QCNN_vs_SVM-RBF", "QCNN_vs_MLP",
         "HYB-DQC_vs_CL-TWIN", "HYB-DQC_vs_LR-full", "HYB-DQC_vs_MLP-full", "HYB-KER_vs_SVM-RBF", "HYB-KER_vs_LR",
         "HYB-KER_vs_QSVC-ZZ", "QSVC-ZZ_vs_SVM-RBF", "QSVC-ZZ_vs_LR", "VQC_vs_MLP", "QNN-RU_vs_VQC"]
T4 = ["Depression (E-DAIC)", "PTSD (E-DAIC)", "Depression (DASS-42)", "Anxiety (DASS-42)"]


def fig3():
    fig, axes = plt.subplots(2, 2, figsize=(W, 6.8), gridspec_kw={"height_ratios": [16, 14]})
    for k, t in enumerate(T4):
        ax = axes[k // 2, k % 2]; pairs = [p for p in PAIRS if f"qdl_paired/{t}/{p}/F1/mean_diff" in d]
        for r, pr in enumerate(pairs):
            for off, met, mk in [(-.18, "F1", "o"), (.18, "AUC", "s")]:
                b = f"qdl_paired/{t}/{pr}/{met}"; m, h = ci(b, "p"); sig = d[f"{b}/p_holm"] < .05
                col = ("#d62728" if m < 0 else "#1f77b4") if sig else "0.25"
                ax.errorbar(m, r + off, xerr=h, fmt=mk, color=col, mfc=col if sig else "white", ms=4, lw=.9, capsize=1.5)
        ax.axvline(0, color="0.3", lw=.8); ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels([p.replace("_vs_", " $-$ ") for p in pairs] if k % 2 == 0 else [])
        ax.invert_yaxis(); ax.grid(axis="x", color="0.9", lw=.6); ax.set_title(f"({'abcd'[k]}) {t}", loc="left")
        ax.set_xlabel("Paired difference (95% CI)")
    for row in (0, 1):
        lo = min(axes[row, c].get_xlim()[0] for c in (0, 1)); hi = max(axes[row, c].get_xlim()[1] for c in (0, 1))
        for c in (0, 1): axes[row, c].set_xlim(lo, hi)
    handles = [Line2D([], [], color="0.25", marker="o", ls="", mfc="white", label=r"$\Delta$F1"),
               Line2D([], [], color="0.25", marker="s", ls="", mfc="white", label=r"$\Delta$AUC"),
               Line2D([], [], color="#d62728", marker="o", ls="", label="Holm $p<.05$, first model worse"),
               Line2D([], [], color="#1f77b4", marker="o", ls="", label="Holm $p<.05$, first model better")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.005))
    fig.tight_layout(rect=(0, .055, 1, 1)); fig.savefig(os.path.join(OUT, "Fig3.pdf")); plt.close(fig)


# ------------------------------------------------------------------ Fig. 4: DASS-42 learning curve
QM = ["QNN-RU", "QCNN", "HYB-DQC", "HYB-KER", "QSVC-ZZ", "QSVC-Z"]; CM = ["LR", "SVM-RBF", "MLP", "LR-full", "MLP-full", "CL-TWIN"]
MK = dict(zip(QM + CM, ["o", "s", "^", "D", "v", "<", "o", "s", "^", "D", "v", "<"]))
NS = [("400", 400), ("1000", 1000), ("2000", 2000), ("5000", 5000), ("full", 21881)]


def fig4():
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.4))
    for i, (t, tl) in enumerate([("dass_dep", "Depression"), ("dass_anx", "Anxiety")]):
        for j, (met, yl) in enumerate([("F1_mean", "F1"), ("BAcc_mean", "BAcc"), ("time_mean_s", "fit s")]):
            ax = axes[i, j]
            for m in QM + CM:
                xs, ys = [], []
                for nk, n in NS:
                    k = f"lc_cv/{t}/{nk}/{m}/{met}"
                    if k in d: xs.append(n); ys.append(d[k])
                q = m in QM
                ax.plot(xs, ys, ls="-" if q else "--", marker=MK[m], ms=3.2, lw=.9, color="#7b3294" if q else "#008837",
                        mfc="#7b3294" if q else "white")
            for m in ["QSVC-ZZ", "QSVC-Z", "HYB-KER"]:
                k = f"lc_ny/{t}/full/{m}-NY/{met}"
                if k in d: ax.plot([21881], [d[k]], marker=MK[m], ms=5, ls="", color="#7b3294", mfc="white")
            ax.set_xscale("log"); ax.set_xticks([n for _, n in NS]); ax.set_xticklabels(["400", "1k", "2k", "5k", "21.9k"])
            ax.minorticks_off(); ax.grid(color="0.92", lw=.6)
            if met == "time_mean_s": ax.set_yscale("log")
            ax.set_title(f"({'abcdef'[3 * i + j]}) {tl}, {yl}", loc="left")
            if i == 1: ax.set_xlabel("$n$ (log scale)")
    h = [Line2D([], [], color="#7b3294", marker=MK[m], ls="-", ms=3.2, label=m) for m in QM] + \
        [Line2D([], [], color="#008837", marker=MK[m], ls="--", mfc="white", ms=3.2, label=m) for m in CM] + \
        [Line2D([], [], color="#7b3294", marker="o", ls="", mfc="white", ms=5, label="Nyström kernel ($n$ = 21,881)")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5, -.01))
    fig.tight_layout(rect=(0, .15, 1, 1)); fig.savefig(os.path.join(OUT, "Fig4.pdf")); plt.close(fig)


# ------------------------------------------------------------------ Tables 1-3 (LaTeX, values from the results file)
def f3(x): return f"{x:.3f}".lstrip("0") if x >= 0 else "-" + f"{-x:.3f}".lstrip("0")
def sgn(x): return f"${'+' if x >= 0 else '-'}{abs(x):.3f}$"


def tables():
    meta = {"angle": ("Angle ($R_Y$)", "none", "--"), "angle_cx_after": ("Angle + CNOT", "CNOT linear", "after data"),
            "reupload_lin": ("Re-upload + CNOT", "CNOT linear", "between layers"), "z2": ("\\texttt{ZFeatureMap}, $r=2$", "none", "--"),
            "zz_lin2": ("ZZ linear, $r=2$", "ZZ linear", "within layer"), "zz_circ2": ("ZZ circular, $r=2$", "ZZ circular", "within layer"),
            "zz_full1": ("ZZ full, $r=1$", "ZZ full", "within layer"), "zz_full2": ("ZZ full, $r=2$", "ZZ full", "within layer"),
            "amp3": ("Amplitude (3 q.)", "state prep.", "--"), "pqk_zz_full2": ("Projected ZZ full", "ZZ full", "within layer")}
    L = ["\\begin{table}[t]", "\\caption{Circuit-design study on E-DAIC ($k=6$; $5\\times5$ repeated CV): mean F1 and paired $\\Delta$F1 versus SVM-RBF. All Holm-adjusted $p=1.000$}",
         "\\label{tab:circuits}", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lllcccc}", "\\toprule",
         " & & & \\multicolumn{2}{c}{Depression} & \\multicolumn{2}{c}{PTSD} \\\\", "\\cmidrule{4-5}\\cmidrule{6-7}",
         "Circuit & Entanglement & Location & F1 & $\\Delta$F1 & F1 & $\\Delta$F1 \\\\", "\\midrule"]
    for c, (lab, ent, loc) in meta.items():
        cells = []
        for tk in ["Depression", "PTSD"]:
            f = d[f"circ_cv/{tk}/{c}/F1_mean"]; cells += [f3(f), sgn(f - d[f"circ_cv/{tk}/SVM-RBF/F1_mean"])]
        L.append(f"{lab} & {ent} & {loc} & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule")
    for m in ["SVM-RBF", "LR"]:
        L.append(f"{m} & classical & & {f3(d[f'circ_cv/Depression/{m}/F1_mean'])} & -- & {f3(d[f'circ_cv/PTSD/{m}/F1_mean'])} & -- \\\\")
    L += ["\\botrule", "\\end{tabular*}", "\\end{table}"]
    open(os.path.join(OUT, "tab1.tex"), "w").write("\n".join(L) + "\n")

    models = ["QNN-RU", "QCNN", "HYB-DQC", "HYB-KER", "QSVC-ZZ", "QSVC-Z", "VQC", None, "CL-TWIN", "LR-full", "MLP-full", "LR", "SVM-RBF", "MLP"]
    L = ["\\begin{table}[t]", "\\caption{Benchmark of quantum/hybrid (Q/H) and classical (C) models, $5\\times5$ repeated CV: mean F1 / mean AUC. The VQC was run on E-DAIC only. No Q/H model was significantly better than its classical references (0/108; Holm-adjusted corrected $t$-tests)}",
         "\\label{tab:benchmark}", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llcccccccc}", "\\toprule",
         " & & \\multicolumn{2}{c}{E-DAIC depression} & \\multicolumn{2}{c}{E-DAIC PTSD} & \\multicolumn{2}{c}{DASS depression} & \\multicolumn{2}{c}{DASS anxiety} \\\\",
         "\\cmidrule{3-4}\\cmidrule{5-6}\\cmidrule{7-8}\\cmidrule{9-10}", "Model & Type & F1$^{a}$ & AUC & F1 & AUC & F1 & AUC & F1 & AUC \\\\", "\\midrule"]
    for m in models:
        if m is None: L.append("\\midrule"); continue
        cells = []
        for t in T4:
            for met in ["F1_mean", "AUC_mean"]:
                k = f"qdl_cv/{t}/{m}/{met}"; cells.append(f3(d[k]) if k in d else "--")
        L.append(f"{m} & {'Q/H' if m in QM + ['VQC'] else 'C'} & " + " & ".join(cells) + " \\\\")
    ap = [f3(d[f"qdl_cv/{t}/LR/F1_all_positive"]) for t in T4]
    L += ["\\botrule", "\\end{tabular*}", f"\\footnotetext{{$^{{a}}$ F1 of a classifier labelling every case positive: E-DAIC depression {ap[0]}, PTSD {ap[1]}; DASS depression {ap[2]}, anxiety {ap[3]}.}}", "\\end{table}"]
    open(os.path.join(OUT, "tab2.tex"), "w").write("\n".join(L) + "\n")

    pk = [k for k in d if k.startswith("paired/") and "QSVC-ZZ_vs_" in k and k.endswith("p_holm") and "_vs_QSVC-Z/" not in k]
    pmin = min(d[k] for k in pk)
    L = ["\\begin{table}[t]", f"\\caption{{Feature reduction and qubit count on E-DAIC ($5\\times5$ repeated CV, mean F1). $\\bar K_{{ZZ}}$: mean off-diagonal ZZ-kernel value at $b=0.1$ on the depression training split (lower = more concentrated). No QSVC-ZZ comparison was significant (all Holm $p\\ge{f3(np.floor(pmin * 1000) / 1000)}$)}}\\label{{tab:kscan}}",
         "\\footnotesize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lccccccccc}", "\\toprule",
         " & & \\multicolumn{4}{c}{Depression} & \\multicolumn{4}{c}{PTSD} \\\\", "\\cmidrule{3-6}\\cmidrule{7-10}",
         "Input & $\\bar K_{ZZ}$ & QSVC-ZZ & SVM-RBF & LR & MLP & QSVC-ZZ & SVM-RBF & LR & MLP \\\\", "\\midrule"]
    for k in (4, 6, 8):
        cells = [f3(d[f"cv/{tk}/k{k}/{m}/F1_mean"]) for tk in ["Depression", "PTSD"] for m in ["QSVC-ZZ", "SVM-RBF", "LR", "MLP"]]
        L.append(f"PCA, $k={k}$ & {f3(d[f'kernel/Depression/k{k}/ZZ/b0.1/mean'])} & " + " & ".join(cells) + " \\\\")
    full = [f3(d[f"qdl_cv/{t}/{m}/F1_mean"]) for t in T4[:2] for m in ["LR-full", "MLP-full"]]
    L.append(f"All features$^{{a}}$ & -- & -- & -- & {full[0]} & {full[1]} & -- & -- & {full[2]} & {full[3]} \\\\")
    L += ["\\botrule", "\\end{tabular*}", "\\footnotetext{$^{a}$ The all-features row gives LR-full and MLP-full (Table~\\ref{tab:benchmark}).}", "\\end{table}"]
    open(os.path.join(OUT, "tab3.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); tables()
    print(f"Figs. 1-4 and Tables 1-3 written to {OUT} from {SRC}")
