"""Figures + LaTeX tables for the circuit-design study.
Usage: python src/circuit_study_figures.py --config config/config_edaic.json --paper paper/analysis --png outputs
Reads <out>/circuit/*.csv (from circuit_study_aggregate.py). Writes:
  <paper>/fig_circuit_study_advantage.pdf, <paper>/fig_circuit_study_geometry.pdf, <paper>/tab_circuit_study_cv.tex, <paper>/tab_circuit_study_contrasts.tex, <paper>/tab_circuit_study_diagnostics.tex
  <png>/circuit_advantage_by_condition.png, <png>/circuit_kernel_geometry.png ; <out>/circuit/text_numbers.json
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G
from circuit_study_aggregate import QMAPS, FACTORS

LABEL = {"angle": "Angle (RY), no ent.", "angle_cx_after": "Angle + CNOT after data", "reupload_lin": "Angle re-upload + CNOT between",
         "z2": "ZFeatureMap (H+P), r=2", "zz_lin2": "ZZ linear, r=2", "zz_circ2": "ZZ circular, r=2", "zz_full1": "ZZ full, r=1",
         "zz_full2": "ZZ full, r=2", "amp3": "Amplitude, 3 qubits", "pqk_zz_full2": "Projected ZZ full, r=2", "SVM-RBF": "SVM-RBF", "LR": "LR"}
COL = {"angle": "#4C72B0", "angle_cx_after": "#4C72B0", "reupload_lin": "#4C72B0", "z2": "#55A868", "zz_lin2": "#C44E52", "zz_circ2": "#C44E52",
       "zz_full1": "#C44E52", "zz_full2": "#C44E52", "amp3": "#8172B2", "pqk_zz_full2": "#DD8452"}

def ci(row, J=25, ntr=220, nte=55):
    h = stats.t.ppf(.975, J - 1) * np.sqrt((1 / J + nte / ntr) * row.sd_diff ** 2); return row.mean_diff - h, row.mean_diff + h

def f3(x):
    x = 0.0 if abs(x) < 5e-4 else x
    return f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 and x >= 0 else (f"{x:.3f}".replace("-0.", "-.", 1) if abs(x) < 1 else f"{x:.3f}")
def fp(p): return "<.001" if p < .001 else f3(p)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); ap.add_argument("--paper", default="paper/analysis"); ap.add_argument("--png", default="outputs")
    a = ap.parse_args(); G.init(a.config); d = os.path.join(G.OUT, "circuit"); os.makedirs(a.paper, exist_ok=True); os.makedirs(a.png, exist_ok=True)
    CV = pd.read_csv(os.path.join(d, "cv_summary.csv")); PR = pd.read_csv(os.path.join(d, "cv_paired.csv")); FC = pd.read_csv(os.path.join(d, "factor_contrasts.csv"))
    DG = pd.read_csv(os.path.join(d, "diagnostics.csv")); HO = pd.read_csv(os.path.join(d, "heldout.csv")); tasks = ["Depression", "PTSD"]
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    # ---------- Fig A: Delta F1 vs SVM-RBF and vs LR, per circuit, with corrected-t 95% CI
    fig, axs = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True)
    for j, (tk, comp) in enumerate([(t, c) for t in tasks for c in ("SVM-RBF", "LR")]):
        ax = axs[j]; P = PR[(PR.task == tk) & (PR.B == comp) & (PR.metric == "F1")].set_index("A").loc[QMAPS[::-1]]
        for i, (m, r) in enumerate(P.iterrows()):
            lo, hi = ci(r); ax.plot([lo, hi], [i, i], color=COL[m], lw=1.6); ax.plot(r.mean_diff, i, "o", color=COL[m], ms=5, mfc=("white" if r.p_corr_holm >= .05 else COL[m]))
        ax.axvline(0, color="k", lw=.8); ax.set_yticks(range(len(P))); ax.set_yticklabels([LABEL[m] for m in P.index]); ax.set_title(f"{tk}: quantum − {comp}\nmin Holm p = {fp(P.p_corr_holm.min())}; advantages: {int(P.advantage.sum())}/10", fontsize=8)
        ax.set_xlabel("ΔF1, mean ± 95% CI\n(25 folds, corrected t)")
    fig.suptitle("Circuit-design study: paired F1 difference of each quantum kernel vs. classical comparators (filled marker = Holm p < .05)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(a.paper, "fig_circuit_study_advantage.pdf")); fig.savefig(os.path.join(a.png, "circuit_advantage_by_condition.png"), dpi=200); plt.close(fig)
    # ---------- Fig B: kernel geometry
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    D0 = DG[(DG.task == "Depression") & (DG["map"] != "pqk_zz_full2")]
    for m in [x for x in QMAPS if x != "pqk_zz_full2"]:
        s = D0[D0["map"] == m].sort_values("bandwidth"); axs[0].plot(s.bandwidth, s.offdiag_mean, "o-", color=COL[m], ms=3, lw=1, label=LABEL[m],
                                                                  ls=("--" if m in ("angle_cx_after", "zz_full1", "zz_circ2") else "-"))
    axs[0].set_xscale("log"); axs[0].set_xlabel("bandwidth b"); axs[0].set_ylabel("mean off-diagonal kernel value"); axs[0].set_title("(a) Concentration vs bandwidth (Depression, train fold)"); axs[0].legend(fontsize=5.5, frameon=False, loc="lower left")
    for k, (col, xl) in enumerate([("g_CQ_lam1e-3", "geometric difference g(K_RBF‖K_Q), λ=1e-3"), ("meyer_wallach", "Meyer–Wallach entanglement Q of encoded states")]):
        ax = axs[k + 1]
        for tk, mk in zip(tasks, ("o", "s")):
            sel = DG[(DG.task == tk) & DG.selected].drop_duplicates("map").set_index("map"); P = PR[(PR.task == tk) & (PR.B == "SVM-RBF") & (PR.metric == "F1")].set_index("A")
            idx = [m for m in QMAPS if m in sel.index and np.isfinite(sel.loc[m, col])]
            for m in idx: ax.plot(sel.loc[m, col], P.loc[m, "mean_diff"], mk, color=COL[m], ms=5, alpha=.85)
            if len(idx) >= 4:
                rho, p = stats.spearmanr(sel.loc[idx, col], P.loc[idx, "mean_diff"]); ax.text(.98, .04 + .07 * tasks.index(tk), f"{tk} ({'●' if mk == 'o' else '■'}): Spearman ρ={rho:.2f}, p={p:.2f}, n={len(idx)}", transform=ax.transAxes, fontsize=6.3, va="bottom", ha="right")
        if col.startswith("g_CQ"):
            for tk, ls in zip(tasks, (":", "-.")):
                ref = DG  # classical reference line from summary json
            S = json.load(open(os.path.join(d, "circuit_summary.json")))
            for tk, ls in zip(tasks, (":", "-.")):
                if tk in S.get("classical_reference_g_rbf_vs_linear", {}): ax.axvline(S["classical_reference_g_rbf_vs_linear"][tk]["lam1e-3"], color="0.5", ls=ls, lw=.8)
            ax.text(.98, .97, "grey lines: classical reference g(K_RBF‖K_linear)", transform=ax.transAxes, ha="right", va="top", fontsize=6, color="0.4")
        ax.axhline(0, color="k", lw=.7); ax.set_xlabel(xl); ax.set_ylabel("CV ΔF1 vs SVM-RBF"); ax.set_title("(b) Geometric difference vs ΔF1" if k == 0 else "(c) Entanglement vs ΔF1")
    fig.tight_layout(); fig.savefig(os.path.join(a.paper, "fig_circuit_study_geometry.pdf")); fig.savefig(os.path.join(a.png, "circuit_kernel_geometry.png"), dpi=200); plt.close(fig)
    # ---------- LaTeX: CV table
    L = [r"\begin{tabular}{llllc|cc|cc}", r"\toprule", r"& & & & & \multicolumn{2}{c|}{Depression} & \multicolumn{2}{c}{PTSD}\\",
         r"Circuit & Encoding & Entanglement & Location & H layers & CV F1 & $\Delta$F1 vs RBF ($p_\mathrm{Holm}$) & CV F1 & $\Delta$F1 vs RBF ($p_\mathrm{Holm}$)\\", r"\midrule"]
    for m in QMAPS + ["SVM-RBF", "LR"]:
        e = FACTORS.get(m, ("classical", "--", "--", "--", "--", "--")); cells = []
        for tk in tasks:
            c = CV[(CV.task == tk) & (CV.model == m)].iloc[0]; cells.append(f"{f3(c.F1_mean)} $\\pm$ {f3(c.F1_sd)}")
            if m in QMAPS:
                p = PR[(PR.task == tk) & (PR.A == m) & (PR.B == "SVM-RBF") & (PR.metric == "F1")].iloc[0]; cells.append(f"{p.mean_diff:+.3f} ({fp(p.p_corr_holm)})")
            else: cells.append("--")
        L.append(f"{LABEL[m]} & {e[0]} & {e[1]} & {e[2]} & {e[3]} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(a.paper, "tab_circuit_study_cv.tex"), "w").write("\n".join(L).replace("_", r"\_").replace(r"$\Delta$F1", r"$\Delta$F1").replace(r"$p\_\mathrm{Holm}$", r"$p_\mathrm{Holm}$"))
    # ---------- LaTeX: factor contrasts
    L = [r"\begin{tabular}{lll|cc|cc}", r"\toprule", r"& & & \multicolumn{2}{c|}{Depression} & \multicolumn{2}{c}{PTSD}\\",
         r"Design factor isolated & A & B & $\Delta$F1 (A$-$B) & $p_\mathrm{Holm}$ [wins/losses/ties] & $\Delta$F1 (A$-$B) & $p_\mathrm{Holm}$ [wins/losses/ties]\\", r"\midrule"]
    for n in FC.contrast.unique():
        cells = []
        for tk in tasks:
            r = FC[(FC.task == tk) & (FC.contrast == n) & (FC.metric == "F1")].iloc[0]
            cells += [f"{r.mean_diff:+.3f}", (f"{fp(r.p_corr_holm)}" if np.isfinite(r.p_corr_holm) else "n/a (identical)") + f" [{r.A_wins}/{r.B_wins}/{r.ties}]"]
        r0 = FC[FC.contrast == n].iloc[0]; L.append(f"{n} & {LABEL[r0.A]} & {LABEL[r0.B]} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(a.paper, "tab_circuit_study_contrasts.tex"), "w").write("\n".join(L))
    # ---------- LaTeX: diagnostics at selected bandwidth (depression and PTSD)
    L = [r"\begin{tabular}{lcccc|ccc|ccc}", r"\toprule", r"& & & & & \multicolumn{3}{c|}{Depression (selected $b$)} & \multicolumn{3}{c}{PTSD (selected $b$)}\\",
         r"Circuit & qubits & depth & CNOT & H layers & $b$ & $\bar K_{ij}$ & $g_{CQ}$ / $Q_{MW}$ & $b$ & $\bar K_{ij}$ & $g_{CQ}$ / $Q_{MW}$\\", r"\midrule"]
    for m in QMAPS:
        cells = []; base = None
        for tk in tasks:
            s = DG[(DG.task == tk) & (DG["map"] == m) & DG.selected]
            if not len(s): cells += ["--"] * 3; continue
            s = s.iloc[0]; base = base if base is not None else s
            mw = "--" if not np.isfinite(s.meyer_wallach) else f3(s.meyer_wallach)
            cells += [f"{s.bandwidth:g}", f3(s.offdiag_mean), f"{s['g_CQ_lam1e-3']:.2f} / {mw}"]
        if m == "pqk_zz_full2": base = DG[(DG["map"] == "zz_full2")].iloc[0]   # same circuit as ZZ full, r=2; only the read-out differs
        dep = "--" if base is None or not np.isfinite(base.depth) else f"{int(base.depth)}"
        nq = 3 if m == "amp3" else 6; ncx = 0 if base is None or not np.isfinite(base.n_2q) else int(base.n_2q)
        L.append(f"{LABEL[m]} & {nq} & {dep} & {ncx if m != 'amp3' else '--'} & {FACTORS[m][3]} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(a.paper, "tab_circuit_study_diagnostics.tex"), "w").write("\n".join(L))
    # ---------- numbers for text
    T = {}
    for tk in tasks:
        for comp in ("SVM-RBF", "LR"):
            P = PR[(PR.task == tk) & (PR.B == comp) & (PR.metric == "F1")]
            T[f"{tk}_{comp}_n_advantage"] = int(P.advantage.sum()); T[f"{tk}_{comp}_n_worse"] = int(P.significantly_worse.sum())
            T[f"{tk}_{comp}_n_positive_mean"] = int((P.mean_diff > 0).sum()); T[f"{tk}_{comp}_max_dF1"] = float(P.mean_diff.max()); T[f"{tk}_{comp}_best_map"] = P.sort_values("mean_diff").iloc[-1].A
            T[f"{tk}_{comp}_min_p_holm"] = float(P.p_corr_holm.min()); T[f"{tk}_{comp}_min_p_raw"] = float(P.p_corr.min())
            Pa = PR[(PR.task == tk) & (PR.B == comp) & (PR.metric == "AUC")]; T[f"{tk}_{comp}_AUC_n_advantage"] = int(Pa.advantage.sum()); T[f"{tk}_{comp}_AUC_n_worse"] = int(Pa.significantly_worse.sum())
    json.dump(T, open(os.path.join(d, "text_numbers.json"), "w"), indent=1, default=str); print(json.dumps(T, indent=1, default=str))

if __name__ == "__main__": main()
