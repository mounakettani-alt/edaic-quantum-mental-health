"""Aggregate the circuit-design study (src/circuit_study.py) into the tables used in the paper.
Usage: python src/circuit_study_aggregate.py --config config/config_edaic.json
Writes <out>/circuit/{heldout,heldout_mcnemar,cv_summary,cv_paired,factor_contrasts,diagnostics,selected_params}.csv and circuit_summary.json.

Pre-specified decision rule ("empirical quantum advantage" for a circuit on a target):
  mean paired Delta F1 (quantum map - SVM-RBF) over the 25 outer folds of the 5x5 repeated CV > 0 AND
  Nadeau-Bengio corrected-t p, Holm-adjusted across the 10 quantum maps of that target, < .05.
  The same rule is reported against LR (secondary comparator) and for AUC (secondary metric).
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G
from classical_pipeline_analysis import wilson, mcnemar_exact, corrected_t

CFGS = {"corpus_dep": "Depression", "corpus_ptsd": "PTSD"}
FOLDS = [f"{r}_{f}" for r in range(5) for f in range(5)]
QMAPS = ["angle", "angle_cx_after", "reupload_lin", "z2", "zz_lin2", "zz_circ2", "zz_full1", "zz_full2", "amp3", "pqk_zz_full2"]
CLASSICAL = ["SVM-RBF", "LR"]
FACTORS = {  # encoding, entanglement, location of entanglement, interference (Hadamard layers), data re-uploading reps, kernel type
    "angle":          ("Angle (RY)", "none", "-", 0, 1, "fidelity"),
    "angle_cx_after": ("Angle (RY)", "CNOT linear", "after data (data-independent)", 0, 1, "fidelity"),
    "reupload_lin":   ("Angle re-uploading", "CNOT linear", "between data layers", 0, 2, "fidelity"),
    "z2":             ("IQP 1st order (ZFeatureMap)", "none", "-", 2, 2, "fidelity"),
    "zz_lin2":        ("IQP 2nd order (ZZFeatureMap)", "ZZ linear", "within data layer", 2, 2, "fidelity"),
    "zz_circ2":       ("IQP 2nd order (ZZFeatureMap)", "ZZ circular", "within data layer", 2, 2, "fidelity"),
    "zz_full1":       ("IQP 2nd order (ZZFeatureMap)", "ZZ full", "within data layer", 1, 1, "fidelity"),
    "zz_full2":       ("IQP 2nd order (ZZFeatureMap)", "ZZ full", "within data layer", 2, 2, "fidelity"),
    "amp3":           ("Amplitude (3 qubits)", "state preparation", "-", 0, 1, "fidelity"),
    "pqk_zz_full2":   ("IQP 2nd order (ZZFeatureMap)", "ZZ full", "within data layer", 2, 2, "projected (1-RDM)"),
}
# pre-specified paired contrasts between circuits (each isolates one design factor)
CONTRASTS = [
    ("entanglement after data (data-independent)", "angle_cx_after", "angle"),
    ("entanglement between re-uploaded data layers", "reupload_lin", "angle"),
    ("ZZ entanglement inside IQP data layer", "zz_full2", "z2"),
    ("topology: full vs linear", "zz_full2", "zz_lin2"),
    ("topology: circular vs linear", "zz_circ2", "zz_lin2"),
    ("repetitions: 2 vs 1 (full ZZ)", "zz_full2", "zz_full1"),
    ("encoding: IQP-1 vs angle", "z2", "angle"),
    ("encoding: amplitude vs angle", "amp3", "angle"),
    ("projected vs fidelity kernel (ZZ full)", "pqk_zz_full2", "zz_full2"),
]

def holm(p):
    p = np.asarray(p, float); p = np.where(np.isnan(p), 1.0, p); o = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj

def paired(a, b):
    d = np.asarray(a) - np.asarray(b); mean, t, p = corrected_t(d, 220, 55, 5, 5)
    try: w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError: w = float("nan")
    return dict(mean_diff=float(d.mean()), sd_diff=float(d.std(ddof=1)), t_corr=t, p_corr=p, p_wilcoxon=w, A_wins=int((d > 0).sum()), B_wins=int((d < 0).sum()), ties=int((d == 0).sum()))

def boot_ci(y, pred, score, B=2000):
    rs = np.random.RandomState(0); y = np.asarray(y); pred = np.asarray(pred); score = np.asarray(score); F, A = [], []
    for _ in range(B):
        i = rs.randint(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        F.append(f1_score(y[i], pred[i], zero_division=0)); A.append(roc_auc_score(y[i], score[i]))
    return np.percentile(F, [2.5, 97.5]), np.percentile(A, [2.5, 97.5])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); a = ap.parse_args()
    G.init(a.config); od = os.path.join(G.OUT, "circuit"); os.makedirs(od, exist_ok=True)
    R = {}
    for p in glob.glob(os.path.join(G.OUT, "circuit_tasks", "*.json")):
        _, cfg, fid = os.path.basename(p)[:-5].split("__"); R[(cfg, fid)] = json.load(open(p))
    S = {"n_task_files": len(R), "decision_rule": __doc__.split("Pre-specified decision rule")[1].strip()}
    # ---------------- held-out
    H, MC, DG, SEL = [], [], [], []
    for cfg, tk in CFGS.items():
        r = R.get((cfg, "H"))
        if not r: continue
        y = np.array(r["y"])
        for m in QMAPS + CLASSICAL:
            v = r["models"][m]; tn, fp, fn, tp = confusion_matrix(y, v["pred"], labels=[0, 1]).ravel(); fci, aci = boot_ci(y, v["pred"], v["score"])
            H.append(dict(task=tk, model=m, TN=tn, FP=fp, FN=fn, TP=tp, F1=v["F1"], F1_lo=fci[0], F1_hi=fci[1], AUC=v["AUC"], AUC_lo=aci[0], AUC_hi=aci[1],
                          recall=tp / (tp + fn), rec_lo=wilson(tp, tp + fn)[0], rec_hi=wilson(tp, tp + fn)[1], inner_cv_f1=v["inner_cv_f1"], params=json.dumps(v["params"]), tune_s=v["tune_s"]))
            if m in QMAPS:
                for c in CLASSICAL:
                    pq = np.array(v["pred"]) == y; pc = np.array(r["models"][c]["pred"]) == y; b_, c_ = int((pq & ~pc).sum()), int((~pq & pc).sum())
                    MC.append(dict(task=tk, A=m, B=c, A_only_correct=b_, B_only_correct=c_, identical_predictions=bool(np.array_equal(v["pred"], r["models"][c]["pred"])), p_exact=mcnemar_exact(b_, c_)))
        d = r["diagnostics"]; S.setdefault("checks", {})[tk] = d["checks"]; S.setdefault("classical_reference_g_rbf_vs_linear", {})[tk] = d["classical_reference_g_rbf_vs_linear"]
        S.setdefault("rbf_gamma_used", {})[tk] = d["rbf_gamma_used"]
        for m, row in d["maps"].items():
            sel_b = r["models"][m]["params"]["bandwidth"]
            for key, val in row.items():
                if isinstance(val, dict) and key not in ("ops",):
                    DG.append(dict(task=tk, map=m, n_qubits=row.get("n_qubits", 6), depth=row.get("depth", np.nan), ops=json.dumps(row.get("ops", {})),
                                   n_2q=row.get("ops", {}).get("cx", 0), bandwidth=(sel_b if key == "selected" else float(key[1:])), selected=(key == "selected" or float(key[1:]) == sel_b), **val))
    Hd = pd.DataFrame(H); Hd.to_csv(os.path.join(od, "heldout.csv"), index=False); pd.DataFrame(MC).to_csv(os.path.join(od, "heldout_mcnemar.csv"), index=False)
    Dg = pd.DataFrame(DG); Dg.to_csv(os.path.join(od, "diagnostics.csv"), index=False)
    # ---------------- repeated CV
    CV, PR, FC = [], [], []
    for cfg, tk in CFGS.items():
        have = [f for f in FOLDS if (cfg, f) in R]
        if len(have) < 5: continue
        M = {m: {f: R[(cfg, f)]["models"][m] for f in have} for m in QMAPS + CLASSICAL}
        for m in QMAPS + CLASSICAL:
            f1 = np.array([M[m][f]["F1"] for f in have]); au = np.array([M[m][f]["AUC"] for f in have])
            CV.append(dict(task=tk, model=m, n_folds=len(have), F1_mean=f1.mean(), F1_sd=f1.std(ddof=1), AUC_mean=au.mean(), AUC_sd=au.std(ddof=1),
                           tune_s_median=float(np.median([M[m][f]["tune_s"] for f in have]))))
            for f in have: SEL.append(dict(task=tk, model=m, fold=f, **M[m][f]["params"]))
        for c in CLASSICAL:
            for met in ("F1", "AUC"):
                rows = [dict(task=tk, A=m, B=c, metric=met, n_folds=len(have), **paired([M[m][f][met] for f in have], [M[c][f][met] for f in have])) for m in QMAPS]
                adj = holm([x["p_corr"] for x in rows])
                for x, pa in zip(rows, adj):
                    x["p_corr_holm"] = pa; x["advantage"] = bool(x["mean_diff"] > 0 and pa < .05); x["significantly_worse"] = bool(x["mean_diff"] < 0 and pa < .05)
                PR += rows
        for met in ("F1", "AUC"):
            rows = [dict(task=tk, contrast=n, A=A, B=B, metric=met, **paired([M[A][f][met] for f in have], [M[B][f][met] for f in have])) for n, A, B in CONTRASTS]
            adj = holm([x["p_corr"] for x in rows])
            for x, pa in zip(rows, adj): x["p_corr_holm"] = pa
            FC += rows
    CVd = pd.DataFrame(CV); PRd = pd.DataFrame(PR); FCd = pd.DataFrame(FC)
    if len(CVd):
        F = pd.DataFrame([dict(model=m, encoding=v[0], entanglement=v[1], location=v[2], hadamard_layers=v[3], reps=v[4], kernel=v[5]) for m, v in FACTORS.items()])
        CVd = CVd.merge(F, on="model", how="left")
    CVd.to_csv(os.path.join(od, "cv_summary.csv"), index=False); PRd.to_csv(os.path.join(od, "cv_paired.csv"), index=False); FCd.to_csv(os.path.join(od, "factor_contrasts.csv"), index=False)
    SELd = pd.DataFrame(SEL); SELd.to_csv(os.path.join(od, "selected_params.csv"), index=False)
    if len(PRd):
        S["advantage_vs_SVM-RBF_F1"] = {tk: PRd[(PRd.task == tk) & (PRd.B == "SVM-RBF") & (PRd.metric == "F1") & PRd.advantage].A.tolist() for tk in CFGS.values()}
        S["advantage_any"] = PRd[PRd.advantage][["task", "A", "B", "metric", "mean_diff", "p_corr_holm"]].to_dict("records")
        S["significantly_worse_any"] = PRd[PRd.significantly_worse][["task", "A", "B", "metric", "mean_diff", "p_corr_holm"]].to_dict("records")
        S["best_quantum_cv_F1"] = {tk: CVd[(CVd.task == tk) & CVd.model.isin(QMAPS)].sort_values("F1_mean").iloc[-1][["model", "F1_mean", "F1_sd"]].to_dict() for tk in CVd.task.unique()}
        S["max_mean_dF1_vs_rbf"] = {tk: PRd[(PRd.task == tk) & (PRd.B == "SVM-RBF") & (PRd.metric == "F1")].mean_diff.max() for tk in PRd.task.unique()}
        S["min_holm_p_vs_rbf_F1"] = {tk: PRd[(PRd.task == tk) & (PRd.B == "SVM-RBF") & (PRd.metric == "F1")].p_corr_holm.min() for tk in PRd.task.unique()}
        # association between kernel geometry (held-out diagnostics at selected bandwidth) and CV Delta F1 vs RBF
        assoc = []
        for tk in PRd.task.unique():
            dsel = Dg[(Dg.task == tk) & Dg.selected].drop_duplicates("map").set_index("map"); pr = PRd[(PRd.task == tk) & (PRd.B == "SVM-RBF") & (PRd.metric == "F1")].set_index("A")
            for col in ("g_CQ_lam1e-3", "offdiag_mean", "meyer_wallach"):
                idx = [m for m in pr.index if m in dsel.index and np.isfinite(dsel.loc[m, col])]
                if len(idx) >= 4:
                    rho, p = stats.spearmanr(dsel.loc[idx, col], pr.loc[idx, "mean_diff"]); assoc.append(dict(task=tk, diagnostic=col, n_maps=len(idx), spearman_rho=rho, p=p))
        S["diagnostic_association"] = assoc
    json.dump(S, open(os.path.join(od, "circuit_summary.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 250)
    print(Hd[["task", "model", "TN", "FP", "FN", "TP", "F1", "AUC", "params"]].to_string(index=False))
    if len(CVd): print(CVd[["task", "model", "n_folds", "F1_mean", "F1_sd", "AUC_mean", "AUC_sd"]].to_string(index=False))
    if len(PRd): print(PRd[PRd.metric == "F1"][["task", "A", "B", "mean_diff", "p_corr", "p_corr_holm", "A_wins", "B_wins", "advantage"]].to_string(index=False))
    if len(FCd): print(FCd[FCd.metric == "F1"][["task", "contrast", "mean_diff", "p_corr", "p_corr_holm", "A_wins", "B_wins", "ties"]].to_string(index=False))
    print(json.dumps({k: v for k, v in S.items() if k != "decision_rule"}, indent=1, default=float)[:3000])

if __name__ == "__main__": main()
