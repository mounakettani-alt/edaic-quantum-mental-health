"""Aggregate the classical-vs-quantum task files into the tables used in the paper.
Usage: python src/quantum_kernel_aggregate.py --config config/config_edaic.json
Writes <out>/quantum/*.csv and quantum_summary.json."""
import argparse, glob, json, math, os, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G
from classical_pipeline_analysis import wilson, mcnemar_exact, corrected_t

CFGS = {"corpus_dep": "Depression", "corpus_ptsd": "PTSD"}
FOLDS = [f"{r}_{f}" for r in range(5) for f in range(5)]
FAMILY = [("QSVC-ZZ", "SVM-RBF"), ("QSVC-ZZ", "LR"), ("QSVC-ZZ", "MLP"), ("QSVC-ZZ", "QSVC-Z"), ("VQC", "MLP")]
PAIRS = [("QSVC-ZZ", "SVM-RBF"), ("QSVC-ZZ", "LR"), ("QSVC-ZZ", "MLP"), ("VQC", "MLP"), ("VQC", "SVM-RBF"), ("QSVC-ZZ", "QSVC-Z"), ("QSVC-ZZ", "VQC")]

def load(out):
    R = {}
    for p in glob.glob(os.path.join(out, "quantum_tasks", "*.json")):
        kind, cfg, fid, k = os.path.basename(p)[:-5].split("__"); k = int(k[1:])
        R.setdefault((cfg, fid, k), {"models": {}})
        r = json.load(open(p)); R[(cfg, fid, k)]["y"] = r["y"]; R[(cfg, fid, k)]["models"].update(r["models"])
        for x in ("kernel_offdiag", "qiskit_qsvc_agreement", "n_tr", "n_va"):
            if x in r: R[(cfg, fid, k)][x] = r[x]
    return R

def boot_ci(y, pred, score, B=2000):
    rs = np.random.RandomState(0); y = np.asarray(y); pred = np.asarray(pred); score = np.asarray(score); F, A = [], []
    for _ in range(B):
        i = rs.randint(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        F.append(f1_score(y[i], pred[i], zero_division=0)); A.append(roc_auc_score(y[i], score[i]))
    return np.percentile(F, [2.5, 97.5]), np.percentile(A, [2.5, 97.5])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); a = ap.parse_args()
    G.init(a.config); R = load(G.OUT); od = os.path.join(G.OUT, "quantum"); os.makedirs(od, exist_ok=True); S = {}
    # ---------------- held-out (seed-42 80/20 split)
    rows = []
    for cfg in CFGS:
        for k in (4, 6, 8):
            r = R.get((cfg, "H", k))
            if not r: continue
            for m, v in r["models"].items():
                tn, fp, fn, tp = confusion_matrix(r["y"], v["pred"], labels=[0, 1]).ravel(); n = tn + fp + fn + tp
                fci, aci = boot_ci(r["y"], v["pred"], v["score"])
                rows.append(dict(task=CFGS[cfg], k=k, model=m, TN=tn, FP=fp, FN=fn, TP=tp, F1=v["F1"], F1_lo=fci[0], F1_hi=fci[1], AUC=v["AUC"], AUC_lo=aci[0], AUC_hi=aci[1],
                                 acc=(tn + tp) / n, acc_lo=wilson(tn + tp, n)[0], acc_hi=wilson(tn + tp, n)[1], recall=tp / (tp + fn), rec_lo=wilson(tp, tp + fn)[0], rec_hi=wilson(tp, tp + fn)[1],
                                 inner_cv_f1=v.get("inner_cv_f1", np.nan), train_acc=v.get("train_acc", np.nan), params=json.dumps(v["params"]), fit_s=v["fit_s"], tune_s=v.get("tune_s", 0.0)))
    H = pd.DataFrame(rows); H.to_csv(os.path.join(od, "heldout.csv"), index=False)
    # McNemar on the held-out k = 6 predictions
    mc = []
    for cfg in CFGS:
        r = R.get((cfg, "H", 6))
        if not r: continue
        y = np.array(r["y"])
        for q, c in PAIRS:
            if q in r["models"] and c in r["models"]:
                pq = np.array(r["models"][q]["pred"]) == y; pc = np.array(r["models"][c]["pred"]) == y
                b, cc = int((pq & ~pc).sum()), int((~pq & pc).sum())
                mc.append(dict(task=CFGS[cfg], A=q, B=c, A_only_correct=b, B_only_correct=cc, p_exact=mcnemar_exact(b, cc)))
    pd.DataFrame(mc).to_csv(os.path.join(od, "heldout_mcnemar.csv"), index=False)
    S["qiskit_qsvc_agreement"] = {CFGS[c]: R[(c, "H", 6)].get("qiskit_qsvc_agreement") for c in CFGS if (c, "H", 6) in R}
    # ---------------- kernel concentration
    kc = []
    for cfg in CFGS:
        for k in (4, 6, 8):
            r = R.get((cfg, "H", k))
            if r and "kernel_offdiag" in r:
                for key, v in r["kernel_offdiag"].items():
                    fm, bw = key.split("_"); kc.append(dict(task=CFGS[cfg], k=k, feature_map=fm, bandwidth=float(bw), offdiag_mean=v["mean"], offdiag_var=v["var"]))
    pd.DataFrame(kc).to_csv(os.path.join(od, "kernel_concentration.csv"), index=False)
    # ---------------- repeated 5x5 CV
    cv, pr, sel = [], [], []
    for cfg in CFGS:
        for k in (4, 6, 8):
            M = {}
            for fid in FOLDS:
                r = R.get((cfg, fid, k))
                if not r: continue
                for m, v in r["models"].items():
                    M.setdefault(m, {})[fid] = v
                    if "params" in v and m.startswith("QSVC"): sel.append(dict(task=CFGS[cfg], k=k, model=m, fold=fid, **v["params"]))
            for m, d in M.items():
                f = np.array([d[x]["F1"] for x in d]); au = np.array([d[x]["AUC"] for x in d])
                cv.append(dict(task=CFGS[cfg], k=k, model=m, n_folds=len(f), F1_mean=f.mean(), F1_sd=f.std(ddof=1) if len(f) > 1 else np.nan,
                               AUC_mean=au.mean(), AUC_sd=au.std(ddof=1) if len(au) > 1 else np.nan,
                               fit_s_median=float(np.median([d[x]["fit_s"] for x in d])), tune_s_median=float(np.median([d[x].get("tune_s", 0.0) for x in d]))))
            for q, c in PAIRS:
                if q in M and c in M:
                    common = [x for x in FOLDS if x in M[q] and x in M[c]]
                    if len(common) < 5: continue
                    for met in ("F1", "AUC"):
                        dd = np.array([M[q][x][met] - M[c][x][met] for x in common])
                        n_tr = M[q][common[0]].get("n_tr", 220); mean, t, p = corrected_t(dd, 220, 55, 5, 5)
                        try: w = stats.wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
                        except ValueError: w = float("nan")
                        npos, nneg = int((dd > 0).sum()), int((dd < 0).sum())
                        sp = stats.binomtest(npos, npos + nneg).pvalue if npos + nneg else 1.0
                        pr.append(dict(task=CFGS[cfg], k=k, A=q, B=c, metric=met, n_folds=len(common), mean_diff=mean, t_corr=t, p_corr=p, p_wilcoxon=w, A_wins=npos, B_wins=nneg, p_sign=sp))
    CV = pd.DataFrame(cv); CV.to_csv(os.path.join(od, "cv_summary.csv"), index=False)
    PR = pd.DataFrame(pr)
    if len(PR):   # Holm correction within each task across the F1 family
        PR["p_corr_holm"] = np.nan
        fam = PR.apply(lambda r: (r.A, r.B) in FAMILY, axis=1)   # pre-specified family of 11 comparisons per target
        for (tk, met), g in PR[fam].groupby(["task", "metric"]):
            o = g["p_corr"].fillna(1).sort_values(); m = len(o); adj = np.maximum.accumulate([min(1, (m - i) * p) for i, p in enumerate(o.values)])
            PR.loc[o.index, "p_corr_holm"] = adj
    PR.to_csv(os.path.join(od, "cv_paired.csv"), index=False)
    pd.DataFrame(sel).to_csv(os.path.join(od, "qsvc_selected_params.csv"), index=False)
    # ---------------- VQC optimisation summary
    vq = []
    for (cfg, fid, k), r in R.items():
        if "VQC" in r["models"]:
            h = r["models"]["VQC"]["loss_history"]
            vq.append(dict(task=CFGS[cfg], fold=fid, n_evals=len(h), loss_first=h[0], loss_min=min(h), loss_last=h[-1], train_acc=r["models"]["VQC"]["train_acc"],
                           F1=r["models"]["VQC"]["F1"], AUC=r["models"]["VQC"]["AUC"], fit_s=r["models"]["VQC"]["fit_s"]))
    pd.DataFrame(vq).sort_values(["task", "fold"]).to_csv(os.path.join(od, "vqc_training.csv"), index=False)
    S["n_task_files"] = len(glob.glob(os.path.join(G.OUT, "quantum_tasks", "*.json")))
    json.dump(S, open(os.path.join(od, "quantum_summary.json"), "w"), indent=1, default=float)
    print(H[H.k == 6][["task", "model", "TN", "FP", "FN", "TP", "F1", "AUC", "params"]].to_string(index=False))
    print(CV.to_string(index=False)); print(PR[PR.metric == "F1"].to_string(index=False) if len(PR) else "no CV pairs yet"); print(S)

if __name__ == "__main__": main()
