"""Aggregate the QML / QDL / hybrid benchmark (qdl_tasks) with the matched k=6 comparators.
E-DAIC matched comparators (SVM-RBF, LR, MLP, QSVC-ZZ, QSVC-Z, VQC) come from quantum_tasks (identical folds/seeds/preprocessing);
DASS-42 comparators are computed inside qdl_tasks.
Writes <out>/qdl/{cv_summary, paired, friedman, heldout, heldout_mcnemar, scaling}.csv and qdl_summary.json.
Statistics: Nadeau-Bengio corrected resampled t-test (5x5 CV, n_test/n_train correction) with Holm adjustment over the
pre-specified comparison family per dataset and metric; Friedman test over all models with fold as block and Nemenyi
critical difference (Demsar 2006); exact McNemar on held-out predictions (Holm within dataset)."""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G
from classical_pipeline_analysis import wilson, mcnemar_exact, corrected_t
from quantum_kernel_aggregate import boot_ci

DS = {"corpus_dep": "Depression (E-DAIC)", "corpus_ptsd": "PTSD (E-DAIC)", "dass_dep": "Depression (DASS-42)", "dass_anx": "Anxiety (DASS-42)"}
FOLDS = [f"{r}_{f}" for r in range(5) for f in range(5)]
QUANTUM = ["QNN-RU", "QCNN", "HYB-DQC", "HYB-KER", "QSVC-ZZ", "QSVC-Z", "VQC"]
CLASSICAL = ["LR", "SVM-RBF", "MLP", "LR-full", "MLP-full", "CL-TWIN"]
# pre-specified comparison family (quantum/hybrid model, classical reference)
FAMILY = ([(q, c) for q in ("QNN-RU", "QCNN") for c in ("LR", "SVM-RBF", "MLP")] +
          [("HYB-DQC", "CL-TWIN"), ("HYB-DQC", "LR-full"), ("HYB-DQC", "MLP-full"),
           ("HYB-KER", "SVM-RBF"), ("HYB-KER", "LR"), ("HYB-KER", "QSVC-ZZ"),
           ("QSVC-ZZ", "SVM-RBF"), ("QSVC-ZZ", "LR"), ("VQC", "MLP"), ("QNN-RU", "VQC")])

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj

def load(out):
    R = {}
    for p in glob.glob(os.path.join(out, "qdl_tasks", "*.json")):
        r = json.load(open(p)); R[(r["ds"], r["fold"])] = r
    for (ds, fid), r in R.items():
        if ds.startswith("dass"): continue
        for f in (f"qk__{ds}__{fid}__k6", f"vqc__{ds}__{fid}__k6"):
            q = json.load(open(os.path.join(out, "quantum_tasks", f + ".json")))
            assert q["y"] == r["y"], "fold mismatch"
            r["models"].update({m: v for m, v in q["models"].items() if m not in r["models"]})
    return R

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); a = ap.parse_args()
    G.init(a.config); R = load(G.OUT); od = os.path.join(G.OUT, "qdl"); os.makedirs(od, exist_ok=True); S = {}
    cv, pr, fr, ho, mc = [], [], [], [], []
    for ds, lab in DS.items():
        folds = [f for f in FOLDS if (ds, f) in R]
        if len(folds) < 25: print(ds, "incomplete", len(folds)); continue
        models = [m for m in QUANTUM + CLASSICAL if all(m in R[(ds, f)]["models"] for f in folds)]
        F = {m: np.array([R[(ds, f)]["models"][m]["F1"] for f in folds]) for m in models}
        A = {m: np.array([R[(ds, f)]["models"][m]["AUC"] for f in folds]) for m in models}
        ntr = np.mean([R[(ds, f)]["n_tr"] for f in folds]); nte = np.mean([R[(ds, f)]["n_va"] for f in folds])
        for m in models:
            v0 = [R[(ds, f)]["models"][m] for f in folds]
            yy = [np.asarray(R[(ds, f)]["y"]) for f in folds]; pr_ = [np.asarray(v["pred"]) for v in v0]
            se_ = np.array([p_[y_ == 1].mean() for y_, p_ in zip(yy, pr_)]); sp_ = np.array([1 - p_[y_ == 0].mean() for y_, p_ in zip(yy, pr_)])
            ba_ = (se_ + sp_) / 2; f1_allpos = float(np.mean([2 * y_.mean() / (1 + y_.mean()) for y_ in yy]))
            cv.append(dict(dataset=lab, model=m, family="quantum/hybrid" if m in QUANTUM else "classical",
                           F1_mean=F[m].mean(), F1_sd=F[m].std(ddof=1), AUC_mean=A[m].mean(), AUC_sd=A[m].std(ddof=1),
                           sens_mean=se_.mean(), sens_sd=se_.std(ddof=1), spec_mean=sp_.mean(), spec_sd=sp_.std(ddof=1),
                           bacc_mean=ba_.mean(), bacc_sd=ba_.std(ddof=1), pos_rate=float(np.mean([p_.mean() for p_ in pr_])), F1_all_positive=f1_allpos,
                           fit_s=np.mean([v["fit_s"] for v in v0]), tune_s=np.mean([v.get("tune_s", 0) for v in v0]),
                           n_params=np.mean([v["n_params"] for v in v0]) if "n_params" in v0[0] else np.nan,
                           train_acc=np.mean([v["train_acc"] for v in v0]) if "train_acc" in v0[0] else np.nan))
        for met, D in (("F1", F), ("AUC", A)):
            rows = []
            for q, c in FAMILY:
                if q in D and c in D:
                    d = D[q] - D[c]; m_, t, p = corrected_t(d, ntr, nte, 5, 5)
                    rows.append(dict(dataset=lab, metric=met, model=q, reference=c, mean_diff=m_, sd_diff=d.std(ddof=1),
                                     ci_lo=m_ - stats.t.ppf(.975, 24) * np.sqrt((1 / 25 + nte / ntr) * d.var(ddof=1)),
                                     ci_hi=m_ + stats.t.ppf(.975, 24) * np.sqrt((1 / 25 + nte / ntr) * d.var(ddof=1)),
                                     t=t, p=p, wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum())))
            adj = holm([r["p"] if np.isfinite(r["p"]) else 1.0 for r in rows])
            for r, h in zip(rows, adj): r["p_holm"] = h; r["significant"] = bool(h < .05); pr.append(r)
            M = np.column_stack([D[m] for m in models]); chi, pf = stats.friedmanchisquare(*M.T)
            rk = np.mean(stats.rankdata(-M, axis=1), 0); kq = len(models)
            q05 = stats.studentized_range.ppf(.95, kq, np.inf) / np.sqrt(2); cd = q05 * np.sqrt(kq * (kq + 1) / (6 * 25))
            m2 = [m for m in models if m != "VQC"]; M2 = np.column_stack([D[m] for m in m2]); chi2, pf2 = stats.friedmanchisquare(*M2.T)
            rk2 = np.mean(stats.rankdata(-M2, axis=1), 0); k2 = len(m2); cd2 = stats.studentized_range.ppf(.95, k2, np.inf) / np.sqrt(2) * np.sqrt(k2 * (k2 + 1) / (6 * 25))
            r2 = dict(zip(m2, rk2))
            for m, r_ in zip(models, rk): fr.append(dict(dataset=lab, metric=met, model=m, mean_rank=r_, friedman_chi2=chi, friedman_p=pf, nemenyi_cd=cd, k_models=kq,
                                                         mean_rank_noVQC=r2.get(m, np.nan), friedman_chi2_noVQC=chi2, friedman_p_noVQC=pf2, nemenyi_cd_noVQC=cd2, k_models_noVQC=k2))
        # held-out
        r = R.get((ds, "H"))
        if r:
            y = np.array(r["y"]); rows = []
            for m, v in r["models"].items():
                tn, fp, fn, tp = confusion_matrix(y, v["pred"], labels=[0, 1]).ravel(); n = tn + fp + fn + tp
                fci, aci = boot_ci(y, v["pred"], v["score"])
                ho.append(dict(dataset=lab, model=m, TN=tn, FP=fp, FN=fn, TP=tp, F1=v["F1"], F1_lo=fci[0], F1_hi=fci[1], AUC=v["AUC"], AUC_lo=aci[0], AUC_hi=aci[1],
                               sens=tp / (tp + fn), sens_lo=wilson(tp, tp + fn)[0], sens_hi=wilson(tp, tp + fn)[1],
                               spec=tn / (tn + fp), spec_lo=wilson(tn, tn + fp)[0], spec_hi=wilson(tn, tn + fp)[1],
                               params=json.dumps(v["params"]), fit_s=v["fit_s"], qiskit_err=v.get("qiskit_max_abs_err", np.nan)))
            for q, c in FAMILY:
                if q in r["models"] and c in r["models"]:
                    pq = np.array(r["models"][q]["pred"]) == y; pc = np.array(r["models"][c]["pred"]) == y
                    b, cc = int((pq & ~pc).sum()), int((~pq & pc).sum()); rows.append(dict(dataset=lab, model=q, reference=c, q_only=b, c_only=cc, p=mcnemar_exact(b, cc)))
            for x, h in zip(rows, holm([x["p"] for x in rows])): x["p_holm"] = h; mc.append(x)
    P = pd.DataFrame(pr)
    for name, d in (("cv_summary", cv), ("paired", pr), ("friedman", fr), ("heldout", ho), ("heldout_mcnemar", mc)):
        pd.DataFrame(d).to_csv(os.path.join(od, name + ".csv"), index=False)
    S["significant"] = P[P.significant].to_dict("records") if len(P) else []
    S["n_comparisons"] = int(len(P)); S["n_significant"] = int(P.significant.sum()) if len(P) else 0
    QC = P[P.reference.isin(CLASSICAL)] if len(P) else P   # quantum/hybrid vs classical only
    S["n_quantum_vs_classical"] = int(len(QC)); S["n_quantum_better_significant"] = int(((QC.significant) & (QC.mean_diff > 0)).sum()) if len(QC) else 0
    S["n_quantum_worse_significant"] = int(((QC.significant) & (QC.mean_diff < 0)).sum()) if len(QC) else 0
    json.dump(S, open(os.path.join(od, "qdl_summary.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(pd.DataFrame(cv).round(3).to_string()); print(P[["dataset", "metric", "model", "reference", "mean_diff", "p", "p_holm", "wins", "losses"]].round(4).to_string())
    print(pd.DataFrame(fr).round(3).to_string()); print(pd.DataFrame(mc).round(4).to_string())
if __name__ == "__main__": main()
