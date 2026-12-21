"""Sensitivity analysis: prevalence-preserving DASS-42 subsample (primary) vs joint-severity-profile balanced subsample.
Uses the held-out split H and the full 5x5 repeated stratified CV (folds 0_0..4_4) for both designs.
Paired quantum/hybrid-vs-reference comparisons (F1 and AUC) use the Nadeau-Bengio corrected t (r=5, k=5) with Holm within
data set x metric, exactly as in the main benchmark. Counts in the summary refer to the balanced sample only.
Output: results_edaic/qdl/sensitivity_balanced.csv, sensitivity_paired.csv, sensitivity_summary.json"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classical_pipeline_analysis import corrected_t
from qnn_hybrid_aggregate import FAMILY, holm
import dass_data as DS

OUT = os.environ.get("RESULTS", "results_edaic")
FOLDS = [f"{r}_{f}" for r in range(5) for f in range(5)]
PAIRS = {"dep": ("dass_dep", "dassbal_dep"), "anx": ("dass_anx", "dassbal_anx")}

def load(ds):
    R = {}
    for fid in ["H"] + FOLDS:
        p = os.path.join(OUT, "qdl_tasks", f"qdl__{ds}__{fid}.json")
        if not os.path.exists(p): raise SystemExit(f"missing {p}")
        R[fid] = json.load(open(p))
    return R

def corr(f):
    sc = lambda its: (f[[f"Q{i}A" for i in its]].to_numpy(float) - 1).sum(1)
    d, a, s = sc(DS.D), sc(DS.A), sc(DS.S)
    return dict(r_DA=float(np.corrcoef(d, a)[0, 1]), r_DS=float(np.corrcoef(d, s)[0, 1]), r_AS=float(np.corrcoef(a, s)[0, 1]))

rows, prs, summ = [], [], {}
f = DS.load_filtered(); bal, nk, no = DS.balanced_pool(f)
summ["filtered_n"] = int(len(f)); summ["balanced_pool_n"] = int(len(bal)); summ["profiles_kept"] = nk; summ["profiles_observed"] = no
for tgt, (ds0, ds1) in PAIRS.items():
    for ds in (ds0, ds1):
        X, y, idx = DS.dataset(ds); summ[f"{ds}_prevalence"] = float(y.mean()); summ[f"{ds}_corr"] = corr(f.loc[idx])
        R = load(ds); models = list(R["H"]["models"])
        for m in models:
            cvf = np.array([R[k]["models"][m]["F1"] for k in FOLDS]); cva = np.array([R[k]["models"][m]["AUC"] for k in FOLDS])
            yy = [np.array(R[k]["y"]) for k in FOLDS]; pp_ = [np.array(R[k]["models"][m]["pred"]) for k in FOLDS]
            sens = np.array([p_[y_ == 1].mean() for y_, p_ in zip(yy, pp_)]); spec = np.array([1 - p_[y_ == 0].mean() for y_, p_ in zip(yy, pp_)])
            posr = np.array([p_.mean() for p_ in pp_]); f1_allpos = np.mean([2 * y_.mean() / (1 + y_.mean()) for y_ in yy])
            rows.append(dict(target=tgt, dataset=ds, design="balanced" if "bal" in ds else "primary", model=m,
                             heldout_F1=R["H"]["models"][m]["F1"], heldout_AUC=R["H"]["models"][m]["AUC"],
                             cv_F1_mean=cvf.mean(), cv_F1_sd=cvf.std(ddof=1), cv_AUC_mean=cva.mean(), cv_AUC_sd=cva.std(ddof=1),
                             cv_sens=sens.mean(), cv_spec=spec.mean(), cv_bacc=((sens + spec) / 2).mean(), pos_rate=posr.mean(),
                             folds_pos_rate_gt_097=int((posr > .97).sum()), F1_all_positive=f1_allpos))
        ntr = np.mean([R[k]["n_tr"] for k in FOLDS]); nte = np.mean([R[k]["n_va"] for k in FOLDS]); J = len(FOLDS)
        for met in ("F1", "AUC"):
            tmp = []
            for q, c in FAMILY:
                if q not in models or c not in models: continue
                d = np.array([R[k]["models"][q][met] - R[k]["models"][c][met] for k in FOLDS])
                m_, t, p = corrected_t(d, ntr, nte, 5, 5); p = 1.0 if not np.isfinite(p) else p
                hw = stats.t.ppf(.975, J - 1) * np.sqrt((1 / J + nte / ntr) * d.var(ddof=1))
                tmp.append(dict(target=tgt, dataset=ds, metric=met, quantum=q, reference=c, diff=m_, ci_lo=m_ - hw, ci_hi=m_ + hw,
                                t=t, p=p, wins=int((d > 0).sum()), losses=int((d < 0).sum())))
            for r_, ph in zip(tmp, holm([r_["p"] for r_ in tmp])): r_["p_holm"] = ph
            prs += tmp
cv = pd.DataFrame(rows); pp = pd.DataFrame(prs); od = os.path.join(OUT, "qdl"); os.makedirs(od, exist_ok=True)
cv.to_csv(os.path.join(od, "sensitivity_balanced.csv"), index=False); pp.to_csv(os.path.join(od, "sensitivity_paired.csv"), index=False)
pb = pp[pp.dataset.str.contains("bal")]; QC = ~pb.reference.isin(["QSVC-ZZ", "VQC"])   # quantum/hybrid vs classical reference
summ["n_paired"] = int(len(pb)); summ["n_paired_quantum_vs_classical"] = int(QC.sum())
summ["n_holm_sig"] = int((pb.p_holm < .05).sum())
summ["n_holm_sig_quantum_better"] = int(((pb.p_holm < .05) & (pb["diff"] > 0) & QC).sum())
summ["n_holm_sig_quantum_worse"] = int(((pb.p_holm < .05) & (pb["diff"] < 0) & QC).sum())
summ["n_raw_p05_balanced"] = int((pb.p < .05).sum())
summ["significant_balanced"] = pb[pb.p_holm < .05][["target", "metric", "quantum", "reference", "diff", "p_holm"]].to_dict("records")
for tgt in PAIRS:
    for met in ("F1", "AUC"):
        w = cv[cv.target == tgt].pivot(index="model", columns="design", values=f"cv_{met}_mean")
        summ[f"{tgt}_mean_{met}_primary"] = float(w["primary"].mean()); summ[f"{tgt}_mean_{met}_balanced"] = float(w["balanced"].mean())
        summ[f"{tgt}_best_balanced_{met}_model"] = str(w["balanced"].idxmax()); summ[f"{tgt}_best_balanced_{met}"] = float(w["balanced"].max())
for ds in ("dassbal_dep", "dassbal_anx"):
    z = cv[cv.dataset == ds].set_index("model")
    summ[f"{ds}_F1_all_positive"] = float(z.F1_all_positive.iloc[0])
    summ[f"{ds}_models_below_all_positive_F1"] = int((z.cv_F1_mean < z.F1_all_positive).sum())
    for m in ("QSVC-ZZ", "LR", "SVM-RBF", "QCNN"):
        for c_ in ("cv_sens", "cv_spec", "cv_bacc", "pos_rate"): summ[f"{ds}_{m}_{c_}"] = float(z.loc[m, c_])
    summ[f"{ds}_best_bacc_model"] = str(z.cv_bacc.idxmax()); summ[f"{ds}_best_bacc"] = float(z.cv_bacc.max())
json.dump(summ, open(os.path.join(od, "sensitivity_summary.json"), "w"), indent=1)
pd.set_option("display.width", 220)
print(cv[cv.design == "balanced"][["dataset", "model", "cv_F1_mean", "cv_AUC_mean", "cv_sens", "cv_spec", "cv_bacc", "pos_rate", "folds_pos_rate_gt_097", "F1_all_positive"]].round(3).to_string(index=False))
print(pb[["target", "metric", "quantum", "reference", "diff", "ci_lo", "ci_hi", "p", "p_holm", "wins", "losses"]].round(3).to_string(index=False))
print(json.dumps(summ, indent=1))
