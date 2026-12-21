"""Aggregate the pre-registered deep / entangled follow-up (deep_vqc.py; PREREGISTRATION_deep_vqc.md).

Writes <out>/deep/{cv_summary.csv, paired.csv, selected_params.csv, heldout.csv, optimizers.csv, optimizers_paired.csv, summary.json}.
Statistics exactly as in the article: Nadeau-Bengio corrected resampled t-test over the 25 outer folds of 5x5 CV
(n_test/n_train correction), Holm adjustment within each data set and metric over the pre-registered family
{VQC-T, QSVC-DEEP} x {LR, SVM-RBF, MLP} (6 comparisons), and two one-sided tests (TOST) of equivalence within +-0.05
(the corrected 90% confidence interval of the mean difference inside the margin). A pre-registered global Holm adjustment
over all 48 primary comparisons (4 data sets x 2 metrics x 6) is reported as well.
Optimizer ablation (secondary): every optimizer vs Adam (4 comparisons) and every optimizer-trained VQC-T vs LR, SVM-RBF and
MLP (15 comparisons), each family Holm-adjusted within data set and metric.
Usage: python src/deep_vqc_aggregate.py [--config config/config_edaic.json]"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G
from classical_pipeline_analysis import corrected_t
from qnn_hybrid_aggregate import holm

DS = {"corpus_dep": "Depression (E-DAIC)", "corpus_ptsd": "PTSD (E-DAIC)", "dass_dep": "Depression (DASS-42)", "dass_anx": "Anxiety (DASS-42)"}
FOLDS = [f"{r}_{f}" for r in range(5) for f in range(5)]
QUANTUM = ["VQC-T", "QSVC-DEEP"]; CLASSICAL = ["LR", "SVM-RBF", "MLP"]
FAMILY = [(q, c) for q in QUANTUM for c in CLASSICAL]
OPTIMIZERS = ["Adam", "SGD-M", "L-BFGS-B", "COBYLA", "SPSA"]
MARGIN = 0.05
ARTICLE_VQC = {"corpus_dep": {"F1": .426, "AUC": .627}, "corpus_ptsd": {"F1": .475, "AUC": .632}}   # untuned VQC of the article (Table 2)

def bacc(y, p): y, p = np.asarray(y), np.asarray(p); return (p[y == 1].mean() + 1 - p[y == 0].mean()) / 2

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); a = ap.parse_args(); G.init(a.config)
    R = {}
    for p in glob.glob(os.path.join(G.OUT, "deep_tasks", "*.json")):
        r = json.load(open(p)); R[(r["ds"], r["fold"])] = r
    od = os.path.join(G.OUT, "deep"); os.makedirs(od, exist_ok=True)
    cv, pr, sel, ho, oc, op = [], [], [], [], [], []
    for ds, lab in DS.items():
        if (ds, "H") in R:
            for m, v in R[(ds, "H")]["models"].items():
                ho.append(dict(dataset=lab, model=m, F1=v["F1"], AUC=v["AUC"], BAcc=bacc(R[(ds, "H")]["y"], v["pred"]), params=json.dumps(v["params"])))
        folds = [f for f in FOLDS if (ds, f) in R]
        if len(folds) < 25: print(lab, "incomplete:", len(folds), "of 25 CV folds"); continue
        M = {met: {m: np.array([R[(ds, f)]["models"][m][met] for f in folds]) for m in QUANTUM + CLASSICAL} for met in ("F1", "AUC")}
        M["BAcc"] = {m: np.array([bacc(R[(ds, f)]["y"], R[(ds, f)]["models"][m]["pred"]) for f in folds]) for m in QUANTUM + CLASSICAL}
        ntr = np.mean([R[(ds, f)]["n_tr"] for f in folds]); nte = np.mean([R[(ds, f)]["n_va"] for f in folds])
        for m in QUANTUM + CLASSICAL:
            v0 = [R[(ds, f)]["models"][m] for f in folds]
            row = dict(dataset=lab, model=m, family="quantum" if m in QUANTUM else "classical",
                       **{f"{met}_mean": M[met][m].mean() for met in ("F1", "AUC", "BAcc")}, **{f"{met}_sd": M[met][m].std(ddof=1) for met in ("F1", "AUC", "BAcc")},
                       fit_s=np.mean([v["fit_s"] for v in v0]), tune_s=np.mean([v["tune_s"] for v in v0]))
            if m == "VQC-T": row.update(n_params=np.mean([v["n_params"] for v in v0]), n_cnot=np.mean([v["n_cnot"] for v in v0]), train_f1=np.mean([v["train_f1"] for v in v0]))
            if m == "QSVC-DEEP": row.update(kernel_offdiag_mean=np.mean([v["kernel_offdiag_mean"] for v in v0]))
            cv.append(row)
            if m in QUANTUM:
                keys = ("L", "ent") if m == "VQC-T" else ("r", "ent")
                for k_, n_ in pd.Series([tuple(v["params"][k] for k in keys) for v in v0]).value_counts().items():
                    sel.append(dict(dataset=lab, model=m, **dict(zip(keys, k_)), folds_selected=int(n_)))
        for met in ("F1", "AUC"):
            rows = []
            for q, c in FAMILY:
                d = M[met][q] - M[met][c]; md, t, p = corrected_t(d, ntr, nte, 5, 5); se = np.sqrt((1 / 25 + nte / ntr) * d.var(ddof=1))
                lo90, hi90 = md - stats.t.ppf(.95, 24) * se, md + stats.t.ppf(.95, 24) * se
                rows.append(dict(dataset=lab, metric=met, model=q, reference=c, mean_diff=md,
                                 ci95_lo=md - stats.t.ppf(.975, 24) * se, ci95_hi=md + stats.t.ppf(.975, 24) * se, t=t, p=p if np.isfinite(p) else 1.0,
                                 equivalent_005=bool(lo90 > -MARGIN and hi90 < MARGIN), min_margin=float(max(abs(lo90), abs(hi90))),
                                 wins=int((d > 0).sum()), losses=int((d < 0).sum())))
            for r, h in zip(rows, holm([r["p"] for r in rows])): r["p_holm"] = h; r["quantum_better"] = bool(h < .05 and r["mean_diff"] > 0); r["quantum_worse"] = bool(h < .05 and r["mean_diff"] < 0)
            pr += rows
        # optimizer ablation
        O = {met: {o: np.array([R[(ds, f)]["optimizers"][o][met] for f in folds]) for o in OPTIMIZERS} for met in ("F1", "AUC")}
        for o in OPTIMIZERS:
            v0 = [R[(ds, f)]["optimizers"][o] for f in folds]
            oc.append(dict(dataset=lab, optimizer=o, F1_mean=O["F1"][o].mean(), F1_sd=O["F1"][o].std(ddof=1), AUC_mean=O["AUC"][o].mean(),
                           AUC_sd=O["AUC"][o].std(ddof=1), train_loss=np.mean([v["train_loss"] for v in v0]),
                           n_loss_evals=np.mean([v["n_loss_evals"] for v in v0]), fit_s=np.mean([v["fit_s"] for v in v0])))
        for met in ("F1", "AUC"):
            for fam, pairs_ in (("vs Adam", [(o, "Adam") for o in OPTIMIZERS[1:]]), ("vs classical", [(o, c) for o in OPTIMIZERS for c in CLASSICAL])):
                rows = []
                for o, c in pairs_:
                    d = O[met][o] - (O[met][c] if c in O[met] else M[met][c]); md, t, p = corrected_t(d, ntr, nte, 5, 5)
                    rows.append(dict(dataset=lab, metric=met, family=fam, optimizer=o, reference=c, mean_diff=md, p=p if np.isfinite(p) else 1.0))
                for r, h in zip(rows, holm([r["p"] for r in rows])): r["p_holm"] = h; r["significant"] = bool(h < .05)
                op += rows
    P = pd.DataFrame(pr)
    if len(P): P["p_holm_global"] = holm(P["p"].to_numpy())
    pd.DataFrame(cv).to_csv(os.path.join(od, "cv_summary.csv"), index=False); P.to_csv(os.path.join(od, "paired.csv"), index=False)
    pd.DataFrame(sel).to_csv(os.path.join(od, "selected_params.csv"), index=False)
    pd.DataFrame(oc).to_csv(os.path.join(od, "optimizers.csv"), index=False); OP = pd.DataFrame(op); OP.to_csv(os.path.join(od, "optimizers_paired.csv"), index=False); pd.DataFrame(ho).to_csv(os.path.join(od, "heldout.csv"), index=False)
    S = {}
    if len(P):
        S = dict(n_comparisons=int(len(P)), n_quantum_better=int(P.quantum_better.sum()), n_quantum_worse=int(P.quantum_worse.sum()),
                 n_quantum_better_global_holm=int(((P.p_holm_global < .05) & (P.mean_diff > 0)).sum()),
                 n_equivalent_005=int(P.equivalent_005.sum()), largest_positive_diff=P.loc[P.mean_diff.idxmax()][["dataset", "metric", "model", "reference", "mean_diff", "p_holm"]].to_dict())
        C = pd.DataFrame(cv); best = {}
        for lab in C.dataset.unique():
            c = C[C.dataset == lab]; best[lab] = dict(best_quantum_F1=float(c[c.family == "quantum"].F1_mean.max()), best_classical_F1=float(c[c.family == "classical"].F1_mean.max()))
        S["best_by_dataset"] = best
        S["article_untuned_VQC"] = {DS[k]: v for k, v in ARTICLE_VQC.items()}
        if len(OP):
            vc = OP[OP.family == "vs classical"]
            S["optimizers"] = dict(n_vs_classical=int(len(vc)), n_optimizer_vqc_better_than_classical=int((vc.significant & (vc.mean_diff > 0)).sum()),
                                   n_optimizer_vqc_worse_than_classical=int((vc.significant & (vc.mean_diff < 0)).sum()),
                                   n_optimizer_differs_from_adam=int(OP[(OP.family == "vs Adam")].significant.sum()))
    json.dump(S, open(os.path.join(od, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float))
    if len(P): print(P[["dataset", "metric", "model", "reference", "mean_diff", "p_holm", "equivalent_005"]].round(3).to_string(index=False))

if __name__ == "__main__": main()
