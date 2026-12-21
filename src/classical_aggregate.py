"""Aggregate results_edaic/tasks into the revision tables (CSV + markdown) and a figure."""
import json, os, glob, sys, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as g, classical_pipeline_analysis as E
from sklearn.metrics import confusion_matrix
g.init(sys.argv[1] if len(sys.argv) > 1 else "config/config_edaic.json"); T = os.path.join(g.OUT, "tasks"); OUT = g.OUT
def L(k):
    p = os.path.join(T, k + ".json"); return json.load(open(p)) if os.path.exists(p) else None
md = []
# ---- Table 1: held-out, exact leakage-free pipeline, Wilson + bootstrap
rows = []; mc = []
for cfg, t in [("corpus_dep", "Depression"), ("corpus_ptsd", "PTSD")]:
    r = L(f"outer__{cfg}__H")
    if not r: continue
    y = np.array(r["y"]); rng = np.random.RandomState(0); B = 10000; idx = rng.randint(0, len(y), (B, len(y)))
    for m, v in r["models"].items():
        p = np.array(v["pred"]); s = np.array(v["score"]); tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel(); w = E.wilson_table(tn, fp, fn, tp)
        Yb, Pb = y[idx], p[idx]; tpb = (Yb & Pb).sum(1); f1b = 2 * tpb / np.maximum(2 * tpb + (Pb & ~Yb.astype(bool)).sum(1) + (Yb.astype(bool) & ~Pb.astype(bool)).sum(1), 1)
        from sklearn.metrics import roc_auc_score
        aucb = [roc_auc_score(y[i], s[i]) for i in idx[:2000] if 0 < y[i].sum() < len(i)]
        rows.append({"Target": t, "Model": m, "TN/FP/FN/TP": f"{tn}/{fp}/{fn}/{tp}",
                     **{k.capitalize(): f"{a:.3f} [{lo:.3f}, {hi:.3f}]" for k, (a, lo, hi) in w.items()},
                     "F1": f"{v['F1']:.3f} [{np.percentile(f1b,2.5):.3f}, {np.percentile(f1b,97.5):.3f}]",
                     "AUC": f"{v['AUC']:.3f} [{np.percentile(aucb,2.5):.3f}, {np.percentile(aucb,97.5):.3f}]", "params": v["params"], "errors": int(fp + fn)})
    preds = {m: np.array(v["pred"]) for m, v in r["models"].items()}
    for m in preds:
        if m == "RF": continue
        b = int(((preds["RF"] == y) & (preds[m] != y)).sum()); c_ = int(((preds["RF"] != y) & (preds[m] == y)).sum())
        mc.append({"Target": t, "Comparison": f"RF vs {m}", "RF right / other wrong": b, "RF wrong / other right": c_, "Exact McNemar p": round(E.mcnemar_exact(b, c_), 3)})
T1 = pd.DataFrame(rows); T1.to_csv(f"{OUT}/classical_heldout.csv", index=False); pd.DataFrame(mc).to_csv(f"{OUT}/classical_heldout_mcnemar.csv", index=False)
if len(T1): md += ["## Table 1. Held-out test set (n = 55), exact leakage-free pipeline\n", T1.drop(columns=["params"]).to_markdown(index=False), "\n", pd.DataFrame(mc).to_markdown(index=False), "\n",
                   "Selected hyperparameters: " + "; ".join(f"{a} {b}: {c}" for a, b, c in T1[["Target", "Model", "params"]].values), "\n"]
# ---- original pipeline (CV on transformed data vs test)
o = []
for cfg, t in [("corpus_dep", "Depression"), ("corpus_ptsd", "PTSD")]:
    r = L(f"orig__{cfg}")
    if r:
        for m, v in r["models"].items(): o.append({"Target": t, "Model": m, "CV F1 (original)": round(v["cv_f1"], 3), "Test F1": round(v["test_F1"], 3), "Test AUC": round(v["test_AUC"], 3), "TN/FP/FN/TP": "/".join(map(str, v["cm"])), "params": v["params"]})
if o:
    O = pd.DataFrame(o); O.to_csv(f"{OUT}/classical_leakage_prone_pipeline.csv", index=False); md += ["## Original pipeline: CV F1 on SMOTE/RFECV-transformed training data vs test\n", O.to_markdown(index=False), "\n"]
# ---- repeated CV with tuning inside (Table 2) + paired tests
cvr = []
for cfg in g.CONFIGS:
    for rr in range(5):
        for f in range(5):
            r = L(f"cv__{cfg}__{rr}_{f}")
            if r:
                for m, v in r["models"].items(): cvr.append({"cfg": cfg, "rep": rr, "fold": f, "model": m, "F1": v["F1"], "AUC": v["AUC"], "n_tr": r["n_tr"], "n_va": r["n_va"], "n_feat": r["n_features"]})
CV = pd.DataFrame(cvr)
if len(CV):
    CV.to_csv(f"{OUT}/classical_repeated_cv_folds.csv", index=False)
    S = CV.groupby(["cfg", "model"]).agg(folds=("F1", "size"), F1=("F1", "mean"), F1_sd=("F1", "std"), AUC=("AUC", "mean"), AUC_sd=("AUC", "std"), features=("n_feat", "median")).round(3).reset_index()
    S.to_csv(f"{OUT}/classical_repeated_cv.csv", index=False); md += ["## Table 2 / Table 4. 5×5 repeated stratified CV, tuning inside each outer training fold\n", S.to_markdown(index=False), "\n"]
    tests = []
    for full, abl in [("corpus_dep", "corpus_dep_abl"), ("corpus_ptsd", "corpus_ptsd_abl")] + [(c, None) for c in g.CONFIGS if not c.endswith("abl")]:
        A = CV[CV.cfg == full].pivot_table(index=["rep", "fold"], columns="model", values=["F1", "AUC"])
        if abl:
            Bb = CV[(CV.cfg == abl)].pivot_table(index=["rep", "fold"], columns="model", values=["F1", "AUC"])
            j = A.index.intersection(Bb.index)
            if len(j) >= 3 and ("F1", "RF") in A:
                for met in ["F1", "AUC"]:
                    tests.append({"Set": full, "Comparison": "RF ablated − RF", "Metric": met, "Folds": len(j), **E.paired_summary(Bb.loc[j, (met, "RF")], A.loc[j, (met, "RF")], CV.n_tr.mean(), CV.n_va.mean(), 5, 5)})
            continue
        ms = sorted(set(CV[CV.cfg == full].model)); A = A.dropna()
        if len(A) < 3: continue
        for i in range(len(ms)):
            for k in range(i + 1, len(ms)):
                for met in ["F1", "AUC"]:
                    tests.append({"Set": full, "Comparison": f"{ms[i]} − {ms[k]}", "Metric": met, "Folds": len(A), **E.paired_summary(A[(met, ms[i])], A[(met, ms[k])], CV.n_tr.mean(), CV.n_va.mean(), 5, 5)})
    PT = pd.DataFrame(tests).round(4); PT.to_csv(f"{OUT}/classical_paired_tests.csv", index=False); md += ["## Paired tests on identical outer folds (Nadeau–Bengio corrected t, Wilcoxon, sign test)\n", PT.to_markdown(index=False), "\n"]
# ---- factorial
fr = []
for rr in range(5):
    for f in range(5):
        for sel in ("out", "in"):
            for smo in ("out_all", "out_orig", "in"):
                r = L(f"fact__{rr}_{f}_{sel}_{smo}")
                if r:
                    for h in ("original", "leakfree"):
                        v = r[h]; fr.append({"rep": rr, "fold": f, "selection": sel, "smote": smo, "hparams": h, "val_prev": r["val_prev"], "F1_as_scored": v["F1"],
                                             "F1_at_observed_prev": E.f1_at_prev(v["TPR"], v["FPR"], r["train_prev"]), "F1_at_50pct": E.f1_at_prev(v["TPR"], v["FPR"], 0.5), "TPR": v["TPR"], "FPR": v["FPR"]})
if fr:
    F = pd.DataFrame(fr); F.to_csv(f"{OUT}/classical_leakage_factorial_folds.csv", index=False)
    FS = F.groupby(["selection", "smote", "hparams"]).agg(folds=("F1_as_scored", "size"), val_prev=("val_prev", "mean"), F1_as_scored=("F1_as_scored", "mean"), F1_sd=("F1_as_scored", "std"),
                                                         F1_obs_prev=("F1_at_observed_prev", "mean"), F1_50=("F1_at_50pct", "mean"), TPR=("TPR", "mean"), FPR=("FPR", "mean")).round(3).reset_index()
    FS.to_csv(f"{OUT}/classical_leakage_factorial.csv", index=False); md += ["## Table 3. Factorial leakage ablation (depression, SVM, training split n = 220, 5×5 CV)\n", FS.to_markdown(index=False), "\n"]
open(f"{OUT}/revision_results.md", "w").write("\n".join(md)); print("\n".join(md)[:6000])
