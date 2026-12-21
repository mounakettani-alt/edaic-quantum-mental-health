"""Check every number printed in the article's follow-up section (Sect. 3.5, Table 5, the follow-up row of Table 6 and the
related sentences in the Methods and Discussion) against the result files of the pre-registered DASS-42 follow-up.

Usage: python src/verify_deep_claims.py [results_dir]
  results_dir  a rerun's results_edaic (with deep_tasks/ and deep/), or reference_results/deep_followup_dass (default).
               From a rerun, the fold-level summary deep/fold_summary.csv is written (one row per fold and model: settings
               and metrics, no respondent-level data); the repository holds only that summary, not the task files.
Exit status 1 if any check fails."""
import collections, glob, json, os, sys
import numpy as np, pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join("reference_results", "deep_followup_dass")
A = os.path.join(D, "deep") if os.path.isdir(os.path.join(D, "deep")) else D
P = pd.read_csv(os.path.join(A, "paired.csv")); O = pd.read_csv(os.path.join(A, "optimizers_paired.csv"))
OC = pd.read_csv(os.path.join(A, "optimizers.csv")); C = pd.read_csv(os.path.join(A, "cv_summary.csv")); G = pd.read_csv(os.path.join(A, "gradient_variance.csv"))
def bacc(y, p): y, p = np.asarray(y), np.asarray(p); return (p[y == 1].mean() + 1 - p[y == 0].mean()) / 2
TASKS = sorted(glob.glob(os.path.join(D, "deep_tasks", "deep__dass*.json")))
if TASKS:   # build the fold-level summary from a rerun's task files
    rec = []
    for f in TASKS:
        r = json.load(open(f))
        for m, v in r["models"].items():
            rec.append(dict(ds=r["ds"], fold=r["fold"], model=m, F1=v["F1"], AUC=v["AUC"], BAcc=bacc(r["y"], v["pred"]), inner_cv_f1=v["inner_cv_f1"],
                            train_f1=v.get("train_f1", np.nan), pos_rate=float(np.mean(v["pred"])), prevalence=float(np.mean(r["y"])), n_tr=r["n_tr"], n_va=r["n_va"],
                            **{k: v["params"].get(k, np.nan) for k in ("L", "ent", "b", "r", "bandwidth", "C")}))
    FS = pd.DataFrame(rec); FS.to_csv(os.path.join(A, "fold_summary.csv"), index=False)
else:
    FS = pd.read_csv(os.path.join(A, "fold_summary.csv"))
F = FS[FS.fold != "H"]
CV = {ds: F[F.ds == ds] for ds in ("dass_dep", "dass_anx")}
REF = json.load(open(os.path.join("reference_results", "quantum_reference_values.json")))
rows, fails = [], 0
def chk(what, got, want, dp=3):
    global fails
    ok = round(float(got), dp) == round(float(want), dp) if not isinstance(want, tuple) else want[0] <= got <= want[1]
    fails += not ok; rows.append((what, got, want, "PASS" if ok else "FAIL"))
lab = {"dass_dep": "Depression (DASS-42)", "dass_anx": "Anxiety (DASS-42)"}
mean = lambda ds, m, col: float(CV[ds][CV[ds].model == m][col].mean())

# replication of Table 2 and completeness
chk("folds per target", min(CV[ds][CV[ds].model == "LR"].fold.nunique() for ds in CV), 25, 0)
for ds in CV:
    for m in ("LR", "SVM-RBF", "MLP"):
        for met in ("F1", "AUC"):
            chk(f"{ds} {m} {met} = Table 2", mean(ds, m, met), REF[f"qdl_cv/{lab[ds]}/{m}/{met}_mean"])
# primary family
chk("comparisons", len(P), 24, 0); chk("favouring quantum", int(P.quantum_better.sum()), 0, 0)
q = P[P.model == "QSVC-DEEP"]; v = P[P.model == "VQC-T"]
chk("DEEP F1 diff min", q[q.metric == "F1"].mean_diff.min(), -0.010); chk("DEEP F1 diff max", q[q.metric == "F1"].mean_diff.max(), 0.015)
chk("DEEP F1 Holm p min", q[q.metric == "F1"].p_holm.min(), .849)
chk("DEEP F1 equivalent (of 6)", int(q[q.metric == "F1"].equivalent_005.sum()), 6, 0); chk("DEEP AUC equivalent (of 6)", int(q[q.metric == "AUC"].equivalent_005.sum()), 4, 0)
chk("DEEP F1 largest 90% bound", q[q.metric == "F1"].min_margin.max(), 0.039)
chk("DEEP AUC diff (abs) min", -q[q.metric == "AUC"].mean_diff.max(), 0.009); chk("DEEP AUC diff (abs) max", -q[q.metric == "AUC"].mean_diff.min(), 0.027)
chk("DEEP AUC Holm p min", q[q.metric == "AUC"].p_holm.min(), .392)
for ds, b in (("dass_dep", .763), ("dass_anx", .785)): chk(f"DEEP BAcc {ds}", C[(C.dataset == lab[ds]) & (C.model == "QSVC-DEEP")].BAcc_mean.iloc[0], b)
cb = C[C.family == "classical"].BAcc_mean; chk("classical BAcc min", cb.min(), .784); chk("classical BAcc max", cb.max(), .820)
for ds, n1, nb in (("dass_dep", 23, 18), ("dass_anx", 19, 20)):
    q_ = CV[ds][CV[ds].model == "QSVC-DEEP"]
    chk(f"DEEP r=1 folds {ds}", int((q_.r == 1).sum()), n1, 0); chk(f"DEEP b<=0.25 folds {ds}", int((q_.bandwidth <= 0.25).sum()), nb, 0)
chk("VQC F1 diff (abs) min", -v[v.metric == "F1"].mean_diff.max(), 0.147); chk("VQC F1 diff (abs) max", -v[v.metric == "F1"].mean_diff.min(), 0.168)
chk("VQC AUC diff (abs) min", -v[v.metric == "AUC"].mean_diff.max(), 0.223); chk("VQC AUC diff (abs) max", -v[v.metric == "AUC"].mean_diff.min(), 0.254)
chk("VQC Holm p max", v.p_holm.max(), .007); chk("VQC all worse", int(v.quantum_worse.sum()), 12, 0)
chk("VQC global Holm p max", v.p_holm_global.max(), .022)
for ds, l1, l46 in (("dass_dep", 8, 16), ("dass_anx", 14, 8)):
    L = collections.Counter(CV[ds][CV[ds].model == "VQC-T"].L.astype(int))
    chk(f"VQC L=1 folds {ds}", L[1], l1, 0); chk(f"VQC L=4 or 6 folds {ds}", L[4] + L[6], l46, 0)
chk("VQC b=0.5 folds (of 50)", int((F[F.model == "VQC-T"].b == 0.5).sum()), 50, 0)
for ds, tr, inn, te, pr, pv in (("dass_dep", .824, .721, .690, .572, .655), ("dass_anx", .793, .702, .677, .546, .630)):
    chk(f"VQC train F1 {ds}", mean(ds, "VQC-T", "train_f1"), tr); chk(f"VQC inner F1 {ds}", mean(ds, "VQC-T", "inner_cv_f1"), inn)
    chk(f"VQC test F1 {ds}", mean(ds, "VQC-T", "F1"), te); chk(f"VQC positive rate {ds}", mean(ds, "VQC-T", "pos_rate"), pr)
    chk(f"prevalence {ds}", mean(ds, "VQC-T", "prevalence"), pv)
for ds, f in (("Depression (DASS-42)", .839), ("Anxiety (DASS-42)", .837)): chk(f"QNN-RU F1 {ds} (Table 2)", REF[f"qdl_cv/{ds}/QNN-RU/F1_mean"], f)
for ds, f in (("dass_dep", .853), ("dass_anx", .835)): chk(f"best quantum F1 {ds}", C[(C.dataset == lab[ds]) & (C.family == "quantum")].F1_mean.max(), f)
for ds, f in (("dass_dep", .852), ("dass_anx", .845)): chk(f"best classical F1 {ds}", C[(C.dataset == lab[ds]) & (C.family == "classical")].F1_mean.max(), f)
# optimizers
va = O[(O.family == "vs Adam") & (O.metric == "F1")]
chk("optimizer F1 diff vs Adam min", va.mean_diff.min(), -0.095); chk("optimizer F1 diff vs Adam max", va.mean_diff.max(), 0.008)
chk("optimizer vs Adam smallest Holm p (F1 and AUC)", O[O.family == "vs Adam"].p_holm.min(), .091)
vc = O[O.family == "vs classical"]; chk("optimizer-VQC vs classical: significantly worse", int((vc.significant & (vc.mean_diff < 0)).sum()), 60, 0)
chk("optimizer-VQC vs classical: Holm p max", vc.p_holm.max(), .007)
for ds, a, l in (("Depression (DASS-42)", .405, .358), ("Anxiety (DASS-42)", .456, .416)):
    o = OC[OC.dataset == ds].set_index("optimizer")
    chk(f"Adam train loss {ds}", o.loc["Adam", "train_loss"], a); chk(f"L-BFGS-B train loss {ds}", o.loc["L-BFGS-B", "train_loss"], l)
    chk(f"L-BFGS-B lowest loss {ds}", float(o.train_loss.idxmin() == "L-BFGS-B"), 1, 0)
    chk(f"L-BFGS-B test F1 below Adam {ds}", float(o.loc["L-BFGS-B", "F1_mean"] < o.loc["Adam", "F1_mean"]), 1, 0)
for ds, f in (("Depression (DASS-42)", .596), ("Anxiety (DASS-42)", .611)):
    o = OC[OC.dataset == ds].set_index("optimizer"); chk(f"SPSA F1 {ds}", o.loc["SPSA", "F1_mean"], f); chk(f"SPSA weakest {ds}", float(o.F1_mean.idxmin() == "SPSA"), 1, 0)
u = G[G.init == "uniform"].groupby("L").grad_var_mean.mean()
chk("gradient variance (uniform) min over L, x1e-5", u.min() * 1e5, 4.0, 1); chk("gradient variance (uniform) max over L, x1e-5", u.max() * 1e5, 4.6, 1)
chk("parameters at L=1", G[G.L == 1].n_params.iloc[0], 24, 0); chk("parameters at L=12", G[G.L == 12].n_params.iloc[0], 156, 0)

for r in rows:
    if r[3] == "FAIL": print("FAIL", r)
print(f"{len(rows) - fails} PASS, {fails} FAIL (follow-up claims vs {D})")
sys.exit(1 if fails else 0)
