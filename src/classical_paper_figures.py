"""Paper figures (PDF) and extra numbers for the revised manuscript.
Writes paper/analysis/fig_classical_confusion.pdf, fig_classical_roc.pdf, fig_classical_cv_vs_test.pdf, fig_classical_leakage_factorial.pdf,
and results_edaic/classical_paper_extras.json (fixed C=1000/gamma=1 SVM under the original pipeline; per-fold winner counts)."""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from ast import literal_eval
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
sys.path.insert(0, os.path.dirname(__file__)); import engine as G
G.init("config/config_edaic.json"); R = G.OUT; P = os.environ.get("PAPER_DIR", os.path.join("paper", "analysis")); os.makedirs(P, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
M = ["LR", "RF", "SVM", "MLP"]; T = [("corpus_dep", "Depression"), ("corpus_ptsd", "PTSD")]
H = {t: G.load(f"outer__{t}__H") for t, _ in T}
tolist = lambda v: v if isinstance(v, list) else literal_eval(v)
extras = {}
# Fig 1 confusion matrices + Fig 2 ROC
f1, a1 = plt.subplots(2, 4, figsize=(6.8, 3.4)); f2, a2 = plt.subplots(1, 2, figsize=(6.8, 3.0))
for i, (t, name) in enumerate(T):
    y = np.array(tolist(H[t]["y"]))
    for j, m in enumerate(M):
        d = H[t]["models"][m]; pr = np.array(tolist(d["pred"])); sc = np.array(tolist(d["score"]))
        cm = confusion_matrix(y, pr); ax = a1[i, j]; ax.imshow(cm, cmap="Blues", vmin=0, vmax=len(y))
        for (r, c), v in np.ndenumerate(cm): ax.text(c, r, v, ha="center", va="center", color="white" if v > 25 else "black", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["Neg", "Pos"]); ax.set_yticklabels(["Neg", "Pos"])
        ax.set_title(f"{name}: {m}", fontsize=8)
        if j == 0: ax.set_ylabel("True")
        if i == 1: ax.set_xlabel("Predicted")
        fp, tp, _ = roc_curve(y, sc); a2[i].plot(fp, tp, lw=1.2, label=f"{m} (AUC {roc_auc_score(y, sc):.3f})")
    a2[i].plot([0, 1], [0, 1], ":", c="grey", lw=.8); a2[i].set_title(name); a2[i].set_xlabel("False positive rate")
    a2[i].legend(loc="lower right", fontsize=7)
a2[0].set_ylabel("True positive rate"); f1.tight_layout(); f1.savefig(f"{P}/fig_classical_confusion.pdf"); f2.tight_layout(); f2.savefig(f"{P}/fig_classical_roc.pdf")
# Fig 3 CV vs test
orig = pd.read_csv(f"{R}/classical_leakage_prone_pipeline.csv"); f3, a3 = plt.subplots(1, 2, figsize=(6.8, 2.8), sharey=True)
for i, (t, name) in enumerate(T):
    o = orig[orig.Target == name].set_index("Model").loc[M]
    vals = [o["CV F1 (original)"].to_numpy(), o["Test F1"].to_numpy(),
            np.array([float(H[t]["models"][m]["inner_cv_f1"]) for m in M]), np.array([float(H[t]["models"][m]["F1"]) for m in M])]
    labs = ["Original CV", "Original test", "Leakage-free CV", "Leakage-free test"]; cols = ["#D55E00", "#E69F00", "#0072B2", "#56B4E9"]
    for k, (v, l, c) in enumerate(zip(vals, labs, cols)):
        x = np.arange(4) + (k - 1.5) * .2; a3[i].bar(x, v, .2, label=l, color=c)
        for xx, vv in zip(x, v): a3[i].text(xx, vv + .01, f"{vv:.2f}", ha="center", fontsize=5.5, rotation=90)
    a3[i].set_xticks(range(4)); a3[i].set_xticklabels(M); a3[i].set_title(name); a3[i].set_ylim(0, 1.15)
a3[0].set_ylabel("F1"); a3[1].legend(fontsize=6, loc="lower right"); f3.tight_layout(); f3.savefig(f"{P}/fig_classical_cv_vs_test.pdf")
# Fig 4 factorial
fac = pd.read_csv(f"{R}/classical_leakage_factorial.csv"); f4, a4 = plt.subplots(figsize=(6.8, 2.6))
order = [("in", "in"), ("out", "in"), ("in", "out_orig"), ("out", "out_orig"), ("in", "out_all"), ("out", "out_all")]
lab = ["Sel. inside\nSMOTE inside\n(leakage-free)", "Sel. outside\nSMOTE inside", "Sel. inside\nSMOTE before\nreal rows", "Sel. outside\nSMOTE before\nreal rows", "Sel. inside\nSMOTE before\nall rows", "Sel. outside\nSMOTE before\nall rows (original)"]
for j, (hp, c, nm) in enumerate([("leakfree", "#0072B2", "Leakage-free hyperparameters"), ("original", "#D55E00", r"RBF, $\gamma$=1, C=1000")]):
    v = [fac[(fac.selection == s) & (fac.smote == mm) & (fac.hparams == hp)].iloc[0] for s, mm in order]
    a4.bar(np.arange(6) + (j - .5) * .38, [r.F1_as_scored for r in v], .38, yerr=[r.F1_sd for r in v], color=c, capsize=2, label=nm, error_kw={"lw": .7})
a4.set_xticks(range(6)); a4.set_xticklabels(lab, fontsize=6.5); a4.set_ylabel("CV F1 (mean $\\pm$ SD, 25 folds)"); a4.set_ylim(0, 1.05)
a4.legend(fontsize=7, loc="upper left"); f4.tight_layout(); f4.savefig(f"{P}/fig_classical_leakage_factorial.pdf")
# Extra 1: fixed C=1000, gamma=1 SVM under the original pipeline (selection + SMOTE once on the training split)
X, y, tr, te = G.outer_folds("corpus_dep", "H"); sup = np.load(f"{R}/timing/corpus_dep_support.npy")
Xs, ys = SMOTE(random_state=G.SEED["smote"]).fit_resample(X[tr][:, sup], y[tr]); sc = StandardScaler().fit(Xs); Xs = sc.transform(Xs); Xt = sc.transform(X[te][:, sup])
clf = SVC(kernel="rbf", gamma=1.0, C=1000, max_iter=10**7, random_state=G.SEED["model"])
cvp = cross_val_predict(clf, Xs, ys, cv=StratifiedKFold(5, shuffle=True, random_state=G.SEED["search"]))
clf.fit(Xs, ys); pt = clf.predict(Xt); tn, fp, fn, tp = confusion_matrix(y[te], pt).ravel()
extras["svm_c1000_g1_original"] = {"cv_f1_on_smoted": float(f1_score(ys, cvp)), "test_f1": float(f1_score(y[te], pt)),
    "test_auc": float(roc_auc_score(y[te], clf.decision_function(Xt))), "cm": [int(tn), int(fp), int(fn), int(tp)]}
# Extra 2: per-fold winner counts in repeated CV
fo = pd.read_csv(f"{R}/classical_repeated_cv_folds.csv")
for cfg in ["corpus_dep", "corpus_ptsd"]:
    w = fo[fo.cfg == cfg].pivot_table(index=["rep", "fold"], columns="model", values="F1")
    extras[f"winners_{cfg}"] = w.idxmax(axis=1).value_counts().to_dict()
    extras[f"ranges_{cfg}"] = {m: [float(w[m].min()), float(w[m].max())] for m in M}
json.dump(extras, open(f"{R}/classical_paper_extras.json", "w"), indent=1); print(json.dumps(extras, indent=1))
