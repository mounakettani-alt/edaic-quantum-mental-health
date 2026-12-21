"""Figure for the revision: (A) factorial leakage decomposition, (B) held-out F1 with CIs,
(C) repeated-CV F1 by label definition. Reads results_edaic/*.csv; writes <results_dir>/figures/."""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ.get("EDAIC_OUT", "results_edaic")
OUT = os.path.join(R, "figures")
os.makedirs(OUT, exist_ok=True)
fac = pd.read_csv(f"{R}/classical_leakage_factorial.csv")
t1 = pd.read_csv(f"{R}/classical_heldout.csv")
folds = pd.read_csv(f"{R}/classical_repeated_cv_folds.csv")

fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
# Panel A
order = [("in", "in"), ("out", "in"), ("in", "out_orig"), ("out", "out_orig"), ("in", "out_all"), ("out", "out_all")]
lab = ["Sel-in\nSMOTE-in\n(clean)", "Sel-out\nSMOTE-in", "Sel-in\nSMOTE-pre\nreal val", "Sel-out\nSMOTE-pre\nreal val", "Sel-in\nSMOTE-pre\nsynth val", "Sel-out\nSMOTE-pre\nsynth val\n(original)"]
x = np.arange(len(order)); w = 0.38
cols = {"leakfree": "#0072B2", "original": "#D55E00"}
for j, hp in enumerate(["leakfree", "original"]):
    v = [fac[(fac.selection == s) & (fac.smote == m) & (fac.hparams == hp)] for s, m in order]
    ax[0].bar(x + (j - .5) * w, [r.F1_as_scored.iloc[0] for r in v], w, yerr=[r.F1_sd.iloc[0] for r in v],
              color=cols[hp], capsize=2, label=f"{hp} hyperparameters")
ax[0].set_xticks(x); ax[0].set_xticklabels(lab, fontsize=7)
ax[0].set_ylabel("Mean CV F1 (5x5, depression SVM)"); ax[0].set_ylim(0, 1.05)
ax[0].set_title("A. Factorial leakage decomposition"); ax[0].legend(fontsize=8, loc="upper left")
# Panel B
tc = t1.columns
f1c = [c for c in tc if c.startswith("F1")][0]
def parse(s):
    a, b = str(s).split("[")
    lo, hi = b.strip("] ").split(",")
    return float(a), float(lo), float(hi)
models = ["LR", "RF", "SVM", "MLP"]
for j, (tg, colr) in enumerate([("Depression", "#009E73"), ("PTSD", "#CC79A7")]):
    sub = t1[t1.Target == tg].set_index("Model").loc[models]
    vals = [parse(s) for s in sub[f1c]]
    m = np.array([v[0] for v in vals]); lo = m - np.array([v[1] for v in vals]); hi = np.array([v[2] for v in vals]) - m
    ax[1].errorbar(np.arange(4) + (j - .5) * .25, m, yerr=[lo, hi], fmt="o", color=colr, capsize=3, label=tg)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(models); ax[1].set_ylim(0.3, 1.02)
ax[1].set_ylabel("Held-out test F1 (bootstrap 95% CI)"); ax[1].set_title("B. Held-out test (n = 55)")
ax[1].legend(fontsize=8)
# Panel C
cfgs = [c for c in ["corpus_dep", "cutoff_dep", "corpus_ptsd", "cutoff_ptsd", "dsm_ptsd"] if c in folds.cfg.unique()]
for j, m in enumerate(models):
    mu = [folds[(folds.cfg == c) & (folds.model == m)].F1.mean() for c in cfgs]
    ax[2].bar(np.arange(len(cfgs)) + (j - 1.5) * .2, mu, .2, label=m)
ax[2].set_xticks(range(len(cfgs))); ax[2].set_xticklabels(cfgs, fontsize=8, rotation=15)
ax[2].set_ylim(0, 1); ax[2].set_ylabel("Mean 5x5 CV F1 (tuning inside CV)")
ax[2].set_title("C. Repeated CV by label definition"); ax[2].legend(fontsize=7, ncol=4)
fig.tight_layout()
fig.savefig(f"{OUT}/edaic_revision_results.png", dpi=200)
print("saved")
