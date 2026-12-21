"""Collate results_edaic/timing/*.json into classical_timing_table.csv and a log-scale bar chart."""
import json, glob, os, sys
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.environ.get("EDAIC_OUT", "results_edaic"); D = f"{R}/timing"; rows = []
for t, name in [("corpus_dep", "Depression"), ("corpus_ptsd", "PTSD")]:
    r = json.load(open(f"{D}/{t}_rfecv.json")); f = json.load(open(f"{D}/{t}_final.json"))
    for m in ["LR", "RF", "SVM", "MLP"]:
        s = json.load(open(f"{D}/{t}_search_{m}.json"))["models"][m]; fm = f["models"][m]
        rows.append({"Target": name, "Model": m, "n_train": f["n_train"], "n_after_SMOTE": f["n_train_after_smote"],
                     "features": r["n_selected"], "final_fit_ms": round(fm["fit_wall_s_median"] * 1000, 1),
                     "final_fit_range_ms": f"{fm['fit_wall_s_min']*1000:.1f}-{fm['fit_wall_s_max']*1000:.1f}",
                     "predict_ms_55": round(fm["predict_ms_median"], 2), "search_100_fits_s": round(s["search_wall_s"], 2),
                     "RFECV_once_s": round(r["rfecv_wall_s"], 1),
                     "nested_total_s": round(6 * r["rfecv_wall_s"] + s["search_wall_s"] + fm["fit_wall_s_median"], 1)})
T = pd.DataFrame(rows); T.to_csv(f"{R}/classical_timing_table.csv", index=False); print(T.to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for j, (col, lab) in enumerate([("final_fit_ms", "Final fit of selected model (ms, median of 10)"), ("search_100_fits_s", "Hyperparameter search, 100 fits (s)")]):
    for i, (tg, c) in enumerate([("Depression", "#009E73"), ("PTSD", "#CC79A7")]):
        v = T[T.Target == tg][col].to_numpy(); ax[j].bar(np.arange(4) + (i - .5) * .38, v, .38, color=c, label=tg)
        for x, y in zip(np.arange(4) + (i - .5) * .38, v): ax[j].text(x, y * 1.1, f"{y:g}", ha="center", fontsize=7)
    ax[j].set_yscale("log"); ax[j].set_xticks(range(4)); ax[j].set_xticklabels(["LR", "RF", "SVM", "MLP"]); ax[j].set_ylabel(lab, fontsize=9)
ax[0].legend(fontsize=8); ax[0].set_title("A. Training time, final model"); ax[1].set_title("B. Tuning cost (20 candidates x 5 folds)")
fig.suptitle("Single-thread CPU time, AMD EPYC 9R14; n_train = 220 (post-SMOTE 334 / 300)", fontsize=9)
fig.tight_layout(); os.makedirs(f"{R}/figures", exist_ok=True); fig.savefig(f"{R}/figures/training_time_by_algorithm.png", dpi=200)
