"""Aggregate the DASS-42 learning curve (learning_curve.py).
Per sample size n x target x model: mean/SD over the 5x2 CV folds of F1, AUC, balanced accuracy, specificity; tuning+fit time.
n = 400 comes from the main benchmark (nested-tuned, repeats 0-1); n > 400 from qdl_lc_tasks (fixed hyperparameters).
Time = final-model fit time per outer fold (tuning excluded at every n).
Paired comparisons: 15 pre-specified quantum/hybrid-vs-classical pairs (the 13 DASS-42 quantum-vs-classical pairs of the main benchmark plus QSVC-Z vs SVM-RBF and LR),
Nadeau-Bengio corrected resampled t (r=2, k=5; r=1 at n=full; pairs present at that n only), Holm within n x target x metric (15 tests).
Time scaling: log-log slope of (tune+fit seconds per fold) against n for each model.
Writes <out>/qdl_lc/{lc_summary.csv, lc_paired.csv, lc_time_slopes.csv, lc_summary.json}; paper/analysis/fig_learning_curve.pdf;
outputs/dass_learning_curve.png"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G
from classical_pipeline_analysis import corrected_t
from qnn_hybrid_aggregate import holm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

G.init("config/config_edaic.json"); OUT = os.path.join(G.OUT, "qdl_lc"); os.makedirs(OUT, exist_ok=True)
PJ = os.environ.get("PAPER_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "analysis")); PO = os.environ.get("OUT_PNG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs"))
QUANTUM = ["QNN-RU", "QCNN", "HYB-DQC", "HYB-KER", "QSVC-ZZ", "QSVC-Z"]
PAIRS = ([(q, c) for q in ("QNN-RU", "QCNN") for c in ("LR", "SVM-RBF", "MLP")] + [("HYB-DQC", "CL-TWIN"), ("HYB-DQC", "LR-full"),
         ("HYB-DQC", "MLP-full"), ("HYB-KER", "SVM-RBF"), ("HYB-KER", "LR"), ("QSVC-ZZ", "SVM-RBF"), ("QSVC-ZZ", "LR"),
         ("QSVC-Z", "SVM-RBF"), ("QSVC-Z", "LR")])
TN = {"dass_dep": "Depression (DASS-42)", "dass_anx": "Anxiety (DASS-42)"}
def bacc_spec(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel(); return (tp / (tp + fn) + tn / (tn + fp)) / 2, tn / (tn + fp)
R = {}
for f in glob.glob(os.path.join(G.OUT, "qdl_lc_tasks", "*.json")):
    r = json.load(open(f)); t, n = r["ds"].split("@"); R[(t, n, r["fold"])] = r
for t in TN:   # n = 400: the main benchmark (nested-tuned), repeats 0 and 1
    for f in sorted(glob.glob(os.path.join(G.OUT, "qdl_tasks", f"qdl__{t}__[01]_[0-4].json"))):
        r = json.load(open(f)); R[(t, "400", r["fold"])] = r
rows, F = [], {}
for (t, n, fold), r in sorted(R.items()):
    for m, v in r["models"].items():
        b, s = bacc_spec(np.array(r["y"]), np.array(v["pred"]))
        F[(t, n, m, fold)] = dict(F1=v["F1"], AUC=v["AUC"], BAcc=b, Spec=s, time=v["fit_s"], n_tr=r["n_tr"], n_va=r["n_va"])
df = pd.DataFrame([dict(target=k[0], n=k[1], model=k[2], fold=k[3], **v) for k, v in F.items()])
df["n_num"] = df.n.map(lambda x: 21881 if x == "full" else int(x)); df["family"] = np.where(df.model.isin(QUANTUM), "quantum/hybrid", "classical")
S = df.groupby(["target", "n", "n_num", "model", "family"]).agg(k_folds=("F1", "size"), F1_mean=("F1", "mean"), F1_sd=("F1", "std"),
        AUC_mean=("AUC", "mean"), AUC_sd=("AUC", "std"), BAcc_mean=("BAcc", "mean"), BAcc_sd=("BAcc", "std"), Spec_mean=("Spec", "mean"),
        time_mean_s=("time", "mean")).reset_index().sort_values(["target", "n_num", "model"])
S.to_csv(os.path.join(OUT, "lc_summary.csv"), index=False)
P = []
for (t, n), g in df.groupby(["target", "n"]):
    folds = sorted(g.fold.unique()); r_ = len({f.split("_")[0] for f in folds}); ntr, nte = g.n_tr.mean(), g.n_va.mean()
    for met in ("F1", "AUC", "BAcc"):
        blk = []
        for q, c in PAIRS:
            if not (g.model == q).any() or not (g.model == c).any(): continue
            dq = g[g.model == q].set_index("fold")[met].reindex(folds); dc = g[g.model == c].set_index("fold")[met].reindex(folds)
            d = (dq - dc).to_numpy(); m_, tt, p = corrected_t(d, ntr, nte, r_, 5)
            half = stats.t.ppf(.975, len(d) - 1) * np.sqrt((1 / len(d) + nte / ntr) * d.var(ddof=1))
            blk.append(dict(target=t, n=21881 if n == "full" else int(n), metric=met, model=q, reference=c, k_folds=len(d), mean_diff=m_, ci_lo=m_ - half, ci_hi=m_ + half,
                            t=tt, p=p, wins=int((d > 0).sum()), losses=int((d < 0).sum())))
        for b_, ph in zip(blk, holm([b_["p"] for b_ in blk])): b_["p_holm"] = ph; b_["significant"] = bool(ph < .05)
        P += blk
P = pd.DataFrame(P).sort_values(["target", "n", "metric", "p"]); P.to_csv(os.path.join(OUT, "lc_paired.csv"), index=False)
sl = []
for m, g in S[S.n != "full"].groupby("model"):
    for t, h in g.groupby("target"):
        h = h[h.n_num <= 5000]
        if h.n_num.nunique() < 2 or 5000 not in set(h.n_num): continue
        b = np.polyfit(np.log(h.n_num), np.log(h.time_mean_s), 1)[0]; sl.append(dict(model=m, target=t, loglog_slope=b,
                       time_400=h[h.n_num == 400].time_mean_s.iloc[0], time_5000=h[h.n_num == 5000].time_mean_s.iloc[0]))
SL = pd.DataFrame(sl, columns=["model", "target", "loglog_slope", "time_400", "time_5000"]); SL.to_csv(os.path.join(OUT, "lc_time_slopes.csv"), index=False)
J = {"n_tasks": len(R), "sizes": sorted(df.n.unique(), key=lambda x: 21881 if x == "full" else int(x)), "per_n": []}
for (t, n), g in S.groupby(["target", "n_num"]):
    q, c = g[g.family == "quantum/hybrid"], g[g.family == "classical"]; e = dict(target=t, n=int(n))
    for met in ("F1", "AUC", "BAcc"):
        bc = c.loc[c[f"{met}_mean"].idxmax()]; e[f"best_classical_{met}"] = [bc.model, float(bc[f"{met}_mean"])]
        if len(q): bq = q.loc[q[f"{met}_mean"].idxmax()]; e[f"best_quantum_{met}"] = [bq.model, float(bq[f"{met}_mean"])]; e[f"gap_{met}"] = float(bq[f"{met}_mean"] - bc[f"{met}_mean"])
    pp = P[(P.target == t) & (P.n == n)]
    e["n_comparisons"] = int(len(pp)); e["n_quantum_better"] = int(((pp.significant) & (pp.mean_diff > 0)).sum()); e["n_quantum_worse"] = int(((pp.significant) & (pp.mean_diff < 0)).sum())
    e["prevalence"] = float(np.mean(R[(t, "full" if n == 21881 else str(n), "0_0")]["y"])); J["per_n"].append(e)
J["total_comparisons"] = int(len(P)); J["total_quantum_better"] = int(((P.significant) & (P.mean_diff > 0)).sum()); J["total_quantum_worse"] = int(((P.significant) & (P.mean_diff < 0)).sum())
J["significant"] = P[P.significant].to_dict("records")
# ---- robustness check (learning_curve_retuning_check.py): the cells with quantum-favouring Holm-significant results, re-tuned at n
TC = []
for ds, pairs in {"dass_dep@5000": [(q, c) for q in ("QCNN", "QSVC-Z") for c in ("LR", "SVM-RBF", "MLP")],
                  "dass_anx@1000": [("HYB-DQC", c) for c in ("CL-TWIN", "LR-full", "MLP-full")],
                  "dass_dep@full": [("QCNN", "SVM-RBF"), ("QNN-RU", "SVM-RBF"), ("HYB-DQC", "CL-TWIN")]}.items():
    fs = sorted(glob.glob(os.path.join(G.OUT, "qdl_lc_tuned_tasks", f"lct__{ds}__*.json"))); nf = 5 if ds.endswith("@full") else 10
    if len(fs) < nf: continue
    t, n = ds.split("@"); RT = {json.load(open(f))["fold"]: json.load(open(f)) for f in fs}; folds = sorted(RT)
    for f in folds:   # models not re-tuned in a cell (full pool: the quantum models) keep their fixed-hyperparameter run on the same test cases
        fx_ = R[(t, n, f)]; assert fx_["y"] == RT[f]["y"]
        for m_ in fx_["models"]: RT[f]["models"].setdefault(m_, dict(fx_["models"][m_], fixed=True))
    g = df[(df.target == t) & (df.n == n)]; ntr, nte = g.n_tr.mean(), g.n_va.mean(); rr = len({f.split("_")[0] for f in folds}); nn = 21881 if n == "full" else int(n)
    for met in ("F1", "AUC", "BAcc"):
        blk = []
        for q, c in pairs:
            def val(r, m):
                if met == "BAcc": return bacc_spec(np.array(r["y"]), np.array(r["models"][m]["pred"]))[0]
                return r["models"][m][met]
            d = np.array([val(RT[f], q) - val(RT[f], c) for f in folds]); m_, tt, pv = corrected_t(d, ntr, nte, rr, 5)
            fx = P[(P.target == t) & (P.n == nn) & (P.metric == met) & (P.model == q) & (P.reference == c)]; fx = fx.iloc[0] if len(fx) else pd.Series({"mean_diff": np.nan, "p_holm": np.nan})   # pair not pre-specified in the LC
            blk.append(dict(target=t, n=nn, metric=met, model=q, reference=c, tuned_q=float(np.mean([val(RT[f], q) for f in folds])),
                            tuned_c=float(np.mean([val(RT[f], c) for f in folds])), tuned_diff=m_, tuned_p=pv, wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                            fixed_diff=float(fx.mean_diff), fixed_p_holm=float(fx.p_holm), quantum_retuned=not RT[folds[0]]["models"][q].get("fixed", False)))
        for b_, ph in zip(blk, holm([b_["tuned_p"] for b_ in blk])): b_["tuned_p_holm"] = ph; b_["tuned_significant"] = bool(ph < .05)
        TC += blk
if TC:
    TC = pd.DataFrame(TC); TC.to_csv(os.path.join(OUT, "lc_tuned_check.csv"), index=False)
    J["tuned_check"] = {"n_comparisons": int(len(TC)), "n_quantum_better": int(((TC.tuned_significant) & (TC.tuned_diff > 0)).sum()),
                        "n_quantum_worse": int(((TC.tuned_significant) & (TC.tuned_diff < 0)).sum()), "rows": TC.to_dict("records")}
# ---- Nystrom (fixed-size reference set) kernels (learning_curve_nystrom.py)
NYF = sorted(glob.glob(os.path.join(G.OUT, "qdl_lc_ny_tasks", "*.json"))); NY = []
if len(NYF) == 30:
    NR = {}
    for f in NYF:
        r = json.load(open(f)); tt_, n_ = r["ds"].split("@"); NR[(tt_, n_, r["fold"])] = r; assert r["y"] == R[(tt_, n_, r["fold"])]["y"]
        for m, v in r["models"].items():
            b, s = bacc_spec(np.array(r["y"]), np.array(v["pred"]))
            NY.append(dict(target=tt_, n=n_, fold=r["fold"], model=m, F1=v["F1"], AUC=v["AUC"], BAcc=b, Spec=s, time=v["fit_s"], converged=v["converged"],
                           m_landmarks=r["m_landmarks"], n_tr=r["n_tr"], n_va=r["n_va"]))
    NY = pd.DataFrame(NY); NY["n_num"] = NY.n.map(lambda x: 21881 if x == "full" else int(x))
    NS = NY.groupby(["target", "n", "n_num", "model"]).agg(k_folds=("F1", "size"), F1_mean=("F1", "mean"), F1_sd=("F1", "std"), AUC_mean=("AUC", "mean"),
          BAcc_mean=("BAcc", "mean"), Spec_mean=("Spec", "mean"), time_mean_s=("time", "mean"), all_converged=("converged", "all")).reset_index()
    NS.to_csv(os.path.join(OUT, "lc_nystrom_summary.csv"), index=False)
    AG = []   # approximation check at n = 5000: Nystrom vs exact kernel on identical folds and test cases
    for (tt_, f_), r in {(k[0], k[2]): v for k, v in NR.items() if k[1] == "5000"}.items():
        ex = R[(tt_, "5000", f_)]
        for m in ("QSVC-ZZ", "QSVC-Z", "HYB-KER", "SVM-RBF"):
            a_, e_ = r["models"][m + "-NY"], ex["models"][m]
            AG.append(dict(target=tt_, fold=f_, model=m, dF1=a_["F1"] - e_["F1"], dAUC=a_["AUC"] - e_["AUC"], agree=float(np.mean(np.array(a_["pred"]) == np.array(e_["pred"])))))
    AG = pd.DataFrame(AG).groupby(["target", "model"]).agg(mean_dF1=("dF1", "mean"), max_abs_dF1=("dF1", lambda x: np.abs(x).max()), mean_dAUC=("dAUC", "mean"),
          max_abs_dAUC=("dAUC", lambda x: np.abs(x).max()), pred_agreement=("agree", "mean")).reset_index(); AG.to_csv(os.path.join(OUT, "lc_nystrom_vs_exact.csv"), index=False)
    NP = []
    for (tt_, n_), g in NY.groupby(["target", "n"]):
        folds = sorted(g.fold.unique()); rr = len({f.split("_")[0] for f in folds}); ntr, nte = g.n_tr.mean(), g.n_va.mean()
        for met in ("F1", "AUC", "BAcc"):
            blk = []
            for q in ("QSVC-ZZ-NY", "QSVC-Z-NY", "HYB-KER-NY"):
                for c in ("SVM-RBF-NY", "LR"):
                    def v_(m, f):
                        if m.endswith("-NY"): return float(g[(g.model == m) & (g.fold == f)][met].iloc[0])
                        return float(df[(df.target == tt_) & (df.n == n_) & (df.model == m) & (df.fold == f)][met].iloc[0])
                    d = np.array([v_(q, f) - v_(c, f) for f in folds]); m_, tt, pv = corrected_t(d, ntr, nte, rr, 5)
                    blk.append(dict(target=tt_, n=21881 if n_ == "full" else int(n_), metric=met, model=q, reference=c, mean_diff=m_, p=pv, wins=int((d > 0).sum()), losses=int((d < 0).sum())))
            for b_, ph in zip(blk, holm([b_["p"] for b_ in blk])): b_["p_holm"] = ph; b_["significant"] = bool(ph < .05)
            NP += blk
    NP = pd.DataFrame(NP); NP.to_csv(os.path.join(OUT, "lc_nystrom_paired.csv"), index=False)
    # secondary, more demanding family: each Nystrom quantum kernel vs EVERY classical model on identical folds (fixed-setting
    # classical models from the learning curve, plus re-tuned SVM-RBF / CL-TWIN where the tuned check ran them); Holm within target x n x metric
    TUN = {}
    for f in glob.glob(os.path.join(G.OUT, "qdl_lc_tuned_tasks", "*.json")):
        r = json.load(open(f)); tt_, n_ = r["ds"].split("@"); TUN[(tt_, n_, r["fold"])] = r
    NB = []
    for (tt_, n_), g in NY.groupby(["target", "n"]):
        folds = sorted(g.fold.unique()); rr = len({f.split("_")[0] for f in folds}); ntr, nte = g.n_tr.mean(), g.n_va.mean()
        refs = [m for m in ("LR", "SVM-RBF", "MLP", "LR-full", "MLP-full", "CL-TWIN") if m not in QUANTUM and all(m in R[(tt_, n_, f)]["models"] for f in folds)]
        tuned = [m for m in ("SVM-RBF", "CL-TWIN", "LR", "MLP", "MLP-full") if all((tt_, n_, f) in TUN and m in TUN[(tt_, n_, f)]["models"]
                 and not TUN[(tt_, n_, f)]["models"][m].get("fixed", False) for f in folds)]
        for met in ("F1", "AUC", "BAcc"):
            def cv_(src, m, f):
                v = src[(tt_, n_, f)]["models"][m]
                return bacc_spec(np.array(src[(tt_, n_, f)]["y"]), np.array(v["pred"]))[0] if met == "BAcc" else v[met]
            blk = []
            for q in ("QSVC-ZZ-NY", "QSVC-Z-NY", "HYB-KER-NY"):
                for c, src, lab in [(c, R, c) for c in refs] + [(c, TUN, c + " (re-tuned)") for c in tuned]:
                    for f in folds: assert src[(tt_, n_, f)]["y"] == NR[(tt_, n_, f)]["y"]
                    d = np.array([cv_(NR, q, f) - cv_(src, c, f) for f in folds]); m_, tt, pv = corrected_t(d, ntr, nte, rr, 5)
                    blk.append(dict(target=tt_, n=21881 if n_ == "full" else int(n_), metric=met, model=q, reference=lab, mean_diff=m_, p=pv,
                                    wins=int((d > 0).sum()), losses=int((d < 0).sum())))
            for b_, ph in zip(blk, holm([b_["p"] for b_ in blk])): b_["p_holm"] = ph; b_["significant"] = bool(ph < .05)
            NB += blk
    NB = pd.DataFrame(NB); NB.to_csv(os.path.join(OUT, "lc_nystrom_vs_all_classical.csv"), index=False)
    J["nystrom"] = {"m_landmarks": int(NY.m_landmarks.max()), "all_converged": bool(NY.converged.all()), "n_comparisons": int(len(NP)),
                    "n_quantum_better": int(((NP.significant) & (NP.mean_diff > 0)).sum()), "n_quantum_worse": int(((NP.significant) & (NP.mean_diff < 0)).sum()),
                    "significant": NP[NP.significant].to_dict("records"), "vs_exact": AG.to_dict("records"),
                    "vs_all_classical": {"n_comparisons": int(len(NB)), "n_quantum_better": int(((NB.significant) & (NB.mean_diff > 0)).sum()),
                                         "n_quantum_worse": int(((NB.significant) & (NB.mean_diff < 0)).sum()), "significant": NB[NB.significant].to_dict("records")}}
json.dump(J, open(os.path.join(OUT, "lc_summary.json"), "w"), indent=1, default=float)
# ---- figure: F1 / BAcc vs n (left two columns), time vs n (right)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 3, figsize=(12, 6.6)); STY = {"QNN-RU": "o-", "QCNN": "s-", "HYB-DQC": "^-", "HYB-KER": "D-", "QSVC-ZZ": "v-", "QSVC-Z": "<-",
       "LR": "o--", "SVM-RBF": "s--", "MLP": "^--", "LR-full": "D--", "MLP-full": "v--", "CL-TWIN": "<--"}
for i, t in enumerate(TN):
    for j, met in enumerate(("F1", "BAcc")):
        a = ax[i, j]
        for m, g in S[S.target == t].groupby("model"):
            g = g.sort_values("n_num"); a.plot(g.n_num, g[f"{met}_mean"], STY[m], ms=4, lw=1, color="#7b3294" if m in QUANTUM else "#008837",
                                               alpha=.85, label=m)
        if isinstance(NY, pd.DataFrame):   # Nystrom quantum kernels (m = 2,000 reference samples) on the full pool: hollow markers
            for m in ("HYB-KER", "QSVC-ZZ", "QSVC-Z"):
                r_ = NS[(NS.target == t) & (NS.n == "full") & (NS.model == m + "-NY")]
                a.plot(r_.n_num, r_[f"{met}_mean"], STY[m][0], ms=6, mfc="none", color="#7b3294", label=f"{m} (Nystr\u00f6m)")
        a.set_xscale("log"); a.set_title(f"{TN[t]}: {met}"); a.set_xlabel("n (log scale)"); a.set_xticks([400, 1000, 2000, 5000, 21881]); a.set_xticklabels(["400", "1k", "2k", "5k", "21.9k"])
    a = ax[i, 2]
    for m, g in S[S.target == t].groupby("model"):
        g = g.sort_values("n_num"); a.plot(g.n_num, g.time_mean_s, STY[m], ms=4, lw=1, color="#7b3294" if m in QUANTUM else "#008837", alpha=.85)
    if isinstance(NY, pd.DataFrame):
        for m in ("HYB-KER", "QSVC-ZZ", "QSVC-Z"):
            r_ = NS[(NS.target == t) & (NS.n == "full") & (NS.model == m + "-NY")]; a.plot(r_.n_num, r_.time_mean_s, STY[m][0], ms=6, mfc="none", color="#7b3294")
    a.set_xscale("log"); a.set_yscale("log"); a.set_title(f"{TN[t]}: fit time per fold (s)"); a.set_xlabel("n (log scale)")
    a.set_xticks([400, 1000, 2000, 5000, 21881]); a.set_xticklabels(["400", "1k", "2k", "5k", "21.9k"])
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=8, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(f"{PJ}/fig_learning_curve.pdf"); fig.savefig(f"{PO}/dass_learning_curve.png", dpi=150)
print(json.dumps({k: v for k, v in J.items() if k != "significant"}, indent=1, default=float)); print("significant:", len(J["significant"]))
