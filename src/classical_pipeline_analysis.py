"""Revision analyses for 'Cross-Disorder Prediction of Depression and PTSD' (E-DAIC).

Analyses (each writes CSV/JSON into results/):
  A  duplicates + whether duplicate pairs straddle the 80/20 split
  B  factorial leakage ablation: selection (out/in CV) x SMOTE (out-all / out-orig / in)
     x hyperparameters (original / leakage-free), F1 at natural and 50% prevalence
  C  nested repeated CV (tuning inside every outer training fold)
  D  Wilson CIs for accuracy / precision / recall on the held-out split + exact McNemar
  E  cutoff-based label sensitivity (PHQ-8 >= 10; PCL-C >= 44; DSM-IV symptom rule)
  F  paired tests: shared-symptom ablation and model-vs-model on identical folds
Usage:  python src/classical_pipeline_analysis.py --config config/config_edaic_template.json [--quick] [--synthetic]
"""
import argparse, json, math, os, platform, subprocess, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# ---------------------------------------------------------------- features
PCL_B, PCL_C_AVOID, PCL_C_NUMB, PCL_D = range(0, 5), range(5, 7), range(7, 12), range(12, 17)  # DSM-IV PCL-C
def depression_features(df, c):
    """Features to predict depression from PCL-C (DSM-IV): items, age, gender,
    four DSM-IV-based cluster sums (re-experiencing B1-B5; avoidance C1-C2;
    emotional numbing C3-C7; hyperarousal D1-D5), numbing-to-arousal ratio, item variance, total."""
    P = df[c["pcl_items"]].to_numpy(float)
    X = pd.DataFrame(P, columns=c["pcl_items"], index=df.index)
    X["age"] = df[c["age_col"]].astype(float); X["gender"] = df[c["gender_col"]].astype(float)
    for name, idx in [("reexp", PCL_B), ("avoid", PCL_C_AVOID), ("numb", PCL_C_NUMB), ("arousal", PCL_D)]:
        X["pcl_" + name] = P[:, list(idx)].sum(1)
    X["numb_to_arousal"] = X["pcl_numb"] / X["pcl_arousal"].clip(lower=1)
    X["pcl_var"] = P.var(1); X["pcl_total"] = P.sum(1)
    return X                                                    # 17+2+4+3 = 26 candidates
def ptsd_features(df, c):
    Q = df[c["phq8_items"]].to_numpy(float)
    X = pd.DataFrame(Q, columns=c["phq8_items"], index=df.index)
    X["age"] = df[c["age_col"]].astype(float); X["gender"] = df[c["gender_col"]].astype(float)
    X["phq_anhed"] = Q[:, 0]; X["phq_mood"] = Q[:, 1]; X["phq_somatic"] = Q[:, [2, 3, 4]].sum(1)
    X["phq_cog"] = Q[:, [5, 6]].sum(1); X["phq_psychomotor"] = Q[:, 7]
    X["cog_to_somatic"] = X["phq_cog"] / X["phq_somatic"].clip(lower=1); X["phq_var"] = Q.var(1)
    return X                                                    # 8+2+5+2 = 17 candidates
ABLATE = {"depression": [8, 12, 14], "ptsd": [0, 2, 6]}         # PCL-C 9,13,15 ; PHQ-8 1,3,7 (0-based)

def ablated(df, c, target):
    d = df.copy(); cols = c["pcl_items"] if target == "depression" else c["phq8_items"]
    keep = [x for i, x in enumerate(cols) if i not in ABLATE[target]]
    c2 = dict(c); c2["pcl_items" if target == "depression" else "phq8_items"] = keep
    if target == "depression":   # recompute clusters on remaining items
        P = d[keep].to_numpy(float); X = pd.DataFrame(P, columns=keep, index=d.index)
        X["age"] = d[c["age_col"]].astype(float); X["gender"] = d[c["gender_col"]].astype(float)
        orig = c["pcl_items"]; grp = {"reexp": PCL_B, "avoid": PCL_C_AVOID, "numb": PCL_C_NUMB, "arousal": PCL_D}
        for g, idx in grp.items():
            cols_g = [orig[i] for i in idx if i not in ABLATE[target]]
            X["pcl_" + g] = d[cols_g].sum(1).astype(float) if cols_g else 0.0
        X["numb_to_arousal"] = X["pcl_numb"] / X["pcl_arousal"].clip(lower=1); X["pcl_var"] = P.var(1); X["pcl_total"] = P.sum(1)
        return X
    Q = d[keep].to_numpy(float); X = pd.DataFrame(Q, columns=keep, index=d.index)
    X["age"] = d[c["age_col"]].astype(float); X["gender"] = d[c["gender_col"]].astype(float)
    full = d[c["phq8_items"]].to_numpy(float); m = np.ones(8, bool); m[ABLATE[target]] = False
    Z = np.where(m, full, 0.0)
    X["phq_mood"] = Z[:, 1]; X["phq_somatic"] = Z[:, [3, 4]].sum(1); X["phq_cog"] = Z[:, 5]; X["phq_psychomotor"] = Z[:, 7]
    X["cog_to_somatic"] = X["phq_cog"] / X["phq_somatic"].clip(lower=1); X["phq_var"] = Q.var(1)
    return X

# ---------------------------------------------------------------- models
def models(seed, quick):
    it = 300 if quick else 2000
    return {
        "LR":  (LogisticRegression(max_iter=it, random_state=seed), {"clf__C": np.logspace(-3, 2, 30), "clf__class_weight": [None, "balanced"]}),
        "RF":  (RandomForestClassifier(n_estimators=50 if quick else 300, random_state=seed, n_jobs=1),
                {"clf__max_depth": [None, 3, 5, 8], "clf__min_samples_leaf": [1, 2, 5, 10], "clf__max_features": ["sqrt", 0.5, None]}),
        "SVM": (SVC(probability=False, max_iter=10**7, random_state=seed), {"clf__C": np.logspace(-3, 3, 40), "clf__gamma": ["scale", 0.01, 0.1, 1.0], "clf__kernel": ["rbf", "linear"]}),
        "MLP": (MLPClassifier(max_iter=it, random_state=seed), {"clf__hidden_layer_sizes": [(16,), (32,), (32, 16)], "clf__alpha": np.logspace(-5, 0, 20)}),
    }
def rfecv(c, seed, quick):
    return RFECV(RandomForestClassifier(n_estimators=20 if quick else c["rfecv_trees"], random_state=seed, n_jobs=1),
                 step=3 if quick else 1, cv=StratifiedKFold(3 if quick else 5, shuffle=True, random_state=seed), scoring="f1", min_features_to_select=3)
def leakfree_pipe(clf, c, quick):
    s = c["seeds"]
    return Pipeline([("rfe", rfecv(c, s["model"], quick)), ("smote", SMOTE(random_state=s["smote"])), ("scale", StandardScaler()), ("clf", clf)])
def score_of(est, X):
    return est.decision_function(X) if hasattr(est, "decision_function") else est.predict_proba(X)[:, 1]

# ---------------------------------------------------------------- statistics
def wilson(k, n, z=1.959964):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; ctr = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return ctr - h, ctr + h
def wilson_table(tn, fp, fn, tp):
    n = tn + fp + fn + tp
    return {"accuracy": ((tn + tp) / n, *wilson(tn + tp, n)), "precision": (tp / (tp + fp), *wilson(tp, tp + fp)),
            "recall": (tp / (tp + fn), *wilson(tp, tp + fn))}
def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def f1_at_prev(tpr, fpr, prev):
    prec = tpr * prev / (tpr * prev + fpr * (1 - prev)) if (tpr * prev + fpr * (1 - prev)) > 0 else 0.0
    return 0.0 if prec + tpr == 0 else 2 * prec * tpr / (prec + tpr)
def corrected_t(d, n_train, n_test, k, r):
    """Nadeau-Bengio corrected resampled t-test for repeated k-fold CV differences."""
    d = np.asarray(d, float); J = len(d); m = d.mean(); v = d.var(ddof=1)
    if v == 0: return m, float("nan"), float("nan")
    t = m / math.sqrt((1 / J + n_test / n_train) * v); p = 2 * stats.t.sf(abs(t), J - 1)
    return m, t, p
def paired_summary(a, b, n_train, n_test, k, r):
    d = np.asarray(a) - np.asarray(b); m, t, p = corrected_t(d, n_train, n_test, k, r)
    try: w = stats.wilcoxon(d).pvalue
    except ValueError: w = float("nan")
    lower = int((d < 0).sum()); sign_p = stats.binomtest(lower, int((d != 0).sum()), 0.5).pvalue if (d != 0).any() else float("nan")
    return {"mean_diff": m, "sd_diff": d.std(ddof=1), "corrected_t": t, "corrected_t_p": p, "wilcoxon_p": w,
            "folds_lower": f"{lower}/{len(d)}", "sign_test_p": sign_p}

# ---------------------------------------------------------------- data
def load(c, synthetic):
    if synthetic: return synthetic_data(c)
    df = pd.read_csv(c["data_file"])
    need = [c["id_col"], c["age_col"], c["gender_col"], c["dep_label_col"], c["ptsd_label_col"]] + c["phq8_items"] + c["pcl_items"]
    miss = [x for x in need if x not in df.columns]
    if miss: sys.exit(f"Columns missing from {c['data_file']}: {miss}. Edit config/config_edaic_template.json.")
    df = df[need].dropna().copy()
    df[c["gender_col"]] = pd.factorize(df[c["gender_col"]])[0]
    return df
def synthetic_data(c, n=275, seed=0):
    """Schema-identical SYNTHETIC data for testing the code only. Not E-DAIC."""
    rs = np.random.RandomState(seed); g = rs.normal(size=n); s = 0.8 * g + 0.6 * rs.normal(size=n)
    phq = np.clip(np.round(0.9 + 0.9 * g[:, None] + 0.7 * rs.normal(size=(n, 8))), 0, 3)
    pcl = np.clip(np.round(2.0 + 0.9 * s[:, None] + 0.8 * rs.normal(size=(n, 17))), 1, 5)
    df = pd.DataFrame(phq, columns=c["phq8_items"]).join(pd.DataFrame(pcl, columns=c["pcl_items"]))
    df[c["id_col"]] = np.arange(300, 300 + n); df[c["age_col"]] = rs.randint(18, 70, n); df[c["gender_col"]] = rs.randint(0, 2, n)
    df[c["dep_label_col"]] = (phq.sum(1) >= np.quantile(phq.sum(1), 0.76)).astype(int)
    df[c["ptsd_label_col"]] = (pcl.sum(1) + rs.normal(0, 4, n) >= np.quantile(pcl.sum(1), 0.684)).astype(int)
    df.iloc[[5, 6]] = df.iloc[[3, 4]].assign(**{c["id_col"]: df.iloc[[5, 6]][c["id_col"]].values}).values  # two duplicates
    return df
def label(df, c, target, mode):
    if mode == "corpus": return df[c["dep_label_col"] if target == "depression" else c["ptsd_label_col"]].astype(int).to_numpy()
    if target == "depression": return (df[c["phq8_items"]].sum(1) >= 10).astype(int).to_numpy()
    P = df[c["pcl_items"]].to_numpy()
    if mode == "cutoff": return (P.sum(1) >= 44).astype(int)
    sym = P >= 3   # DSM-IV symptom rule: >=1 B, >=3 C, >=2 D items rated moderately or above
    return ((sym[:, 0:5].sum(1) >= 1) & (sym[:, 5:12].sum(1) >= 3) & (sym[:, 12:17].sum(1) >= 2)).astype(int)

# ---------------------------------------------------------------- analyses
def A_duplicates(df, c, out):
    cols = [c["age_col"], c["gender_col"], c["dep_label_col"], c["ptsd_label_col"]] + c["phq8_items"] + c["pcl_items"]
    dup = df[df.duplicated(cols, keep=False)].copy(); dup["group"] = dup.groupby(cols).ngroup()
    rows = []
    for target in ["depression", "ptsd"]:
        y = label(df, c, target, "corpus")
        tr, te = train_test_split(df.index, test_size=c["test_size"], stratify=y, random_state=c["seeds"]["split"])
        for gid, g in dup.groupby("group"):
            side = ["test" if i in set(te) else "train" for i in g.index]
            rows.append({"target": target, "group": gid, "ids": list(g[c["id_col"]]), "sides": side, "straddles_split": len(set(side)) > 1})
    pd.DataFrame(rows).to_csv(f"{out}/A_duplicates.csv", index=False); return rows

def B_factorial(df, c, out, quick, target="depression", model="SVM"):
    """Selection {out,in} x SMOTE {out_all, out_orig, in} x hparams {original, leakfree}; same original-row folds."""
    s = c["seeds"]; X = (depression_features if target == "depression" else ptsd_features)(df, c).to_numpy(); y = label(df, c, target, "corpus")
    tr, _ = train_test_split(np.arange(len(y)), test_size=c["test_size"], stratify=y, random_state=s["split"])
    X, y = X[tr], y[tr]; n = len(y); reps = min(2, c["repeats"]) if quick else c["repeats"]; k = c["folds"]; rows = []
    for r in range(reps):
        fold = np.empty(n, int)
        for f, (_, va) in enumerate(StratifiedKFold(k, shuffle=True, random_state=s["cv"] + r).split(X, y)): fold[va] = f
        for sel in ["out", "in"]:
            cols_out = rfecv(c, s["model"], quick).fit(X, y).support_ if sel == "out" else None
            for os_ in ["out_all", "out_orig", "in"]:
                if os_.startswith("out"):
                    Xs = X[:, cols_out] if sel == "out" else X
                    Xr, yr = SMOTE(random_state=s["smote"] + r).fit_resample(Xs, y)
                    fr = np.concatenate([fold, np.random.RandomState(s["smote"] + r).randint(0, k, len(yr) - n)])
                    is_orig = np.arange(len(yr)) < n
                else:
                    Xr, yr, fr, is_orig = (X[:, cols_out] if sel == "out" else X), y, fold, np.ones(n, bool)
                for hp in ["original", "leakfree"]:
                    clf = SVC(**c["fixed_hparams"][f"SVM_{hp}"], max_iter=10**7) if model == "SVM" else None
                    for f in range(k):
                        trm, vam = fr != f, fr == f
                        if os_ == "out_orig": vam = vam & is_orig
                        steps = []
                        if sel == "in": steps.append(("rfe", rfecv(c, s["model"], quick)))
                        if os_ == "in": steps.append(("smote", SMOTE(random_state=s["smote"])))
                        steps += [("scale", StandardScaler()), ("clf", clone(clf))]
                        est = Pipeline(steps).fit(Xr[trm], yr[trm]); p = est.predict(Xr[vam]); yt = yr[vam]
                        tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel(); tpr = tp / max(tp + fn, 1); fpr = fp / max(fp + tn, 1)
                        rows.append({"rep": r, "fold": f, "selection": sel, "smote": os_, "hparams": hp, "val_prev": yt.mean(),
                                     "F1_as_scored": f1_score(yt, p, zero_division=0), "F1_natural_prev": f1_at_prev(tpr, fpr, y.mean()),
                                     "F1_50pct_prev": f1_at_prev(tpr, fpr, 0.5)})
    R = pd.DataFrame(rows); R.to_csv(f"{out}/B_factorial_folds_{target}_{model}.csv", index=False)
    S = R.groupby(["selection", "smote", "hparams"])[["val_prev", "F1_as_scored", "F1_natural_prev", "F1_50pct_prev"]].agg(["mean", "std"]).round(3)
    S.to_csv(f"{out}/B_factorial_summary_{target}_{model}.csv"); return S

def repeated_cv(Xdf, y, c, quick, est_factory, reps, k):
    s = c["seeds"]; X = Xdf.to_numpy(); res = []
    for r in range(reps):
        for f, (tr, va) in enumerate(StratifiedKFold(k, shuffle=True, random_state=s["cv"] + r).split(X, y)):
            est = est_factory().fit(X[tr], y[tr]); sc = score_of(est, X[va]); p = est.predict(X[va])
            res.append({"rep": r, "fold": f, "F1": f1_score(y[va], p, zero_division=0), "AUC": roc_auc_score(y[va], sc), "n_tr": len(tr), "n_va": len(va)})
    return pd.DataFrame(res)

def C_nested_and_F(df, c, out, quick, label_mode="corpus"):
    s = c["seeds"]; reps = min(2, c["repeats"]) if quick else c["repeats"]; k = c["folds"]; nsearch = 3 if quick else c["n_search"]; allres = []; tests = []
    for target in ["depression", "ptsd"]:
        y = label(df, c, target, label_mode); Xdf = (depression_features if target == "depression" else ptsd_features)(df, c)
        per_model = {}
        for name, (clf, space) in models(s["model"], quick).items():
            if quick and name in ("MLP",): continue
            def nested(clf=clf, space=space):   # tuning happens INSIDE each outer training fold
                return RandomizedSearchCV(leakfree_pipe(clone(clf), c, quick), space, n_iter=nsearch, scoring="f1",
                                          cv=StratifiedKFold(3 if quick else 5, shuffle=True, random_state=s["search"]), random_state=s["search"], n_jobs=1, refit=True)
            R = repeated_cv(Xdf, y, c, quick, nested, reps, k); R["target"], R["model"], R["labels"] = target, name, label_mode
            per_model[name] = R; allres.append(R)
        if label_mode == "corpus":   # F: ablation with the RF nested pipeline on identical folds
            clf, space = models(s["model"], quick)["RF"]
            fac = lambda: RandomizedSearchCV(leakfree_pipe(clone(clf), c, quick), space, n_iter=nsearch, scoring="f1",
                                             cv=StratifiedKFold(3 if quick else 5, shuffle=True, random_state=s["search"]), random_state=s["search"], n_jobs=1)
            A = repeated_cv(ablated(df, c, target), y, c, quick, fac, reps, k); A["target"], A["model"], A["labels"] = target, "RF_ablated", label_mode; allres.append(A)
            ntr, nva = per_model["RF"]["n_tr"].mean(), per_model["RF"]["n_va"].mean()
            for metric in ["F1", "AUC"]:
                tests.append({"target": target, "comparison": "RF_ablated - RF", "metric": metric, **paired_summary(A[metric], per_model["RF"][metric], ntr, nva, k, reps)})
                names = list(per_model)
                for i in range(len(names)):
                    for j in range(i + 1, len(names)):
                        tests.append({"target": target, "comparison": f"{names[i]} - {names[j]}", "metric": metric,
                                      **paired_summary(per_model[names[i]][metric], per_model[names[j]][metric], ntr, nva, k, reps)})
    R = pd.concat(allres); R.to_csv(f"{out}/C_nested_cv_folds_{label_mode}.csv", index=False)
    S = R.groupby(["labels", "target", "model"])[["F1", "AUC"]].agg(["mean", "std"]).round(3); S.to_csv(f"{out}/C_nested_cv_summary_{label_mode}.csv")
    if tests: pd.DataFrame(tests).round(4).to_csv(f"{out}/F_paired_tests.csv", index=False)
    return S, pd.DataFrame(tests)

def D_heldout(df, c, out, quick):
    """Leakage-free models tuned on the 220-participant training split, scored once on the 55 test participants."""
    s = c["seeds"]; rows = []; preds = {}
    for target in ["depression", "ptsd"]:
        y = label(df, c, target, "corpus"); X = (depression_features if target == "depression" else ptsd_features)(df, c).to_numpy()
        tr, te = train_test_split(np.arange(len(y)), test_size=c["test_size"], stratify=y, random_state=s["split"])
        for name, (clf, space) in models(s["model"], quick).items():
            if quick and name == "MLP": continue
            g = RandomizedSearchCV(leakfree_pipe(clone(clf), c, quick), space, n_iter=3 if quick else c["n_search"], scoring="f1",
                                   cv=StratifiedKFold(3 if quick else 5, shuffle=True, random_state=s["search"]), random_state=s["search"], n_jobs=1).fit(X[tr], y[tr])
            p = g.predict(X[te]); preds[(target, name)] = (p, y[te]); tn, fp, fn, tp = confusion_matrix(y[te], p, labels=[0, 1]).ravel()
            w = wilson_table(tn, fp, fn, tp)
            rows.append({"target": target, "model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                         **{f"{m}{suf}": round(v[i], 3) for m, v in w.items() for i, suf in enumerate(["", "_lo", "_hi"])}})
    mc = []
    for (t, m), (p, yt) in preds.items():
        if m == "RF": continue
        pr, _ = preds[(t, "RF")]; b = int(((pr == yt) & (p != yt)).sum()); cc = int(((pr != yt) & (p == yt)).sum())
        mc.append({"target": t, "comparison": f"RF vs {m}", "RF_right_other_wrong": b, "RF_wrong_other_right": cc, "exact_p": round(mcnemar_exact(b, cc), 4)})
    pd.DataFrame(rows).to_csv(f"{out}/D_heldout_wilson.csv", index=False); pd.DataFrame(mc).to_csv(f"{out}/D_mcnemar.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(mc)

def manifest(c, out, synthetic, quick):
    try: commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__), text=True).strip()
    except Exception: commit = "not-a-git-checkout"
    import sklearn, imblearn
    json.dump({"commit": commit, "seeds": c["seeds"], "synthetic_data": synthetic, "quick": quick, "python": platform.python_version(),
               "sklearn": sklearn.__version__, "imblearn": imblearn.__version__, "numpy": np.__version__, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
              open(f"{out}/run_manifest.json", "w"), indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic_template.json"); ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--only", default="ABCDE"); a = ap.parse_args()
    c = json.load(open(a.config)); os.makedirs(a.out, exist_ok=True); np.random.seed(c["seeds"]["model"])
    df = load(c, a.synthetic).reset_index(drop=True); manifest(c, a.out, a.synthetic, a.quick)
    print(f"N={len(df)}  dep prev={label(df,c,'depression','corpus').mean():.3f}  ptsd prev={label(df,c,'ptsd','corpus').mean():.3f}")
    if "A" in a.only: print("A duplicates:", A_duplicates(df, c, a.out))
    if "B" in a.only: print("B factorial (depression, SVM):\n", B_factorial(df, c, a.out, a.quick))
    if "D" in a.only: w, m = D_heldout(df, c, a.out, a.quick); print("D held-out + Wilson:\n", w.to_string()); print(m.to_string())
    if "C" in a.only: S, T = C_nested_and_F(df, c, a.out, a.quick); print("C nested CV:\n", S); print("F paired tests:\n", T.to_string())
    if "E" in a.only:
        for mode in ["cutoff", "dsm_rule"]:
            print(f"E label sensitivity ({mode}): dep prev={label(df,c,'depression',mode).mean():.3f} ptsd prev={label(df,c,'ptsd',mode).mean():.3f}")
            print(C_nested_and_F(df, c, a.out, a.quick, label_mode=mode)[0])
