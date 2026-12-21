"""Resumable task engine for the full E-DAIC revision protocol (exact, not reduced).
Each task is small (one RFECV fit + classifier fits) and writes results/tasks/<key>.json.
Run repeatedly:  python src/experiment_engine.py --config config/config_edaic.json --budget 85 --workers 18
"""
import argparse, json, os, sys, time, warnings, multiprocessing as mp
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, ParameterSampler, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
sys.path.insert(0, os.path.dirname(__file__))
import classical_pipeline_analysis as E

C = None; DF = None; OUT = None
SEED = {}
SPACES = {
  "LR":  {"C": list(np.logspace(-3, 2, 30)), "class_weight": [None, "balanced"]},
  "RF":  {"max_depth": [None, 3, 5, 8], "min_samples_leaf": [1, 2, 5, 10], "max_features": ["sqrt", 0.5, None]},
  "SVM": {"C": list(np.logspace(-3, 3, 40)), "gamma": ["scale", 0.01, 0.1, 1.0], "kernel": ["rbf", "linear"]},
  "MLP": {"hidden_layer_sizes": [(16,), (32,), (32, 16)], "alpha": list(np.logspace(-5, 0, 20))},
}
def make(model, p):
    s = SEED["model"]
    if model == "LR":  return LogisticRegression(max_iter=2000, random_state=s, **p)
    if model == "RF":  return RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=1, **p)
    if model == "SVM": return SVC(max_iter=10**7, random_state=s, **p)
    if model == "MLP": return MLPClassifier(max_iter=2000, random_state=s, **p)
def cands(model): return list(ParameterSampler(SPACES[model], n_iter=20, random_state=SEED["search"]))
def score(est, X): return est.decision_function(X) if hasattr(est, "decision_function") else est.predict_proba(X)[:, 1]

CONFIGS = {  # name: (label_mode, target, variant, models)
  "corpus_dep":      ("corpus", "depression", "full",    ["LR", "RF", "SVM", "MLP"]),
  "corpus_dep_abl":  ("corpus", "depression", "ablated", ["RF"]),
  "corpus_ptsd":     ("corpus", "ptsd",       "full",    ["LR", "RF", "SVM", "MLP"]),
  "corpus_ptsd_abl": ("corpus", "ptsd",       "ablated", ["RF"]),
  "cutoff_dep":      ("cutoff", "depression", "full",    ["LR", "RF", "SVM", "MLP"]),
  "cutoff_ptsd":     ("cutoff", "ptsd",       "full",    ["LR", "RF", "SVM", "MLP"]),
  "dsm_ptsd":        ("dsm_rule", "ptsd",     "full",    ["LR", "RF", "SVM", "MLP"]),
}
def data(cfg):
    lm, t, v, _ = CONFIGS[cfg]
    X = (E.ablated(DF, C, t) if v == "ablated" else (E.depression_features if t == "depression" else E.ptsd_features)(DF, C)).to_numpy(float)
    return X, E.label(DF, C, t, lm)
def outer_folds(cfg, fold_id):
    X, y = data(cfg)
    if fold_id == "H":   # held-out 80/20 split, stratified on the target
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED["split"]); return X, y, tr, te
    rep, f = map(int, fold_id.split("_"))
    tr, va = list(StratifiedKFold(5, shuffle=True, random_state=SEED["cv"] + rep).split(X, y))[f]; return X, y, tr, va
def rfecv():
    return RFECV(RandomForestClassifier(n_estimators=C["rfecv_trees"], random_state=SEED["model"], n_jobs=1), step=1,
                 cv=StratifiedKFold(5, shuffle=True, random_state=SEED["model"]), scoring="f1", min_features_to_select=1)
def fit_transform(Xtr, ytr, selection=True, oversample=True):
    sup = rfecv().fit(Xtr, ytr).support_ if selection else np.ones(Xtr.shape[1], bool)
    Xs, ys = (SMOTE(random_state=SEED["smote"]).fit_resample(Xtr[:, sup], ytr) if oversample else (Xtr[:, sup], ytr))
    sc = StandardScaler().fit(Xs); return sup, sc, sc.transform(Xs), ys

# ---------------------------------------------------------------- tasks
def t_inner(cfg, fold_id, k):
    X, y, tr, _ = outer_folds(cfg, fold_id); Xo, yo = X[tr], y[tr]
    itr, iva = list(StratifiedKFold(5, shuffle=True, random_state=SEED["search"]).split(Xo, yo))[k]
    sup, sc, Xs, ys = fit_transform(Xo[itr], yo[itr]); Xv = sc.transform(Xo[iva][:, sup])
    return {m: [f1_score(yo[iva], make(m, p).fit(Xs, ys).predict(Xv), zero_division=0) for p in cands(m)] for m in CONFIGS[cfg][3]}
def t_outer(cfg, fold_id):
    inner = [load(f"inner__{cfg}__{fold_id}__{k}") for k in range(5)]
    X, y, tr, va = outer_folds(cfg, fold_id); sup, sc, Xs, ys = fit_transform(X[tr], y[tr]); Xv = sc.transform(X[va][:, sup])
    res = {"n_tr": len(tr), "n_va": len(va), "n_features": int(sup.sum()), "va_idx": va.tolist(), "y": y[va].tolist(), "models": {}}
    for m in CONFIGS[cfg][3]:
        cv = np.mean([i[m] for i in inner], 0); b = int(np.argmax(cv)); est = make(m, cands(m)[b]).fit(Xs, ys)
        p = est.predict(Xv); s = score(est, Xv)
        res["models"][m] = {"params": {k_: (v if not isinstance(v, (np.floating,)) else float(v)) for k_, v in cands(m)[b].items()},
                            "inner_cv_f1": float(cv[b]), "F1": f1_score(y[va], p, zero_division=0), "AUC": roc_auc_score(y[va], s),
                            "pred": p.tolist(), "score": [float(v) for v in s]}
    return res
def t_outer2(cfg, fold_id):
    """Tuning inside the repeated CV: RFECV fitted on the outer training fold only; 20-candidate search with
    SMOTE + scaling refitted in each inner fold; refit and score once on the untouched outer validation fold."""
    X, y, tr, va = outer_folds(cfg, fold_id); sup = rfecv().fit(X[tr], y[tr]).support_
    Xo, yo = X[tr][:, sup], y[tr]; inner = {m: [] for m in CONFIGS[cfg][3]}
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED["search"]).split(Xo, yo):
        Xs, ys = SMOTE(random_state=SEED["smote"]).fit_resample(Xo[a], yo[a]); sc = StandardScaler().fit(Xs)
        Xs, Xv = sc.transform(Xs), sc.transform(Xo[b])
        for m in inner: inner[m].append([f1_score(yo[b], make(m, p).fit(Xs, ys).predict(Xv), zero_division=0) for p in cands(m)])
    Xs, ys = SMOTE(random_state=SEED["smote"]).fit_resample(Xo, yo); sc = StandardScaler().fit(Xs); Xs = sc.transform(Xs); Xv = sc.transform(X[va][:, sup])
    res = {"n_tr": len(tr), "n_va": len(va), "n_features": int(sup.sum()), "va_idx": va.tolist(), "y": y[va].tolist(), "models": {}}
    for m in inner:
        cv = np.mean(inner[m], 0); b = int(np.argmax(cv)); est = make(m, cands(m)[b]).fit(Xs, ys); p = est.predict(Xv); s_ = score(est, Xv)
        res["models"][m] = {"params": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in cands(m)[b].items()}, "inner_cv_f1": float(cv[b]),
                            "F1": f1_score(y[va], p, zero_division=0), "AUC": roc_auc_score(y[va], s_), "pred": p.tolist()}
    return res
def t_orig_heldout(cfg):
    """Original pipeline: RFECV + SMOTE once on the training split, then tuning CV on the transformed data; test untouched."""
    X, y, tr, te = outer_folds(cfg, "H"); sup = rfecv().fit(X[tr], y[tr]).support_
    Xr, yr = SMOTE(random_state=SEED["smote"]).fit_resample(X[tr][:, sup], y[tr])
    res = {"n_features": int(sup.sum()), "models": {}}
    for m in CONFIGS[cfg][3]:
        cvs = []
        for p in cands(m):
            f = []
            for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED["search"]).split(Xr, yr):
                sc = StandardScaler().fit(Xr[a]); f.append(f1_score(yr[b], make(m, p).fit(sc.transform(Xr[a]), yr[a]).predict(sc.transform(Xr[b])), zero_division=0))
            cvs.append(np.mean(f))
        bi = int(np.argmax(cvs)); sc = StandardScaler().fit(Xr); est = make(m, cands(m)[bi]).fit(sc.transform(Xr), yr)
        Xt = sc.transform(X[te][:, sup]); p = est.predict(Xt)
        res["models"][m] = {"params": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in cands(m)[bi].items()}, "cv_f1": float(cvs[bi]),
                            "test_F1": f1_score(y[te], p, zero_division=0), "test_AUC": roc_auc_score(y[te], score(est, Xt)),
                            "cm": confusion_matrix(y[te], p, labels=[0, 1]).ravel().tolist()}
    return res
def t_factorial(rep, fold, sel, smo):
    X, y, tr, _ = outer_folds("corpus_dep", "H"); X, y = X[tr], y[tr]; n = len(y)
    fold_of = np.empty(n, int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED["cv"] + rep).split(X, y)): fold_of[va] = f
    sup_out = np.array(load("factsel__out")["support"]) if sel == "out" else None
    Xb = X[:, sup_out] if sel == "out" else X
    if smo.startswith("out"):
        Xr, yr = SMOTE(random_state=SEED["smote"] + rep).fit_resample(Xb, y)
        fr = np.concatenate([fold_of, np.random.RandomState(SEED["smote"] + rep).randint(0, 5, len(yr) - n)]); orig = np.arange(len(yr)) < n
    else: Xr, yr, fr, orig = Xb, y, fold_of, np.ones(n, bool)
    trm = fr != fold; vam = (fr == fold) & (orig if smo == "out_orig" else True)
    Xt, yt = Xr[trm], yr[trm]
    sup = rfecv().fit(Xt, yt).support_ if sel == "in" else np.ones(Xt.shape[1], bool)
    if smo == "in": Xt2, yt2 = SMOTE(random_state=SEED["smote"]).fit_resample(Xt[:, sup], yt)
    else: Xt2, yt2 = Xt[:, sup], yt
    sc = StandardScaler().fit(Xt2); Xv = sc.transform(Xr[vam][:, sup]); yv = yr[vam]
    lf = load("outer__corpus_dep__H")["models"]["SVM"]["params"]
    hp = {"original": {"kernel": "rbf", "gamma": 1.0, "C": 1000.0}, "leakfree": lf}
    out = {"val_prev": float(yv.mean()), "train_prev": float(y.mean())}
    for h, p in hp.items():
        pr = SVC(max_iter=10**7, random_state=SEED["model"], **p).fit(sc.transform(Xt2), yt2).predict(Xv)
        tn, fp, fn, tp = confusion_matrix(yv, pr, labels=[0, 1]).ravel()
        out[h] = {"F1": f1_score(yv, pr, zero_division=0), "TPR": tp / max(tp + fn, 1), "FPR": fp / max(fp + tn, 1)}
    return out

# ---------------------------------------------------------------- scheduling
def path(key): return os.path.join(OUT, "tasks", key.replace("/", "_") + ".json")
def done(key): return os.path.exists(path(key))
def load(key): return json.load(open(path(key)))
def all_tasks():
    T = []
    for cfg in ("corpus_dep", "corpus_ptsd"):   # held-out split: exact leakage-free pipeline (RFECV inside every inner fold)
        T += [(f"inner__{cfg}__H__{k}", ("inner", cfg, "H", k), []) for k in range(5)]
        T.append((f"outer__{cfg}__H", ("outer", cfg, "H"), [f"inner__{cfg}__H__{k}" for k in range(5)]))
        T.append((f"orig__{cfg}", ("orig", cfg), []))
    T.append(("factsel__out", ("factsel",), []))
    for r in range(5):
        for f in range(5):
            for sel in ("out", "in"):
                for smo in ("out_all", "out_orig", "in"):
                    T.append((f"fact__{r}_{f}_{sel}_{smo}", ("fact", r, f, sel, smo), ["outer__corpus_dep__H", "factsel__out"]))
    for cfg in CONFIGS:
        for r in range(5):
            for f in range(5): T.append((f"cv__{cfg}__{r}_{f}", ("cv", cfg, f"{r}_{f}"), []))
    return T
def t_factsel():
    X, y, tr, _ = outer_folds("corpus_dep", "H"); return {"support": rfecv().fit(X[tr], y[tr]).support_.tolist()}
def run(task):
    key, spec = task; t0 = time.time()
    kind = spec[0]
    r = {"inner": lambda: t_inner(*spec[1:]), "outer": lambda: t_outer(*spec[1:]), "orig": lambda: t_orig_heldout(*spec[1:]),
         "fact": lambda: t_factorial(*spec[1:]), "cv": lambda: t_outer2(*spec[1:]), "factsel": lambda: t_factsel()}[kind]()
    tmp = path(key) + ".tmp"; json.dump(r, open(tmp, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o)); os.replace(tmp, path(key))
    return key, round(time.time() - t0, 1)
def init(cfgpath):
    global C, DF, OUT, SEED
    C = json.load(open(cfgpath)); C["data_file"] = os.environ.get("EDAIC_DATA", C["data_file"]); SEED = C["seeds"]; OUT = os.environ.get("EDAIC_OUT", C.get("out", "results_edaic"))
    if not os.path.exists(C["data_file"]):   # DASS-42-only runs need no E-DAIC file; any E-DAIC task then fails with this message
        DF = None; print(f"note: E-DAIC file {C['data_file']} not found; only DASS-42 tasks can run", file=sys.stderr); return
    df = pd.read_csv(C["data_file"]); df[C["gender_col"]] = pd.factorize(df[C["gender_col"]])[0]; DF = df.reset_index(drop=True)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--budget", type=float, default=85); ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--priority", default=""); a = ap.parse_args(); init(a.config); os.makedirs(os.path.join(OUT, "tasks"), exist_ok=True)
    start = time.time(); T = all_tasks(); finished = 0
    pri = [p for p in a.priority.split(",") if p]
    def ready():
        R = [(k, s) for k, s, dep in T if not done(k) and all(done(d) for d in dep)]
        return sorted(R, key=lambda x: (0 if any(p in x[0] for p in pri) else 1, 0 if x[0].startswith("outer") else 1))
    pool = mp.Pool(a.workers, initializer=init, initargs=(a.config,)); inflight = {}
    while True:
        R = [t for t in ready() if t[0] not in inflight]
        while R and len(inflight) < a.workers and time.time() - start < a.budget - 40:
            t = R.pop(0); inflight[t[0]] = pool.apply_async(run, (t,))
        for k in [k for k, h in inflight.items() if h.ready()]:
            try: inflight.pop(k).get(); finished += 1
            except Exception as ex: print("FAILED", k, "".join(__import__("traceback").format_exception(ex))[-4000:], flush=True); inflight.pop(k, None)
        if not inflight and (not R or time.time() - start >= a.budget - 40): break
        if time.time() - start > a.budget: break
        time.sleep(0.5)
    pool.terminate()
    left = sum(not done(k) for k, _, _ in T); print(f"finished {finished} this run; remaining {left} of {len(T)}; {time.time()-start:.0f}s")
