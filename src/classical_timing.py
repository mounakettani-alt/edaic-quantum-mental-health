"""Training-time benchmark for each algorithm on the held-out E-DAIC split (seed 42, n_train = 220).
Usage: python src/classical_timing.py --config config/config_edaic.json --target corpus_dep [--part rfecv|final|search]
Single-threaded (set OPENBLAS/OMP/MKL_NUM_THREADS=1). Writes results_edaic/timing/<target>_<part>.json."""
import argparse, json, os, sys, time, platform, warnings
warnings.filterwarnings("ignore")
import numpy as np
from ast import literal_eval
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G

ap = argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--target"); ap.add_argument("--part")
ap.add_argument("--models", default="LR,RF,SVM,MLP"); ap.add_argument("--reps", type=int, default=10)
a = ap.parse_args()
G.init(a.config)
OUTD = os.path.join(G.OUT, "timing"); os.makedirs(OUTD, exist_ok=True)
X, y, tr, te = G.outer_folds(a.target, "H")
held = G.load(f"outer__{a.target}__H")["models"]

def clock(fn):
    w0, c0 = time.perf_counter(), time.process_time(); r = fn(); return time.perf_counter() - w0, time.process_time() - c0, r

res = {"target": a.target, "part": a.part, "n_train": int(len(tr)), "n_test": int(len(te)),
       "python": platform.python_version(), "cpu": platform.processor() or platform.machine()}
if a.part == "rfecv":   # model-independent step: RFECV (100-tree RF, step 1, 5-fold) on the training split
    w, c, sel = clock(lambda: G.rfecv().fit(X[tr], y[tr]))
    res.update(rfecv_wall_s=w, rfecv_cpu_s=c, n_candidates=int(X.shape[1]), n_selected=int(sel.support_.sum()))
    np.save(os.path.join(OUTD, f"{a.target}_support.npy"), sel.support_)
else:
    sup = np.load(os.path.join(OUTD, f"{a.target}_support.npy"))
    Xs, ys = SMOTE(random_state=G.SEED["smote"]).fit_resample(X[tr][:, sup], y[tr])
    sc = StandardScaler().fit(Xs); Xs = sc.transform(Xs); Xt = sc.transform(X[te][:, sup])
    res["n_train_after_smote"] = int(len(ys)); res["models"] = {}
    for m in a.models.split(","):
        if a.part == "final":   # fit of the selected configuration, repeated
            pp = held[m]["params"]; p = dict(pp if isinstance(pp, dict) else literal_eval(pp)); p = {k: (tuple(v) if isinstance(v, list) else v) for k, v in p.items()}; fits, preds, cpus = [], [], []
            for _ in range(a.reps):
                w, c, est = clock(lambda: G.make(m, p).fit(Xs, ys)); fits.append(w); cpus.append(c)
                preds.append(clock(lambda: est.predict(Xt))[0])
            res["models"][m] = {"params": str(p), "fit_wall_s_median": float(np.median(fits)), "fit_wall_s_min": float(np.min(fits)),
                                "fit_wall_s_max": float(np.max(fits)), "fit_cpu_s_median": float(np.median(cpus)),
                                "predict_ms_median": float(np.median(preds) * 1000), "reps": a.reps}
        else:                   # hyperparameter search: 20 candidates x 5 inner folds on the selected features
            def search():
                for itr, iva in StratifiedKFold(5, shuffle=True, random_state=G.SEED["search"]).split(X[tr], y[tr]):
                    Xi, yi = SMOTE(random_state=G.SEED["smote"]).fit_resample(X[tr][itr][:, sup], y[tr][itr])
                    s = StandardScaler().fit(Xi); Xi = s.transform(Xi)
                    for p in G.cands(m): G.make(m, p).fit(Xi, yi)
            w, c, _ = clock(search)
            res["models"][m] = {"search_wall_s": w, "search_cpu_s": c, "fits": 100}
json.dump(res, open(os.path.join(OUTD, f"{a.target}_{a.part}{'_' + a.models.replace(',', '') if a.part == 'search' else ''}.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
