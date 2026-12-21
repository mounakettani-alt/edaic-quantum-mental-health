"""DASS-42 learning curve for the QML / QDL / hybrid benchmark (fixed-hyperparameter design).
Why fixed hyperparameters: the sandbox used for the paper has 2 CPU cores; full nested tuning at n = 5,000 would take > 5 h
of wall time per target. Each model therefore keeps the configuration that its nested inner CV selected most often across the
25 outer folds of the main benchmark at n = 400 (ties -> first in grid order).
Leakage control: the 400 respondents used for that selection (data/dass/subsample_ids.csv) are never test cases at n > 400;
they may be training cases. Test metrics at n > 400 are computed on the remaining rows of each outer test fold.
Design:
  n in {1000, 2000, 5000}: nested seeded subsamples of the 21,881 filtered respondents (they contain the n = 400 sample);
      all 12 models, 5-fold x 2-repeat CV (StratifiedKFold seed 2026 + r, r = 0, 1).
  n = full (21,881): 5-fold x 1 repeat (compute); all models except the quantum/hybrid kernel models (Gram matrices of 17,505^2 exceed the 3 GB process memory limit).
  n = 400: taken from the main benchmark (nested-tuned), folds r = 0, 1 (learning_curve_aggregate.py).
Preprocessing, seeds, epochs and model code are those of qdl_benchmark.task().
Usage: python src/learning_curve.py --workers 2 --budget 30000     (resumable; one JSON per task)
Outputs: <out>/qdl_lc_tasks/*.json, <out>/qdl_lc/fixed_params.json"""
import argparse, collections, glob, json, multiprocessing as mp, os, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G, qnn_hybrid_benchmark as B, quantum_kernel_engine as QE, dass_data as DS

SIZES = ["1000", "2000", "5000", "full"]; REPEATS = 2; TARGETS = ["dass_dep", "dass_anx"]
MODELS = ["QNN-RU", "QCNN", "HYB-DQC", "CL-TWIN", "HYB-KER", "LR-full", "MLP-full", "SVM-RBF", "LR", "MLP", "QSVC-ZZ", "QSVC-Z"]
KERNEL = {"HYB-KER", "QSVC-ZZ", "QSVC-Z", "SVM-RBF"}
def fixed_params(out):
    P = {}
    for t in TARGETS:
        P[t] = {}
        for m in MODELS:
            c = collections.Counter(json.dumps(json.load(open(f))["models"][m]["params"], sort_keys=True)
                                    for f in sorted(glob.glob(os.path.join(out, "qdl_tasks", f"qdl__{t}__[0-4]_[0-4].json"))))
            gr = [json.dumps({a: (list(b) if isinstance(b, tuple) else b) for a, b in p.items()}, sort_keys=True) for p in (B.GRID.get(m) or QE.GRIDS[m])]
            top = max(c.values()); best = next(g for g in gr if c.get(g, 0) == top)
            P[t][m] = {"params": json.loads(best), "selected_in_folds": top, "of": sum(c.values())}
    return P
def _p(m, p): return {a: (tuple(b) if a == "hidden_layer_sizes" else b) for a, b in p.items()}
def task(ds, fold_id, P):
    t, n = ds.split("@"); X, y, idx = DS.dataset(ds); r, f = map(int, fold_id.split("_")); seed = G.SEED["smote"]
    tr, va = list(StratifiedKFold(5, shuffle=True, random_state=G.SEED["cv"] + r).split(X, y))[f]
    prim = set(pd.read_csv(os.path.join(DS.ROOT, "subsample_ids.csv")).row_index); te = va[~np.isin(idx[va], list(prim))]
    Xa, ya, fq = QE.prep(X[tr], y[tr], B.K, seed); Xb = fq(X[te]); Fa, _, ff = B.prep_full(X[tr], y[tr], seed); Fb = ff(X[te]); yv = y[te]
    res = {"ds": ds, "fold": fold_id, "n": n, "n_tr": int(len(tr)), "n_va": int(len(va)), "n_test_scored": int(len(te)), "y": yv.tolist(), "models": {}}
    for m in MODELS:
        if n == "full" and m in KERNEL - {"SVM-RBF"}: continue
        p = _p(m, P[t][m]["params"]); t0 = time.perf_counter()
        if m in ("QNN-RU", "QCNN", "HYB-DQC", "CL-TWIN"):
            A, Bb = (Xa, Xb) if m in ("QNN-RU", "QCNN") else (Fa, Fb)
            mod = B.QModel(m, p, A.shape[1]).fit(A, ya); s_ = mod.decision(Bb); pr = (s_ > 0).astype(int)
        elif m == "HYB-KER":
            Ka = p["lam"] * QE.qkernel(Xa, None, B.K, "ZZ", p["b"]) + (1 - p["lam"]) * B.rbf(Xa, Xa, p["gamma"])
            Kb = p["lam"] * QE.qkernel(Xb, Xa, B.K, "ZZ", p["b"]) + (1 - p["lam"]) * B.rbf(Xb, Xa, p["gamma"])
            clf = SVC(kernel="precomputed", C=p["C"], random_state=G.SEED["model"]).fit(Ka, ya); pr, s_ = clf.predict(Kb), clf.decision_function(Kb)
        elif m in ("LR-full", "MLP-full"): pr, s_ = B.run_classical(m, p, Fa, ya, Fb, G.SEED["model"])
        else: pr, s_, _ = QE.fit_predict(m, p, Xa, ya, Xb, B.K, G.SEED["model"])
        res["models"][m] = {"params": P[t][m]["params"], "F1": float(f1_score(yv, pr, zero_division=0)), "AUC": float(roc_auc_score(yv, s_)),
                            "pred": np.asarray(pr).astype(int).tolist(), "tune_s": 0.0, "fit_s": time.perf_counter() - t0}
    return res
def all_tasks():
    return [(f"lc__{t}@{n}__{r}_{f}", (f"{t}@{n}", f"{r}_{f}")) for n in SIZES for t in TARGETS for r in range(REPEATS if n != "full" else 1) for f in range(5)]
def path(key): return os.path.join(G.OUT, "qdl_lc_tasks", key + ".json")
_P = {}
def run(t):
    key, (ds, fid) = t; t0 = time.time(); r = task(ds, fid, _P["P"]); r["wall_s"] = time.time() - t0
    tmp = path(key) + ".tmp"; json.dump(r, open(tmp, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o)); os.replace(tmp, path(key))
    return key, round(time.time() - t0, 1)
def init(cfg): G.init(cfg); _P["P"] = json.load(open(os.path.join(G.OUT, "qdl_lc", "fixed_params.json")))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=float, default=3600); ap.add_argument("--only", default="")
    a = ap.parse_args(); G.init(a.config); os.makedirs(os.path.join(G.OUT, "qdl_lc_tasks"), exist_ok=True); os.makedirs(os.path.join(G.OUT, "qdl_lc"), exist_ok=True)
    json.dump(fixed_params(G.OUT), open(os.path.join(G.OUT, "qdl_lc", "fixed_params.json"), "w"), indent=1)
    T = [t for t in all_tasks() if not os.path.exists(path(t[0])) and (not a.only or any(s in t[0] for s in a.only.split(",")))]
    start = time.time(); done = 0
    with mp.Pool(a.workers, initializer=init, initargs=(a.config,)) as pool:
        it = pool.imap_unordered(run, T)
        while True:
            try: k_, s_ = it.next(timeout=max(1, a.budget - (time.time() - start))); done += 1; print(k_, s_, flush=True)
            except (StopIteration, mp.TimeoutError): break
            except Exception as ex: print("FAILED", "".join(__import__("traceback").format_exception(ex))[-4000:], flush=True)   # full (remote) traceback
            if time.time() - start > a.budget: break
        pool.terminate()
    left = sum(not os.path.exists(path(t[0])) for t in all_tasks()); print(f"finished {done}; remaining {left} of {len(all_tasks())}", flush=True)
