"""Quantum kernels with a fixed-size reference (landmark) set: Nystrom approximation, DASS-42 learning curve.
Exact quantum-kernel SVMs need an n_train x n_train Gram matrix (17,505^2 at n = 21,881: > 3 GB per process). Here each kernel
model uses m = 2,000 reference samples drawn at random (RandomState(13)) from the SMOTE-balanced training fold:
    Phi(x) = k(x, L) K_LL^{-1/2}   (eigenvalues < 1e-10 dropped),   then a linear SVM (hinge loss, same C) on Phi.
This is the standard Nystrom approximation of the kernel SVM (Williams & Seeger, NeurIPS 13, 2000). Cost is O(n m) kernel evaluations.
Models (all on the same 6-dim PCA angle features as the exact versions; hyperparameters = learning-curve fixed_params.json):
    QSVC-ZZ-NY, QSVC-Z-NY  (fidelity kernels, Qiskit-equivalent statevectors), HYB-KER-NY (lam*K_ZZ + (1-lam)*K_RBF),
    SVM-RBF-NY (classical matched control: same landmarks, same linear SVM).
Sizes/folds: n = 5000 (5x2 CV; compared with the exact kernels on identical folds and test cases) and n = full (5x1 CV).
Test cases exclude the 400 respondents of the main benchmark, as in learning_curve.py.
Usage: python src/learning_curve_nystrom.py --workers 2    (resumable)   Outputs: <out>/qdl_lc_ny_tasks/*.json"""
import argparse, json, multiprocessing as mp, os, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G, qnn_hybrid_benchmark as B, quantum_kernel_engine as QE, dass_data as DS

M_LANDMARKS = 2000; LM_SEED = 13; TARGETS = ["dass_dep", "dass_anx"]; SIZES = {"5000": 2, "full": 1}
MODELS = ["QSVC-ZZ-NY", "QSVC-Z-NY", "HYB-KER-NY", "SVM-RBF-NY"]
def kern(m, p, A, L, chunk=2000):   # row-chunked to bound memory (4 GB container); identical values
    if len(A) > chunk: return np.vstack([kern(m, p, A[i:i + chunk], L, chunk) for i in range(0, len(A), chunk)])
    if m == "QSVC-ZZ-NY": return QE.qkernel(A, L, B.K, "ZZ", p["bandwidth"])
    if m == "QSVC-Z-NY": return QE.qkernel(A, L, B.K, "Z", p["bandwidth"])
    if m == "HYB-KER-NY": return p["lam"] * QE.qkernel(A, L, B.K, "ZZ", p["b"]) + (1 - p["lam"]) * B.rbf(A, L, p["gamma"])
    g = p["gamma"]; g = 1.0 / (A.shape[1] * _var["v"]) if g == "scale" else g; return B.rbf(A, L, g)
_var = {}
def task(ds, fold_id, P):
    t, n = ds.split("@"); X, y, idx = DS.dataset(ds); r, f = map(int, fold_id.split("_")); seed = G.SEED["smote"]
    tr, va = list(StratifiedKFold(5, shuffle=True, random_state=G.SEED["cv"] + r).split(X, y))[f]
    prim = set(pd.read_csv(os.path.join(DS.ROOT, "subsample_ids.csv")).row_index); te = va[~np.isin(idx[va], list(prim))]
    Xa, ya, fq = QE.prep(X[tr], y[tr], B.K, seed); Xb = fq(X[te]); yv = y[te]; _var["v"] = Xa.var()
    L = Xa[np.sort(np.random.RandomState(LM_SEED).choice(len(Xa), min(M_LANDMARKS, len(Xa)), replace=False))]
    res = {"ds": ds, "fold": fold_id, "n": n, "n_tr": int(len(tr)), "n_va": int(len(va)), "n_test_scored": int(len(te)), "n_train_smote": int(len(ya)),
           "m_landmarks": int(len(L)), "y": yv.tolist(), "models": {}}
    for m in MODELS:
        p = P[t][m.replace("-NY", "")]["params"]; t0 = time.perf_counter()
        Kll = kern(m, p, L, L); w, V = np.linalg.eigh((Kll + Kll.T) / 2); keep = w > 1e-10; W = V[:, keep] / np.sqrt(w[keep])
        Fa = kern(m, p, Xa, L) @ W; Fb = kern(m, p, Xb, L) @ W
        clf = LinearSVC(C=p["C"], loss="hinge", dual=True, max_iter=50000, random_state=G.SEED["model"]).fit(Fa, ya)
        s_ = clf.decision_function(Fb); pr = (s_ > 0).astype(int)
        res["models"][m] = {"params": p, "rank_kept": int(keep.sum()), "F1": float(f1_score(yv, pr, zero_division=0)), "AUC": float(roc_auc_score(yv, s_)),
                            "pred": pr.tolist(), "tune_s": 0.0, "fit_s": time.perf_counter() - t0, "converged": bool(clf.n_iter_ < 50000)}
    return res
def all_tasks(): return [(f"lcny__{t}@{n}__{r}_{f}", (f"{t}@{n}", f"{r}_{f}")) for n, R in SIZES.items() for t in TARGETS for r in range(R) for f in range(5)]
def path(key): return os.path.join(G.OUT, "qdl_lc_ny_tasks", key + ".json")
_P = {}
def init(cfg): G.init(cfg); _P["P"] = json.load(open(os.path.join(G.OUT, "qdl_lc", "fixed_params.json")))
def run(t):
    key, (ds, fid) = t; t0 = time.time(); r = task(ds, fid, _P["P"]); r["wall_s"] = time.time() - t0
    tmp = path(key) + ".tmp"; json.dump(r, open(tmp, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o)); os.replace(tmp, path(key))
    return key, round(time.time() - t0, 1)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=float, default=30000); ap.add_argument("--only", default="")
    a = ap.parse_args(); G.init(a.config); os.makedirs(os.path.join(G.OUT, "qdl_lc_ny_tasks"), exist_ok=True)
    T = [t for t in all_tasks() if not os.path.exists(path(t[0])) and (not a.only or any(s in t[0] for s in a.only.split(",")))]; start = time.time(); done = 0
    with mp.Pool(a.workers, initializer=init, initargs=(a.config,)) as pool:
        it = pool.imap_unordered(run, T)
        while True:
            try: k_, s_ = it.next(timeout=max(1, a.budget - (time.time() - start))); done += 1; print(k_, s_, flush=True)
            except (StopIteration, mp.TimeoutError): break
            except Exception as ex: print("FAILED", "".join(__import__("traceback").format_exception(ex))[-4000:], flush=True)   # full (remote) traceback
            if time.time() - start > a.budget: break
        pool.terminate()
    left = sum(not os.path.exists(path(t[0])) for t in all_tasks()); print(f"finished {done}; remaining {left} of {len(all_tasks())}", flush=True)
