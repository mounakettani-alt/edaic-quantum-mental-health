"""Classical vs quantum (Qiskit) classifiers on E-DAIC with matched inputs.
Every model sees the same k-dimensional input built inside each training fold:
SMOTE -> StandardScaler -> PCA(k) -> MinMax to [0, pi]  (k = number of qubits).
Models (tuned by inner stratified 5-fold CV on F1, all preprocessing refitted per inner fold):
  classical:  SVM-RBF, LR, MLP
  quantum:    QSVC-ZZ  (SVC on the Qiskit fidelity kernel of ZZFeatureMap(k, reps=2), bandwidth-scaled)
              QSVC-Z   (same with the non-entangling ZFeatureMap(k, reps=2); k = 6 only)
              VQC      (ZZFeatureMap(k, reps=1) + RealAmplitudes(k, reps=2), COBYLA 80 iterations, untuned; k = 6 only)
Exact statevector simulation (qiskit 1.2.4, qiskit-machine-learning 0.8.2).
Usage: python src/quantum_kernel_engine.py --config config/config_edaic.json --workers 2 --budget 3600
Tasks are resumable and written to <out>/quantum_tasks/<key>.json"""
import argparse, json, os, sys, time, warnings, multiprocessing as mp
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G

KS = [4, 6, 8]
BANDWIDTHS = [0.1, 0.25, 0.5, 1.0]
CS = [0.1, 1.0, 10.0, 100.0]
GRIDS = {
    "SVM-RBF": [{"C": c, "gamma": g} for c in CS for g in [0.01, 0.1, 1.0, "scale"]],
    "LR": [{"C": float(c)} for c in np.logspace(-3, 2, 8)],
    "MLP": [{"hidden_layer_sizes": h, "alpha": a} for h in [(8,), (16,)] for a in [1e-4, 1e-2, 1.0]],
    "QSVC-ZZ": [{"bandwidth": b, "C": c} for b in BANDWIDTHS for c in CS],
    "QSVC-Z": [{"bandwidth": b, "C": c} for b in BANDWIDTHS for c in CS],
}
VQC_ITERS = 80

def prep(Xtr, ytr, k, seed):
    Xs, ys = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
    sc = StandardScaler().fit(Xs); pca = PCA(n_components=k, svd_solver="full").fit(sc.transform(Xs))
    mm = MinMaxScaler(feature_range=(0, np.pi)).fit(pca.transform(sc.transform(Xs)))
    f = lambda X: mm.transform(pca.transform(sc.transform(X)))
    return f(Xs), ys, f

_SV = {}
def statevectors(X, k, fmap):
    from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap
    from qiskit.quantum_info import Statevector
    key = (k, fmap)
    if key not in _SV:
        _SV[key] = (ZZFeatureMap(k, reps=2) if fmap == "ZZ" else ZFeatureMap(k, reps=2))
    qc = _SV[key]; P = qc.parameters
    return np.array([Statevector(qc.assign_parameters(dict(zip(P, x)))).data for x in X])
def qkernel(XA, XB, k, fmap, bw):
    """Fidelity kernel |<phi(bw*a)|phi(bw*b)>|^2; identical to qiskit_machine_learning FidelityStatevectorKernel."""
    A = statevectors(bw * XA, k, fmap); B = A if XB is None else statevectors(bw * XB, k, fmap)
    return np.abs(A.conj() @ B.T) ** 2

def fit_predict(model, p, Xa, ya, Xb, k, seed):
    """Returns (pred, score, fit_seconds)."""
    t0 = time.perf_counter()
    if model.startswith("QSVC"):
        fm = model.split("-")[1]
        Ka = qkernel(Xa, None, k, fm, p["bandwidth"]); Kb = qkernel(Xb, Xa, k, fm, p["bandwidth"])
        clf = SVC(kernel="precomputed", C=p["C"], random_state=seed).fit(Ka, ya); t = time.perf_counter() - t0
        return clf.predict(Kb), clf.decision_function(Kb), t
    if model == "SVM-RBF": clf = SVC(kernel="rbf", random_state=seed, **p)
    elif model == "LR": clf = LogisticRegression(max_iter=5000, random_state=seed, **p)
    elif model == "MLP": clf = MLPClassifier(max_iter=3000, random_state=seed, **p)
    clf.fit(Xa, ya); t = time.perf_counter() - t0
    s = clf.decision_function(Xb) if hasattr(clf, "decision_function") else clf.predict_proba(Xb)[:, 1]
    return clf.predict(Xb), s, t

def models_for(k): return ["SVM-RBF", "LR", "MLP", "QSVC-ZZ"] + (["QSVC-Z"] if k == 6 else [])

def t_qk(cfg, fold_id, k):
    """Classical + quantum-kernel models for one outer fold and qubit count, tuned in inner CV."""
    X, y, tr, va = G.outer_folds(cfg, fold_id); seed = G.SEED["smote"]; ms = models_for(k)
    inner = {m: np.zeros(len(GRIDS[m])) for m in ms}; tune_t = {m: 0.0 for m in ms}
    for itr, iva in StratifiedKFold(5, shuffle=True, random_state=G.SEED["search"]).split(X[tr], y[tr]):
        Xa, ya, f = prep(X[tr][itr], y[tr][itr], k, seed); Xb, yb = f(X[tr][iva]), y[tr][iva]
        for m in ms:
            t0 = time.perf_counter()
            if m.startswith("QSVC"):
                fm = m.split("-")[1]
                for bw in BANDWIDTHS:
                    Ka = qkernel(Xa, None, k, fm, bw); Kb = qkernel(Xb, Xa, k, fm, bw)
                    for j, p in enumerate(GRIDS[m]):
                        if p["bandwidth"] != bw: continue
                        pr = SVC(kernel="precomputed", C=p["C"], random_state=G.SEED["model"]).fit(Ka, ya).predict(Kb)
                        inner[m][j] += f1_score(yb, pr, zero_division=0) / 5
            else:
                for j, p in enumerate(GRIDS[m]):
                    inner[m][j] += f1_score(yb, fit_predict(m, p, Xa, ya, Xb, k, G.SEED["model"])[0], zero_division=0) / 5
            tune_t[m] += time.perf_counter() - t0
    Xa, ya, f = prep(X[tr], y[tr], k, seed); Xb = f(X[va])
    res = {"n_tr": int(len(tr)), "n_va": int(len(va)), "k": k, "y": y[va].tolist(), "models": {}}
    if fold_id == "H":   # kernel-concentration diagnostic on the training input
        res["kernel_offdiag"] = {}
        for fm in (["ZZ", "Z"] if k == 6 else ["ZZ"]):
            for bw in BANDWIDTHS:
                K = qkernel(Xa, None, k, fm, bw); o = K[~np.eye(len(K), dtype=bool)]
                res["kernel_offdiag"][f"{fm}_{bw}"] = {"mean": float(o.mean()), "var": float(o.var())}
    for m in ms:
        j = int(np.argmax(inner[m])); p = GRIDS[m][j]
        pr, s, t = fit_predict(m, p, Xa, ya, Xb, k, G.SEED["model"])
        res["models"][m] = {"params": {a: (list(b) if isinstance(b, tuple) else b) for a, b in p.items()}, "inner_cv_f1": float(inner[m][j]),
                            "F1": float(f1_score(y[va], pr, zero_division=0)), "AUC": float(roc_auc_score(y[va], s)),
                            "pred": pr.astype(int).tolist(), "score": np.asarray(s, float).tolist(), "fit_s": t, "tune_s": tune_t[m]}
    if fold_id == "H" and k == 6:   # cross-check: Qiskit's own QSVC + FidelityStatevectorKernel give the same predictions
        from qiskit.circuit.library import ZZFeatureMap
        from qiskit_machine_learning.kernels import FidelityStatevectorKernel
        from qiskit_machine_learning.algorithms import QSVC
        p = res["models"]["QSVC-ZZ"]["params"]
        q = QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=ZZFeatureMap(k, reps=2)), C=p["C"], random_state=G.SEED["model"])
        q.fit(p["bandwidth"] * Xa, ya); pq = q.predict(p["bandwidth"] * Xb)
        res["qiskit_qsvc_agreement"] = float((pq == np.array(res["models"]["QSVC-ZZ"]["pred"])).mean())
    return res

def t_vqc(cfg, fold_id, k=6):
    from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
    from qiskit.primitives import Sampler
    from qiskit_machine_learning.algorithms import VQC
    from qiskit_machine_learning.optimizers import COBYLA
    from qiskit_machine_learning.utils import algorithm_globals
    algorithm_globals.random_seed = G.SEED["model"]
    X, y, tr, va = G.outer_folds(cfg, fold_id); Xa, ya, f = prep(X[tr], y[tr], k, G.SEED["smote"]); Xb = f(X[va])
    ans = RealAmplitudes(k, reps=2); x0 = np.random.RandomState(G.SEED["model"]).uniform(-np.pi, np.pi, ans.num_parameters)
    hist = []
    v = VQC(feature_map=ZZFeatureMap(k, reps=1), ansatz=ans, optimizer=COBYLA(maxiter=VQC_ITERS), sampler=Sampler(),
            initial_point=x0, callback=lambda w, l: hist.append(float(l)))
    t0 = time.perf_counter(); v.fit(Xa, ya); t = time.perf_counter() - t0
    proba = v.predict_proba(Xb); pr = np.argmax(proba, 1); s = proba[:, 1]
    yv = y[va]
    return {"n_tr": int(len(tr)), "n_va": int(len(va)), "k": k, "y": yv.tolist(), "models": {"VQC": {
        "params": {"feature_map": "ZZFeatureMap(reps=1)", "ansatz": "RealAmplitudes(reps=2)", "n_params": int(ans.num_parameters), "optimizer": f"COBYLA({VQC_ITERS})"},
        "train_acc": float(v.score(Xa, ya)), "F1": float(f1_score(yv, pr, zero_division=0)), "AUC": float(roc_auc_score(yv, s)),
        "pred": pr.astype(int).tolist(), "score": s.tolist(), "fit_s": t, "loss_history": hist}}}

def all_tasks():
    T = []
    folds = ["H"] + [f"{r}_{f}" for r in range(5) for f in range(5)]
    for cfg in ("corpus_dep", "corpus_ptsd"):
        for fid in folds:
            for k in KS: T.append((f"qk__{cfg}__{fid}__k{k}", ("qk", cfg, fid, k)))
            T.append((f"vqc__{cfg}__{fid}__k6", ("vqc", cfg, fid, 6)))
    return T
def path(key): return os.path.join(G.OUT, "quantum_tasks", key + ".json")
def run(task):
    key, spec = task; t0 = time.time()
    r = t_qk(*spec[1:]) if spec[0] == "qk" else t_vqc(*spec[1:])
    tmp = path(key) + ".tmp"; json.dump(r, open(tmp, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o)); os.replace(tmp, path(key))
    return key, round(time.time() - t0, 1)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=float, default=3600); ap.add_argument("--only", default="")
    a = ap.parse_args(); G.init(a.config); os.makedirs(os.path.join(G.OUT, "quantum_tasks"), exist_ok=True)
    T = [t for t in all_tasks() if not os.path.exists(path(t[0])) and (not a.only or any(s in t[0] for s in a.only.split(",")))]
    T.sort(key=lambda t: (0 if "__H__" in t[0] else 1, 0 if t[0].startswith("vqc") else 1))   # held-out first, VQC interleaved early
    start = time.time(); done = 0
    with mp.Pool(a.workers, initializer=G.init, initargs=(a.config,)) as pool:
        it = pool.imap_unordered(run, T)
        while True:
            try: k_, s = it.next(timeout=max(1, a.budget - (time.time() - start))); done += 1; print(k_, s, flush=True)
            except (StopIteration, mp.TimeoutError): break
            except Exception as ex: print("FAILED", "".join(__import__("traceback").format_exception(ex))[-4000:], flush=True)   # full (remote) traceback
            if time.time() - start > a.budget: break
        pool.terminate()
    left = sum(not os.path.exists(path(t[0])) for t in all_tasks()); print(f"finished {done}; remaining {left} of {len(all_tasks())}", flush=True)
