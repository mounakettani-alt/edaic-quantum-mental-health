"""Quantum machine learning / quantum deep learning / hybrid benchmark (T12).
Models (all trained in numpy on the exact simulator in statevector_simulator.py; circuits exportable to Qiskit):
  QNN-RU    data re-uploading quantum neural network, k=6 qubits, input = matched PCA(6) angles in [0, pi]
  QCNN      quantum convolutional neural network, 6 -> 3 -> 1 qubits, same input
  HYB-DQC   hybrid dressed quantum circuit: full standardized features -> Linear(d,6) -> (pi/2)tanh -> 6-qubit VQC
            -> <Z_q> (6 values) -> Linear(6,1)   (Mari et al. 2020)
  CL-TWIN   classical twin of HYB-DQC: quantum layer replaced by a classical tanh Dense(6,6) layer(s)
  HYB-KER   hybrid kernel SVM: K = lam*K_ZZ(b) + (1-lam)*K_RBF(gamma), K_ZZ = Qiskit ZZFeatureMap(6, reps=2) fidelity kernel
  LR-full, MLP-full   classical models on the same full standardized features as HYB-DQC / CL-TWIN
For the external DASS-42 targets (dass_data.py) the matched k=6 comparators LR / SVM-RBF / MLP / QSVC-ZZ / QSVC-Z are run here with the grids of
quantum_kernel_engine.py; for E-DAIC they are taken from results_edaic/quantum_tasks (identical folds, seeds and preprocessing).
Training: full-batch Adam (lr 0.05, beta1 .9, beta2 .999, eps 1e-8), 150 epochs, binary cross-entropy on logits,
weights initialised from RandomState(13). Hyper-parameters tuned by the same inner stratified 5-fold CV on F1.
Usage: python src/qnn_hybrid_benchmark.py --workers 2 --budget 3600   (resumable; JSON per task in results_edaic/qdl_tasks/)
"""
import argparse, json, os, sys, time, warnings, multiprocessing as mp
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G
import quantum_kernel_engine as QE
import statevector_simulator as S
import dass_data as DS

K = 6; EPOCHS = 150; LR_ADAM = 0.05; INIT_SEED = 13
GRID = {
    "QNN-RU": [{"L": L, "b": b} for L in (1, 2, 3) for b in (0.5, 1.0)],
    "QCNN": [{"b": b} for b in (0.5, 1.0)],
    "HYB-DQC": [{"L": L, "wd": wd} for L in (1, 2) for wd in (1e-2, 1e-1)],
    "CL-TWIN": [{"L": L, "wd": wd} for L in (1, 2) for wd in (1e-2, 1e-1)],
    "HYB-KER": [{"lam": lam, "b": b, "gamma": g, "C": c} for lam in (0.25, 0.5, 0.75) for b in QE.BANDWIDTHS
                for g in (0.1, 1.0) for c in QE.CS],
    "LR-full": [{"C": float(c)} for c in np.logspace(-3, 2, 8)],
    "MLP-full": [{"hidden_layer_sizes": h, "alpha": a} for h in [(8,), (16,)] for a in [1e-4, 1e-2, 1.0]],
}
MATCHED = ["SVM-RBF", "LR", "MLP", "QSVC-ZZ", "QSVC-Z"]

# ------------------------------------------------------------------ data
def get_folds(ds, fold_id):
    if ds.startswith("corpus"): return G.outer_folds(ds, fold_id)
    X, y, _ = DS.dataset(ds)
    if fold_id == "H":
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=G.SEED["split"]); return X, y, tr, te
    r, f = map(int, fold_id.split("_"))
    tr, va = list(StratifiedKFold(5, shuffle=True, random_state=G.SEED["cv"] + r).split(X, y))[f]; return X, y, tr, va
def prep_full(Xtr, ytr, seed):
    Xs, ys = SMOTE(random_state=seed).fit_resample(Xtr, ytr); sc = StandardScaler().fit(Xs)
    return sc.transform(Xs), ys, sc.transform

# ------------------------------------------------------------------ optimisation
def bce(z, y):
    p = 1 / (1 + np.exp(-z)); L = np.mean(np.logaddexp(0, z) - y * z); return L, (p - y) / len(y)
class Adam:
    def __init__(s, shapes, lr): s.m = [np.zeros(sh) for sh in shapes]; s.v = [np.zeros(sh) for sh in shapes]; s.t = 0; s.lr = lr
    def step(s, P, Gr):
        s.t += 1
        for i, (p, g) in enumerate(zip(P, Gr)):
            s.m[i] = .9 * s.m[i] + .1 * g; s.v[i] = .999 * s.v[i] + .001 * g * g
            p -= s.lr * (s.m[i] / (1 - .9 ** s.t)) / (np.sqrt(s.v[i] / (1 - .999 ** s.t)) + 1e-8)

class QModel:
    """kind in {QNN-RU, QCNN, HYB-DQC, CL-TWIN}; .fit(X, y), .decision(X) -> logits"""
    def __init__(s, kind, p, d): s.kind, s.p, s.d = kind, p, d
    def _init(s):
        r = np.random.RandomState(INIT_SEED); k = s.kind; P = {}
        if k == "QNN-RU": s.circ, nw, s.ro = S.reupload_qnn(K, s.p["L"])
        elif k == "QCNN": s.circ, nw, s.ro = S.qcnn(K)
        elif k == "HYB-DQC": s.circ, nw, s.ro = S.dressed_vqc(K, s.p["L"])
        if k in ("QNN-RU", "QCNN", "HYB-DQC"): P["w"] = r.uniform(-np.pi, np.pi, nw)
        if k in ("QNN-RU", "QCNN"): P["s"] = np.array([2.0]); P["c"] = np.array([0.0])
        if k in ("HYB-DQC", "CL-TWIN"):
            P["W1"] = r.normal(0, 1 / np.sqrt(s.d), (s.d, K)); P["b1"] = np.zeros(K)
            P["W2"] = r.normal(0, 1 / np.sqrt(K), K); P["b2"] = np.zeros(1)
        if k == "CL-TWIN":
            for l in range(s.p["L"]): P[f"H{l}"] = r.normal(0, 1 / np.sqrt(K), (K, K)); P[f"h{l}"] = np.zeros(K)
        s.P = P
    def _fwd_bwd(s, X, y=None):
        P, k = s.P, s.kind; gr = {}
        if k in ("QNN-RU", "QCNN"):
            a = s.p["b"] * X; E, psi = S.expect(s.circ, K, P["w"], a, s.ro); z = P["s"][0] * E[:, 0] + P["c"][0]
            if y is None: return z
            L, gz = bce(z, y); gr["s"] = np.array([gz @ E[:, 0]]); gr["c"] = np.array([gz.sum()])
            gw, _ = S.adjoint_grad(s.circ, K, P["w"], a, s.ro, (gz * P["s"][0])[:, None], psi); gr["w"] = gw
            return L, gr
        u = X @ P["W1"] + P["b1"]; t = np.tanh(u)
        if k == "HYB-DQC":
            a = (np.pi / 2) * t; E, psi = S.expect(s.circ, K, P["w"], a, s.ro); h = E
        else:
            hs = [t]
            for l in range(s.p["L"]): hs.append(np.tanh(hs[-1] @ P[f"H{l}"] + P[f"h{l}"]))
            h = hs[-1]
        z = h @ P["W2"] + P["b2"][0]
        if y is None: return z
        L, gz = bce(z, y); wd = s.p["wd"]
        gr["W2"] = h.T @ gz; gr["b2"] = np.array([gz.sum()]); gh = np.outer(gz, P["W2"])
        if k == "HYB-DQC":
            gw, ga = S.adjoint_grad(s.circ, K, P["w"], a, s.ro, gh, psi); gr["w"] = gw; gt = ga * (np.pi / 2)
        else:
            for l in reversed(range(s.p["L"])):
                gpre = gh * (1 - hs[l + 1] ** 2); gr[f"H{l}"] = hs[l].T @ gpre + wd * P[f"H{l}"]; gr[f"h{l}"] = gpre.sum(0)
                gh = gpre @ P[f"H{l}"].T
            gt = gh
        gu = gt * (1 - t ** 2); gr["W1"] = X.T @ gu + wd * P["W1"]; gr["b1"] = gu.sum(0); gr["W2"] = gr["W2"] + wd * P["W2"]
        return L, gr
    def fit(s, X, y):
        s._init(); keys = list(s.P); opt = Adam([s.P[q].shape for q in keys], LR_ADAM); s.loss = []
        for _ in range(EPOCHS):
            L, gr = s._fwd_bwd(X, y); s.loss.append(float(L)); opt.step([s.P[q] for q in keys], [gr[q] for q in keys])
        s.loss.append(float(s._fwd_bwd(X, y)[0])); return s
    def decision(s, X): return s._fwd_bwd(X)
    def n_params(s): return int(sum(v.size for v in s.P.values()))

# ------------------------------------------------------------------ hybrid kernel
def rbf(A, B, g):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T; return np.exp(-g * np.maximum(d, 0))

def run_classical(m, p, Xa, ya, Xb, seed):
    if m == "LR-full": c = LogisticRegression(max_iter=5000, random_state=seed, **p)
    else: c = MLPClassifier(max_iter=3000, random_state=seed, **p)
    c.fit(Xa, ya); s_ = c.decision_function(Xb) if hasattr(c, "decision_function") else c.predict_proba(Xb)[:, 1]
    return c.predict(Xb), s_

def models_for(ds): return ["QNN-RU", "QCNN", "HYB-DQC", "CL-TWIN", "HYB-KER", "LR-full", "MLP-full"] + (MATCHED if ds.startswith("dass") else [])

def task(ds, fold_id):
    X, y, tr, va = get_folds(ds, fold_id); seed = G.SEED["smote"]; ms = models_for(ds)
    inner = {m: np.zeros(len(GRID.get(m, QE.GRIDS.get(m, [])))) for m in ms}; tune = {m: 0.0 for m in ms}
    for itr, iva in StratifiedKFold(5, shuffle=True, random_state=G.SEED["search"]).split(X[tr], y[tr]):
        Xa, ya, f = QE.prep(X[tr][itr], y[tr][itr], K, seed); Xb, yb = f(X[tr][iva]), y[tr][iva]
        Fa, yfa, ff = prep_full(X[tr][itr], y[tr][itr], seed); Fb = ff(X[tr][iva])
        assert np.array_equal(ya, yfa)
        KQ = {b: (QE.qkernel(Xa, None, K, "ZZ", b), QE.qkernel(Xb, Xa, K, "ZZ", b)) for b in QE.BANDWIDTHS}   # shared by HYB-KER / QSVC-ZZ
        KZ = {b: (QE.qkernel(Xa, None, K, "Z", b), QE.qkernel(Xb, Xa, K, "Z", b)) for b in QE.BANDWIDTHS} if "QSVC-Z" in ms else {}
        for m in ms:
            t0 = time.perf_counter(); gr = GRID.get(m) or QE.GRIDS[m]
            if m in ("QNN-RU", "QCNN"):
                for j, p in enumerate(gr): inner[m][j] += f1_score(yb, (QModel(m, p, K).fit(Xa, ya).decision(Xb) > 0).astype(int), zero_division=0) / 5
            elif m in ("HYB-DQC", "CL-TWIN"):
                for j, p in enumerate(gr): inner[m][j] += f1_score(yb, (QModel(m, p, Fa.shape[1]).fit(Fa, ya).decision(Fb) > 0).astype(int), zero_division=0) / 5
            elif m == "HYB-KER":
                KR = {g: (rbf(Xa, Xa, g), rbf(Xb, Xa, g)) for g in (0.1, 1.0)}
                for j, p in enumerate(gr):
                    Ka = p["lam"] * KQ[p["b"]][0] + (1 - p["lam"]) * KR[p["gamma"]][0]; Kb = p["lam"] * KQ[p["b"]][1] + (1 - p["lam"]) * KR[p["gamma"]][1]
                    pr = SVC(kernel="precomputed", C=p["C"], random_state=G.SEED["model"]).fit(Ka, ya).predict(Kb)
                    inner[m][j] += f1_score(yb, pr, zero_division=0) / 5
            elif m in ("LR-full", "MLP-full"):
                for j, p in enumerate(gr): inner[m][j] += f1_score(yb, run_classical(m, p, Fa, ya, Fb, G.SEED["model"])[0], zero_division=0) / 5
            elif m in ("QSVC-ZZ", "QSVC-Z"):
                for bw in QE.BANDWIDTHS:
                    Ka, Kb = (KQ if m == "QSVC-ZZ" else KZ)[bw]
                    for j, p in enumerate(gr):
                        if p["bandwidth"] != bw: continue
                        pr = SVC(kernel="precomputed", C=p["C"], random_state=G.SEED["model"]).fit(Ka, ya).predict(Kb)
                        inner[m][j] += f1_score(yb, pr, zero_division=0) / 5
            else:
                for j, p in enumerate(gr): inner[m][j] += f1_score(yb, QE.fit_predict(m, p, Xa, ya, Xb, K, G.SEED["model"])[0], zero_division=0) / 5
            tune[m] += time.perf_counter() - t0
    Xa, ya, f = QE.prep(X[tr], y[tr], K, seed); Xb = f(X[va]); Fa, _, ff = prep_full(X[tr], y[tr], seed); Fb = ff(X[va]); yv = y[va]
    res = {"ds": ds, "fold": fold_id, "n_tr": int(len(tr)), "n_va": int(len(va)), "n_train_smote": int(len(ya)), "d_full": int(Fa.shape[1]),
           "y": yv.tolist(), "models": {}}
    for m in ms:
        gr = GRID.get(m) or QE.GRIDS[m]; j = int(np.argmax(inner[m])); p = gr[j]; t0 = time.perf_counter(); extra = {}
        if m in ("QNN-RU", "QCNN", "HYB-DQC", "CL-TWIN"):
            A, B = (Xa, Xb) if m in ("QNN-RU", "QCNN") else (Fa, Fb)
            mod = QModel(m, p, A.shape[1]).fit(A, ya); t = time.perf_counter() - t0; s_ = mod.decision(B); pr = (s_ > 0).astype(int)
            ztr = mod.decision(A)
            extra = {"n_params": mod.n_params(), "loss_first": mod.loss[0], "loss_last": mod.loss[-1], "loss_curve": mod.loss[::10],
                     "train_acc": float(((ztr > 0).astype(int) == ya).mean()), "train_f1": float(f1_score(ya, (ztr > 0).astype(int)))}
            if m in ("QNN-RU", "QCNN", "HYB-DQC"):
                c = mod.circ; extra["n_cnot"] = int(sum(g[0] == "cx" for g in c)); extra["n_gates"] = len(c)
                if fold_id == "H":   # Qiskit cross-check of the trained model on 5 test points
                    from qiskit.quantum_info import Statevector
                    a = (p["b"] * Xb[:5]) if m != "HYB-DQC" else (np.pi / 2) * np.tanh(Fb[:5] @ mod.P["W1"] + mod.P["b1"])
                    ours = S.forward(c, K, mod.P["w"], a)
                    extra["qiskit_max_abs_err"] = float(max(np.max(np.abs(Statevector(S.to_qiskit(c, K, mod.P["w"], a[i])).data - ours[i])) for i in range(5)))
        elif m == "HYB-KER":
            Ka = p["lam"] * QE.qkernel(Xa, None, K, "ZZ", p["b"]) + (1 - p["lam"]) * rbf(Xa, Xa, p["gamma"])
            Kb = p["lam"] * QE.qkernel(Xb, Xa, K, "ZZ", p["b"]) + (1 - p["lam"]) * rbf(Xb, Xa, p["gamma"])
            clf = SVC(kernel="precomputed", C=p["C"], random_state=G.SEED["model"]).fit(Ka, ya); t = time.perf_counter() - t0
            pr, s_ = clf.predict(Kb), clf.decision_function(Kb)
        elif m in ("LR-full", "MLP-full"):
            pr, s_ = run_classical(m, p, Fa, ya, Fb, G.SEED["model"]); t = time.perf_counter() - t0
        else:
            pr, s_, t = QE.fit_predict(m, p, Xa, ya, Xb, K, G.SEED["model"])
        res["models"][m] = {"params": {a_: (list(b_) if isinstance(b_, tuple) else b_) for a_, b_ in p.items()}, "inner_cv_f1": float(inner[m][j]),
                            "F1": float(f1_score(yv, pr, zero_division=0)), "AUC": float(roc_auc_score(yv, s_)),
                            "pred": np.asarray(pr).astype(int).tolist(), "score": np.asarray(s_, float).tolist(), "fit_s": t, "tune_s": tune[m], **extra}
    return res

DATASETS = ["corpus_dep", "corpus_ptsd", "dass_dep", "dass_anx"]
SENS_DATASETS = ["dassbal_dep", "dassbal_anx"]   # joint-severity-balanced DASS stress test: held-out split + full 5x5 CV
def all_tasks():
    folds = ["H"] + [f"{r}_{f}" for r in range(5) for f in range(5)]
    sens = folds
    return [(f"qdl__{ds}__{fid}", (ds, fid)) for ds in DATASETS for fid in folds] + \
           [(f"qdl__{ds}__{fid}", (ds, fid)) for ds in SENS_DATASETS for fid in sens]
def path(key): return os.path.join(G.OUT, "qdl_tasks", key + ".json")
def run(t):
    key, (ds, fid) = t; t0 = time.time(); r = task(ds, fid); r["wall_s"] = time.time() - t0
    tmp = path(key) + ".tmp"; json.dump(r, open(tmp, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o)); os.replace(tmp, path(key))
    return key, round(time.time() - t0, 1)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=float, default=3600); ap.add_argument("--only", default="")
    a = ap.parse_args(); G.init(a.config); os.makedirs(os.path.join(G.OUT, "qdl_tasks"), exist_ok=True)
    T = [t for t in all_tasks() if not os.path.exists(path(t[0])) and (not a.only or any(s in t[0] for s in a.only.split(",")))]
    T.sort(key=lambda t: 0 if t[0].endswith("__H") else 1)
    start = time.time(); done = 0
    with mp.Pool(a.workers, initializer=G.init, initargs=(a.config,)) as pool:
        it = pool.imap_unordered(run, T)
        while True:
            try: k_, s_ = it.next(timeout=max(1, a.budget - (time.time() - start))); done += 1; print(k_, s_, flush=True)
            except (StopIteration, mp.TimeoutError): break
            except Exception as ex: print("FAILED", "".join(__import__("traceback").format_exception(ex))[-4000:], flush=True)   # full (remote) traceback
            if time.time() - start > a.budget: break
        pool.terminate()
    left = sum(not os.path.exists(path(t[0])) for t in all_tasks()); print(f"finished {done}; remaining {left} of {len(all_tasks())}", flush=True)
