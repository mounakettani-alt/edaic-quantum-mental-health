"""Deep / highly entangled quantum models: a tuned VQC (VQC-T) and deep ZZ kernels (QSVC-DEEP).

Pre-registered follow-up (see PREREGISTRATION_deep_vqc.md). It asks whether deeper circuits and more entanglement,
tuned as carefully as the classical models, change the null result of the article. The design is fixed before any
result is seen; every comparison listed there is reported whatever its outcome.

Models (inputs: the same fold-internal SMOTE -> standardise -> PCA(6) -> min-max [0, pi] features as the article):
  VQC-T      ZZ feature map (2 repetitions, all-to-all ZZ terms, input scaled by b) followed by L trainable layers of
             RY-RZ rotations on every qubit and a CNOT entangler (linear, circular or all-to-all), a final RY-RZ layer and
             a trainable linear read-out of <Z_q> on all six qubits. Trained with full-batch Adam (lr 0.05, 150 epochs,
             binary cross-entropy) from a small-angle initialisation (weights ~ U(-0.1, 0.1), RandomState(13)), which
             keeps deep circuits near the identity at the start and limits barren plateaus.
             Grid: L in {1, 2, 4, 6} x entangler in {linear, circular, full} x b in {0.5, 1} (24 settings).
  QSVC-DEEP  fidelity-kernel SVM with the ZZ feature map at r repetitions and the chosen ZZ entanglement.
             Grid: r in {1, 2, 3, 4} x entanglement in {linear, circular, full} x b in {0.1, 0.25, 0.5, 1} x C in {0.1, 1, 10, 100}.
  LR, SVM-RBF, MLP  matched classical references with the article's grids (quantum_engine.GRIDS), on identical inputs.
All hyperparameters are selected by the article's inner stratified 5-fold CV on F1 (seed 99) inside every outer fold.
Optimizer ablation (secondary): in every outer fold the VQC-T architecture selected by inner CV is retrained from the same
initialisation with Adam, SGD with momentum, L-BFGS-B, COBYLA (the article's optimizer, here with 1,000 evaluations instead
of 80) and SPSA (the gradient-free optimizer used on quantum hardware); budgets and settings in OPT_BUDGET. Settings that
need a step size are fixed by training data only (SGD: lowest training loss; SPSA: Qiskit's calibration rule).
Outer folds: the article's held-out split (H) and 5x5 repeated stratified CV, on E-DAIC (depression, PTSD) and DASS-42
(depression, anxiety; n = 400).

Circuits are simulated exactly with statevector_simulator.py (RY / RZ / CNOT; adjoint gradients). The ZZ feature map is written with
these gates (H = RY(pi/2) RZ(pi), P(l) = RZ(l), each up to a global phase); self_test() checks the states against
Qiskit's ZZFeatureMap, the trained circuits against qiskit Statevector, and the gradients against finite differences.

Usage:  python src/deep_vqc.py --selftest
        python src/deep_vqc.py --config config/config_edaic.json --workers 4 --budget 3600   (resumable; JSON per task)
        python src/deep_vqc.py --diag                                                     (gradient-variance diagnostic)
"""
import argparse, itertools, json, os, sys, time, warnings, multiprocessing as mp
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G
import quantum_kernel_engine as QE
import statevector_simulator as S
import qnn_hybrid_benchmark as B

K = 6; EPOCHS = 150; LR_ADAM = 0.05; INIT_SEED = 13; INIT_SCALE = 0.1; ZZ_REPS_VQC = 2
TOPO = ("linear", "circular", "full")
GRID = {
    "VQC-T": [{"L": L, "ent": e, "b": b} for L in (1, 2, 4, 6) for e in TOPO for b in (0.5, 1.0)],
    "QSVC-DEEP": [{"r": r, "ent": e, "bandwidth": b, "C": c} for r in (1, 2, 3, 4) for e in TOPO for b in QE.BANDWIDTHS for c in QE.CS],
}
CLASSICAL = ["LR", "SVM-RBF", "MLP"]
MODELS = ["VQC-T", "QSVC-DEEP"] + CLASSICAL
DATASETS = ["corpus_dep", "corpus_ptsd", "dass_dep", "dass_anx"]

# ------------------------------------------------------------------ circuits
def pairs(ent, n=K):
    if ent == "linear": return [(q, q + 1) for q in range(n - 1)]
    if ent == "circular": return [(n - 1, 0)] + [(q, q + 1) for q in range(n - 1)]
    if ent == "full": return list(itertools.combinations(range(n), 2))
    raise ValueError(ent)

def zz_angles(X, b, ent, n=K):
    """Per-sample angle matrix for zz_circuit: [2 b x_q (n) | 2 (pi - b x_i)(pi - b x_j) per pair | pi | pi/2]."""
    Z = b * X; P = pairs(ent, n)
    cols = [2 * Z[:, q] for q in range(n)] + [2 * (np.pi - Z[:, i]) * (np.pi - Z[:, j]) for i, j in P]
    cols += [np.full(len(X), np.pi), np.full(len(X), np.pi / 2)]
    return np.column_stack(cols)

def zz_circuit(reps, ent, n=K):
    """Qiskit ZZFeatureMap(n, reps, entanglement=ent) with gates RY/RZ/CNOT; angle sources index zz_angles columns."""
    P = pairs(ent, n); c_pi, c_half = n + len(P), n + len(P) + 1; c = []
    for _ in range(reps):
        for q in range(n): c += [("rz", q, ("x", c_pi)), ("ry", q, ("x", c_half))]          # Hadamard (global phase)
        for q in range(n): c.append(("rz", q, ("x", q)))                                     # P(2 x_q)
        for j, (a, t) in enumerate(P): c += [("cx", a, t), ("rz", t, ("x", n + j)), ("cx", a, t)]   # exp(-i phi Z_a Z_t)
    return c

def ansatz(L, ent, n=K):
    """L x [RY RZ on every qubit, CNOT entangler `ent`] + final RY RZ layer; all angles trainable."""
    c, w = [], 0
    for _ in range(L):
        for q in range(n): c += [("ry", q, ("w", w)), ("rz", q, ("w", w + 1))]; w += 2
        for a, t in pairs(ent, n): c.append(("cx", a, t))
    for q in range(n): c += [("ry", q, ("w", w)), ("rz", q, ("w", w + 1))]; w += 2
    return c, w

def vqc_circuit(L, ent, n=K):
    """Full VQC-T circuit: ZZ feature map (2 reps, all-to-all ZZ terms) followed by ansatz(L, ent)."""
    c, w = ansatz(L, ent, n); return zz_circuit(ZZ_REPS_VQC, "full", n) + c, w

def run_from(psi, circ, w, n=K):
    """Apply a weights-only circuit to the states psi (N, 2^n)."""
    for g in circ:
        psi = S.cx(psi, n, g[1], g[2]) if g[0] == "cx" else (S.ry if g[0] == "ry" else S.rz)(psi, n, g[1], w[g[2][1]])
    return psi

def deep_states(X, r, ent, b):
    return S.forward(zz_circuit(r, ent), K, np.zeros(0), zz_angles(X, b, ent))

def deep_kernel(XA, XB, r, ent, b):
    A = deep_states(XA, r, ent, b); Bs = A if XB is None else deep_states(XB, r, ent, b)
    return np.abs(A.conj() @ Bs.T) ** 2

# ------------------------------------------------------------------ tuned VQC
class VQCT:
    """The encoding does not depend on trainable weights, so its states are computed once per input matrix and the
    training loop simulates only the ansatz (identical results; the adjoint sweep starts from the final state)."""
    def __init__(s, p, init="small", seed=INIT_SEED): s.p, s.init, s.seed = p, init, seed; s._cache = {}
    def _init(s):
        r = np.random.RandomState(s.seed); s.ans, nw = ansatz(s.p["L"], s.p["ent"]); s.circ = zz_circuit(ZZ_REPS_VQC, "full") + s.ans
        w = r.uniform(-INIT_SCALE, INIT_SCALE, nw) if s.init == "small" else r.uniform(-np.pi, np.pi, nw)
        s.P = {"w": w, "v": r.normal(0, 1 / np.sqrt(K), K), "c": np.zeros(1)}
    def _angles(s, X): return zz_angles(X, s.p["b"], "full")
    def _enc(s, X):
        key = (X.shape, hash(X.tobytes()))
        if key not in s._cache:
            if len(s._cache) > 4: s._cache.clear()
            s._cache[key] = S.forward(zz_circuit(ZZ_REPS_VQC, "full"), K, np.zeros(0), s._angles(X))
        return s._cache[key]
    def _fwd_bwd(s, X, y=None):
        psi = run_from(s._enc(X), s.ans, s.P["w"]); p = np.abs(psi) ** 2
        E = np.stack([p @ S.zsign(K, q) for q in range(K)], 1); z = E @ s.P["v"] + s.P["c"][0]
        if y is None: return z
        L, gz = B.bce(z, y)
        gw, _ = S.adjoint_grad(s.ans, K, s.P["w"], None, list(range(K)), np.outer(gz, s.P["v"]), psi)
        return L, {"w": gw, "v": E.T @ gz, "c": np.array([gz.sum()])}
    def fit(s, X, y):
        s._init(); keys = list(s.P); opt = B.Adam([s.P[q].shape for q in keys], LR_ADAM); s.loss = []
        for _ in range(EPOCHS):
            L, gr = s._fwd_bwd(X, y); s.loss.append(float(L)); opt.step([s.P[q] for q in keys], [gr[q] for q in keys])
        s.loss.append(float(s._fwd_bwd(X, y)[0])); return s
    def decision(s, X): return s._fwd_bwd(X)
    def n_params(s): return int(sum(v.size for v in s.P.values()))

# ------------------------------------------------------------------ optimizer ablation
OPTIMIZERS = ["Adam", "SGD-M", "L-BFGS-B", "COBYLA", "SPSA"]
OPT_BUDGET = {"Adam": "150 steps, lr 0.05", "SGD-M": "150 steps, momentum 0.9, lr in {0.01, 0.05, 0.2, 0.5} chosen by lowest training loss",
              "L-BFGS-B": "150 iterations", "COBYLA": "1000 loss evaluations, rhobeg 0.5",
              "SPSA": "300 iterations (900 loss evaluations + 51 for calibration); c 0.2, alpha 0.602, gamma 0.101, A 0, a calibrated to a "
                      "first-step magnitude of 2*pi/10, blocking with tolerance 2 sd of the initial loss (Qiskit SPSA defaults)"}
def fit_with(p, X, y, opt):
    """Train VQC-T (architecture p) from the same small-angle initialisation with optimizer `opt`; returns (model, info)."""
    from scipy.optimize import minimize
    m = VQCT(p); m._init(); keys = list(m.P); shapes = [m.P[k].shape for k in keys]; sizes = [m.P[k].size for k in keys]; n_ev = [0]
    def unpack(th):
        i = 0
        for k, sh, sz in zip(keys, shapes, sizes): m.P[k] = th[i:i + sz].reshape(sh).copy(); i += sz
    def lg(th):
        unpack(th); n_ev[0] += 1; L, g = m._fwd_bwd(X, y); return L, np.concatenate([g[k].ravel() for k in keys])
    def lo(th): unpack(th); n_ev[0] += 1; return m._fwd_bwd(X, y)[0]
    th = np.concatenate([m.P[k].ravel() for k in keys]); t0 = time.perf_counter()
    if opt == "Adam":
        m.fit(X, y); th = np.concatenate([m.P[k].ravel() for k in keys]); n_ev[0] = EPOCHS + 1
    elif opt == "SGD-M":
        th0, best = th.copy(), None
        for lr in (0.01, 0.05, 0.2, 0.5):
            t_, vel = th0.copy(), np.zeros_like(th0)
            for _ in range(EPOCHS): _, g = lg(t_); vel = 0.9 * vel - lr * g; t_ = t_ + vel
            L_ = lo(t_)
            if np.isfinite(L_) and (best is None or L_ < best[0]): best = (L_, t_, lr)
        th = best[1]; chosen_lr = best[2]
    elif opt == "L-BFGS-B":
        th = minimize(lg, th, jac=True, method="L-BFGS-B", options={"maxiter": EPOCHS}).x
    elif opt == "COBYLA":
        th = minimize(lo, th, method="COBYLA", options={"maxiter": 1000, "rhobeg": 0.5}).x
    elif opt == "SPSA":
        r = np.random.RandomState(INIT_SEED); c, A, al, ga = 0.2, 0.0, 0.602, 0.101; mag = 0.0
        for _ in range(25):   # calibration (Qiskit SPSA.calibrate): average |gradient estimate| at the start
            d = r.choice([-1.0, 1.0], len(th)); mag += abs(lo(th + c * d) - lo(th - c * d)) / (2 * c) / 25
        a = 2 * np.pi / 10 * (A + 1) ** al / max(mag, 1e-12)
        cur = lo(th); tol = 2 * np.std([lo(th + c * r.choice([-1.0, 1.0], len(th))) for _ in range(25)])
        for k in range(300):   # blocking (Qiskit SPSA blocking=True): reject a step that raises the loss by more than tol
            ak, ck = a / (k + 1 + A) ** al, c / (k + 1) ** ga; d = r.choice([-1.0, 1.0], len(th))
            new = th - ak * (lo(th + ck * d) - lo(th - ck * d)) / (2 * ck) * d; Ln = lo(new)
            if Ln < cur + tol: th, cur = new, Ln
    unpack(th); L = float(m._fwd_bwd(X, y)[0])
    info = {"train_loss": L, "n_loss_evals": int(n_ev[0]), "fit_s": time.perf_counter() - t0}
    if opt == "SGD-M": info["lr"] = chosen_lr
    return m, info

# ------------------------------------------------------------------ one outer fold
def task(ds, fold_id):
    X, y, tr, va = B.get_folds(ds, fold_id); seed = G.SEED["smote"]
    gr = {m: GRID.get(m) or QE.GRIDS[m] for m in MODELS}
    inner = {m: np.zeros(len(gr[m])) for m in MODELS}; tune = {m: 0.0 for m in MODELS}
    for itr, iva in StratifiedKFold(5, shuffle=True, random_state=G.SEED["search"]).split(X[tr], y[tr]):
        Xa, ya, f = QE.prep(X[tr][itr], y[tr][itr], K, seed); Xb, yb = f(X[tr][iva]), y[tr][iva]
        t0 = time.perf_counter()
        for j, p in enumerate(gr["VQC-T"]):
            inner["VQC-T"][j] += f1_score(yb, (VQCT(p).fit(Xa, ya).decision(Xb) > 0).astype(int), zero_division=0) / 5
        tune["VQC-T"] += time.perf_counter() - t0; t0 = time.perf_counter()
        for r_ in (1, 2, 3, 4):
            for e in TOPO:
                for bw in QE.BANDWIDTHS:
                    Sa = deep_states(Xa, r_, e, bw); Sb = deep_states(Xb, r_, e, bw)
                    Ka = np.abs(Sa.conj() @ Sa.T) ** 2; Kb = np.abs(Sb.conj() @ Sa.T) ** 2
                    for j, p in enumerate(gr["QSVC-DEEP"]):
                        if (p["r"], p["ent"], p["bandwidth"]) != (r_, e, bw): continue
                        pr = SVC(kernel="precomputed", C=p["C"], random_state=G.SEED["model"]).fit(Ka, ya).predict(Kb)
                        inner["QSVC-DEEP"][j] += f1_score(yb, pr, zero_division=0) / 5
        tune["QSVC-DEEP"] += time.perf_counter() - t0
        for m in CLASSICAL:
            t0 = time.perf_counter()
            for j, p in enumerate(gr[m]): inner[m][j] += f1_score(yb, QE.fit_predict(m, p, Xa, ya, Xb, K, G.SEED["model"])[0], zero_division=0) / 5
            tune[m] += time.perf_counter() - t0
    Xa, ya, f = QE.prep(X[tr], y[tr], K, seed); Xb = f(X[va]); yv = y[va]
    res = {"ds": ds, "fold": fold_id, "n_tr": int(len(tr)), "n_va": int(len(va)), "n_train_smote": int(len(ya)), "y": yv.tolist(), "models": {}}
    for m in MODELS:
        j = int(np.argmax(inner[m])); p = gr[m][j]; t0 = time.perf_counter(); extra = {}
        if m == "VQC-T":
            mod = VQCT(p).fit(Xa, ya); t = time.perf_counter() - t0; s_ = mod.decision(Xb); pr = (s_ > 0).astype(int); ztr = mod.decision(Xa)
            extra = {"n_params": mod.n_params(), "n_cnot": int(sum(g[0] == "cx" for g in mod.circ)), "n_gates": len(mod.circ),
                     "loss_first": mod.loss[0], "loss_last": mod.loss[-1], "loss_curve": mod.loss[::10],
                     "train_f1": float(f1_score(ya, (ztr > 0).astype(int)))}
            if fold_id == "H":   # Qiskit cross-check of the trained circuit on 5 test points
                from qiskit.quantum_info import Statevector
                a = mod._angles(Xb[:5]); ours = S.forward(mod.circ, K, mod.P["w"], a)
                extra["qiskit_max_abs_err"] = float(max(np.max(np.abs(np.abs(np.vdot(Statevector(S.to_qiskit(mod.circ, K, mod.P["w"], a[i])).data, ours[i])) - 1))
                                                        for i in range(5)))
        elif m == "QSVC-DEEP":
            Ka = deep_kernel(Xa, None, p["r"], p["ent"], p["bandwidth"]); Kb = deep_kernel(Xb, Xa, p["r"], p["ent"], p["bandwidth"])
            clf = SVC(kernel="precomputed", C=p["C"], random_state=G.SEED["model"]).fit(Ka, ya); t = time.perf_counter() - t0
            pr, s_ = clf.predict(Kb), clf.decision_function(Kb)
            iu = np.triu_indices(len(Ka), 1); extra = {"kernel_offdiag_mean": float(Ka[iu].mean()), "kernel_offdiag_var": float(Ka[iu].var())}
        else:
            pr, s_, t = QE.fit_predict(m, p, Xa, ya, Xb, K, G.SEED["model"])
        res["models"][m] = {"params": {a_: (list(b_) if isinstance(b_, tuple) else b_) for a_, b_ in p.items()}, "inner_cv_f1": float(inner[m][j]),
                            "F1": float(f1_score(yv, pr, zero_division=0)), "AUC": float(roc_auc_score(yv, s_)),
                            "pred": np.asarray(pr).astype(int).tolist(), "score": np.asarray(s_, float).tolist(), "fit_s": t, "tune_s": tune[m], **extra}
    p = res["models"]["VQC-T"]["params"]; res["optimizers"] = {}      # optimizer ablation on the selected architecture
    for o in OPTIMIZERS:
        mod, info = fit_with(p, Xa, ya, o); s_ = mod.decision(Xb); pr = (s_ > 0).astype(int)
        res["optimizers"][o] = {"F1": float(f1_score(yv, pr, zero_division=0)), "AUC": float(roc_auc_score(yv, s_)), "pred": pr.tolist(), **info}
    return res

def all_tasks():
    folds = ["H"] + [f"{r}_{f}" for r in range(5) for f in range(5)]
    return [(f"deep__{ds}__{fid}", (ds, fid)) for ds in DATASETS for fid in folds]
def path(key): return os.path.join(G.OUT, "deep_tasks", key + ".json")
def run(t):
    key, (ds, fid) = t; t0 = time.time(); r = task(ds, fid); r["wall_s"] = time.time() - t0
    tmp = path(key) + ".tmp"; json.dump(r, open(tmp, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o)); os.replace(tmp, path(key))
    return key, round(time.time() - t0, 1)

# ------------------------------------------------------------------ diagnostics and self-test
def diag(n_init=50):
    """Barren-plateau diagnostic (McClean et al. 2018): variance over random initialisations of the gradient of the cost
    C = mean over training samples of <Z_0>, for every trainable angle (averaged over angles), on each data set's held-out
    training split; small-angle and uniform U(-pi, pi) initialisation, 1 to 12 layers, three entanglers."""
    rows = []
    for ds in DATASETS:
        if ds.startswith("corpus") and G.DF is None: print(ds, "skipped (no E-DAIC file)", flush=True); continue
        X, y, tr, _ = B.get_folds(ds, "H"); Xa, ya, _ = QE.prep(X[tr], y[tr], K, G.SEED["smote"])
        for L in (1, 2, 4, 6, 8, 12):
            for e in TOPO:
                for init in ("small", "uniform"):
                    g = np.array([VQCT({"L": L, "ent": e, "b": 1.0}, init, seed=1000 + s)._grad_all(Xa, ya) for s in range(n_init)])
                    rows.append(dict(dataset=ds, L=L, ent=e, init=init, n_params=int(g.shape[1]), grad_var_mean=float(g.var(0).mean()), grad_abs_mean=float(np.abs(g).mean())))
        print(ds, "done", flush=True)
    return rows
def _grad_all(s, X, y):
    s._init(); psi = run_from(s._enc(X), s.ans, s.P["w"])
    return S.adjoint_grad(s.ans, K, s.P["w"], None, [0], np.full((len(X), 1), 1.0 / len(X)), psi)[0]
VQCT._grad_all = _grad_all

def self_test():
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit.quantum_info import Statevector
    r = np.random.RandomState(0); X = r.uniform(0, np.pi, (6, K)); out = {}
    for reps in (1, 2, 3, 4):
        for e in TOPO:
            qc = ZZFeatureMap(K, reps=reps, entanglement=e); P = qc.parameters
            for b in (0.25, 1.0):
                ref = np.array([Statevector(qc.assign_parameters(dict(zip(P, b * x)))).data for x in X])
                ours = deep_states(X, reps, e, b); fid = np.abs(np.einsum("ij,ij->i", ref.conj(), ours))
                out[f"zz_r{reps}_{e}_b{b}"] = float(np.max(np.abs(fid - 1)))
    Kq = QE.qkernel(X, None, K, "ZZ", 0.5); Kd = deep_kernel(X, None, 2, "full", 0.5); out["kernel_vs_article_QSVC-ZZ"] = float(np.max(np.abs(Kq - Kd)))
    for L in (1, 4):
        for e in TOPO:
            m = VQCT({"L": L, "ent": e, "b": 1.0}, "uniform"); m._init(); a = m._angles(X)
            ours = S.forward(m.circ, K, m.P["w"], a)
            out[f"vqc_L{L}_{e}_vs_qiskit"] = float(max(abs(abs(np.vdot(Statevector(S.to_qiskit(m.circ, K, m.P["w"], a[i])).data, ours[i])) - 1) for i in range(len(X))))
    m = VQCT({"L": 2, "ent": "full", "b": 1.0}, "uniform"); y = np.array([0, 1, 0, 1, 1, 0]); m._init(); _, g = m._fwd_bwd(X, y); w0 = m.P["w"].copy(); fd = []
    for j in range(0, len(w0), 7):
        for sg in (1, -1): m.P["w"] = w0.copy(); m.P["w"][j] += sg * 1e-6; fd.append(m._fwd_bwd(X, y)[0])
    fd = np.array(fd).reshape(-1, 2); fdg = (fd[:, 0] - fd[:, 1]) / 2e-6
    out["grad_vs_finite_diff"] = float(np.max(np.abs(fdg - g["w"][::7])))
    out["PASS"] = bool(max(v for k, v in out.items() if k != "grad_vs_finite_diff") < 1e-10 and out["grad_vs_finite_diff"] < 1e-6)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=float, default=3600); ap.add_argument("--only", default="")
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--diag", action="store_true")
    a = ap.parse_args()
    if a.selftest: print(json.dumps(self_test(), indent=1)); sys.exit(0)
    G.init(a.config); os.makedirs(os.path.join(G.OUT, "deep_tasks"), exist_ok=True)
    if a.diag:
        import pandas as pd; os.makedirs(os.path.join(G.OUT, "deep"), exist_ok=True)
        pd.DataFrame(diag()).to_csv(os.path.join(G.OUT, "deep", "gradient_variance.csv"), index=False); sys.exit(0)
    T = [t for t in all_tasks() if not os.path.exists(path(t[0])) and (not a.only or any(s in t[0] for s in a.only.split(",")))]
    T.sort(key=lambda t: 0 if t[0].endswith("__H") else 1)
    start = time.time(); done = 0
    with mp.Pool(a.workers, initializer=G.init, initargs=(a.config,)) as pool:
        it = pool.imap_unordered(run, T)
        while True:
            try: k_, s_ = it.next(timeout=max(1, a.budget - (time.time() - start))); done += 1; print(k_, s_, flush=True)
            except (StopIteration, mp.TimeoutError): break
            except Exception as ex: print("FAILED", "".join(__import__("traceback").format_exception(ex))[-4000:], flush=True)
            if time.time() - start > a.budget: break
        pool.terminate()
    left = sum(not os.path.exists(path(t[0])) for t in all_tasks()); print(f"finished {done}; remaining {left} of {len(all_tasks())}", flush=True)
