"""Circuit-design study: under which encoding / entanglement / interference conditions does a quantum kernel beat its
classical counterpart on E-DAIC?  All circuits are built and simulated exactly with Qiskit (Statevector).
Input (identical for every model, fitted inside each training fold): SMOTE -> StandardScaler -> PCA(6) -> MinMax [0, pi].
Quantum fidelity kernels K(x,x') = |<psi(b x)|psi(b x')>|^2 for the circuits in MAPS, plus the projected quantum kernel (PQK,
Huang et al. 2021, Eq. 9) on the ZZ-full states. Classical comparators on the same input: SVM-RBF and LR.
Tuning: inner stratified 5-fold CV on F1 (bandwidth b x C; PQK also gamma). Folds: seed-42 held-out split + 5x5 repeated CV.
Held-out task also stores diagnostics: kernel concentration, Meyer-Wallach entanglement, geometric difference g(K_RBF||K_Q)
(Huang et al. 2021, Eq. 5), the invariance check for entanglement placed after the encoding, and the no-Hadamard control.
Usage: python src/circuit_study.py --config config/config_edaic.json --workers 2 --budget 3600"""
import argparse, json, os, sys, time, warnings, multiprocessing as mp
warnings.filterwarnings("ignore")
import numpy as np
from scipy.linalg import sqrtm, eigh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G
from quantum_kernel_engine import prep

K_Q = 6
BW = [0.1, 0.25, 0.5, 1.0]; CS = [0.1, 1.0, 10.0, 100.0]; GAMMAS_PQK = [0.1, 1.0, 10.0]
RBF_GRID = [{"C": c, "gamma": g} for c in CS for g in [0.01, 0.1, 1.0, "scale"]]
LR_GRID = [{"C": float(c)} for c in np.logspace(-3, 2, 8)]
# name: (description, factor levels)
MAPS = {
    "angle":         ("RY(b x_i) on each qubit",                                  dict(encoding="angle",   entanglement="none",              location="-",            hadamard_layers=0, reps=1)),
    "angle_cx_after":("RY(b x_i) then fixed CNOT ladder",                         dict(encoding="angle",   entanglement="CNOT linear",       location="after data",   hadamard_layers=0, reps=1)),
    "reupload_lin":  ("[RY(b x_i); CNOT ladder] x 2",                             dict(encoding="angle re-uploading", entanglement="CNOT linear", location="between data layers", hadamard_layers=0, reps=2)),
    "z2":            ("ZFeatureMap, reps 2: [H; P(2 b x_i)] x 2",                 dict(encoding="IQP first order", entanglement="none",       location="-",            hadamard_layers=2, reps=2)),
    "zz_lin2":       ("ZZFeatureMap linear, reps 2",                              dict(encoding="IQP second order", entanglement="ZZ linear",  location="within data layer", hadamard_layers=2, reps=2)),
    "zz_circ2":      ("ZZFeatureMap circular, reps 2",                            dict(encoding="IQP second order", entanglement="ZZ circular",location="within data layer", hadamard_layers=2, reps=2)),
    "zz_full1":      ("ZZFeatureMap full, reps 1",                                dict(encoding="IQP second order", entanglement="ZZ full",    location="within data layer", hadamard_layers=1, reps=1)),
    "zz_full2":      ("ZZFeatureMap full, reps 2",                                dict(encoding="IQP second order", entanglement="ZZ full",    location="within data layer", hadamard_layers=2, reps=2)),
    "amp3":          ("amplitude encoding of (b(x - pi/2), 1, 0) on 3 qubits",   dict(encoding="amplitude", entanglement="state-preparation", location="-",            hadamard_layers=0, reps=1)),
}
QMODELS = list(MAPS) + ["pqk_zz_full2"]

def circuit(name, k=K_Q):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap
    x = ParameterVector("x", k)
    if name in ("angle", "angle_cx_after"):
        qc = QuantumCircuit(k); [qc.ry(x[i], i) for i in range(k)]
        if name == "angle_cx_after": [qc.cx(i, i + 1) for i in range(k - 1)]
        return qc
    if name == "reupload_lin":
        qc = QuantumCircuit(k)
        for _ in range(2):
            [qc.ry(x[i], i) for i in range(k)]; [qc.cx(i, i + 1) for i in range(k - 1)]
        return qc
    if name == "z2": return ZFeatureMap(k, reps=2)
    if name == "zz_full2_noH":   # ZZFeatureMap(full, reps 2) with every Hadamard removed: diagonal circuit
        qc = QuantumCircuit(k)
        for _ in range(2):
            for i in range(k): qc.p(2 * x[i], i)
            for i in range(k):
                for j in range(i + 1, k): qc.cx(i, j); qc.p(2 * (np.pi - x[i]) * (np.pi - x[j]), j); qc.cx(i, j)
        return qc
    ent = {"zz_lin2": "linear", "zz_circ2": "circular", "zz_full1": "full", "zz_full2": "full"}[name]
    return ZZFeatureMap(k, reps=1 if name == "zz_full1" else 2, entanglement=ent)

_C = {}
def states(name, X):
    """Exact Qiskit statevectors of the encoded inputs (rows of X already multiplied by the bandwidth)."""
    from qiskit.quantum_info import Statevector
    if name not in _C: _C[name] = circuit(name)
    qc = _C[name]; P = qc.parameters
    return np.array([Statevector(qc.assign_parameters(dict(zip(P, x)))).data for x in X])

def amp_states(Xc, b):
    """Amplitude encoding: |psi> = sum_i v_i |i>, v = (b (x - pi/2), 1, 0) / norm, 8 amplitudes = 3 qubits (Qiskit StatePreparation)."""
    from qiskit.quantum_info import Statevector
    from qiskit.circuit.library import StatePreparation
    V = np.hstack([b * (Xc - np.pi / 2), np.ones((len(Xc), 1)), np.zeros((len(Xc), 1))]); V /= np.linalg.norm(V, axis=1, keepdims=True)
    return np.array([Statevector(StatePreparation(v)).data for v in V])

def encode(name, X, b): return amp_states(X, b) if name == "amp3" else states(name, b * X)
def fid(A, B): return np.abs(A.conj() @ B.T) ** 2
def rdm1(S, k=K_Q):
    """One-qubit reduced density matrices of each state; Qiskit little-endian (qubit q = axis k-1-q)."""
    T = S.reshape((len(S),) + (2,) * k); out = np.empty((len(S), k, 2, 2), complex)
    for q in range(k):
        ax = 1 + (k - 1 - q); M = np.moveaxis(T, ax, 1).reshape(len(S), 2, -1); out[:, q] = M @ M.conj().transpose(0, 2, 1)
    return out
def pqk(RA, RB, g):
    D = ((np.abs(RA[:, None] - RB[None]) ** 2).sum(axis=(2, 3, 4))); return np.exp(-g * D)
def meyer_wallach(S): R = rdm1(S); return float(np.mean(2 * (1 - np.mean(np.real(np.einsum("nqij,nqji->nq", R, R)), axis=1))))
def gdiff(KC, KQ, lam):
    """g(K_C || K_Q) = sqrt(|| sqrt(K_Q) (K_C + lam I)^-1 sqrt(K_Q) ||_inf), both traces normalised to N (Huang et al. 2021, Eq. 5)."""
    N = len(KC); KC = KC * N / np.trace(KC); KQ = KQ * N / np.trace(KQ)
    w, V = eigh((KQ + KQ.T) / 2); sQ = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    M = sQ @ np.linalg.solve(KC + lam * np.eye(N), sQ); return float(np.sqrt(np.linalg.eigvalsh((M + M.T) / 2).max()))

def svc_pre(Ka, ya, Kb, C, seed): c = SVC(kernel="precomputed", C=C, random_state=seed).fit(Ka, ya); return c.predict(Kb), c.decision_function(Kb)

def task(cfg, fold_id):
    X, y, tr, va = G.outer_folds(cfg, fold_id); sm, ms = G.SEED["smote"], G.SEED["model"]
    grids = {m: [(b, C) for b in BW for C in CS] for m in MAPS}; grids["pqk_zz_full2"] = [(b, g, C) for b in BW for g in GAMMAS_PQK for C in CS]
    grids["SVM-RBF"] = RBF_GRID; grids["LR"] = LR_GRID
    inner = {m: np.zeros(len(v)) for m, v in grids.items()}; tt = {m: 0.0 for m in grids}
    def evaluate(Xa, ya, Xb, yb=None, chosen=None):
        """chosen=None: score every grid point on (Xb, yb); else return (pred, score) for the chosen config of each model."""
        res = {}
        for m in MAPS:
            t0 = time.perf_counter()
            for b in (BW if chosen is None else [chosen[m][0]]):
                SA = encode(m, Xa, b); SB = encode(m, Xb, b); Ka, Kb = fid(SA, SA), fid(SB, SA)
                if m == "zz_full2":
                    RA, RB = rdm1(SA), rdm1(SB)
                    for g in (GAMMAS_PQK if chosen is None else [chosen["pqk_zz_full2"][1]]):
                        if chosen is not None and b != chosen["pqk_zz_full2"][0]: continue
                        PA, PB = pqk(RA, RA, g), pqk(RB, RA, g)
                        for j, p in enumerate(grids["pqk_zz_full2"]):
                            if chosen is None and p[0] == b and p[1] == g: inner["pqk_zz_full2"][j] += f1_score(yb, svc_pre(PA, ya, PB, p[2], ms)[0], zero_division=0) / 5
                        if chosen is not None: res["pqk_zz_full2"] = svc_pre(PA, ya, PB, chosen["pqk_zz_full2"][2], ms)
                for j, p in enumerate(grids[m]):
                    if chosen is None and p[0] == b: inner[m][j] += f1_score(yb, svc_pre(Ka, ya, Kb, p[1], ms)[0], zero_division=0) / 5
                if chosen is not None: res[m] = svc_pre(Ka, ya, Kb, chosen[m][1], ms)
            tt[m] += time.perf_counter() - t0
        if chosen is not None and "pqk_zz_full2" in chosen and chosen["pqk_zz_full2"][0] != chosen["zz_full2"][0]:   # PQK bandwidth differs from ZZ-full's
            b, g, C = chosen["pqk_zz_full2"]; SA = encode("zz_full2", Xa, b); SB = encode("zz_full2", Xb, b); RA, RB = rdm1(SA), rdm1(SB)
            res["pqk_zz_full2"] = svc_pre(pqk(RA, RA, g), ya, pqk(RB, RA, g), C, ms)
        for m, mk in (("SVM-RBF", lambda p: SVC(kernel="rbf", random_state=ms, **p)), ("LR", lambda p: LogisticRegression(max_iter=5000, random_state=ms, **p))):
            t0 = time.perf_counter()
            for j, p in enumerate(grids[m] if chosen is None else [chosen[m]]):
                c = mk(p).fit(Xa, ya); pr = c.predict(Xb)
                if chosen is None: inner[m][j] += f1_score(yb, pr, zero_division=0) / 5
                else: res[m] = (pr, c.decision_function(Xb))
            tt[m] += time.perf_counter() - t0
        return res
    for itr, iva in StratifiedKFold(5, shuffle=True, random_state=G.SEED["search"]).split(X[tr], y[tr]):
        Xa, ya, f = prep(X[tr][itr], y[tr][itr], K_Q, sm); evaluate(Xa, ya, f(X[tr][iva]), y[tr][iva])
    chosen = {m: grids[m][int(np.argmax(inner[m]))] for m in grids}
    Xa, ya, f = prep(X[tr], y[tr], K_Q, sm); Xb = f(X[va]); yv = y[va]
    t0 = time.perf_counter(); res = evaluate(Xa, ya, Xb, chosen=chosen); t_final = time.perf_counter() - t0
    out = {"k": K_Q, "n_tr": int(len(tr)), "n_va": int(len(va)), "y": yv.tolist(), "final_fit_all_s": t_final, "models": {}}
    for m, (pr, s) in res.items():
        p = chosen[m]; p = p if isinstance(p, dict) else dict(zip(["bandwidth", "gamma", "C"] if m == "pqk_zz_full2" else ["bandwidth", "C"], p))
        out["models"][m] = {"params": p, "inner_cv_f1": float(inner[m].max()), "F1": float(f1_score(yv, pr, zero_division=0)), "AUC": float(roc_auc_score(yv, s)),
                            "pred": np.asarray(pr).astype(int).tolist(), "score": np.asarray(s, float).tolist(), "tune_s": tt[m]}
    if fold_id == "H": out["diagnostics"] = diagnostics(Xa, ya, chosen)
    return out

def diagnostics(Xa, ya, chosen):
    from qiskit.quantum_info import Statevector, partial_trace, Operator
    D = {"maps": {}, "checks": {}}
    g_rbf = chosen["SVM-RBF"]["gamma"]; g_rbf = 1.0 / (Xa.shape[1] * Xa.var()) if g_rbf == "scale" else g_rbf; KC = rbf_kernel(Xa, gamma=g_rbf)
    D["rbf_gamma_used"] = float(g_rbf)
    for m in MAPS:
        qc = None if m == "amp3" else circuit(m); row = {}
        if qc is not None:
            d = qc.decompose(reps=3); row.update(n_qubits=qc.num_qubits, depth=int(d.depth()), ops={k: int(v) for k, v in d.count_ops().items()})
        else: row.update(n_qubits=3)
        for b in BW:
            S = encode(m, Xa, b); K = fid(S, S); o = K[~np.eye(len(K), dtype=bool)]
            row[f"b{b}"] = {"offdiag_mean": float(o.mean()), "offdiag_var": float(o.var()), "meyer_wallach": meyer_wallach(S) if m != "amp3" else float("nan"),
                            "g_CQ_lam1e-3": gdiff(KC, K, 1e-3), "g_CQ_lam1e-2": gdiff(KC, K, 1e-2)}
        D["maps"][m] = row
    b = chosen["pqk_zz_full2"][0]; S = encode("zz_full2", Xa, b); R = rdm1(S); Kp = pqk(R, R, chosen["pqk_zz_full2"][1]); o = Kp[~np.eye(len(Kp), dtype=bool)]
    D["maps"]["pqk_zz_full2"] = {"selected": {"offdiag_mean": float(o.mean()), "offdiag_var": float(o.var()), "g_CQ_lam1e-3": gdiff(KC, Kp, 1e-3), "g_CQ_lam1e-2": gdiff(KC, Kp, 1e-2)}}
    # reference: g between two classical kernels (RBF vs linear) on the same data
    KL = Xa @ Xa.T; D["classical_reference_g_rbf_vs_linear"] = {"lam1e-3": gdiff(KC, KL, 1e-3), "lam1e-2": gdiff(KC, KL, 1e-2)}
    # check 1: a data-independent entangler after the encoding leaves the fidelity kernel unchanged
    A = fid(encode("angle", Xa, 0.5), encode("angle", Xa, 0.5)); B = fid(encode("angle_cx_after", Xa, 0.5), encode("angle_cx_after", Xa, 0.5))
    D["checks"]["max_abs_K_angle_minus_K_angle_cx_after"] = float(np.abs(A - B).max())
    # check 2: closed forms of product kernels
    xa = 0.5 * Xa; Kcf = np.prod(np.cos((xa[:, None, :] - xa[None, :, :]) / 2) ** 2, axis=2); D["checks"]["max_abs_K_angle_minus_prod_cos2"] = float(np.abs(A - Kcf).max())
    # check 3: removing all Hadamards from ZZ-full leaves a diagonal circuit; |0...0> only acquires a phase, so K = 1
    S = states("zz_full2_noH", 0.5 * Xa[:20]); K = fid(S, S); D["checks"]["noH_kernel_min"] = float(K.min()); D["checks"]["noH_kernel_max"] = float(K.max())
    # check 4: own 1-RDMs equal qiskit partial_trace
    S = encode("zz_full2", Xa[:3], 0.5); R = rdm1(S)
    err = max(float(np.abs(partial_trace(Statevector(S[i]), [j for j in range(K_Q) if j != q]).data - R[i, q]).max()) for i in range(3) for q in range(K_Q))
    D["checks"]["max_abs_rdm_vs_qiskit_partial_trace"] = err
    return D

def all_tasks(): return [(f"circ__{c}__{f}", (c, f)) for c in ("corpus_dep", "corpus_ptsd") for f in ["H"] + [f"{r}_{i}" for r in range(5) for i in range(5)]]
def path(key): return os.path.join(G.OUT, "circuit_tasks", key + ".json")
def run(t):
    key, (c, f) = t; t0 = time.time(); r = task(c, f); tmp = path(key) + ".tmp"
    json.dump(r, open(tmp, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o)); os.replace(tmp, path(key)); return key, round(time.time() - t0, 1)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=float, default=3600); ap.add_argument("--only", default="")
    a = ap.parse_args(); G.init(a.config); os.makedirs(os.path.join(G.OUT, "circuit_tasks"), exist_ok=True)
    T = [t for t in all_tasks() if not os.path.exists(path(t[0])) and (not a.only or any(s in t[0] for s in a.only.split(",")))]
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
