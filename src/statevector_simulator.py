"""Batched statevector simulator with adjoint differentiation for RY / RZ / CNOT circuits.
Qubit order follows Qiskit (little-endian: basis index i = sum_q b_q 2^q), so every circuit here can be
exported to an identical qiskit.QuantumCircuit (to_qiskit) and checked against qiskit.quantum_info.Statevector.

A circuit is a list of gates:
    ("ry", q, src)   rotation RY(theta) on qubit q
    ("rz", q, src)   rotation RZ(theta) on qubit q
    ("cx", c, t)     CNOT with control c and target t
src = ("w", j)  -> trainable weight w[j] (shared over the batch)
src = ("x", j)  -> per-sample input angle a[:, j] (data encoding; gradient returned for hybrid back-propagation)
Observables are Pauli-Z expectations <Z_q>, q in `readout`.
Gradients: adjoint method (reverse-mode sweep over the gate list), exact to machine precision; verified against
finite differences and against qiskit Statevector in self_test().
"""
import numpy as np

def _view(psi, n, q):            # (N, 2^n) -> (N, 2^(n-1-q), 2, 2^q): bit q on axis 2
    return psi.reshape(psi.shape[0], 2 ** (n - 1 - q), 2, 2 ** q)

def _apply_1q(psi, n, q, a, b, c, d):
    """apply [[a,b],[c,d]] (each scalar or shape (N,)) to qubit q; returns new array"""
    v = _view(psi, n, q); s0 = v[:, :, 0, :]; s1 = v[:, :, 1, :]
    sh = (-1, 1, 1)
    A, B, C_, D = (np.reshape(z, sh) if np.ndim(z) else z for z in (a, b, c, d))
    out = np.empty_like(v); out[:, :, 0, :] = A * s0 + B * s1; out[:, :, 1, :] = C_ * s0 + D * s1
    return out.reshape(psi.shape)

def ry(psi, n, q, th, deriv=False, dagger=False):
    h = th / 2; c, s = np.cos(h), np.sin(h)
    if dagger: s = -s
    if deriv:   # d/dtheta RY = 1/2 [[-s, -c],[c, -s]]
        return _apply_1q(psi, n, q, -s / 2, -c / 2, c / 2, -s / 2)
    return _apply_1q(psi, n, q, c, -s, s, c)

def rz(psi, n, q, th, deriv=False, dagger=False):
    h = th / 2; e0, e1 = np.exp(-1j * h), np.exp(1j * h)
    if dagger: e0, e1 = np.conj(e0), np.conj(e1)
    if deriv: return _apply_1q(psi, n, q, -0.5j * e0, 0, 0, 0.5j * e1)
    return _apply_1q(psi, n, q, e0, 0, 0, e1)

def cx(psi, n, c, t):
    idx = np.arange(2 ** n); m = ((idx >> c) & 1) == 1
    perm = np.where(m, idx ^ (1 << t), idx)
    return psi[:, perm]

def _angle(src, w, a):
    kind, j = src
    return w[j] if kind == "w" else a[:, j]

def zsign(n, q): return 1.0 - 2.0 * ((np.arange(2 ** n) >> q) & 1)

def forward(circ, n, w, a, N=None):
    N = a.shape[0] if a is not None else N
    psi = np.zeros((N, 2 ** n), complex); psi[:, 0] = 1.0
    for g in circ:
        if g[0] == "cx": psi = cx(psi, n, g[1], g[2])
        else: psi = (ry if g[0] == "ry" else rz)(psi, n, g[1], _angle(g[2], w, a))
    return psi

def expect(circ, n, w, a, readout):
    psi = forward(circ, n, w, a); p = np.abs(psi) ** 2
    return np.stack([p @ zsign(n, q) for q in readout], 1), psi

def adjoint_grad(circ, n, w, a, readout, gout, psi=None):
    """gout: (N, len(readout)) = dL/d<Z_q> per sample. Returns (dL/dw (len w,), dL/da (N, a.shape[1]))."""
    if psi is None: psi = forward(circ, n, w, a)
    O = sum(gout[:, [i]] * zsign(n, q)[None, :] for i, q in enumerate(readout))  # diagonal effective observable
    lam = O * psi; gw = np.zeros(len(w)); ga = np.zeros_like(a) if a is not None else None
    for g in reversed(circ):
        if g[0] == "cx":
            psi = cx(psi, n, g[1], g[2]); lam = cx(lam, n, g[1], g[2]); continue
        f = ry if g[0] == "ry" else rz; th = _angle(g[2], w, a)
        psi = f(psi, n, g[1], th, dagger=True)                      # psi_{k-1}
        mu = f(psi, n, g[1], th, deriv=True)
        gk = 2.0 * np.real(np.sum(np.conj(lam) * mu, 1))            # (N,)
        if g[2][0] == "w": gw[g[2][1]] += gk.sum()
        else: ga[:, g[2][1]] += gk
        lam = f(lam, n, g[1], th, dagger=True)
    return gw, ga

# ------------------------------------------------------------------ ansatz builders
def ring(n): return [(q, (q + 1) % n) for q in range(n)] if n > 2 else [(0, 1)]

def reupload_qnn(n, L):
    """Data re-uploading QNN (Perez-Salinas et al. 2020; Schuld et al. 2021):
    L x [ RY(x_q) on all q ; RY(w) RZ(w) on all q ; CNOT ring ]. Read-out <Z_0>."""
    c = []; j = 0
    for _ in range(L):
        c += [("ry", q, ("x", q)) for q in range(n)]
        for q in range(n): c += [("ry", q, ("w", j)), ("rz", q, ("w", j + 1))]; j += 2
        c += [("cx", a_, b_) for a_, b_ in ring(n)]
    return c, j, [0]

def _conv(c, a_, b_, j):   # two-qubit convolution unit: RY RY - CNOT - RY RY - CNOT(b->a)
    c += [("ry", a_, ("w", j)), ("ry", b_, ("w", j + 1)), ("cx", a_, b_), ("ry", a_, ("w", j + 2)), ("ry", b_, ("w", j + 3)), ("cx", b_, a_)]
    return j + 4
def _pool(c, src, dst, j):  # pooling: controlled information transfer src -> dst, then src is discarded
    c += [("ry", src, ("w", j)), ("cx", src, dst), ("ry", dst, ("w", j + 1))]
    return j + 2

def qcnn(n=6):
    """QCNN (Cong et al. 2019; Pesah et al. 2021) for 6 qubits: angle encoding, conv on all neighbouring pairs,
    pool 6->3 (keep 1,3,5), conv on the 3-qubit ring, pool 3->1 (keep 5). Read-out <Z_5>. Weights NOT shared
    across pairs (generic QCNN); the hierarchical, logarithmic-depth structure is the QCNN property."""
    assert n == 6
    c = [("ry", q, ("x", q)) for q in range(n)]; j = 0
    for a_, b_ in [(0, 1), (2, 3), (4, 5), (1, 2), (3, 4), (5, 0)]: j = _conv(c, a_, b_, j)
    for s, d in [(0, 1), (2, 3), (4, 5)]: j = _pool(c, s, d, j)
    for a_, b_ in [(1, 3), (3, 5)]: j = _conv(c, a_, b_, j)
    for s, d in [(1, 5), (3, 5)]: j = _pool(c, s, d, j)
    return c, j, [5]

def dressed_vqc(n, L):
    """Quantum layer of the dressed quantum circuit (Mari et al. 2020): RY(a_q) encoding of the classical
    pre-net output, then L x [RY(w) RZ(w) ; CNOT ring]. Read-out <Z_q> for all q."""
    c = [("ry", q, ("x", q)) for q in range(n)]; j = 0
    for _ in range(L):
        for q in range(n): c += [("ry", q, ("w", j)), ("rz", q, ("w", j + 1))]; j += 2
        c += [("cx", a_, b_) for a_, b_ in ring(n)]
    return c, j, list(range(n))

def to_qiskit(circ, n, w, a_row):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n)
    for g in circ:
        if g[0] == "cx": qc.cx(g[1], g[2])
        else:
            th = float(w[g[2][1]] if g[2][0] == "w" else a_row[g[2][1]])
            (qc.ry if g[0] == "ry" else qc.rz)(th, g[1])
    return qc

def to_qiskit_symbolic(circ, n, name="x"):
    """Parameterised Qiskit circuit for drawing (x_j data, w_j weights)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    nx = 1 + max([g[2][1] for g in circ if g[0] != "cx" and g[2][0] == "x"] + [-1])
    nw = 1 + max([g[2][1] for g in circ if g[0] != "cx" and g[2][0] == "w"] + [-1])
    X = ParameterVector(name, max(nx, 1)); W = ParameterVector("w", max(nw, 1)); qc = QuantumCircuit(n)
    for g in circ:
        if g[0] == "cx": qc.cx(g[1], g[2])
        else:
            th = X[g[2][1]] if g[2][0] == "x" else W[g[2][1]]
            (qc.ry if g[0] == "ry" else qc.rz)(th, g[1])
    return qc

def self_test(seed=0):
    """Returns dict of max errors: statevector vs Qiskit, <Z> vs Qiskit SparsePauliOp, adjoint vs central differences."""
    from qiskit.quantum_info import Statevector, SparsePauliOp
    rng = np.random.RandomState(seed); out = {}
    for name, (c, nw, ro), n in [("reupload_L2", reupload_qnn(6, 2), 6), ("qcnn", qcnn(6), 6), ("dressed_L2", dressed_vqc(6, 2), 6)]:
        w = rng.uniform(-np.pi, np.pi, nw); a = rng.uniform(0, np.pi, (5, n))
        E, psi = expect(c, n, w, a, ro)
        e_sv = e_z = 0.0
        for i in range(5):
            sv = Statevector(to_qiskit(c, n, w, a[i])).data; e_sv = max(e_sv, np.max(np.abs(sv - psi[i])))
            for k, q in enumerate(ro):
                lab = ["I"] * n; lab[n - 1 - q] = "Z"
                ez = Statevector(to_qiskit(c, n, w, a[i])).expectation_value(SparsePauliOp("".join(lab))).real
                e_z = max(e_z, abs(ez - E[i, k]))
        gout = rng.normal(size=E.shape); gw, ga = adjoint_grad(c, n, w, a, ro, gout)
        L = lambda w_, a_: float(np.sum(gout * expect(c, n, w_, a_, ro)[0])); h = 1e-6
        fw = np.array([(L(w + h * np.eye(nw)[j], a) - L(w - h * np.eye(nw)[j], a)) / (2 * h) for j in range(nw)])
        fa = np.zeros_like(a)
        for i in range(a.shape[0]):
            for j in range(n):
                d = np.zeros_like(a); d[i, j] = h; fa[i, j] = (L(w, a + d) - L(w, a - d)) / (2 * h)
        out[name] = {"max_abs_statevector_err": float(e_sv), "max_abs_expZ_err": float(e_z),
                     "max_abs_grad_w_err": float(np.max(np.abs(fw - gw))), "max_abs_grad_x_err": float(np.max(np.abs(fa - ga))),
                     "n_params": int(nw), "n_gates": len(c), "depth_qiskit": int(to_qiskit(c, n, w, a[0]).depth()),
                     "n_cnot": int(sum(g[0] == "cx" for g in c))}
    return out

if __name__ == "__main__":
    import json; print(json.dumps(self_test(), indent=1))
