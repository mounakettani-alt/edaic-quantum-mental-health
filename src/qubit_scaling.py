"""Scalability of the simulated quantum models vs number of qubits (simulation cost, not hardware cost).
For n = 4..12 qubits and N = 300 samples (about the SMOTE-balanced E-DAIC training size) it times
  * one training epoch (forward + adjoint gradient) of the re-uploading QNN (L = 2) and the dressed circuit (L = 2)
  * the ZZFeatureMap(n, reps=2) fidelity Gram matrix (Qiskit Statevector + inner products)
and reports trainable parameters, CNOT count and circuit depth (Qiskit). Median of 3 repeats.
Usage: python src/qubit_scaling.py  -> <out>/qdl/scaling.csv"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G, statevector_simulator as S, quantum_kernel_engine as QE

def med(f, r=3):
    t = []
    for _ in range(r): t0 = time.perf_counter(); f(); t.append(time.perf_counter() - t0)
    return float(np.median(t))
def main():
    G.init("config/config_edaic.json"); rs = np.random.RandomState(0); N = 300; rows = []
    QE.qkernel(np.random.RandomState(1).uniform(0, np.pi, (20, 4)), None, 4, "ZZ", 0.5)   # warm-up (imports/caches), not timed
    for n in (4, 6, 8, 10, 12):
        X = rs.uniform(0, np.pi, (N, n)); g = rs.normal(size=(N, 1))
        c, nw, ro = S.reupload_qnn(n, 2); w = rs.uniform(-np.pi, np.pi, nw)
        t_qnn = med(lambda: S.adjoint_grad(c, n, w, X, ro, g))
        cd, nwd, rod = S.dressed_vqc(n, 2); wd_ = rs.uniform(-np.pi, np.pi, nwd); gd = rs.normal(size=(N, n))
        t_dqc = med(lambda: S.adjoint_grad(cd, n, wd_, X, rod, gd))
        t_k = med(lambda: QE.qkernel(X, None, n, "ZZ", 0.5), r=2) if n <= 10 else np.nan
        qc = S.to_qiskit(c, n, w, X[0])
        rows.append(dict(qubits=n, hilbert_dim=2 ** n, qnn_params=nw, qnn_cnot=sum(x[0] == "cx" for x in c), qnn_depth=qc.depth(),
                         qnn_epoch_s=t_qnn, dqc_epoch_s=t_dqc, zz_gram_s=t_k, state_MB=N * 2 ** n * 16 / 1e6))
        print(rows[-1], flush=True)
    od = os.path.join(G.OUT, "qdl"); os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(os.path.join(od, "scaling.csv"), index=False)
if __name__ == "__main__": main()
