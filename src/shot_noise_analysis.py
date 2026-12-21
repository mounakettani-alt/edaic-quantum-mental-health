"""Finite-shot sensitivity of the held-out QSVC-ZZ (k = 6) with the inner-CV-selected bandwidth and C.
Exact statevector fidelities K are replaced by shot estimates K_hat = Binomial(S, K) / S (the compute-uncompute
estimator measures the all-zeros outcome with probability K). Training-kernel diagonal fixed at 1 and the upper
triangle mirrored, as in qiskit-machine-learning's FidelityQuantumKernel. 20 seeds per shot budget.
A Qiskit cross-check estimates 40 fidelities with ComputeUncompute + the reference Sampler at 1,024 shots and
compares the empirical error SD with the binomial prediction sqrt(K(1-K)/S).
Usage: python src/shot_noise_analysis.py --config config/config_edaic.json"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.svm import SVC
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G
import quantum_kernel_engine as Q

SHOTS = [128, 1024, 8192]; SEEDS = range(20)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); a = ap.parse_args(); G.init(a.config)
    od = os.path.join(G.OUT, "quantum"); os.makedirs(od, exist_ok=True); rows, check = [], {}
    for cfg, name in (("corpus_dep", "Depression"), ("corpus_ptsd", "PTSD")):
        task = json.load(open(Q.path(f"qk__{cfg}__H__k6"))); p = task["models"]["QSVC-ZZ"]["params"]
        X, y, tr, va = G.outer_folds(cfg, "H"); Xa, ya, f = Q.prep(X[tr], y[tr], 6, G.SEED["smote"]); Xb = f(X[va]); yb = y[va]
        Ka = Q.qkernel(Xa, None, 6, "ZZ", p["bandwidth"]); Kb = Q.qkernel(Xb, Xa, 6, "ZZ", p["bandwidth"])
        ex = SVC(kernel="precomputed", C=p["C"], random_state=G.SEED["model"]).fit(Ka, ya); pe = ex.predict(Kb)
        assert (pe == np.array(task["models"]["QSVC-ZZ"]["pred"])).all()
        rows.append(dict(task=name, shots="exact", seed=-1, F1=f1_score(yb, pe), AUC=roc_auc_score(yb, ex.decision_function(Kb)), agree=1.0))
        iu = np.triu_indices(len(Ka), 1)
        for S in SHOTS:
            for s in SEEDS:
                rs = np.random.RandomState(1000 * S + s)
                Kh = np.eye(len(Ka)); Kh[iu] = rs.binomial(S, np.clip(Ka[iu], 0, 1)) / S; Kh = np.maximum(Kh, Kh.T)
                Kbh = rs.binomial(S, np.clip(Kb, 0, 1)) / S
                c = SVC(kernel="precomputed", C=p["C"], random_state=G.SEED["model"]).fit(Kh, ya); ph = c.predict(Kbh)
                rows.append(dict(task=name, shots=S, seed=s, F1=f1_score(yb, ph, zero_division=0), AUC=roc_auc_score(yb, c.decision_function(Kbh)), agree=float((ph == pe).mean())))
        if cfg == "corpus_dep":   # Qiskit sampler cross-check on 40 test-train pairs
            from qiskit.circuit.library import ZZFeatureMap
            from qiskit.primitives import Sampler
            from qiskit_machine_learning.state_fidelities import ComputeUncompute
            fid = ComputeUncompute(sampler=Sampler(options={"shots": 1024, "seed": 7}))
            i = np.arange(40) % len(Xb); j = np.arange(40) * 5 % len(Xa)
            est = np.array(fid.run([ZZFeatureMap(6, reps=2)] * 40, [ZZFeatureMap(6, reps=2)] * 40, p["bandwidth"] * Xb[i], p["bandwidth"] * Xa[j]).result().fidelities)
            tru = Kb[i, j]; err = est - tru
            check = dict(n_pairs=40, shots=1024, mean_abs_err=float(np.abs(err).mean()), err_sd=float(err.std(ddof=1)),
                         binomial_sd_pred=float(np.sqrt(np.mean(tru * (1 - tru) / 1024))), max_abs_err=float(np.abs(err).max()))
    D = pd.DataFrame(rows); D.to_csv(os.path.join(od, "shot_noise_runs.csv"), index=False)
    Sm = D[D.shots != "exact"].groupby(["task", "shots"]).agg(F1_mean=("F1", "mean"), F1_sd=("F1", "std"), F1_min=("F1", "min"), F1_max=("F1", "max"),
                                                              AUC_mean=("AUC", "mean"), AUC_sd=("AUC", "std"), agree_mean=("agree", "mean")).reset_index()
    Sm.to_csv(os.path.join(od, "shot_noise_summary.csv"), index=False); json.dump(check, open(os.path.join(od, "sampler_check.json"), "w"), indent=1)
    print(D[D.shots == "exact"].to_string(index=False)); print(Sm.to_string(index=False)); print(check)

if __name__ == "__main__": main()
