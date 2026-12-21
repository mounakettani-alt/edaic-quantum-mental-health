"""Robustness check for the learning-curve comparisons that reached Holm p < .05 in favour of a quantum/hybrid model.
The learning curve (learning_curve.py) fixes hyperparameters at their n = 400 selection. Here every model in those
comparisons, and the other classical references for the same quantum model, is re-tuned by the full nested inner CV of
qdl_benchmark.task() at the actual sample size (same grids, seeds, folds). Test metrics exclude the 400 tuning respondents of the
main benchmark, exactly as in the learning curve, so the two runs are scored on identical test cases.
Cells:  dass_dep @ 5000 : QCNN, QSVC-Z  vs  LR, SVM-RBF, MLP
        dass_anx @ 1000 : HYB-DQC        vs  CL-TWIN, LR-full, MLP-full
        dass_dep @ full : SVM-RBF and CL-TWIN re-tuned (5x1 CV); compared with the fixed-hyperparameter QCNN, QNN-RU, HYB-DQC
Usage: python src/learning_curve_retuning_check.py --workers 2      (resumable; one JSON per task)
Outputs: <out>/qdl_lc_tuned_tasks/*.json ; summary in learning_curve_aggregate.py (lc_tuned_check.csv)"""
import argparse, json, multiprocessing as mp, os, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G, qnn_hybrid_benchmark as B, dass_data as DS

CELLS = {"dass_dep@5000": ["QCNN", "QSVC-Z", "LR", "SVM-RBF", "MLP"], "dass_anx@1000": ["HYB-DQC", "CL-TWIN", "LR-full", "MLP-full"],
         "dass_dep@full": ["SVM-RBF", "CL-TWIN"]}   # full pool: only the classical references are re-tuned (quantum tuning not tractable);
B.models_for = lambda ds: CELLS[ds]                  # the quantum models keep their fixed hyperparameters (qdl_lc_tasks)
def all_tasks(): return [(f"lct__{ds}__{r}_{f}", (ds, f"{r}_{f}")) for ds in CELLS for r in range(1 if ds.endswith("@full") else 2) for f in range(5)]
def path(key): return os.path.join(G.OUT, "qdl_lc_tuned_tasks", key + ".json")
def run(t):
    key, (ds, fid) = t; t0 = time.time()
    # B.task() precomputes the ZZ Gram matrices (used by HYB-KER / QSVC-ZZ) and, if QSVC-Z is present, the Z ones. Cells without
    # those models skip them (memory: the sandbox container is limited to 4 GB). Models that are run are unaffected.
    need = {"ZZ": any(m in CELLS[ds] for m in ("HYB-KER", "QSVC-ZZ")), "Z": "QSVC-Z" in CELLS[ds]}; qk = B.QE.qkernel
    B.QE.qkernel = lambda XA, XB, k, fmap, bw: qk(XA, XB, k, fmap, bw) if need[fmap] else None
    try: r = B.task(ds, fid)
    finally: B.QE.qkernel = qk
    X, y, idx = DS.dataset(ds); rr, ff = map(int, fid.split("_"))
    _, va = list(StratifiedKFold(5, shuffle=True, random_state=G.SEED["cv"] + rr).split(X, y))[ff]
    prim = set(pd.read_csv(os.path.join(DS.ROOT, "subsample_ids.csv")).row_index); keep = ~np.isin(idx[va], list(prim))
    assert np.array_equal(np.array(r["y"]), y[va]); yv = y[va][keep]
    out = {"ds": ds, "fold": fid, "n_test_scored": int(keep.sum()), "y": yv.tolist(), "models": {}}
    for m, v in r["models"].items():
        pr = np.array(v["pred"])[keep]; s_ = np.array(v["score"])[keep]
        out["models"][m] = {"params": v["params"], "F1": float(f1_score(yv, pr, zero_division=0)), "AUC": float(roc_auc_score(yv, s_)),
                            "pred": pr.astype(int).tolist(), "tune_s": v["tune_s"], "fit_s": v["fit_s"]}
    out["wall_s"] = time.time() - t0
    tmp = path(key) + ".tmp"; json.dump(out, open(tmp, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o)); os.replace(tmp, path(key))
    return key, round(time.time() - t0, 1)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config_edaic.json"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=float, default=30000); ap.add_argument("--only", default="")
    a = ap.parse_args(); G.init(a.config); os.makedirs(os.path.join(G.OUT, "qdl_lc_tuned_tasks"), exist_ok=True)
    T = [t for t in all_tasks() if not os.path.exists(path(t[0])) and (not a.only or any(x in t[0] for x in a.only.split(",")))]; start = time.time(); done = 0
    with mp.Pool(a.workers, initializer=G.init, initargs=(a.config,)) as pool:
        it = pool.imap_unordered(run, T)
        while True:
            try: k_, s_ = it.next(timeout=max(1, a.budget - (time.time() - start))); done += 1; print(k_, s_, flush=True)
            except (StopIteration, mp.TimeoutError): break
            except Exception as ex: print("FAILED", "".join(__import__("traceback").format_exception(ex))[-4000:], flush=True)   # full (remote) traceback
            if time.time() - start > a.budget: break
        pool.terminate()
    left = sum(not os.path.exists(path(t[0])) for t in all_tasks()); print(f"finished {done}; remaining {left} of {len(all_tasks())}", flush=True)
