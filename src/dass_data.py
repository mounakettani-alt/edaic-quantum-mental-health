"""External mental-health data set: DASS-42 open data (Open Psychometrics, collected 2017-2019).
Download: https://openpsychometrics.org/_rawdata/DASS_data_21.02.19.zip  (data.csv, tab-separated; see data/dass/codebook.txt)
Scoring keys (verified against the official DASS scoring template, UNSW Psychology Foundation):
  Depression 3,5,10,13,16,17,21,24,26,31,34,37,38,42 ; Anxiety 2,4,7,9,15,19,20,23,25,28,30,36,40,41 ;
  Stress 1,6,8,11,12,14,18,22,27,29,32,33,35,39. Responses are stored 1-4 and scored 0-3.
Targets mirror the E-DAIC cross-disorder design (one construct predicted only from the other constructs' items):
  dass_dep : Depression >= 14 ("moderate" or worse, DASS manual)  from Anxiety + Stress items, age, female
  dass_anx : Anxiety    >= 10 ("moderate" or worse, DASS manual)  from Depression + Stress items, age, female
Quality filters (fixed a priori): none of the three fake vocabulary words (VCL6, VCL9, VCL12) endorsed; age 18-80;
gender male/female; all 42 items answered; uniquenetworklocation == 1 (one survey per network, limits duplicates).
A simple random subsample of N_SUB respondents is drawn with RandomState(42) so that sample size matches small
clinical studies and exact simulation stays tractable; the selected row indices are written to data/dass/subsample_ids.csv (local only;
the repository holds only their SHA-256 fingerprints, PAPER_SAMPLE_SHA256, which the run checks).
Sensitivity variant (dassbal_dep / dassbal_anx): joint-severity-profile balancing supplied by a co-author. Each respondent of the
filtered pool gets a Depression x Anxiety x Stress severity profile (DASS manual bands: D 0-9/10-13/14-20/21-27/28+,
A 0-7/8-9/10-14/15-19/20+, S 0-14/15-18/19-25/26-33/34+); profiles with < BAL_MIN respondents are dropped and BAL_MIN are
sampled from each remaining profile (random_state 42); N_SUB respondents are then drawn from that balanced pool (RandomState 42).
This flattens the severity distribution and removes much of the D-A-S correlation, so it is a stress test, not a population sample."""
import os
import numpy as np, pandas as pd
D = [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42]
A = [2, 4, 7, 9, 15, 19, 20, 23, 25, 28, 30, 36, 40, 41]
S = [1, 6, 8, 11, 12, 14, 18, 22, 27, 29, 32, 33, 35, 39]
assert sorted(D + A + S) == list(range(1, 43))
N_SUB = 400; SEED = 42; BAL_MIN = 50
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dass")
_cache = {}
def load_filtered(path=None):
    path = path or os.environ.get("DASS_DATA", os.path.join(ROOT, "data.csv"))
    df = pd.read_csv(path, sep="\t")
    items = [f"Q{i}A" for i in range(1, 43)]
    ok = (df[["VCL6", "VCL9", "VCL12"]].sum(1) == 0) & df.age.between(18, 80) & df.gender.isin([1, 2]) \
         & df[items].isin([1, 2, 3, 4]).all(1) & (df.uniquenetworklocation == 1)
    return df[ok]
_pool = {}
def _load_cached():
    if "f" not in _pool: _pool["f"] = load_filtered()
    return _pool["f"]
def _band(x, cuts): return np.searchsorted(np.asarray(cuts), x, side="left")   # 0..4 ; score <= cuts[j] -> band j
def balanced_pool(f):
    sc = lambda its: (f[[f"Q{i}A" for i in its]].to_numpy(float) - 1).sum(1)
    prof = pd.Series([f"{a}|{b}|{c}" for a, b, c in zip(_band(sc(D), [9, 13, 20, 27]), _band(sc(A), [7, 9, 14, 19]),
                                                      _band(sc(S), [14, 18, 25, 33]))], index=f.index)
    cnt = prof.value_counts(); keep = cnt[cnt >= BAL_MIN].index
    idx = [prof[prof == k].sample(n=BAL_MIN, random_state=SEED).index for k in sorted(keep)]
    return f.loc[np.sort(np.concatenate(idx))], len(keep), int(cnt.size)
def dataset(name):
    key = name
    if key in _cache: return _cache[key]
    n_sub = N_SUB
    if "@" in name:   # learning curve: "dass_dep@1000"; "@full" = whole filtered pool. RandomState.choice(replace=False) takes the
        name, n_ = name.split("@"); n_sub = None if n_ == "full" else int(n_)   # first n of one seeded permutation -> nested subsamples
    f = _load_cached()
    if name.startswith("dassbal"): f = balanced_pool(f)[0]; name = name.replace("dassbal", "dass")
    idx = np.sort(f.index.to_numpy()) if n_sub is None else np.sort(np.random.RandomState(SEED).choice(f.index.to_numpy(), n_sub, replace=False))
    d = f.loc[idx]
    sc = lambda its: (d[[f"Q{i}A" for i in its]].to_numpy(float) - 1)
    feats = {"dass_dep": A + S, "dass_anx": D + S}[name]
    X = np.column_stack([sc(feats), d.age.to_numpy(float), (d.gender == 2).to_numpy(float)])
    y = (sc(D).sum(1) >= 14).astype(int) if name == "dass_dep" else (sc(A).sum(1) >= 10).astype(int)
    _cache[key] = (X, y, idx); return X, y, idx
PAPER_SAMPLE_SHA256 = {   # fingerprints of the paper's samples (SHA-256 of the comma-joined row indices); the IDs are not distributed
    "subsample_ids.csv": "3aeb1e45ad78b6d992705a6fc3278ca5cbbdf693911a7cbaa389b8e253495f32",
    "subsample_ids_balanced.csv": "059be152d90eaa50279eca9f8ccfdd5ee9cf23d5ed8749b510ddabc5c6f5fcd0"}
def _write_ids(idx, name):
    import hashlib
    pd.DataFrame({"row_index": idx}).to_csv(os.path.join(ROOT, name), index=False)
    h = hashlib.sha256(",".join(map(str, idx)).encode()).hexdigest()
    print(name, "identical to the paper's sample" if h == PAPER_SAMPLE_SHA256[name] else "DIFFERS from the paper's sample (check the data file)")

if __name__ == "__main__":
    f = load_filtered(); print("raw", len(pd.read_csv(os.environ.get("DASS_DATA", os.path.join(ROOT, "data.csv")), sep="\t")), "-> filtered", len(f), "(paper: 39775 -> 21881)")
    for n in ("dass_dep", "dass_anx"):
        X, y, idx = dataset(n); print(n, X.shape, "prevalence %.3f" % y.mean())
    _write_ids(list(idx), "subsample_ids.csv")
    b, nk, no = balanced_pool(f); print("balanced pool", len(b), "rows from", nk, "of", no, "observed profiles")
    for n in ("dassbal_dep", "dassbal_anx"):
        X, y, idx = dataset(n); print(n, X.shape, "prevalence %.3f" % y.mean())
    _write_ids(list(idx), "subsample_ids_balanced.csv")
