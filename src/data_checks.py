"""Data checks reported in Sect. 2.1 and Limitation 6 of the revised paper.
Usage: python src/data_checks.py [config]   -> results_edaic/data_checks.json (+ printed summary)
Checks: prevalence, gender counts, missing values, PHQ-8 item sum vs severity, label vs cut-off agreement,
best single PCL-C cut-off, DSM-IV symptom rule vs corpus PTSD label, duplicate participants and split straddling."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
sys.path.insert(0, os.path.dirname(__file__))
import experiment_engine as G, classical_pipeline_analysis as E

cfgp = sys.argv[1] if len(sys.argv) > 1 else "config/config_edaic.json"
G.init(cfgp); C = G.C
raw = pd.read_csv(C["data_file"])          # unfactorized copy for gender counts / missingness
df = G.DF
P = df[C["pcl_items"]].to_numpy(float); Q = df[C["phq8_items"]].to_numpy(float)
dep = df[C["dep_label_col"]].astype(int).to_numpy(); pt = df[C["ptsd_label_col"]].astype(int).to_numpy()

def kappa(a, b):
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()); return float((po - pe) / (1 - pe))
def agree(lab, ref):
    return {"positives": int(lab.sum()), "agreement": float((lab == ref).mean()), "kappa": kappa(lab, ref),
            "corpus_pos_to_neg": int(((ref == 1) & (lab == 0)).sum()), "corpus_neg_to_pos": int(((ref == 0) & (lab == 1)).sum())}

out = {"n": int(len(df)), "depression_positives": int(dep.sum()), "ptsd_positives": int(pt.sum()),
       "gender_counts": raw[C["gender_col"]].value_counts(dropna=False).to_dict(),
       "missing_by_column": {k: int(v) for k, v in raw.isna().sum().items() if v > 0},
       "missing_items": int(np.isnan(P).sum() + np.isnan(Q).sum())}
# Participant identifiers are deliberately not written: the output holds counts only, so it can be shared
# without redistributing participant-level information from the licensed corpus.
if "Depression_severity" in raw: out["phq8_sum_equals_severity"] = bool((Q.sum(1) == raw["Depression_severity"]).all())
phq = Q.sum(1); pcl = P.sum(1)
out["dep_negatives_with_phq8_10_16"] = int(((dep == 0) & (phq >= 10) & (phq <= 16)).sum())
out["pcl44_negatives_at_or_above"] = int(((pt == 0) & (pcl >= 44)).sum()); out["pcl44_positives_below"] = int(((pt == 1) & (pcl < 44)).sum())
errs = {int(t): int(((pcl >= t).astype(int) != pt).sum()) for t in range(17, 86)}
best = min(errs, key=errs.get); out["best_pcl_cutoff_item_sum"] = {"cutoff": best, "errors": errs[best]}
if "PTSD_severity" in raw:
    s = raw["PTSD_severity"].to_numpy(float); e2 = {int(t): int((((s >= t) & ~np.isnan(s)).astype(int) != pt).sum()) for t in range(17, 86)}
    b2 = min(e2, key=e2.get); out["best_pcl_cutoff_severity_column"] = {"cutoff": b2, "errors": e2[b2]}
out["label_dep_phq8_ge10"] = agree(E.label(df, C, "depression", "cutoff"), dep)
out["label_ptsd_pcl_ge44"] = agree(E.label(df, C, "ptsd", "cutoff"), pt)
out["label_ptsd_dsm_iv_rule"] = agree(E.label(df, C, "ptsd", "dsm_rule"), pt)
# duplicates
cols = [C["age_col"], C["gender_col"], C["dep_label_col"], C["ptsd_label_col"]] + C["phq8_items"] + C["pcl_items"]
dup = df[df.duplicated(cols, keep=False)]
groups = [g.index.to_numpy() for _, g in dup.groupby(cols)]
out["n_duplicate_groups"] = len(groups); out["duplicate_group_sizes"] = sorted(len(g) for g in groups)
for name, y in [("depression", dep), ("ptsd", pt)]:
    tr, te = train_test_split(np.arange(len(y)), test_size=C["test_size"], stratify=y, random_state=C["seeds"]["split"])
    tes = set(te.tolist())
    out[f"seed42_sides_{name}"] = [["test" if i in tes else "train" for i in g] for g in groups]
    hits = 0
    for s in range(1000):
        _, te2 = train_test_split(np.arange(len(y)), test_size=C["test_size"], stratify=y, random_state=s); t2 = set(te2.tolist())
        hits += any(len({i in t2 for i in g}) > 1 for g in groups)
    out[f"straddle_rate_1000_splits_{name}"] = hits / 1000
os.makedirs(G.OUT, exist_ok=True)
json.dump(out, open(os.path.join(G.OUT, "data_checks.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
