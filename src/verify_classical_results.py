"""Classical companion analysis: compare a rerun against its reference values (284 numeric checks).
Usage: python src/verify_classical_results.py [results_dir]   -> <results_dir>/classical_verification_report.md; exit 1 if any check fails.
Deterministic checks use tolerance 0.0015 (3-decimal rounding) or exact equality for counts.
Training-time checks (Table 5) are hardware-dependent and are reported as INFO, never FAIL."""
import json, os, re, sys
import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "results_edaic"
rows = []
def chk(where, what, got, exp, tol=0.0015, info=False):
    if isinstance(exp, (int, float)) and not isinstance(exp, bool) and got is not None:
        ok = abs(float(got) - exp) <= tol
    else: ok = got == exp
    rows.append((where, what, got, exp, "INFO" if info else ("PASS" if ok else "FAIL")))
def num(s, k=0): return float(re.findall(r"-?\d+\.\d+|-?\d+", str(s))[k])
def J(p): return json.load(open(os.path.join(R, p)))
def CSV(p): return pd.read_csv(os.path.join(R, p))

# ---- Sect. 2.1 data checks and Limitation 6
d = J("data_checks.json")
for k, v in [("n", 275), ("depression_positives", 66), ("ptsd_positives", 87), ("missing_items", 0),
             ("dep_negatives_with_phq8_10_16", 20), ("pcl44_negatives_at_or_above", 12), ("pcl44_positives_below", 8)]: chk("Sect. 2.1", k, d[k], v, 0)
chk("Sect. 2.1", "gender male/female/unknown", [d["gender_counts"].get(g) for g in ("male", "female", "unknown")], [169, 105, 1])
chk("Sect. 2.1", "PCL-C total missing (participants)", d["missing_by_column"].get("PTSD_severity"), 2, 0)
chk("Sect. 2.1", "best single PCL-C cut-off (cutoff, errors)", [d["best_pcl_cutoff_item_sum"]["cutoff"], d["best_pcl_cutoff_item_sum"]["errors"]], [43, 17])
chk("Sect. 2.1", "DSM-IV rule reproduces PTSD label (agreement)", d["label_ptsd_dsm_iv_rule"]["agreement"], 1.0, 0)
chk("Sect. 3.4", "PHQ-8>=10 positives", d["label_dep_phq8_ge10"]["positives"], 86, 0)
chk("Sect. 3.4", "PHQ-8>=10 agreement", d["label_dep_phq8_ge10"]["agreement"], 0.927, 0.0005)
chk("Sect. 3.4", "PHQ-8>=10 kappa", d["label_dep_phq8_ge10"]["kappa"], 0.82, 0.005)
chk("Sect. 3.4", "PCL-C>=44 positives", d["label_ptsd_pcl_ge44"]["positives"], 91, 0)
chk("Sect. 3.4", "PCL-C>=44 agreement", d["label_ptsd_pcl_ge44"]["agreement"], 0.927, 0.0005)
chk("Sect. 3.4", "PCL-C>=44 kappa", d["label_ptsd_pcl_ge44"]["kappa"], 0.83, 0.005)
chk("Limitation 6", "duplicate groups (sizes)", d["duplicate_group_sizes"], [2, 2])
chk("Limitation 6", "seed-42: all duplicates in train (both targets)",
    all(s == "train" for t in ("depression", "ptsd") for g in d[f"seed42_sides_{t}"] for s in g), True)
for t, v in [("depression", 0.547), ("ptsd", 0.542)]: chk("Limitation 6", f"straddle rate ({t}), paper 'about 54%'", d[f"straddle_rate_1000_splits_{t}"], v, 0.0005)

# ---- Table 1 (held-out) and McNemar
T1 = {("Depression", "LR"): "34/8/1/12 .836 .717 .911 .600 .387 .781 .923 .667 .986 .727 .522 .875 .927 .840 .986",
      ("Depression", "RF"): "35/7/3/10 .818 .697 .898 .588 .360 .784 .769 .497 .918 .667 .435 .839 .923 .843 .981",
      ("Depression", "SVM"): "38/4/2/11 .891 .782 .949 .733 .480 .891 .846 .578 .957 .786 .571 .933 .929 .851 .989",
      ("Depression", "MLP"): "38/4/4/9 .855 .738 .924 .692 .424 .873 .692 .424 .873 .692 .444 .870 .925 .845 .983",
      ("PTSD", "LR"): "34/4/2/15 .891 .782 .949 .789 .567 .915 .882 .657 .967 .833 .667 .947 .944 .846 1.00",
      ("PTSD", "RF"): "35/3/2/15 .909 .804 .961 .833 .608 .942 .882 .657 .967 .857 .710 .968 .942 .825 1.00",
      ("PTSD", "SVM"): "34/4/2/15 .891 .782 .949 .789 .567 .915 .882 .657 .967 .833 .667 .947 .943 .844 1.00",
      ("PTSD", "MLP"): "34/4/1/16 .909 .804 .961 .800 .584 .919 .941 .730 .990 .865 .722 .970 .949 .867 .997"}
t1 = CSV("classical_heldout.csv").set_index(["Target", "Model"])
names = ["Acc", "Acc lo", "Acc hi", "Prec", "Prec lo", "Prec hi", "Rec", "Rec lo", "Rec hi", "F1", "F1 lo", "F1 hi", "AUC", "AUC lo", "AUC hi"]
for key, s in T1.items():
    cm, *vals = s.split(); r = t1.loc[key]
    chk("Table 1", f"{key[0]} {key[1]} TN/FP/FN/TP", r["TN/FP/FN/TP"], cm)
    got = [num(r[c], i) for c in ("Accuracy", "Precision", "Recall", "F1", "AUC") for i in range(3)]
    for n_, g, e in zip(names, got, vals):
        tol = 0.0051 if e == "1.00" else 0.0015          # 1.00 printed with 2 decimals
        if n_.endswith(("lo", "hi")) and n_.startswith(("F1", "AUC")): tol = max(tol, 0.0015)  # bootstrap, seeded (RandomState 0)
        chk("Table 1", f"{key[0]} {key[1]} {n_}", round(g, 3), float(e), tol)
mc = CSV("classical_heldout_mcnemar.csv")
chk("Sect. 3.1", "smallest McNemar p", round(mc["Exact McNemar p"].min(), 3), 0.219, 0.0005)
chk("Sect. 3.1", "PTSD McNemar p all 1.00", bool((mc[mc.Target == "PTSD"]["Exact McNemar p"] == 1.0).all()), True)
chk("Sect. 3.1", "max discordant cases", int((mc.iloc[:, 2] + mc.iloc[:, 3]).max()), 10, 0)

# ---- Sect. 3.2 / Fig. 3: original vs leakage-free CV and test
op = CSV("classical_leakage_prone_pipeline.csv")
for t, lo, hi, tlo, thi in [("Depression", .890, .959, .692, .786), ("PTSD", .878, .899, .821, .914)]:
    s = op[op.Target == t]
    chk("Sect. 3.2", f"{t} original CV F1 min", s["CV F1 (original)"].min(), lo); chk("Sect. 3.2", f"{t} original CV F1 max", s["CV F1 (original)"].max(), hi)
    chk("Sect. 3.2", f"{t} original test F1 min", s["Test F1"].min(), tlo); chk("Sect. 3.2", f"{t} original test F1 max", s["Test F1"].max(), thi)
inner = {}
for cfg, t, lo, hi in [("corpus_dep", "Depression", .746, .801), ("corpus_ptsd", "PTSD", .758, .792)]:
    tp_ = os.path.join(R, "tasks", f"outer__{cfg}__H.json")
    if os.path.exists(tp_): v = {k: float(x["inner_cv_f1"]) for k, x in json.load(open(tp_))["models"].items()}
    else: v = J("classical_heldout_inner_cv_f1.json")[cfg]          # reference_results/ ships this summary instead of task files
    inner[t] = v
    chk("Sect. 3.2", f"{t} leakage-free CV F1 min", min(v.values()), lo); chk("Sect. 3.2", f"{t} leakage-free CV F1 max", max(v.values()), hi)
json.dump({c: inner[t] for c, t in [("corpus_dep", "Depression"), ("corpus_ptsd", "PTSD")]}, open(os.path.join(R, "classical_heldout_inner_cv_f1.json"), "w"), indent=1)
o = op[op.Target == "Depression"].set_index("Model")["CV F1 (original)"]
gaps = [o[k] - inner["Depression"][k] for k in o.index]
chk("Abstract/Sect. 3.2", "depression CV overstatement min (0.14)", round(min(gaps), 2), 0.14, 0.005)
chk("Abstract/Sect. 3.2", "depression CV overstatement max (0.19)", round(max(gaps), 2), 0.19, 0.005)

# ---- Table 2 factorial
fac = CSV("classical_leakage_factorial.csv").set_index(["selection", "smote", "hparams"])
F = {("in", "in"): (.715, .094, .716, .255, .234, .255), ("out", "in"): (.722, .094, .722, .106, .121, .106),
     ("in", "out_orig"): (.856, .064, .856, .849, .070, .850), ("out", "out_orig"): (.866, .061, .866, .829, .102, .829),
     ("in", "out_all"): (.947, .025, .873, .924, .031, .903), ("out", "out_all"): (.954, .020, .884, .912, .037, .906)}
for (sel, smo), (f, sd, fo, f2, sd2, fo2) in F.items():
    a, b = fac.loc[(sel, smo, "leakfree")], fac.loc[(sel, smo, "original")]
    for lab, g, e in [("F1 lf", a.F1_as_scored, f), ("SD lf", a.F1_sd, sd), ("F1obs lf", a.F1_obs_prev, fo),
                      ("F1 orig-hp", b.F1_as_scored, f2), ("SD orig-hp", b.F1_sd, sd2), ("F1obs orig-hp", b.F1_obs_prev, fo2)]:
        chk("Table 2", f"sel={sel} smote={smo} {lab}", g, e)
chk("Table 2", "validation prevalence (real rows)", fac.loc[("in", "in", "leakfree")].val_prev, 0.241)
x = J("classical_paper_extras.json")["svm_c1000_g1_original"]
chk("Sect. 3.2", "C=1000/gamma=1 SVM tuning-CV F1 (original pipeline)", x["cv_f1_on_smoted"], 0.910)
chk("Sect. 3.2", "C=1000/gamma=1 SVM test F1", x["test_f1"], 0.0, 0.0005)
chk("Sect. 3.2", "C=1000/gamma=1 SVM test AUC", x["test_auc"], 0.919)

# ---- Table 3 repeated CV, ablation, Table 4 labels
rc = CSV("classical_repeated_cv.csv").set_index(["cfg", "model"])
RC = {("corpus_dep", "LR"): (.724, .068, .927, .036), ("corpus_dep", "RF"): (.706, .080, .925, .033), ("corpus_dep", "SVM"): (.721, .068, .922, .041),
      ("corpus_dep", "MLP"): (.736, .086, .921, .040), ("corpus_dep_abl", "RF"): (.683, .094, .903, .039),
      ("corpus_ptsd", "LR"): (.772, .079, .916, .032), ("corpus_ptsd", "RF"): (.787, .072, .924, .032), ("corpus_ptsd", "SVM"): (.764, .074, .914, .037),
      ("corpus_ptsd", "MLP"): (.747, .044, .901, .031), ("corpus_ptsd_abl", "RF"): (.726, .088, .901, .041)}
for k, (f, sd, a, sa) in RC.items():
    r = rc.loc[k]
    for lab, g, e in [("F1", r.F1, f), ("F1 SD", r.F1_sd, sd), ("AUC", r.AUC, a), ("AUC SD", r.AUC_sd, sa)]: chk("Table 3", f"{k[0]} {k[1]} {lab}", g, e)
LB = {("cutoff_dep", "LR"): (.769, .929), ("cutoff_dep", "RF"): (.776, .929), ("cutoff_dep", "SVM"): (.763, .926), ("cutoff_dep", "MLP"): (.760, .917),
      ("cutoff_ptsd", "LR"): (.744, .911), ("cutoff_ptsd", "RF"): (.740, .904), ("cutoff_ptsd", "SVM"): (.747, .899), ("cutoff_ptsd", "MLP"): (.738, .892)}
for k, (f, a) in LB.items(): chk("Table 4", f"{k[0]} {k[1]} F1", rc.loc[k].F1, f); chk("Table 4", f"{k[0]} {k[1]} AUC", rc.loc[k].AUC, a)
for m in ("LR", "RF", "SVM", "MLP"):
    chk("Table 4", f"DSM-IV rule == corpus PTSD ({m} F1)", rc.loc[("dsm_ptsd", m)].F1, rc.loc[("corpus_ptsd", m)].F1, 0)
pt = CSV("classical_paired_tests.csv")
ab = pt[pt.Comparison.str.contains("ablated")].set_index(["Set", "Metric"])
for s, met, dm, lower, p in [("corpus_dep", "F1", -0.023, "16/25", 0.59), ("corpus_dep", "AUC", -0.022, None, 0.13),
                             ("corpus_ptsd", "F1", -0.061, "20/25", 0.077), ("corpus_ptsd", "AUC", -0.023, None, 0.11)]:
    r = ab.loc[(s, met)]
    chk("Table 3", f"{s} ablation delta {met}", r.mean_diff, dm, 0.0006)
    chk("Table 3", f"{s} ablation corrected-t p {met}", r.corrected_t_p, p, 0.005 if p >= 0.1 else 0.0006)
    if lower: chk("Table 3", f"{s} ablation folds lower {met}", r.folds_lower, lower)
chk("Sect. 3.3", "ablation Wilcoxon p (dep F1)", round(ab.loc[("corpus_dep", "F1")].wilcoxon_p, 2), 0.14, 0.005)
chk("Sect. 3.3", "ablation Wilcoxon p (PTSD F1) < 0.001", bool(ab.loc[("corpus_ptsd", "F1")].wilcoxon_p < 0.001), True)
mp = pt[~pt.Comparison.str.contains("ablated")]
cor = mp[mp.Set.isin(["corpus_dep", "corpus_ptsd"])]
chk("Sect. 3.3", "smallest model-pair corrected p, F1 (0.35)", round(cor[cor.Metric == "F1"].corrected_t_p.min(), 2), 0.35, 0.005)
chk("Sect. 3.3", "smallest model-pair corrected p, AUC (0.17)", round(cor[cor.Metric == "AUC"].corrected_t_p.min(), 2), 0.17, 0.005)
chk("Sect. 3.4", "cut-off labels: all corrected p >= 0.30", bool(mp[mp.Set.str.startswith("cutoff")].corrected_t_p.min() >= 0.30), True)
ex = J("classical_paper_extras.json")
chk("Sect. 3.3", "depression per-fold winners", ex["winners_corpus_dep"], {"LR": 10, "MLP": 9, "RF": 4, "SVM": 2})
chk("Sect. 3.3", "PTSD per-fold winners", ex["winners_corpus_ptsd"], {"RF": 10, "SVM": 7, "LR": 5, "MLP": 3})

# ---- Table 5 timing (hardware-dependent, INFO only)
tp = os.path.join(R, "classical_timing_table.csv")
if os.path.exists(tp):
    tt = pd.read_csv(tp).set_index(["Target", "Model"])
    TT = {("Depression", "LR"): (1.2, 0.18), ("Depression", "RF"): (83.1, 8.94), ("Depression", "SVM"): (1.7, 0.73), ("Depression", "MLP"): (149.9, 19.81),
          ("PTSD", "LR"): (1.1, 0.13), ("PTSD", "RF"): (72.1, 7.48), ("PTSD", "SVM"): (1.0, 0.63), ("PTSD", "MLP"): (354.5, 30.32)}
    for k, (fit, srch) in TT.items():
        chk("Table 5", f"{k[0]} {k[1]} final fit ms (paper {fit})", tt.loc[k].final_fit_ms, fit, info=True)
        chk("Table 5", f"{k[0]} {k[1]} search s (paper {srch})", tt.loc[k].search_100_fits_s, srch, info=True)
    chk("Table 5", "selected features depression / PTSD", [int(tt.loc[("Depression", "LR")].features), int(tt.loc[("PTSD", "LR")].features)], [23, 16])

n_fail = sum(r[4] == "FAIL" for r in rows); n_pass = sum(r[4] == "PASS" for r in rows)
lines = ["# Verification of the revised paper against this rerun", "",
         f"Results directory: `{R}`. **{n_pass} PASS, {n_fail} FAIL**, {sum(r[4] == 'INFO' for r in rows)} INFO (timing; hardware-dependent).", "",
         "| Location in paper | Quantity | Rerun | Paper | Status |", "|---|---|---|---|---|"]
lines += [f"| {a} | {b} | {round(c, 4) if isinstance(c, float) else c} | {d_} | {e} |" for a, b, c, d_, e in rows]
open(os.path.join(R, "classical_verification_report.md"), "w").write("\n".join(lines) + "\n")
for r in rows:
    if r[4] == "FAIL": print("FAIL", r)
print(f"{n_pass} PASS, {n_fail} FAIL -> {R}/classical_verification_report.md")
sys.exit(1 if n_fail else 0)
