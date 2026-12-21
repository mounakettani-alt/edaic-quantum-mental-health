"""Check the numbers printed in the manuscript against a results file in the reference format.

Usage:  python src/verify_article_claims.py [reference_results/quantum_reference_values.json] [reference_results/data_checks.json]

Every claim is recomputed from the stored values and compared with the value printed in the paper at the
paper's precision. Exit status 1 if any check fails.
"""
import json, os, sys
import numpy as np
from scipy import stats

QE = sys.argv[1] if len(sys.argv) > 1 else "reference_results/quantum_reference_values.json"
DC = sys.argv[2] if len(sys.argv) > 2 else "reference_results/data_checks.json"
d = json.load(open(QE)); dc = json.load(open(DC))
rows, fails = [], 0


def chk(where, what, got, want, dp=3):
    global fails
    ok = (round(float(got), dp) == round(float(want), dp)) if not isinstance(want, (list, tuple)) else (want[0] - 1e-12 <= got <= want[1] + 1e-12)
    fails += (not ok); rows.append((where, what, got, want, "PASS" if ok else "FAIL"))


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj


T4 = ["Depression (E-DAIC)", "PTSD (E-DAIC)", "Depression (DASS-42)", "Anxiety (DASS-42)"]
Q = ["QNN-RU", "QCNN", "HYB-DQC", "HYB-KER", "QSVC-ZZ", "QSVC-Z", "VQC"]
C = ["CL-TWIN", "LR-full", "MLP-full", "LR", "SVM-RBF", "MLP"]

# ---- Sect. 2.1 data
chk("2.1", "N", dc["n"], 275, 0); chk("2.1", "depression positives", dc["depression_positives"], 66, 0)
chk("2.1", "PTSD positives", dc["ptsd_positives"], 87, 0); chk("2.1", "DSM-IV rule kappa", dc["label_ptsd_dsm_iv_rule"]["kappa"], 1.0, 2)
chk("2.1", "DASS filtered n", d["sens/filtered_n"], 21881, 0)
for t, p in [("Depression (DASS-42)", .655), ("Anxiety (DASS-42)", .630)]:
    f = d[f"qdl_cv/{t}/LR/F1_all_positive"]; chk("2.1", f"prevalence {t}", f / (2 - f), p)

# ---- Table 1 and circuit study
T1 = {"angle": (.720, .748), "angle_cx_after": (.720, .748), "reupload_lin": (.723, .758), "z2": (.713, .775),
      "zz_lin2": (.695, .730), "zz_circ2": (.702, .739), "zz_full1": (.698, .757), "zz_full2": (.706, .760),
      "amp3": (.721, .756), "pqk_zz_full2": (.692, .741), "SVM-RBF": (.707, .759), "LR": (.726, .771)}
for c, (a, b) in T1.items():
    chk("Table 1", f"{c} depression F1", d[f"circ_cv/Depression/{c}/F1_mean"], a)
    chk("Table 1", f"{c} PTSD F1", d[f"circ_cv/PTSD/{c}/F1_mean"], b)
adv = [k for k in d if k.startswith("circ_paired") and k.endswith("/advantage")]
chk("3.1", "circuit comparisons", len(adv), 80, 0); chk("3.1", "circuit advantages", sum(int(d[k]) for k in adv), 0, 0)
chk("3.1", "min Holm p", min(d[k] for k in d if k.startswith("circ_paired") and k.endswith("p_holm")), 1.0)
chk("3.1", "identity checks pass", sum(d[k] for k in d if k.startswith("circ_check")), 8, 0)
chk("3.1", "ZZ off-diagonal at b=0.25 (max over 4)", max(d[f"circ_diag/Depression/{c}/b0.25/offdiag_mean"] for c in ["zz_lin2", "zz_circ2", "zz_full1", "zz_full2"]), (0, .11))
chk("3.1", "product kernels off-diagonal at b=0.25 (min)", min(d[f"circ_diag/Depression/{c}/b0.25/offdiag_mean"] for c in ["angle", "z2", "amp3"]), (.72, 1))
chk("3.1", "PTSD ZZ g at b=0.1 (min)", min(d[f"circ_diag/PTSD/{c}/b0.1/g_CQ"] for c in ["zz_lin2", "zz_circ2", "zz_full1", "zz_full2"]), 51, 0)
chk("3.1", "PTSD ZZ g at b=0.1 (max)", max(d[f"circ_diag/PTSD/{c}/b0.1/g_CQ"] for c in ["zz_lin2", "zz_circ2", "zz_full1", "zz_full2"]), 120, 0)
for tk, want in [("Depression", -.006), ("PTSD", -.015)]:
    chk("3.1", f"ZZ full r=2 minus ZFeatureMap {tk}", d[f"circ_contrast/{tk}/zz_full2_vs_z2/F1/mean_diff"], want)
for tk, want in [("Depression", -.014), ("PTSD", -.019)]:
    chk("3.1", f"projected minus fidelity {tk}", d[f"circ_contrast/{tk}/pqk_zz_full2_vs_zz_full2/F1/mean_diff"], want)
ne, zz = ["angle", "z2", "amp3"], ["zz_lin2", "zz_circ2", "zz_full1", "zz_full2"]
gne = [d[f"circ_diag/{t}/{c}/b0.1/g_CQ"] for t in ["Depression", "PTSD"] for c in ne]
chk("3.1", "non-entangling g at b=0.1 (min)", min(gne), 1.0, 1); chk("3.1", "non-entangling g at b=0.1 (max)", max(gne), 3.8, 1)
gzd = [d[f"circ_diag/Depression/{c}/b0.1/g_CQ"] for c in zz]
chk("3.1", "ZZ g depression at b=0.1 (min)", min(gzd), 2.8, 1); chk("3.1", "ZZ g depression at b=0.1 (max)", max(gzd), 13.0, 1)
for tk, a_, b_ in [("Depression", .700, .718), ("PTSD", .746, .760)]:
    chk("3.1", f"mean F1 entangling ZZ {tk}", np.mean([d[f"circ_cv/{tk}/{c}/F1_mean"] for c in zz]), a_)
    chk("3.1", f"mean F1 non-entangling {tk}", np.mean([d[f"circ_cv/{tk}/{c}/F1_mean"] for c in ne]), b_)
chk("3.1", "CNOT after data: identical CV F1", int(all(d[f"circ_cv/{tk}/angle/{m}"] == d[f"circ_cv/{tk}/angle_cx_after/{m}"] for tk in ["Depression", "PTSD"] for m in ["F1_mean", "F1_sd"])), 1, 0)
chk("3.1", "CNOT after data: AUC equal to 3 decimals", int(all(round(d[f"circ_cv/{tk}/angle/AUC_mean"], 3) == round(d[f"circ_cv/{tk}/angle_cx_after/AUC_mean"], 3) for tk in ["Depression", "PTSD"])), 1, 0)
chk("4.2", "ZZ off-diagonal k=6 b=0.1", d["kernel/Depression/k6/ZZ/b0.1/mean"], .222); chk("4.2", "ZZ off-diagonal k=6 b=1", d["kernel/Depression/k6/ZZ/b1.0/mean"], .020)
chk("3.1", "held-out ZZ circular PTSD F1", d["circ_heldout/PTSD/zz_circ2/F1"], .889)
chk("3.1", "held-out LR PTSD F1", d["circ_heldout/PTSD/LR/F1"], .857)
tc = stats.t.ppf(.975, 24); hw = []
for k, v in d.items():
    if k.startswith("circ_paired") and k.endswith("/F1/p_corr") and 0 < v < 1:
        md = d[k.replace("p_corr", "mean_diff")]
        if abs(md) > 1e-12: hw.append(tc * abs(md) / stats.t.ppf(1 - v / 2, 24))
chk("Limitations", "CI half-width min", min(hw), .033); chk("Limitations", "CI half-width max", max(hw), .109)

# ---- Table 2 and benchmark
T2 = {"QNN-RU": [.721, .923, .776, .918, .839, .882, .837, .886], "QCNN": [.728, .927, .776, .925, .835, .889, .841, .898],
      "HYB-DQC": [.712, .909, .794, .928, .832, .874, .835, .886], "HYB-KER": [.713, .917, .738, .912, .857, .880, .841, .878],
      "QSVC-ZZ": [.706, .888, .760, .905, .835, .852, .825, .858], "QSVC-Z": [.713, .918, .775, .916, .843, .885, .842, .894],
      "VQC": [.426, .627, .475, .632, None, None, None, None], "CL-TWIN": [.698, .922, .757, .907, .827, .879, .848, .898],
      "LR-full": [.714, .925, .774, .913, .829, .879, .841, .905], "MLP-full": [.709, .912, .760, .912, .835, .868, .841, .898],
      "LR": [.726, .929, .771, .919, .838, .893, .845, .897], "SVM-RBF": [.707, .920, .759, .919, .852, .875, .839, .890],
      "MLP": [.727, .927, .780, .917, .840, .892, .839, .894]}
for m, vals in T2.items():
    for i, t in enumerate(T4):
        for j, met in enumerate(["F1_mean", "AUC_mean"]):
            if vals[2 * i + j] is not None: chk("Table 2", f"{m} {t} {met}", d[f"qdl_cv/{t}/{m}/{met}"], vals[2 * i + j])
for t, want in zip(T4, [.387, .481, .792, .773]): chk("Table 2", f"all-positive F1 {t}", d[f"qdl_cv/{t}/LR/F1_all_positive"], want)
sig = [k for k in d if k.startswith("qdl_paired") and k.endswith("/significant")]
qc = [k for k in sig if "_vs_VQC" not in k and "HYB-KER_vs_QSVC-ZZ" not in k]
chk("3.2", "quantum-vs-classical comparisons", len(qc), 108, 0)
chk("3.2", "favourable significant", sum(1 for k in qc if d[k] and d[k.replace("significant", "mean_diff")] > 0), 0, 0)
gaps = [max(d[f"qdl_cv/{t}/{m}/F1_mean"] for m in Q if f"qdl_cv/{t}/{m}/F1_mean" in d) - max(d[f"qdl_cv/{t}/{m}/F1_mean"] for m in C) for t in T4]
chk("3.2", "max |best Q - best C| F1", max(abs(g) for g in gaps), .013)
for t, want in [("PTSD (E-DAIC)", .036)]:
    chk("3.2", f"HYB-DQC - CL-TWIN {t}", d[f"qdl_cv/{t}/HYB-DQC/F1_mean"] - d[f"qdl_cv/{t}/CL-TWIN/F1_mean"], want)
# ---- Table 3 (qubit count)
T3 = {4: {"Depression": [.692, .710, .727, .716], "PTSD": [.764, .768, .772, .753]}, 6: {"Depression": [.706, .707, .726, .727], "PTSD": [.760, .759, .771, .780]},
      8: {"Depression": [.639, .703, .725, .714], "PTSD": [.735, .750, .775, .758]}}
for k, tv in T3.items():
    chk("Table 3", f"ZZ off-diagonal b=0.1 k={k}", d[f"kernel/Depression/k{k}/ZZ/b0.1/mean"], {4: .514, 6: .222, 8: .097}[k])
    for tk, vals in tv.items():
        for m, v in zip(["QSVC-ZZ", "SVM-RBF", "LR", "MLP"], vals): chk("Table 3", f"{tk} k={k} {m}", d[f"cv/{tk}/k{k}/{m}/F1_mean"], v)
pk = [k for k in d if k.startswith("paired/") and "QSVC-ZZ_vs_" in k and "QSVC-Z/" not in k and k.endswith("p_holm") and "_vs_QSVC-Z/" not in k]
chk("Table 3", "QSVC-ZZ vs classical comparisons", len(pk), 36, 0)
chk("Table 3", "min Holm p (k = 4, 8)", min(d[k] for k in pk if "/k6/" not in k), .749)
# ---- sensitivity sample
chk("3.2", "balanced profiles kept", d["sens/profiles_kept"], 79, 0); chk("3.2", "profiles observed", d["sens/profiles_observed"], 124, 0)
chk("3.2", "balanced pool", d["sens/balanced_pool_n"], 3950, 0); chk("3.2", "sensitivity comparisons", d["sens/n_paired_quantum_vs_classical"], 52, 0)
chk("3.2", "sensitivity favourable", d["sens/n_holm_sig_quantum_better"], 0, 0)
chk("3.2", "ZZ specificity (depression)", d["sens_cv/dassbal_dep/QSVC-ZZ/spec"], .18, 2); chk("3.2", "LR specificity", d["sens_cv/dassbal_dep/LR/spec"], .63, 2)
chk("3.2", "ZZ AUC (depression)", d["sens_cv/dassbal_dep/QSVC-ZZ/AUC_mean"], .556)
fam = {}
for k, v in d.items():
    if k.startswith("sens_paired") and k.endswith("/p"):
        _, t, pair, met, _ = k.split("/"); fam.setdefault((t, met), []).append((k, v))
adj = {k: a for l in fam.values() for (k, _), a in zip(l, holm([v for _, v in l]))}
chk("3.2", "Holm p ZZ vs LR AUC (anxiety)", adj["sens_paired/dassbal_anx/QSVC-ZZ_vs_LR/AUC/p"], .012)
chk("3.2", "Holm p ZZ vs SVM-RBF AUC (anxiety)", adj["sens_paired/dassbal_anx/QSVC-ZZ_vs_SVM-RBF/AUC/p"], .042)
# ---- learning curve and Nystrom
chk("3.3", "learning-curve comparisons", d["lc/total_comparisons"], 414, 0)
chk("3.3", "favourable", d["lc/total_quantum_better"], 6, 0); chk("3.3", "unfavourable", d["lc/total_quantum_worse"], 7, 0)
tuned = [k for k in d if k.startswith("lc_tuned") and k.endswith("tuned_significant") and d[k]]
pos = [d[k.replace("tuned_significant", "tuned_diff")] for k in tuned if d[k.replace("tuned_significant", "tuned_diff")] > 0]
chk("3.3", "favourable after re-tuning", len(pos), 3, 0); chk("3.3", "smallest re-tuned gain", min(pos), .012); chk("3.3", "largest re-tuned gain", max(pos), .015)
chk("3.3", "reversed after re-tuning", d["lc_tuned/dass_dep/21881/HYB-DQC_vs_CL-TWIN/AUC/tuned_diff"], -.002)
chk("3.3", "reversed Holm p", d["lc_tuned/dass_dep/21881/HYB-DQC_vs_CL-TWIN/AUC/tuned_p_holm"], .018)
chk("3.3", "Nystrom HYB-KER max mean |dAUC|", max(abs(d[f"lc_ny_vs_exact/{t}/HYB-KER/mean_dAUC"]) for t in ["dass_dep", "dass_anx"]), .0043, 4)
chk("3.3", "Nystrom QSVC agreement (min)", min(d[f"lc_ny_vs_exact/{t}/{m}/pred_agreement"] for t in ["dass_dep", "dass_anx"] for m in ["QSVC-ZZ", "QSVC-Z"]), (.997, 1))
chk("3.3", "Nystrom HYB-KER agreement (min)", min(d[f"lc_ny_vs_exact/{t}/HYB-KER/pred_agreement"] for t in ["dass_dep", "dass_anx"]), .969)
P = [k for k in d if k.startswith("lc_ny_paired") and k.endswith("/significant")]
chk("3.3", "matched Nystrom family size", len(P), 72, 0)
chk("3.3", "matched favourable", sum(1 for k in P if d[k] and d[k.replace("significant", "mean_diff")] > 0), 8, 0)
chk("3.3", "matched unfavourable", sum(1 for k in P if d[k] and d[k.replace("significant", "mean_diff")] < 0), 12, 0)
for t, lo, hi, mlp in [("dass_dep", .845, .850, .858), ("dass_anx", .861, .866, .869)]:
    v = [d[f"lc_ny/{t}/full/{m}/F1_mean"] for m in ["QSVC-ZZ-NY", "QSVC-Z-NY", "HYB-KER-NY"]]
    chk("3.3", f"full-pool Nystrom F1 min {t}", min(v), lo); chk("3.3", f"full-pool Nystrom F1 max {t}", max(v), hi)
    chk("3.3", f"MLP-full full pool {t}", d[f"lc_cv/{t}/full/MLP-full/F1_mean"], mlp)
ny = [d[f"lc_ny/{t}/full/{m}/time_mean_s"] for t in ["dass_dep", "dass_anx"] for m in ["QSVC-ZZ-NY", "QSVC-Z-NY", "HYB-KER-NY"]]
chk("3.3", "Nystrom quantum fit time min (s)", min(ny), 109, 0); chk("3.3", "Nystrom quantum fit time max (s)", max(ny), 377, 0)
qn = [d[f"lc_cv/{t}/full/{m}/time_mean_s"] for t in ["dass_dep", "dass_anx"] for m in ["QNN-RU", "QCNN", "HYB-DQC"]]
chk("3.3", "QNN fit time min (s)", min(qn), 154, 0); chk("3.3", "QNN fit time max (s)", max(qn), 267, 0)
# best quantum/hybrid vs best classical model at every learning-curve size ("within .007", Sect. 3.3 and 4.4)
LQ = ["QNN-RU", "QCNN", "HYB-DQC", "HYB-KER", "QSVC-ZZ", "QSVC-Z"]; LC = ["CL-TWIN", "LR", "LR-full", "MLP", "MLP-full", "SVM-RBF"]
def _best(t, n, ms, met): return max(d[k] for k in (f"lc_cv/{t}/{n}/{m}/{met}_mean" for m in ms) if k in d)
gap = max(abs(_best(t, n, LQ, met) - _best(t, n, LC, met)) for t in ["dass_dep", "dass_anx"]
          for n in ["400", "1000", "2000", "5000", "full"] for met in ["F1", "AUC", "BAcc"])
chk("3.3", "largest |best Q/H - best classical| over sizes (F1, AUC, BAcc)", gap, .007)

# ---- shots and cost at n <= 400
chk("4.3", "held-out ZZ depression F1 exact", d["heldout/Depression/k6/QSVC-ZZ/F1"], .733)
chk("4.3", "F1 at 128 shots", d["shots/Depression/128/F1_mean"], .675)
ft = [v for k, v in d.items() if k.startswith("qdl_cv") and k.endswith("/fit_s") and k.split("/")[2] in Q]
chk("4.3", "quantum fit time min at n<=400 (s)", min(ft), 1, 0); chk("4.3", "quantum fit time max at n<=400 (s)", max(ft), 93, 0)

# ---- equivalence tests (Sect. 2.5 and 3.4, Table 4)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import equivalence_tests as EQ
ER = EQ.compute(d)
def eqn(study, dass, met, dl):
    return sum(r[f"equivalent_{dl}"] for r in ER if r["study"] == study and ("DASS" in r["target"]) == dass and r["metric"] == met)
chk("3.4", "DASS-42 F1 equivalent (0.05)", eqn("benchmark", True, "F1", 0.05), 24, 0)
chk("3.4", "DASS-42 AUC equivalent (0.05)", eqn("benchmark", True, "AUC", 0.05), 18, 0)
chk("3.4", "E-DAIC benchmark F1 equivalent (0.05)", eqn("benchmark", False, "F1", 0.05), 0, 0)
chk("3.4", "E-DAIC benchmark AUC equivalent (0.05)", eqn("benchmark", False, "AUC", 0.05), 17, 0)
chk("3.4", "circuit F1 equivalent (0.05)", eqn("circuit", False, "F1", 0.05), 0, 0)
chk("3.4", "circuit AUC equivalent (0.05)", eqn("circuit", False, "AUC", 0.05), 19, 0)
chk("3.4", "F1 equivalent (0.02), all", sum(r["equivalent_0.02"] for r in ER if r["metric"] == "F1"), 0, 0)
chk("3.4", "AUC equivalent (0.02), all", sum(r["equivalent_0.02"] for r in ER if r["metric"] == "AUC"), 2, 0)
med = [float(np.median([r["min_margin"] for r in ER if r["study"] == st and r["target"] == tg and r["metric"] == "F1"]))
       for st, tgs in (("benchmark", ["Depression (E-DAIC)", "PTSD (E-DAIC)"]), ("circuit", ["Depression", "PTSD"])) for tg in tgs]
chk("3.4", "E-DAIC median smallest F1 margin (min)", min(med), .057); chk("3.4", "E-DAIC median smallest F1 margin (max)", max(med), .069)
exc = {r["pair"]: r["min_margin"] for r in ER if r["study"] == "benchmark" and r["target"] == "Anxiety (DASS-42)" and r["metric"] == "F1" and not r["equivalent_0.05"]}
chk("3.4", "exception ZZ vs SVM-RBF margin", exc.get("QSVC-ZZ_vs_SVM-RBF", np.nan), .048); chk("3.4", "exception ZZ vs LR margin", exc.get("QSVC-ZZ_vs_LR", np.nan), .052)
chk("3.4", "number of non-equivalent DASS-42 F1 comparisons", len(exc) + sum(1 for r in ER if r["study"] == "benchmark" and r["target"] == "Depression (DASS-42)" and r["metric"] == "F1" and not r["equivalent_0.05"]), 2, 0)
spread = max(max(d[f"qdl_cv/{t}/{m}/F1_mean"] for m in C) - min(d[f"qdl_cv/{t}/{m}/F1_mean"] for m in C) for t in T4)
chk("2.5", "largest classical F1 spread", spread, .029); chk("2.5", "margin / spread", 0.05 / spread, 1.7, 1)

NOT_STORED = []
REPORT = os.path.join(os.path.dirname(os.path.abspath(QE)), "article_claims_report.md")
with open(REPORT, "w") as fh:
    fh.write(f"# Manuscript claims vs {QE}\n\n{len(rows) - fails} PASS, {fails} FAIL\n\n| Section | Claim | Recomputed | Paper | |\n|---|---|---|---|---|\n")
    for r in rows: fh.write(f"| {r[0]} | {r[1]} | {r[2] if isinstance(r[2], int) else round(float(r[2]), 4)} | {r[3]} | {r[4]} |\n")
    fh.write("\nEvery number printed in the manuscript is recomputed above from the reference file.\n")
print(f"{len(rows) - fails} PASS, {fails} FAIL -> {REPORT}")
for r in rows:
    if r[4] == "FAIL": print("FAIL", r)
sys.exit(1 if fails else 0)
