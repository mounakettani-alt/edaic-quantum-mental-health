"""Claim registry for the DASS-42 learning-curve section (part_qdl_lc.tex) and the abstract/discussion sentences that cite it.
Each check recomputes a value from the stored results, formats it as printed, and requires the exact text in the manuscript.
Usage: python src/verify_learning_curve_claims.py [paper_dir] [results_dir]  -> <results_dir>/lc_claims_report.md ; exit 1 on any FAIL"""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
PD = sys.argv[1] if len(sys.argv) > 1 else "paper/analysis"; R = sys.argv[2] if len(sys.argv) > 2 else "results_edaic"
_need = [os.path.join(PD, f) for f in ("part_qdl_lc.tex", "part_abstract.tex", "part_discussion.tex")]
if not all(os.path.exists(f) for f in _need):
    print(f"Manuscript prose (part_*.tex) not found in {PD}: the manuscript source is not distributed with this repository. "
          "Skipping the text-matching claim check; numeric values are verified by src/verify_quantum_results.py."); sys.exit(0)
L = os.path.join(R, "qdl_lc"); J = json.load(open(os.path.join(L, "lc_summary.json")))
S = pd.read_csv(os.path.join(L, "lc_summary.csv")); TS = pd.read_csv(os.path.join(L, "lc_time_slopes.csv")); TC = pd.read_csv(os.path.join(L, "lc_tuned_check.csv"))
TEX = {f: open(os.path.join(PD, f)).read() for f in ("part_qdl_lc.tex", "part_abstract.tex", "part_discussion.tex")}
rows = []
def d3(x): return f"{x:.3f}".lstrip("0").replace("-0.", "-.")
def sg(x): return ("$+" if x >= 0 else "$-") + d3(abs(x)) + "$"
def chk(desc, printed, f="part_qdl_lc.tex"):
    rows.append((desc, printed, "PASS" if printed in TEX[f] else "FAIL", f))
def S_(t, n, m, k): return float(S[(S.target == t) & (S.n_num == n) & (S.model == m)][k].iloc[0])
Q = ["QNN-RU", "QCNN", "HYB-DQC", "HYB-KER", "QSVC-ZZ", "QSVC-Z"]
def best(t, n, fam, k="AUC_mean"):
    g = S[(S.target == t) & (S.n_num == n)]; g = g[g.model.isin(Q)] if fam == "q" else g[~g.model.isin(Q)]; return g[k].max()
# design
chk("number of LC tasks", f"Ninety learning-curve tasks gave {J['total_comparisons']} comparisons") if J["n_tasks"] == 90 else rows.append(("n_tasks", J["n_tasks"], "FAIL", ""))
sys.path.insert(0, os.path.dirname(__file__))
import dass_data as DS
prev = {t: [DS.dataset(t if n == 400 else f"{t}@{n}")[1].mean() for n in (400, 1000, 2000, 5000, "full")] for t in ("dass_dep", "dass_anx")}
chk("prevalence range", f"between {d3(min(prev['dass_dep']))} and {d3(max(prev['dass_dep']))} (depression) and {d3(min(prev['dass_anx']))} and {d3(max(prev['dass_anx']))} (anxiety)")
chk("full-pool size and ratio to 400", "$n=21{,}881$"); chk("factor 55", "by a factor of 55") if round(21881 / 400) == 55 else None
# learning-curve results
for t, a, b in (("dass_dep", "depression", None), ("dass_anx", "anxiety", None)):
    pass
chk("dep best AUC 400->2000", f"depression {d3(best('dass_dep',400,'q'))} $\\to$ {d3(best('dass_dep',2000,'q'))} quantum/hybrid and {d3(best('dass_dep',400,'c'))} $\\to$ {d3(best('dass_dep',2000,'c'))} classical")
chk("anx best AUC 400->2000", f"anxiety {d3(best('dass_anx',400,'q'))} $\\to$ {d3(best('dass_anx',2000,'q'))} quantum/hybrid and {d3(best('dass_anx',400,'c'))} $\\to$ {d3(best('dass_anx',2000,'c'))} classical")
mx = max(max(abs(c["gap_F1"]), abs(c["gap_AUC"]), abs(c["gap_BAcc"])) for c in J["per_n"])
chk("max quantum-classical gap", f"at most {d3(mx)} in AUC, F1 and balanced accuracy")
chk("full pool HYB-DQC vs MLP-full AUC", f"(HYB-DQC) reached AUC {d3(S_('dass_dep',21881,'HYB-DQC','AUC_mean'))} / {d3(S_('dass_anx',21881,'HYB-DQC','AUC_mean'))} (depression / anxiety), against {d3(S_('dass_dep',21881,'MLP-full','AUC_mean'))} / {d3(S_('dass_anx',21881,'MLP-full','AUC_mean'))}")
chk("best quantum at full pool is HYB-DQC", "best quantum or hybrid model (HYB-DQC)") if all(S[(S.target == t) & (S.n_num == 21881) & S.model.isin(Q)].sort_values("AUC_mean").model.iloc[-1] == "HYB-DQC" for t in ("dass_dep", "dass_anx")) else rows.append(("best q full", "", "FAIL", ""))
sig = pd.DataFrame(J["significant"]); pos, neg = sig[sig.mean_diff > 0], sig[sig.mean_diff < 0]
chk("6 better / 7 worse", f"{len(pos)} were Holm-significant in favour of a quantum or hybrid model and {len(neg)} against it")
chk("all significant are AUC", "The favourable ones were AUC differences") if (sig.metric == "AUC").all() else rows.append(("all AUC", "", "FAIL", ""))
chk("favourable range", f"AUC differences of {d3(pos.mean_diff.min())}--{d3(pos.mean_diff.max())}")
chk("4 of 6 vs SVM-RBF", "Four of the six were against SVM-RBF") if (pos.reference == "SVM-RBF").sum() == 4 else rows.append(("4/6", "", "FAIL", ""))
zz = neg[neg.model.isin(["HYB-KER", "QSVC-ZZ"])]; oth = neg[~neg.model.isin(["HYB-KER", "QSVC-ZZ"])]
chk("unfavourable ZZ count/range", f"Six involved a ZZ-kernel model (HYB-KER or QSVC-ZZ) against SVM-RBF or LR at $n=2{{,}}000$ or $5{{,}}000$ ($-{d3(abs(zz.mean_diff).min())}$ to $-{d3(abs(zz.mean_diff).max())}$)") if len(zz) == 6 else rows.append(("zz", len(zz), "FAIL", ""))
chk("seventh unfavourable", f"QNN-RU against the MLP on the full pool for depression ($-{d3(abs(oth.mean_diff.iloc[0]))}$)") if len(oth) == 1 and oth.model.iloc[0] == "QNN-RU" else rows.append(("7th", "", "FAIL", ""))
# tuned check
def tc(t, n, met, q, c): return TC[(TC.target == t) & (TC.n == n) & (TC.metric == met) & (TC.model == q) & (TC.reference == c)].iloc[0]
nt = len(glob.glob(os.path.join(R, "qdl_lc_tuned_tasks", "*.json")))
chk("tuned tasks/comparisons", f"({nt} tasks, {len(TC)} comparisons)")
fav = TC[(TC.tuned_significant) & (TC.tuned_diff > 0)]; chk("3 of 6 remain", "three of the six favourable results remained") if len(fav) == 3 else rows.append(("3 remain", len(fav), "FAIL", ""))
r = tc("dass_dep", 5000, "AUC", "QCNN", "SVM-RBF"); chk("QCNN vs SVM 5000 tuned", f"by $+{d3(r.tuned_diff)}$ at $n=5{{,}}000$ ({r.wins}/{r.losses} folds, Holm $p={d3(r.tuned_p_holm)}$)")
a, b = tc("dass_dep", 21881, "AUC", "QCNN", "SVM-RBF"), tc("dass_dep", 21881, "AUC", "QNN-RU", "SVM-RBF")
p4 = lambda x: f"{x:.4f}".lstrip("0")
chk("full tuned QCNN/QNN-RU", f"by $+{d3(a.tuned_diff)}$ on the full pool ({a.wins}/{a.losses} folds, Holm $p={p4(a.tuned_p_holm)}$ and ${p4(b.tuned_p_holm)}$)") if d3(a.tuned_diff) == d3(b.tuned_diff) and (b.wins, b.losses) == (a.wins, a.losses) else rows.append(("full tuned", "", "FAIL", ""))
r = tc("dass_anx", 1000, "AUC", "HYB-DQC", "MLP-full"); chk("HYB-DQC vs MLP-full tuned", f"HYB-DQC against MLP-full ({sg(r.tuned_diff)}, Holm $p={r.tuned_p_holm:.2f}$)".replace("0.", "."))
r = tc("dass_dep", 5000, "AUC", "QSVC-Z", "SVM-RBF"); chk("QSVC-Z vs SVM tuned", f"QSVC-Z against SVM-RBF ({sg(r.tuned_diff)}, $p={d3(r.tuned_p_holm)}$)")
r = tc("dass_dep", 21881, "AUC", "HYB-DQC", "CL-TWIN"); chk("HYB-DQC vs CL-TWIN reversal", f"significant deficit ({sg(r.tuned_diff)}, $p={d3(r.tuned_p_holm)}$)") if r.tuned_significant and r.tuned_diff < 0 else rows.append(("reversal", "", "FAIL", ""))
pc5, pcf = [], []
for f in glob.glob(os.path.join(R, "qdl_lc_tuned_tasks", "lct__dass_dep@5000__*.json")): pc5.append(json.load(open(f))["models"]["SVM-RBF"]["params"] == {"C": 0.1, "gamma": 1.0})
for f in glob.glob(os.path.join(R, "qdl_lc_tuned_tasks", "lct__dass_dep@full__*.json")): pcf.append(json.load(open(f))["models"]["SVM-RBF"]["params"] == {"C": 0.1, "gamma": 1.0})
chk("SVM-RBF selected setting", f"in {sum(pc5)} of {len(pc5)} folds at $n=5{{,}}000$ and in {sum(pcf)} of {len(pcf)} on the full pool")
r = tc("dass_dep", 5000, "F1", "QCNN", "SVM-RBF"); f5 = {m: tc("dass_dep", 5000, "F1", m, "LR").tuned_q for m in ("QCNN", "QSVC-Z")}
f5.update(LR=tc("dass_dep", 5000, "F1", "QCNN", "LR").tuned_c, MLP=tc("dass_dep", 5000, "F1", "QCNN", "MLP").tuned_c, SVM=r.tuned_c)
chk("tuned F1 5000", f"{d3(r.tuned_c)} vs {d3(r.tuned_q)} for QCNN at $n=5{{,}}000$, the highest of the five re-tuned models") if max(f5, key=f5.get) == "SVM" else rows.append(("F1 highest", "", "FAIL", ""))
a, b = tc("dass_dep", 21881, "F1", "QCNN", "SVM-RBF"), tc("dass_dep", 21881, "F1", "QNN-RU", "SVM-RBF"); chk("tuned F1 full", f"{d3(a.tuned_c)} vs {d3(a.tuned_q)} / {d3(b.tuned_q)} for QCNN / QNN-RU on the full pool")
ns = all(not tc("dass_dep", 5000, m, "QCNN", c).tuned_significant for m in ("F1", "AUC", "BAcc") for c in ("LR", "MLP")); chk("QCNN vs LR/MLP n.s.", "QCNN showed no significant difference on any metric") if ns else rows.append(("QCNN LR/MLP", "", "FAIL", ""))
a, b, c = tc("dass_dep", 5000, "BAcc", "QCNN", "SVM-RBF"), tc("dass_dep", 21881, "BAcc", "QCNN", "SVM-RBF"), tc("dass_dep", 21881, "BAcc", "QNN-RU", "SVM-RBF")
chk("BAcc vs SVM", f"({sg(a.tuned_diff)} at $n=5{{,}}000$; {sg(b.tuned_diff)} for both QCNN and QNN-RU on the full pool)") if d3(b.tuned_diff) == d3(c.tuned_diff) and not (a.tuned_significant or b.tuned_significant or c.tuned_significant) else rows.append(("bacc", "", "FAIL", ""))
au = {m: tc("dass_dep", 5000, "AUC", "QCNN", m) for m in ("LR", "MLP")}
chk("tuned AUC equal at 5000", f"QCNN {d3(au['LR'].tuned_q)}, LR {d3(au['LR'].tuned_c)}, MLP {d3(au['MLP'].tuned_c)}")
chk("full AUC equal", f"QCNN and QNN-RU {d3(S_('dass_dep',21881,'QCNN','AUC_mean'))}, LR {d3(S_('dass_dep',21881,'LR','AUC_mean'))}, MLP-full {d3(S_('dass_dep',21881,'MLP-full','AUC_mean'))}") if d3(S_('dass_dep',21881,'QCNN','AUC_mean')) == d3(S_('dass_dep',21881,'QNN-RU','AUC_mean')) else rows.append(("full AUC", "", "FAIL", ""))
# cost
sl = TS[TS.model.isin(["QNN-RU", "QCNN", "HYB-DQC"])].loglog_slope; sk = TS[TS.model.isin(["HYB-KER", "QSVC-ZZ", "QSVC-Z"])].loglog_slope
chk("slopes NN", f"were {sl.min():.2f}--{sl.max():.2f} for QNN-RU, QCNN and HYB-DQC, and {sk.min():.2f}--{sk.max():.2f} for the exact kernel models".replace("0.", "0."))
q5 = S[(S.n_num == 5000) & S.model.isin(Q)].time_mean_s; c5 = S[(S.n_num == 5000) & ~S.model.isin(Q)].time_mean_s
chk("fit time 5000", f"was {q5.min():.0f}--{q5.max():.0f}~s per fold (QSVC-Z fastest)") if S[(S.n_num == 5000) & S.model.isin(Q)].sort_values("time_mean_s").model.iloc[0] == "QSVC-Z" else rows.append(("fast", "", "FAIL", ""))
chk("classical <1 s at 5000", "against $<1$~s for every classical model") if c5.max() < 1 else rows.append(("<1s", c5.max(), "FAIL", ""))
qf = S[(S.n_num == 21881) & S.model.isin(["QNN-RU", "QCNN", "HYB-DQC"])].time_mean_s; cf = S[(S.n_num == 21881) & ~S.model.isin(Q)]
chk("fit time full", f"needed {qf.min():.0f}--{qf.max():.0f}~s per fold, against $\\le{cf.time_mean_s.max():.1f}$~s for the slowest classical model ({cf.sort_values('time_mean_s').model.iloc[-1]})")
# Nystrom (only when the 30 tasks are complete)
if "nystrom" in J:
    NS = pd.read_csv(os.path.join(L, "lc_nystrom_summary.csv")); AG = pd.read_csv(os.path.join(L, "lc_nystrom_vs_exact.csv")); NP = pd.read_csv(os.path.join(L, "lc_nystrom_paired.csv"))
    qk = AG[AG.model != "SVM-RBF"]
    chk("NY max |dAUC| vs exact", f"at most {abs(qk.max_abs_dAUC).max():.4f} AUC".replace("0.", ".")); chk("NY agreement", f"{qk.pred_agreement.min() * 100:.1f}\\%")
    chk("NY sig counts", f"{J['nystrom']['n_quantum_better']} of the {J['nystrom']['n_comparisons']} Nystr\\\"{{o}}m comparisons")
    nf = NS[(NS.n == "full") & NS.model.isin(["QSVC-ZZ-NY", "QSVC-Z-NY", "HYB-KER-NY"])]
    chk("NY time full", f"{nf.time_mean_s.min():.0f}--{nf.time_mean_s.max():.0f}~s per fold")
    zz = qk[qk.model.isin(["QSVC-ZZ", "QSVC-Z"])]
    chk("NY ZZ/Z max |dAUC|", f"at most {zz.max_abs_dAUC.max():.4f}".replace("0.", ".") + " and at least " + f"{np.floor(zz.pred_agreement.min() * 1000) / 10:.1f}\\%")
    hk = AG[(AG.model == "HYB-KER") & (AG.target == "dass_anx")].iloc[0]; chk("NY HYB-KER anx mean dAUC", f"mean $+{hk.mean_dAUC:.3f}$".replace("0.", "."))
    nc = len([1 for f in glob.glob(os.path.join(R, "qdl_lc_ny_tasks", "*.json")) for m, v in json.load(open(f))["models"].items() if m == "QSVC-Z-NY" and not v["converged"] and "anx" in f])
    chk("NY non-converged QSVC-Z anx folds", f"in all {nc} QSVC-Z anxiety folds")
    posn = NP[NP.significant & (NP.mean_diff > 0)]; qz = int((posn.model == "QSVC-Z-NY").sum())
    chk("NY favourable from QSVC-Z", f"{['zero','one','two','three','four','five','six','seven','eight'][qz]} of the {['zero','one','two','three','four','five','six','seven','eight'][len(posn)]} came from QSVC-Z")
    f1p, aup = posn[posn.metric == "F1"].mean_diff, posn[posn.metric == "AUC"].mean_diff
    chk("NY favourable F1 range", f"F1 $+{f1p.min():.3f}$ to $+{f1p.max():.3f}$".replace("0.", "."))
    chk("NY favourable AUC range", f"AUC $+{aup.min():.3f}$ to $+{aup.max():.3f}$".replace("0.", "."))
    VA = J["nystrom"]["vs_all_classical"]; NB = pd.read_csv(os.path.join(L, "lc_nystrom_vs_all_classical.csv")); pb = NB[NB.significant & (NB.mean_diff > 0)]
    chk("NY vs-all counts", f"{VA['n_quantum_better']} of {VA['n_comparisons']} comparisons favoured a quantum kernel ({int((pb.model == 'QSVC-Z-NY').sum())} of them QSVC-Z) and {VA['n_quantum_worse']} favoured")
    assert not pb.reference.isin(["LR-full", "MLP-full", "CL-TWIN (re-tuned)"]).any(); chk("NY none vs strongest", "None of the favourable ones was against LR-full, MLP-full or the re-tuned CL-TWIN")
    za = NB[(NB.target == "dass_anx") & (NB.model == "QSVC-ZZ-NY") & (NB.metric == "AUC") & ~NB.reference.str.contains("re-tuned")]
    assert len(za) == 12 and (za.significant & (za.mean_diff < 0)).all(); chk("NY ZZ anx worse than all six", f"(by at least {abs(za.mean_diff).min():.3f})".replace("0.", "."))
    for t_, lab in (("dass_dep", "depression"), ("dass_anx", "anxiety")):
        g_ = NS[(NS.target == t_) & (NS.n == "full") & NS.model.isin(["QSVC-ZZ-NY", "QSVC-Z-NY", "HYB-KER-NY"])]
        chk(f"NY full F1/AUC range {lab}", f"F1 {g_.F1_mean.min():.3f}--{g_.F1_mean.max():.3f} and AUC {g_.AUC_mean.min():.3f}--{g_.AUC_mean.max():.3f} for {lab}".replace("0.", "."))
    rb = NS[(NS.n == "full") & (NS.model == "SVM-RBF-NY")]; chk("NY RBF time full", f"against {rb.time_mean_s.min():.0f}--{rb.time_mean_s.max():.0f}~s for the Nystr")
# abstract
chk("abstract LC counts", f"{len(pos)} of {J['total_comparisons']}", "part_abstract.tex")
pf = (TC.tuned_significant & (TC.tuned_diff > 0)).sum(); chk("abstract tuned", f"{pf} survived", "part_abstract.tex")
with open(os.path.join(R, "lc_claims_report.md"), "w") as fh:
    fh.write("| # | claim | printed text required | file | result |\n|---|---|---|---|---|\n")
    for i, (d, p, s_, f) in enumerate(rows, 1): fh.write(f"| {i} | {d} | `{p}` | {f} | {s_} |\n")
nf_ = sum(r_[2] == "FAIL" for r_ in rows); print(f"LC claims checked: {len(rows)}; PASS {len(rows) - nf_}; FAIL {nf_}")
for r_ in rows:
    if r_[2] == "FAIL": print("  FAIL", r_[0], "->", r_[1])
sys.exit(1 if nf_ else 0)
