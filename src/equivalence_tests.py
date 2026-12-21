"""Equivalence tests (TOST) for the quantum-versus-classical comparisons of the article.

Usage:  python src/equivalence_tests.py [results.json] [out_dir]
  results.json  reference_results/quantum_reference_values.json (default) or the quantum_values.json of a rerun.
  out_dir       default paper/article  (writes equivalence.csv, equivalence_summary.json and tab4.tex)

For each paired comparison d = S(quantum) - S(classical) over the J = 25 outer folds of 5x5 repeated CV, two
one-sided tests (Schuirmann 1987) are run with the Nadeau-Bengio corrected standard error used throughout the
article (nu = J - 1 = 24, n_te/n_tr = 1/4):
    H01: E[d] <= -Delta   and   H02: E[d] >= +Delta,   p_TOST = max(p1, p2).
Equivalence within +/- Delta is declared when the Holm-adjusted p_TOST < .05, Holm being applied within the same
families as the difference tests (benchmark: target x metric; circuit study: target x comparator x metric).
Margins: Delta = 0.05 (primary) and 0.02 (strict). For every comparison the smallest margin at which equivalence
would hold at alpha = .05 (unadjusted) is also reported: |mean| + t_{0.95, nu} * se, i.e. the larger absolute bound
of the 90% confidence interval.
The standard error is taken from the stored interval or SD of the fold differences when present; otherwise it is
recovered exactly from the stored mean difference and two-sided corrected-t p-value: se = |d| / t_{nu}^{-1}(1 - p/2).
"""
import json, os, sys
import numpy as np
from scipy import stats

NU, MARGINS = 24, (0.05, 0.02)
T975, T95 = stats.t.ppf(.975, NU), stats.t.ppf(.95, NU)
CORR = np.sqrt(1 / 25 + 0.25)   # Nadeau-Bengio factor, J = 25, n_te/n_tr = 1/4


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def se_of(d, base, p_key):
    m = d[f"{base}/mean_diff"]
    if f"{base}/ci_lo" in d: return (d[f"{base}/ci_hi"] - d[f"{base}/ci_lo"]) / (2 * T975)
    if f"{base}/sd_diff" in d: return CORR * d[f"{base}/sd_diff"]
    p = d.get(f"{base}/{p_key}")
    if p is None or not np.isfinite(p) or p >= 1 or abs(m) < 1e-15: return np.nan
    return abs(m) / stats.t.ppf(1 - p / 2, NU)


def tost(m, se, delta):
    if not np.isfinite(se) or se <= 0: return np.nan
    return max(stats.t.sf((m + delta) / se, NU), stats.t.cdf((m - delta) / se, NU))


def compute(d):
  """Return the list of comparisons with TOST results (also used by verify_article_claims.py)."""
  rows = []
  # main benchmark: quantum/hybrid vs classical pairs (108 comparisons; quantum-vs-quantum pairs excluded)
  for k in d:
      if k.startswith("qdl_paired/") and k.endswith("/mean_diff"):
          b = k[: -len("/mean_diff")]; _, tgt, pair, met = b.split("/")
          if pair.endswith("_vs_VQC") or pair == "HYB-KER_vs_QSVC-ZZ": continue
          rows.append(dict(study="benchmark", target=tgt, pair=pair, metric=met, family=f"benchmark|{tgt}|{met}",
                           mean=d[k], se=se_of(d, b, "p")))
  # circuit-design study: 10 kernels vs SVM-RBF and LR (80 comparisons)
  for k in d:
      if k.startswith("circ_paired/") and k.endswith("/mean_diff"):
          b = k[: -len("/mean_diff")]; _, tgt, pair, met = b.split("/"); comp = pair.split("_vs_")[1]
          rows.append(dict(study="circuit", target=tgt, pair=pair, metric=met, family=f"circuit|{tgt}|{comp}|{met}",
                           mean=d[k], se=se_of(d, b, "p_corr")))

  for r in rows:
      r["min_margin"] = abs(r["mean"]) + T95 * r["se"] if np.isfinite(r["se"]) else np.nan
      for dl in MARGINS: r[f"p_tost_{dl}"] = tost(r["mean"], r["se"], dl)
  for dl in MARGINS:
      fams = {}
      for i, r in enumerate(rows): fams.setdefault(r["family"], []).append(i)
      for idx in fams.values():
          adj = holm([rows[i][f"p_tost_{dl}"] if np.isfinite(rows[i][f"p_tost_{dl}"]) else 1.0 for i in idx])
          for i, a in zip(idx, adj): rows[i][f"p_tost_holm_{dl}"] = a; rows[i][f"equivalent_{dl}"] = bool(a < .05)
  return rows


def main():
    SRC = sys.argv[1] if len(sys.argv) > 1 else "reference_results/quantum_reference_values.json"
    OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join("paper", "article")
    os.makedirs(OUT, exist_ok=True)
    d = json.load(open(SRC)); rows = compute(d)
    with open(os.path.join(OUT, "equivalence.csv"), "w", encoding="utf-8") as fh:
        cols = ["study", "target", "pair", "metric", "mean", "se", "min_margin"] + [f"{c}_{dl}" for dl in MARGINS for c in ("p_tost", "p_tost_holm", "equivalent")]
        fh.write(",".join(cols) + "\n")
        for r in rows: fh.write(",".join(str(r[c]) for c in cols) + "\n")

    TG = {"benchmark": ["Depression (E-DAIC)", "PTSD (E-DAIC)", "Depression (DASS-42)", "Anxiety (DASS-42)"], "circuit": ["Depression", "PTSD"]}
    LAB = {"Depression (E-DAIC)": "E-DAIC depression", "PTSD (E-DAIC)": "E-DAIC PTSD", "Depression (DASS-42)": "DASS-42 depression",
           "Anxiety (DASS-42)": "DASS-42 anxiety", "Depression": "E-DAIC depression", "PTSD": "E-DAIC PTSD"}
    summ = {}
    for st in ("benchmark", "circuit"):
        for tg in TG[st]:
            for met in ("F1", "AUC"):
                R = [r for r in rows if r["study"] == st and r["target"] == tg and r["metric"] == met]
                summ[f"{st}|{tg}|{met}"] = dict(n=len(R), eq_005=sum(r["equivalent_0.05"] for r in R), eq_002=sum(r["equivalent_0.02"] for r in R),
                                               median_min_margin=float(np.median([r["min_margin"] for r in R])))
    for st in ("benchmark", "circuit"):
        for met in ("F1", "AUC"):
            R = [r for r in rows if r["study"] == st and r["metric"] == met]
            summ[f"{st}|all|{met}"] = dict(n=len(R), eq_005=sum(r["equivalent_0.05"] for r in R), eq_002=sum(r["equivalent_0.02"] for r in R),
                                          median_min_margin=float(np.median([r["min_margin"] for r in R])))
    json.dump(summ, open(os.path.join(OUT, "equivalence_summary.json"), "w"), indent=1)


    def f3(x): return f"{x:.3f}".lstrip("0")


    L = ["\\begin{table}[t]",
         "\\caption{Equivalence tests (TOST, Nadeau--Bengio corrected $t$, Holm-adjusted within the families of the difference tests): number of quantum-versus-classical comparisons shown to be equivalent within $\\pm0.05$ and $\\pm0.02$, and the median smallest margin at which equivalence would hold}",
         "\\label{tab:equiv}", "\\footnotesize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llcccccc}", "\\toprule",
         " & & \\multicolumn{3}{c}{F1} & \\multicolumn{3}{c}{AUC} \\\\", "\\cmidrule{3-5}\\cmidrule{6-8}",
         "Study & Target & $\\pm0.05$ & $\\pm0.02$ & Median margin & $\\pm0.05$ & $\\pm0.02$ & Median margin \\\\", "\\midrule"]
    for st, name in (("benchmark", "Benchmark"), ("circuit", "Circuit study")):
        for j, tg in enumerate(TG[st] + ["all"]):
            cells = []
            for met in ("F1", "AUC"):
                s = summ[f"{st}|{tg}|{met}"]; cells += [f"{s['eq_005']}/{s['n']}", f"{s['eq_002']}/{s['n']}", f3(s["median_min_margin"])]
            L.append(f"{name if j == 0 else ''} & {LAB.get(tg, 'All targets')} & " + " & ".join(cells) + " \\\\")
        L.append("\\midrule" if st == "benchmark" else "\\botrule")
    L += ["\\end{tabular*}", "\\end{table}"]
    open(os.path.join(OUT, "tab4.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"{len(rows)} comparisons -> {OUT}/equivalence.csv, equivalence_summary.json, tab4.tex")
    for k, v in summ.items(): print(k, v)


if __name__ == "__main__":
    main()
