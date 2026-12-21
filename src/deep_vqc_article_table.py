"""LaTeX table of the pre-registered deep-circuit / optimizer follow-up (DASS-42), written from the result files.
Usage: python src/deep_vqc_article_table.py [results_dir] [out.tex]
  results_dir  folder with deep_tasks/ (a rerun; also writes table_values.csv next to the aggregate files), or reference_results/deep_followup_dass
              (reads its table_values.csv; default)
Mean over the 25 outer folds of 5x5 repeated CV of F1, AUC and balanced accuracy (BAcc) for every model and for VQC-T
retrained with each optimizer."""
import glob, json, os, sys
import numpy as np, pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join("reference_results", "deep_followup_dass")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join("paper", "article", "tab5.tex")
DS = [("dass_dep", "Depression (DASS-42)"), ("dass_anx", "Anxiety (DASS-42)")]

def bacc(y, p): y, p = np.asarray(y), np.asarray(p); return (p[y == 1].mean() + 1 - p[y == 0].mean()) / 2

def from_tasks(d):
    rows = {}
    for f in glob.glob(os.path.join(d, "deep_tasks", "*.json")):
        r = json.load(open(f))
        if r["fold"] == "H" or not r["ds"].startswith("dass"): continue
        lab = dict(DS)[r["ds"]]
        for m, v in r["models"].items(): rows.setdefault((lab, m), []).append((v["F1"], v["AUC"], bacc(r["y"], v["pred"])))
        for o, v in r["optimizers"].items():
            if o != "Adam": rows.setdefault((lab, f"VQC-T/{o}"), []).append((v["F1"], v["AUC"], bacc(r["y"], v["pred"])))
    return {k: np.mean(v, 0) for k, v in rows.items() if len(v) == 25}

def from_csv(d):
    t = pd.read_csv(os.path.join(d, "table_values.csv")); return {(r.dataset, r.model): np.array([r.F1, r.AUC, r.BAcc]) for _, r in t.iterrows()}

if os.path.isdir(os.path.join(SRC, "deep_tasks")):
    V = from_tasks(SRC); AGG = os.path.join(SRC, "deep") if os.path.isdir(os.path.join(SRC, "deep")) else SRC   # next to the aggregate files
    pd.DataFrame([dict(dataset=k[0], model=k[1], F1=v[0], AUC=v[1], BAcc=v[2]) for k, v in sorted(V.items())]).to_csv(
        os.path.join(AGG, "table_values.csv"), index=False)
else: V = from_csv(SRC)
ROWS = [("LR", "LR", "C"), ("SVM-RBF", "SVM-RBF", "C"), ("MLP", "MLP", "C"), ("QSVC-DEEP", "QSVC-DEEP", "Q"), ("VQC-T", "VQC-T (Adam)", "Q"),
        ("VQC-T/SGD-M", "\\quad SGD with momentum", "Q"), ("VQC-T/L-BFGS-B", "\\quad L-BFGS-B", "Q"), ("VQC-T/COBYLA", "\\quad COBYLA", "Q"), ("VQC-T/SPSA", "\\quad SPSA", "Q")]
f3 = lambda x: "--" if not np.isfinite(x) else f"{x:.3f}"[1:] if x < 1 else f"{x:.3f}"
L = ["\\begin{table}[t]",
     "\\caption{Pre-registered follow-up on DASS-42 ($n=400$, $5\\times5$ repeated CV): mean F1, AUC and balanced accuracy (BAcc) of the tuned "
     "classical models, the deep ZZ-kernel SVM (QSVC-DEEP), the tuned deep VQC (VQC-T, trained with Adam) and the selected VQC-T architecture "
     "retrained with four other optimizers. Inputs, folds and inner-CV tuning were identical for all models}\\label{tab:deep}",
     "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llcccccc}", "\\toprule",
     " & & \\multicolumn{3}{c}{Depression} & \\multicolumn{3}{c}{Anxiety} \\\\", "\\cmidrule{3-5}\\cmidrule{6-8}",
     "Model & Type$^{a}$ & F1 & AUC & BAcc & F1 & AUC & BAcc \\\\", "\\midrule"]
for i, (k, name, t) in enumerate(ROWS):
    if i == 3: L.append("\\midrule")
    cells = []
    for _, lab in DS: cells += [f3(x) for x in V[(lab, k)]]
    L.append(f"{name} & {t} & " + " & ".join(cells) + " \\\\")
L += ["\\botrule", "\\end{tabular*}",
      "\\footnotetext{$^{a}$ C: classical; Q: quantum. Of the 24 pre-registered quantum-versus-classical comparisons (two quantum models $\\times$ three "
      "classical models $\\times$ two targets $\\times$ F1 and AUC), none favoured the quantum model; all 12 VQC-T comparisons were significantly "
      "unfavourable (Holm-adjusted $p\\le.007$). No optimizer differed significantly from Adam (all Holm-adjusted $p\\ge.091$).}", "\\end{table}"]
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True); open(OUT, "w").write("\n".join(L) + "\n"); print("written", OUT)
