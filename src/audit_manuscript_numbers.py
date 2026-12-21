"""Traceability screen: every decimal number written in the manuscript prose must equal (at its printed precision) a value
stored in the aggregated result files of its section. Generated tables (tab_*.tex) are checked separately by regeneration.
A number that matches nothing is UNTRACED and must be justified by hand (design constant, literature value, derived quantity)
or corrected. Usage: python src/audit_manuscript_numbers.py [paper_dir] [results_dir] -> <results_dir>/manuscript_trace.csv"""
import csv, glob, json, os, re, sys
import numpy as np
PD = sys.argv[1] if len(sys.argv) > 1 else "paper/analysis"; R = sys.argv[2] if len(sys.argv) > 2 else "results_edaic"
if not glob.glob(os.path.join(PD, "part_*.tex")):
    print(f"Manuscript prose (part_*.tex) not found in {PD}: the manuscript source is not distributed with this repository. "
          "Skipping the traceability screen."); sys.exit(0)
SECTION = {"part_results.tex": [""], "part_data.tex": [""], "part_pipes.tex": [""], "part_eval.tex": [""], "part_timing.tex": ["", "timing", "qdl_lc"],
           "part_qresults.tex": ["quantum", ""], "part_quantum_methods.tex": ["quantum", "circuit"], "part_circuit_methods.tex": ["circuit"],
           "part_circuit_results.tex": ["circuit"], "part_qdl_methods.tex": ["qdl", "qdl_lc"], "part_qdl_results.tex": ["qdl"],
           "part_qdl_sensitivity.tex": ["qdl"], "part_qdl_lc.tex": ["qdl_lc"],
           "part_abstract.tex": ["", "quantum", "circuit", "qdl", "qdl_lc", "timing"], "part_discussion.tex": ["", "quantum", "circuit", "qdl", "qdl_lc", "timing"]}
def harvest(o, out):
    if isinstance(o, dict): [harvest(v, out) for v in o.values()]
    elif isinstance(o, list):
        if len(o) > 200 and all(isinstance(x, (int, float)) for x in o[:50]): return   # per-case vectors (y, pred, score)
        [harvest(v, out) for v in o]
    elif isinstance(o, (int, float)) and not isinstance(o, bool) and np.isfinite(o): out.append(float(o))
    elif isinstance(o, str):
        try: out.append(float(o))
        except ValueError: pass
POOL = {}
for sub in {s for v in SECTION.values() for s in v}:
    vals = []
    for f in glob.glob(os.path.join(R, sub, "*.json")) + glob.glob(os.path.join(R, sub, "*.csv")):
        if os.path.getsize(f) > 20e6: continue
        if f.endswith(".json"): harvest(json.load(open(f)), vals)
        else:
            for row in csv.reader(open(f)):
                for c in row:
                    try: vals.append(float(c))
                    except ValueError: pass
    POOL[sub] = np.unique(np.array(vals))
NUM = re.compile(r"(?<![\w.{])([-+−]?)(\d*\.\d+)(\s*\\?%)?")
def clean(t):
    t = re.sub(r"(?<!\\)%.*", "", t)                                  # comments
    t = re.sub(r"\\(cite|ref|label|input|includegraphics|doi|url|href)(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\(bibitem)\{[^}]*\}.*", " ", t); return t
rows = []
for name, subs in SECTION.items():
    p = os.path.join(PD, name)
    if not os.path.exists(p): continue
    pool = np.unique(np.concatenate([POOL[s] for s in subs] + [np.abs(POOL[s]) for s in subs]))
    for ln, line in enumerate(open(p).read().split("\n"), 1):
        for m in NUM.finditer(clean(line)):
            x = float(m.group(2)); d = len(m.group(2).split(".")[1]); pct = bool(m.group(3))
            cand = pool * 100 if pct else pool
            hit = bool(np.any(np.abs(cand - x) <= 0.5 * 10 ** -d + 1e-9))
            ctx = line[max(0, m.start() - 50): m.end() + 30].replace("\n", " ")
            rows.append(dict(file=name, line=ln, number=m.group(0).strip(), traced=hit, context=ctx))
with open(os.path.join(R, "manuscript_trace.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
n = len(rows); u = [r for r in rows if not r["traced"]]
print(f"prose decimal numbers: {n}; traced to a result file: {n - len(u)}; UNTRACED: {len(u)}")
for r in u: print(f"  {r['file']}:{r['line']}  {r['number']:>8}  ...{r['context']}...")
