"""Verify a rerun of the classical-vs-quantum benchmark against the values reported in the paper.
  python src/verify_quantum_results.py results_edaic            # compare <out>/quantum/*.csv with reference_results/quantum_reference_values.json
  python src/verify_quantum_results.py results_edaic --freeze   # (authors only) write the reference file from the current outputs
Each value is graded
  EXACT    equal at the precision printed in the paper (3 decimals; integers exactly)
  SIMILAR  within the tolerance band below (expected when library versions / BLAS / CPU differ)
  FAIL     outside the band
Timing is hardware dependent and reported as INFO only. Exit status 1 if any FAIL.
Tolerance bands: held-out metrics on 55 participants +-0.05 (one or two changed predictions move F1 by ~0.03);
repeated-CV means +-0.02; SDs +-0.02; kernel statistics +-0.01; shot-noise means +-0.03; p-values: same side of 0.05.
Circuit study (<out>/circuit, if present): same bands; geometric difference g graded with the held-out band; analytic identities must hold."""
import json, os, sys
import pandas as pd

REF = os.path.join(os.path.dirname(__file__), "..", "reference_results", "quantum_reference_values.json")

def collect(out):
    q = os.path.join(out, "quantum"); V = {}
    H = pd.read_csv(os.path.join(q, "heldout.csv"))
    for _, r in H.iterrows():
        b = f"heldout/{r.task}/k{r.k}/{r.model}"
        for c in ("TN", "FP", "FN", "TP"): V[f"{b}/{c}"] = ("int", int(r[c]))
        for c in ("F1", "AUC", "recall", "acc"): V[f"{b}/{c}"] = ("held", float(r[c]))
        V[f"{b}/fit_s"] = ("time", float(r.fit_s))
    for _, r in pd.read_csv(os.path.join(q, "heldout_mcnemar.csv")).iterrows():
        V[f"mcnemar/{r.task}/{r.A}_vs_{r.B}/p"] = ("p", float(r.p_exact))
    for _, r in pd.read_csv(os.path.join(q, "cv_summary.csv")).iterrows():
        b = f"cv/{r.task}/k{r.k}/{r.model}"
        V[f"{b}/n_folds"] = ("int", int(r.n_folds)); V[f"{b}/F1_mean"] = ("cv", float(r.F1_mean)); V[f"{b}/F1_sd"] = ("sd", float(r.F1_sd))
        V[f"{b}/AUC_mean"] = ("cv", float(r.AUC_mean)); V[f"{b}/AUC_sd"] = ("sd", float(r.AUC_sd)); V[f"{b}/fit_s_median"] = ("time", float(r.fit_s_median))
    for _, r in pd.read_csv(os.path.join(q, "cv_paired.csv")).iterrows():
        b = f"paired/{r.task}/k{r.k}/{r.A}_vs_{r.B}/{r.metric}"
        V[f"{b}/mean_diff"] = ("cv", float(r.mean_diff)); V[f"{b}/p_corr"] = ("p", float(r.p_corr))
        if not pd.isna(r.p_corr_holm): V[f"{b}/p_holm"] = ("p", float(r.p_corr_holm))
    for _, r in pd.read_csv(os.path.join(q, "kernel_concentration.csv")).iterrows():
        V[f"kernel/{r.task}/k{r.k}/{r.feature_map}/b{r.bandwidth}/mean"] = ("kern", float(r.offdiag_mean))
    for _, r in pd.read_csv(os.path.join(q, "shot_noise_summary.csv")).iterrows():
        V[f"shots/{r.task}/{r.shots}/F1_mean"] = ("shot", float(r.F1_mean)); V[f"shots/{r.task}/{r.shots}/agree"] = ("shot", float(r.agree_mean))
    s = json.load(open(os.path.join(q, "quantum_summary.json")))
    for t, v in s["qiskit_qsvc_agreement"].items(): V[f"qiskit_agreement/{t}"] = ("held", float(v))
    V["n_task_files"] = ("int", int(s["n_task_files"]))
    c = os.path.join(out, "circuit")
    if os.path.exists(os.path.join(c, "cv_paired.csv")):   # circuit-design study
        for _, r in pd.read_csv(os.path.join(c, "heldout.csv")).iterrows():
            b = f"circ_heldout/{r.task}/{r.model}"
            for x in ("TN", "FP", "FN", "TP"): V[f"{b}/{x}"] = ("int", int(r[x]))
            for x in ("F1", "AUC"): V[f"{b}/{x}"] = ("held", float(r[x]))
        for _, r in pd.read_csv(os.path.join(c, "cv_summary.csv")).iterrows():
            b = f"circ_cv/{r.task}/{r.model}"; V[f"{b}/F1_mean"] = ("cv", float(r.F1_mean)); V[f"{b}/F1_sd"] = ("sd", float(r.F1_sd))
            V[f"{b}/AUC_mean"] = ("cv", float(r.AUC_mean)); V[f"{b}/AUC_sd"] = ("sd", float(r.AUC_sd))
        for _, r in pd.read_csv(os.path.join(c, "cv_paired.csv")).iterrows():
            b = f"circ_paired/{r.task}/{r.A}_vs_{r.B}/{r.metric}"; V[f"{b}/mean_diff"] = ("cv", float(r.mean_diff))
            if hasattr(r, "sd_diff"): V[f"{b}/sd_diff"] = ("cv", float(r.sd_diff))   # for figure confidence intervals
            if not pd.isna(r.p_corr): V[f"{b}/p_corr"] = ("p", float(r.p_corr))
            V[f"{b}/p_holm"] = ("p", float(r.p_corr_holm)); V[f"{b}/advantage"] = ("int", int(bool(r.advantage)))
        for _, r in pd.read_csv(os.path.join(c, "factor_contrasts.csv")).iterrows():
            b = f"circ_contrast/{r.task}/{r.A}_vs_{r.B}/{r.metric}"; V[f"{b}/mean_diff"] = ("cv", float(r.mean_diff)); V[f"{b}/p_holm"] = ("p", float(r.p_corr_holm))
        for _, r in pd.read_csv(os.path.join(c, "diagnostics.csv")).iterrows():
            if r["map"] == "pqk_zz_full2": continue
            b = f"circ_diag/{r.task}/{r['map']}/b{r.bandwidth}"; V[f"{b}/offdiag_mean"] = ("kern", float(r.offdiag_mean))
            V[f"{b}/g_CQ"] = ("held", float(r["g_CQ_lam1e-3"]))
        cs = json.load(open(os.path.join(c, "circuit_summary.json")))
        for t, ch in cs.get("checks", {}).items():   # analytical identities: must hold to numerical precision
            V[f"circ_check/{t}/angle_vs_cx_after_lt_1e-10"] = ("int", int(ch["max_abs_K_angle_minus_K_angle_cx_after"] < 1e-10))
            V[f"circ_check/{t}/angle_closed_form_lt_1e-10"] = ("int", int(ch["max_abs_K_angle_minus_prod_cos2"] < 1e-10))
            V[f"circ_check/{t}/noH_kernel_is_1"] = ("int", int(abs(ch["noH_kernel_min"] - 1) < 1e-10))
            V[f"circ_check/{t}/rdm_vs_qiskit_lt_1e-10"] = ("int", int(ch["max_abs_rdm_vs_qiskit_partial_trace"] < 1e-10))
        V["circ_n_task_files"] = ("int", int(cs["n_task_files"]))
    d = os.path.join(out, "qdl")
    if os.path.exists(os.path.join(d, "paired.csv")):   # QML / QDL / hybrid benchmark (E-DAIC + DASS-42)
        for _, r in pd.read_csv(os.path.join(d, "cv_summary.csv")).iterrows():
            b = f"qdl_cv/{r.dataset}/{r.model}"; V[f"{b}/F1_mean"] = ("cv", float(r.F1_mean)); V[f"{b}/F1_sd"] = ("sd", float(r.F1_sd))
            V[f"{b}/AUC_mean"] = ("cv", float(r.AUC_mean)); V[f"{b}/fit_s"] = ("time", float(r.fit_s))
            for k in ("bacc_mean", "spec_mean", "sens_mean", "pos_rate", "F1_all_positive"): V[f"{b}/{k}"] = ("cv", float(r[k]))
        for _, r in pd.read_csv(os.path.join(d, "paired.csv")).iterrows():
            b = f"qdl_paired/{r.dataset}/{r.model}_vs_{r.reference}/{r.metric}"; V[f"{b}/mean_diff"] = ("cv", float(r.mean_diff))
            if hasattr(r, "ci_lo"): V[f"{b}/ci_lo"] = ("cv", float(r.ci_lo)); V[f"{b}/ci_hi"] = ("cv", float(r.ci_hi))   # for figure confidence intervals
            V[f"{b}/p"] = ("p", float(r.p)); V[f"{b}/p_holm"] = ("p", float(r.p_holm)); V[f"{b}/significant"] = ("int", int(bool(r.significant)))
        for _, r in pd.read_csv(os.path.join(d, "heldout.csv")).iterrows():
            b = f"qdl_heldout/{r.dataset}/{r.model}"
            for x in ("TN", "FP", "FN", "TP"): V[f"{b}/{x}"] = ("int", int(r[x]))
            for x in ("F1", "AUC"): V[f"{b}/{x}"] = ("held", float(r[x]))
            if not pd.isna(r.qiskit_err): V[f"{b}/qiskit_err_lt_1e-12"] = ("int", int(r.qiskit_err < 1e-12))
        for _, r in pd.read_csv(os.path.join(d, "heldout_mcnemar.csv")).iterrows():
            V[f"qdl_mcnemar/{r.dataset}/{r.model}_vs_{r.reference}/p"] = ("p", float(r.p))
        st = json.load(open(os.path.join(d, "simulator_selftest.json")))
        for c_, v in st.items():
            V[f"qdl_sim/{c_}/statevector_lt_1e-12"] = ("int", int(v["max_abs_statevector_err"] < 1e-12))
            V[f"qdl_sim/{c_}/grad_lt_1e-6"] = ("int", int(max(v["max_abs_grad_w_err"], v["max_abs_grad_x_err"]) < 1e-6))
        qs = json.load(open(os.path.join(d, "qdl_summary.json"))); V["qdl_n_significant"] = ("int", int(qs["n_significant"]))
        V["qdl_n_quantum_better_significant"] = ("int", int(qs["n_quantum_better_significant"]))
        sp = os.path.join(d, "sensitivity_summary.json")
        if os.path.exists(sp):   # joint-severity-balanced DASS-42 sensitivity analysis (Sect. qdlsens)
            ss = json.load(open(sp))
            for k_ in ("filtered_n", "balanced_pool_n", "profiles_kept", "profiles_observed", "n_paired", "n_paired_quantum_vs_classical", "n_holm_sig", "n_holm_sig_quantum_better", "n_holm_sig_quantum_worse"):
                V[f"sens/{k_}"] = ("int", int(ss[k_]))
            for k_ in ("dass_dep_prevalence", "dassbal_dep_prevalence", "dassbal_anx_prevalence", "dep_mean_F1_primary", "dep_mean_F1_balanced",
                       "anx_mean_F1_primary", "anx_mean_F1_balanced", "dep_mean_AUC_balanced", "anx_mean_AUC_balanced"):
                V[f"sens/{k_}"] = ("cv", float(ss[k_]))
            for k_, v_ in ss["dassbal_dep_corr"].items(): V[f"sens/balanced_{k_}"] = ("kern", float(v_))
            for k_, v_ in ss["dass_dep_corr"].items(): V[f"sens/primary_{k_}"] = ("kern", float(v_))
            for r in pd.read_csv(os.path.join(d, "sensitivity_paired.csv")).itertuples():
                if "bal" in r.dataset: V[f"sens_paired/{r.dataset}/{r.quantum}_vs_{r.reference}/{r.metric}/diff"] = ("cv", float(r.diff)); \
                    V[f"sens_paired/{r.dataset}/{r.quantum}_vs_{r.reference}/{r.metric}/p"] = ("p", float(r.p))
            for r in pd.read_csv(os.path.join(d, "sensitivity_balanced.csv")).itertuples():
                V[f"sens_cv/{r.dataset}/{r.model}/F1_mean"] = ("cv", float(r.cv_F1_mean)); V[f"sens_cv/{r.dataset}/{r.model}/AUC_mean"] = ("cv", float(r.cv_AUC_mean)); V[f"sens_cv/{r.dataset}/{r.model}/bacc"] = ("cv", float(r.cv_bacc)); V[f"sens_cv/{r.dataset}/{r.model}/spec"] = ("cv", float(r.cv_spec))
        lc = os.path.join(out, "qdl_lc")
        if os.path.exists(os.path.join(lc, "lc_summary.json")):   # DASS-42 learning curve (Sect. qdllc)
            lj = json.load(open(os.path.join(lc, "lc_summary.json")))
            for k_ in ("n_tasks", "total_comparisons", "total_quantum_better", "total_quantum_worse"): V[f"lc/{k_}"] = ("int", int(lj[k_]))
            for r in pd.read_csv(os.path.join(lc, "lc_summary.csv")).itertuples():
                b = f"lc_cv/{r.target}/{r.n}/{r.model}"
                for k_ in ("F1_mean", "AUC_mean", "BAcc_mean", "Spec_mean"): V[f"{b}/{k_}"] = ("cv", float(getattr(r, k_)))
                V[f"{b}/k_folds"] = ("int", int(r.k_folds)); V[f"{b}/time_mean_s"] = ("time", float(r.time_mean_s))
            for r in pd.read_csv(os.path.join(lc, "lc_paired.csv")).itertuples():
                b = f"lc_paired/{r.target}/{r.n}/{r.model}_vs_{r.reference}/{r.metric}"
                V[f"{b}/mean_diff"] = ("cv", float(r.mean_diff)); V[f"{b}/p_holm"] = ("p", float(r.p_holm)); V[f"{b}/significant"] = ("int", int(bool(r.significant)))
            tc_ = os.path.join(lc, "lc_tuned_check.csv")   # re-tuned robustness check (learning_curve_retuning_check.py)
            if os.path.exists(tc_):
                for r in pd.read_csv(tc_).itertuples():
                    b = f"lc_tuned/{r.target}/{r.n}/{r.model}_vs_{r.reference}/{r.metric}"
                    V[f"{b}/tuned_diff"] = ("cv", float(r.tuned_diff)); V[f"{b}/tuned_p_holm"] = ("p", float(r.tuned_p_holm)); V[f"{b}/tuned_significant"] = ("int", int(bool(r.tuned_significant)))
            ns_ = os.path.join(lc, "lc_nystrom_summary.csv")   # Nystrom quantum kernels (learning_curve_nystrom.py)
            if os.path.exists(ns_):
                for r in pd.read_csv(ns_).itertuples():
                    b = f"lc_ny/{r.target}/{r.n}/{r.model}"
                    for k_ in ("F1_mean", "AUC_mean", "BAcc_mean", "Spec_mean"): V[f"{b}/{k_}"] = ("cv", float(getattr(r, k_)))
                    V[f"{b}/k_folds"] = ("int", int(r.k_folds)); V[f"{b}/time_mean_s"] = ("time", float(r.time_mean_s))
                for r in pd.read_csv(os.path.join(lc, "lc_nystrom_vs_exact.csv")).itertuples():
                    V[f"lc_ny_vs_exact/{r.target}/{r.model}/mean_dAUC"] = ("cv", float(r.mean_dAUC)); V[f"lc_ny_vs_exact/{r.target}/{r.model}/pred_agreement"] = ("cv", float(r.pred_agreement))
                for r in pd.read_csv(os.path.join(lc, "lc_nystrom_paired.csv")).itertuples():
                    b = f"lc_ny_paired/{r.target}/{r.n}/{r.model}_vs_{r.reference}/{r.metric}"
                    V[f"{b}/mean_diff"] = ("cv", float(r.mean_diff)); V[f"{b}/p_holm"] = ("p", float(r.p_holm)); V[f"{b}/significant"] = ("int", int(bool(r.significant)))
        sc_ = os.path.join(d, "scaling.csv")
        if os.path.exists(sc_):
            for r in pd.read_csv(sc_).itertuples():
                for k_ in ("qnn_params", "qnn_cnot", "qnn_depth"): V[f"scaling/{r.qubits}q/{k_}"] = ("int", int(getattr(r, k_)))
                V[f"scaling/{r.qubits}q/qnn_epoch_s"] = ("time", float(r.qnn_epoch_s))
    return V

TOL = {"held": 0.05, "cv": 0.02, "sd": 0.02, "kern": 0.01, "shot": 0.03}

def grade(kind, e, g):
    if kind == "time": return "INFO"
    if kind == "int": return "EXACT" if e == g else "FAIL"
    if kind == "p":
        if round(e, 3) == round(g, 3): return "EXACT"
        return "SIMILAR" if (e < 0.05) == (g < 0.05) else "FAIL"
    if round(e, 3) == round(g, 3): return "EXACT"
    return "SIMILAR" if abs(e - g) <= TOL[kind] else "FAIL"

def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results_edaic"
    if not os.path.isdir(os.path.join(out, "quantum")):
        print(f"No rerun found in {out} (no quantum/ folder): nothing to compare. Run the pipeline first; the reference values themselves are checked against the manuscript by src/verify_article_claims.py."); return
    V = collect(out)
    if "--freeze" in sys.argv:
        json.dump({k: v[1] for k, v in V.items()}, open(REF, "w"), indent=0, sort_keys=True); print(f"froze {len(V)} values -> {REF}"); return
    json.dump({k: v[1] for k, v in V.items()}, open(os.path.join(out, "quantum_values.json"), "w"), indent=0, sort_keys=True)  # rerun values, same format as the reference (for verify_article_claims.py)
    E = json.load(open(REF)); rows = []
    for k, e in sorted(E.items()):
        if k not in V: rows.append((k, e, None, "FAIL")); continue
        kind, g = V[k]
        if kind == "int" and k.endswith(("/TN", "/FP", "/FN", "/TP")):   # confusion counts: allow 2 changed predictions
            st = "EXACT" if e == g else ("SIMILAR" if abs(e - g) <= 2 else "FAIL")
        else: st = grade(kind, e, g)
        rows.append((k, e, g, st))
    D = pd.DataFrame(rows, columns=["value", "paper", "rerun", "status"]); c = D.status.value_counts().to_dict()
    rep = os.path.join(out, "quantum_verification_report.md")
    with open(rep, "w") as f:
        f.write(f"# Quantum benchmark verification\n\n{c}\n\n| value | paper | rerun | status |\n|---|---|---|---|\n")
        for r in rows: f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |\n")
    print(c); print(D[D.status == "FAIL"].to_string(index=False) if (D.status == "FAIL").any() else "no FAIL"); print("report:", rep)
    sys.exit(1 if (D.status == "FAIL").any() else 0)

if __name__ == "__main__": main()
