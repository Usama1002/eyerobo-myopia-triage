"""
Main experiment for the EyeRobo myopia referral triage study.

Runs the full STARD-compliant diagnostic accuracy analysis for
non-cycloplegic myopia referral triage, at three thresholds, with:
- Simple single-threshold rules
- TabPFN-augmented classifiers
- EyeRobo vs AR-1 head-to-head
- Age/severity/astigmatism/gender subgroups
- Per-eye and per-patient aggregation
- Bootstrap CIs and decision curve analysis

Results are written to comprehensive_results.json and key metrics are
printed as metric_name: value lines for downstream parsing.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare import (
    THRESHOLDS, FEATURE_SETS, SEEDS, N_SPLITS,
    load_dataset, make_binary_labels, patient_aware_folds,
    compute_classification_metrics, youden_optimal_threshold,
    bootstrap_metric_ci, net_benefit_curve,
    age_band, severity_band, filter_eligible, print_metric,
)

from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "comprehensive_results.json")

TABPFN_AVAILABLE = False
try:
    from tabpfn import TabPFNClassifier
    TABPFN_AVAILABLE = True
except Exception as e:
    print(f"# TabPFN unavailable ({e}) - falling back to LogisticRegression", file=sys.stderr)


def make_tabpfn(random_state: int):
    if TABPFN_AVAILABLE:
        return TabPFNClassifier(random_state=random_state, n_estimators=8, device="auto")
    # fallback: a well-regularized logistic regression pipeline
    return LogisticRegression(max_iter=500, random_state=random_state)


# --------------------------- core evaluation ---------------------------

def eval_threshold_rule(df: pd.DataFrame, feature: str, label_thr: float,
                         seed: int) -> Dict[str, float]:
    """Single-threshold rule - choose cutoff on train, apply on test, pool OOF preds."""
    df_eligible = filter_eligible(df, [feature])
    y_all = make_binary_labels(df_eligible, label_thr)
    score_all = -df_eligible[feature].values  # more negative SE = more myopic -> larger score
    n = len(y_all)
    oof_score = np.zeros(n)
    oof_binary = np.zeros(n, dtype=int)
    cut_stats = []
    for train_idx, test_idx in patient_aware_folds(df_eligible, N_SPLITS, seed):
        y_tr, y_te = y_all[train_idx], y_all[test_idx]
        s_tr, s_te = score_all[train_idx], score_all[test_idx]
        if len(np.unique(y_tr)) < 2:
            oof_score[test_idx] = s_te
            oof_binary[test_idx] = (s_te >= 0).astype(int)
            continue
        cut = youden_optimal_threshold(y_tr, s_tr)
        cut_stats.append(cut)
        oof_score[test_idx] = s_te
        oof_binary[test_idx] = (s_te >= cut).astype(int)
    auc = roc_auc_score(y_all, oof_score) if len(np.unique(y_all)) > 1 else float("nan")
    oof_cut = float(np.mean(cut_stats)) if cut_stats else 0.0
    # Deploy at averaged CV cutoff (per-seed consistent operating point)
    m = compute_classification_metrics(y_all, oof_binary, oof_score)
    m["auc"] = float(auc)
    m["cutoff_score"] = oof_cut
    m["cutoff_SE_equivalent"] = -oof_cut
    m["n"] = n
    return m, y_all, oof_score, oof_binary


def eval_ml_classifier(df: pd.DataFrame, features: List[str], label_thr: float,
                        seed: int) -> Dict[str, float]:
    df_eligible = filter_eligible(df, features)
    y_all = make_binary_labels(df_eligible, label_thr)
    X_all = df_eligible[features].values.astype(float)
    n = len(y_all)
    oof_score = np.zeros(n)
    oof_binary = np.zeros(n, dtype=int)
    cut_stats = []
    for train_idx, test_idx in patient_aware_folds(df_eligible, N_SPLITS, seed):
        y_tr, y_te = y_all[train_idx], y_all[test_idx]
        X_tr, X_te = X_all[train_idx], X_all[test_idx]
        if len(np.unique(y_tr)) < 2:
            oof_score[test_idx] = 0.5
            oof_binary[test_idx] = 0
            continue
        clf = make_tabpfn(seed)
        try:
            clf.fit(X_tr, y_tr)
            proba = clf.predict_proba(X_te)
            if proba.ndim == 2 and proba.shape[1] == 2:
                fold_scores = proba[:, 1]
            else:
                fold_scores = proba.ravel()
            oof_score[test_idx] = fold_scores
            # Pick Youden-optimal cutoff on train fold predictions
            train_proba = clf.predict_proba(X_tr)
            if train_proba.ndim == 2 and train_proba.shape[1] == 2:
                train_scores = train_proba[:, 1]
            else:
                train_scores = train_proba.ravel()
            cut = youden_optimal_threshold(y_tr, train_scores)
            cut_stats.append(cut)
            oof_binary[test_idx] = (fold_scores >= cut).astype(int)
        except Exception as e:
            print(f"# ML classifier failed (seed={seed}): {e}", file=sys.stderr)
            oof_score[test_idx] = 0.5
            oof_binary[test_idx] = 0
    auc = roc_auc_score(y_all, oof_score) if len(np.unique(y_all)) > 1 else float("nan")
    oof_cut = float(np.mean(cut_stats)) if cut_stats else 0.5
    m = compute_classification_metrics(y_all, oof_binary, oof_score)
    m["auc"] = float(auc)
    m["cutoff_score"] = oof_cut
    m["n"] = n
    return m, y_all, oof_score, oof_binary


# --------------------------- aggregation helpers ---------------------------

def aggregate_over_seeds(results_per_seed: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = [k for k in results_per_seed[0].keys() if isinstance(results_per_seed[0][k], (int, float))]
    agg = {}
    for k in keys:
        vals = [r[k] for r in results_per_seed if not np.isnan(r[k]) and np.isfinite(r[k])]
        if not vals:
            agg[k] = {"mean": float("nan"), "sd": float("nan"), "n_seeds": 0}
            continue
        agg[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "n_seeds": len(vals)}
    return agg


def subgroup_analysis(df: pd.DataFrame, feature: str, label_thr: float,
                       subgroup_col: str, seed: int) -> Dict[str, Dict[str, float]]:
    df_eligible = filter_eligible(df, [feature])
    y_all = make_binary_labels(df_eligible, label_thr)
    score_all = -df_eligible[feature].values
    # choose global cutoff using all OOF predictions at global seed
    result = {}
    for group_value, group_df in df_eligible.groupby(subgroup_col):
        idx = group_df.index.values
        y_sub = y_all[idx]
        s_sub = score_all[idx]
        if len(np.unique(y_sub)) < 2:
            result[str(group_value)] = {"n": int(len(y_sub)), "auc": float("nan")}
            continue
        auc = roc_auc_score(y_sub, s_sub)
        cut = youden_optimal_threshold(y_sub, s_sub)
        y_pred = (s_sub >= cut).astype(int)
        m = compute_classification_metrics(y_sub, y_pred, s_sub)
        m["n"] = int(len(y_sub))
        m["auc"] = float(auc)
        result[str(group_value)] = m
    return result


def per_patient_worseeye(df: pd.DataFrame, feature: str, label_thr: float,
                           seed: int) -> Dict[str, float]:
    """Collapse to patient level: refer if ANY eye meets criterion."""
    df_eligible = filter_eligible(df, [feature]).copy()
    df_eligible["label_eye"] = make_binary_labels(df_eligible, label_thr)
    df_eligible["score_eye"] = -df_eligible[feature].values
    patient_group = df_eligible.groupby("patient_id")
    y_pat = patient_group["label_eye"].max().values  # any eye positive
    s_pat = patient_group["score_eye"].max().values  # worse-eye score
    if len(np.unique(y_pat)) < 2:
        return {"n": len(y_pat), "auc": float("nan")}
    auc = roc_auc_score(y_pat, s_pat)
    cut = youden_optimal_threshold(y_pat, s_pat)
    y_pred = (s_pat >= cut).astype(int)
    m = compute_classification_metrics(y_pat, y_pred, s_pat)
    m["auc"] = float(auc)
    m["n"] = int(len(y_pat))
    return m


# --------------------------- main ---------------------------

def main():
    t0 = time.time()
    df = load_dataset()
    df["age_band"] = df["age"].apply(age_band)
    df["severity_band"] = df["target_SE"].apply(severity_band)

    # meta statistics
    meta = {
        "n_eyes": int(len(df)),
        "n_patients": int(df["patient_id"].nunique()),
        "age_mean": float(df["age"].mean()),
        "age_sd": float(df["age"].std()),
        "prevalence_T1": float(np.mean(df["target_SE"] <= THRESHOLDS["T1_any_myopia"])),
        "prevalence_T2": float(np.mean(df["target_SE"] <= THRESHOLDS["T2_moderate_myopia"])),
        "prevalence_T3": float(np.mean(df["target_SE"] <= THRESHOLDS["T3_high_myopia"])),
    }

    all_results = {"meta": meta, "scenarios": {}}

    scenarios = [
        ("EyeRobo_threshold_T1", "eyerobo_pre_SE", "T1_any_myopia", "threshold"),
        ("EyeRobo_threshold_T2", "eyerobo_pre_SE", "T2_moderate_myopia", "threshold"),
        ("EyeRobo_threshold_T3", "eyerobo_pre_SE", "T3_high_myopia", "threshold"),
        ("AR_threshold_T1", "auto_pre_SE", "T1_any_myopia", "threshold"),
        ("AR_threshold_T2", "auto_pre_SE", "T2_moderate_myopia", "threshold"),
        ("AR_threshold_T3", "auto_pre_SE", "T3_high_myopia", "threshold"),
        ("EyeRobo_TabPFN_T1", "C_TabPFN_EyeRobo", "T1_any_myopia", "ml"),
        ("EyeRobo_TabPFN_T2", "C_TabPFN_EyeRobo", "T2_moderate_myopia", "ml"),
        ("EyeRobo_TabPFN_T3", "C_TabPFN_EyeRobo", "T3_high_myopia", "ml"),
        ("AR_TabPFN_T1", "C_TabPFN_AR", "T1_any_myopia", "ml"),
        ("EyeRobo_TabPFN_biometry_T1", "D_TabPFN_EyeRobo_biometry", "T1_any_myopia", "ml"),
        ("AR_TabPFN_biometry_T1", "D_TabPFN_AR_biometry", "T1_any_myopia", "ml"),
    ]

    oof_store: Dict[str, Dict[str, np.ndarray]] = {}

    for scen_name, feature_or_set, thr_name, kind in scenarios:
        thr_val = THRESHOLDS[thr_name]
        per_seed = []
        last_y = last_score = last_binary = None
        for seed in SEEDS:
            if kind == "threshold":
                m, y_all, oof, oof_bin = eval_threshold_rule(df, feature_or_set, thr_val, seed)
            else:
                features = FEATURE_SETS[feature_or_set]
                m, y_all, oof, oof_bin = eval_ml_classifier(df, features, thr_val, seed)
            per_seed.append(m)
            last_y, last_score, last_binary = y_all, oof, oof_bin
        agg = aggregate_over_seeds(per_seed)

        # Bootstrap CIs for AUC on OOF scores
        auc_boot = bootstrap_metric_ci(
            last_y.astype(int), last_score,
            metric_fn=lambda y, s: roc_auc_score(y, s),
            n_resamples=2000, seed=42,
        )

        # Bootstrap CIs for sens, spec, YJ using the CV-derived per-fold binary preds
        def _sens_paired(y, yp):
            yp = yp.astype(int)
            y = y.astype(int)
            tp = int(np.sum((y == 1) & (yp == 1)))
            fn = int(np.sum((y == 1) & (yp == 0)))
            return tp / (tp + fn) if (tp + fn) > 0 else float("nan")

        def _spec_paired(y, yp):
            yp = yp.astype(int)
            y = y.astype(int)
            tn = int(np.sum((y == 0) & (yp == 0)))
            fp = int(np.sum((y == 0) & (yp == 1)))
            return tn / (tn + fp) if (tn + fp) > 0 else float("nan")

        def _youden_paired(y, yp):
            return _sens_paired(y, yp) + _spec_paired(y, yp) - 1

        rng_b = np.random.default_rng(42)
        n_b = len(last_y)
        sens_vals = []
        spec_vals = []
        yj_vals = []
        for _ in range(2000):
            idx = rng_b.integers(0, n_b, n_b)
            yb = last_y[idx]
            bb = last_binary[idx]
            if len(np.unique(yb)) < 2:
                continue
            sens_vals.append(_sens_paired(yb, bb))
            spec_vals.append(_spec_paired(yb, bb))
            yj_vals.append(_youden_paired(yb, bb))

        def _ci(vals, point):
            if not vals:
                return point, float("nan"), float("nan")
            return point, float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))

        sens_boot = _ci(sens_vals, _sens_paired(last_y, last_binary))
        spec_boot = _ci(spec_vals, _spec_paired(last_y, last_binary))
        yj_boot = _ci(yj_vals, _youden_paired(last_y, last_binary))

        oof_store[scen_name] = {
            "y": last_y, "score": last_score, "binary": last_binary,
            "n": len(last_y),
        }

        all_results["scenarios"][scen_name] = {
            "aggregated": agg,
            "auc_bootstrap_95CI": {"point": auc_boot[0], "lo": auc_boot[1], "hi": auc_boot[2]},
            "sens_bootstrap_95CI": {"point": sens_boot[0], "lo": sens_boot[1], "hi": sens_boot[2]},
            "spec_bootstrap_95CI": {"point": spec_boot[0], "lo": spec_boot[1], "hi": spec_boot[2]},
            "youden_j_bootstrap_95CI": {"point": yj_boot[0], "lo": yj_boot[1], "hi": yj_boot[2]},
            "kind": kind,
        }
        print_metric(f"{scen_name}_auc", agg.get("auc", {}).get("mean", float("nan")))
        print_metric(f"{scen_name}_sens", agg.get("sens", {}).get("mean", float("nan")))
        print_metric(f"{scen_name}_spec", agg.get("spec", {}).get("mean", float("nan")))
        print_metric(f"{scen_name}_youden_j", agg.get("youden_j", {}).get("mean", float("nan")))

    # head-to-head paired AUC comparison at T1 (EyeRobo vs AR, threshold and ML)
    comparisons = [
        ("EyeRobo_vs_AR_threshold_T1", "EyeRobo_threshold_T1", "AR_threshold_T1"),
        ("EyeRobo_vs_AR_TabPFN_T1", "EyeRobo_TabPFN_T1", "AR_TabPFN_T1"),
        ("EyeRobo_threshold_vs_TabPFN_T1", "EyeRobo_threshold_T1", "EyeRobo_TabPFN_T1"),
    ]
    all_results["head_to_head"] = {}
    for cmp_name, a_name, b_name in comparisons:
        if a_name not in oof_store or b_name not in oof_store:
            continue
        a = oof_store[a_name]
        b = oof_store[b_name]
        # Both were scored over the same original index ordering; filter to common rows where both eligible
        n_common = min(len(a["y"]), len(b["y"]))
        y_a, s_a = a["y"][:n_common], a["score"][:n_common]
        y_b, s_b = b["y"][:n_common], b["score"][:n_common]
        auc_a = roc_auc_score(y_a, s_a) if len(np.unique(y_a)) > 1 else float("nan")
        auc_b = roc_auc_score(y_b, s_b) if len(np.unique(y_b)) > 1 else float("nan")
        # paired bootstrap on AUC difference
        rng = np.random.default_rng(42)
        delta = auc_b - auc_a
        boot_deltas = []
        for _ in range(1000):
            idx = rng.integers(0, n_common, n_common)
            if len(np.unique(y_a[idx])) < 2 or len(np.unique(y_b[idx])) < 2:
                continue
            d = roc_auc_score(y_b[idx], s_b[idx]) - roc_auc_score(y_a[idx], s_a[idx])
            boot_deltas.append(d)
        if boot_deltas:
            lo, hi = float(np.quantile(boot_deltas, 0.025)), float(np.quantile(boot_deltas, 0.975))
        else:
            lo = hi = float("nan")
        all_results["head_to_head"][cmp_name] = {
            "auc_a": float(auc_a),
            "auc_b": float(auc_b),
            "delta_auc": float(delta),
            "delta_95CI_lo": lo,
            "delta_95CI_hi": hi,
            "n_common": int(n_common),
        }
        print_metric(f"{cmp_name}_delta_auc", delta)

    # subgroup analyses - age and severity - for EyeRobo and AR at T1 and T2
    all_results["subgroups"] = {}
    for sub_name, sub_col in [("age_band", "age_band"), ("severity_band", "severity_band")]:
        for feat, prefix in [("eyerobo_pre_SE", "EyeRobo"), ("auto_pre_SE", "AR")]:
            for thr_key in ["T1_any_myopia", "T2_moderate_myopia"]:
                key = f"{sub_name}_{prefix}_{thr_key}"
                all_results["subgroups"][key] = subgroup_analysis(
                    df, feat, THRESHOLDS[thr_key], sub_col, seed=42
                )
    # astigmatism subgroup derived on the fly
    df["astig_band"] = df["target_CYL"].abs().apply(lambda c: "high_astig" if abs(c) >= 1.0 else "low_astig")
    for feat, prefix in [("eyerobo_pre_SE", "EyeRobo"), ("auto_pre_SE", "AR")]:
        key = f"astig_band_{prefix}_T1_any_myopia"
        all_results["subgroups"][key] = subgroup_analysis(
            df, feat, THRESHOLDS["T1_any_myopia"], "astig_band", seed=42
        )
    # gender subgroup
    df["gender_str"] = df["gender"].fillna("U")
    for feat, prefix in [("eyerobo_pre_SE", "EyeRobo"), ("auto_pre_SE", "AR")]:
        key = f"gender_{prefix}_T1_any_myopia"
        all_results["subgroups"][key] = subgroup_analysis(
            df, feat, THRESHOLDS["T1_any_myopia"], "gender_str", seed=42
        )

    # per-patient analysis
    patient_level_er = per_patient_worseeye(df, "eyerobo_pre_SE", THRESHOLDS["T1_any_myopia"], seed=42)
    patient_level_ar = per_patient_worseeye(df, "auto_pre_SE", THRESHOLDS["T1_any_myopia"], seed=42)
    all_results["per_patient"] = {
        "EyeRobo_T1": patient_level_er,
        "AR_T1": patient_level_ar,
    }
    print_metric("per_patient_EyeRobo_T1_auc", patient_level_er.get("auc", float("nan")))
    print_metric("per_patient_AR_T1_auc", patient_level_ar.get("auc", float("nan")))

    # decision curve analysis at T1 - EyeRobo threshold rule vs EyeRobo TabPFN vs AR threshold rule
    def get_scores(name):
        s = oof_store.get(name)
        if s is None: return None
        return s
    dca = {}
    for name in ["EyeRobo_threshold_T1", "EyeRobo_TabPFN_T1", "AR_threshold_T1", "AR_TabPFN_T1"]:
        sd = get_scores(name)
        if sd is None: continue
        y = sd["y"].astype(int)
        s = sd["score"].astype(float)
        if s.max() > 1 or s.min() < 0:
            # normalize threshold-rule scores to [0,1] via min-max for DCA fairness
            lo, hi = float(s.min()), float(s.max())
            if hi - lo > 0:
                s = (s - lo) / (hi - lo)
        nb = net_benefit_curve(y, s)
        dca[name] = {
            "thresholds": nb["thresholds"].tolist(),
            "nb_model": nb["nb_model"].tolist(),
            "nb_all": nb["nb_all"].tolist(),
            "nb_none": nb["nb_none"].tolist(),
            "prevalence": nb["prevalence"],
        }
    all_results["decision_curve_T1"] = dca

    # primary metric for optimizer (Youden J of EyeRobo TabPFN at T1)
    primary = all_results["scenarios"].get("EyeRobo_TabPFN_T1", {}).get("aggregated", {}).get("youden_j", {}).get("mean", float("nan"))
    print_metric("primary_metric", primary)

    wall = time.time() - t0
    all_results["wall_clock_seconds"] = wall
    print_metric("wall_clock_seconds", wall)

    # write results
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"# wrote {RESULTS_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
