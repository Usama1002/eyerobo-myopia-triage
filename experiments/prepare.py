"""
Evaluation harness for the EyeRobo myopia referral triage study.

Provides:
- load_dataset(): pandas DataFrame with SE targets and feature columns
- make_binary_labels(df, threshold): 0/1 labels at a given SE cutoff
- patient_aware_folds(df, n_splits, seed): 5-fold GroupKFold on patient_id
- compute_classification_metrics(y_true, y_pred, y_prob): sens, spec, PPV, NPV, AUC, Youden J
- bootstrap_metric_ci(): paired bootstrap 95% CI
- net_benefit_curve(): decision curve net benefit over a range of threshold probabilities
- THRESHOLDS, FEATURE_SETS: constants
"""

from __future__ import annotations

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Iterable
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix


DATA_PATH = os.environ.get(
    "EYEROBO_DATA",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dataset.csv"),
)

THRESHOLDS = {
    "T1_any_myopia": -0.50,
    "T2_moderate_myopia": -3.00,
    "T3_high_myopia": -6.00,
}

FEATURE_SETS = {
    "A_SE_only_EyeRobo": ["eyerobo_pre_SE"],
    "A_SE_only_AR": ["auto_pre_SE"],
    "B_SPH_CYL_EyeRobo": ["eyerobo_pre_SPH", "eyerobo_pre_CYL"],
    "B_SPH_CYL_AR": ["auto_pre_SPH", "auto_pre_CYL"],
    "C_TabPFN_EyeRobo": [
        "eyerobo_pre_SPH", "eyerobo_pre_CYL", "eyerobo_pre_AX", "eyerobo_pre_pupil",
        "age", "gender_enc", "IOP", "treatment_enc",
    ],
    "C_TabPFN_AR": [
        "auto_pre_SPH", "auto_pre_CYL", "auto_pre_AX",
        "age", "gender_enc", "IOP", "treatment_enc",
    ],
    "D_TabPFN_EyeRobo_biometry": [
        "eyerobo_pre_SPH", "eyerobo_pre_CYL", "eyerobo_pre_AX", "eyerobo_pre_pupil",
        "age", "gender_enc", "IOP", "treatment_enc",
        "iol_pre_AL", "iol_pre_K1", "iol_pre_K2", "iol_pre_ACD",
    ],
    "D_TabPFN_AR_biometry": [
        "auto_pre_SPH", "auto_pre_CYL", "auto_pre_AX",
        "age", "gender_enc", "IOP", "treatment_enc",
        "iol_pre_AL", "iol_pre_K1", "iol_pre_K2", "iol_pre_ACD",
    ],
}

SEEDS = [42, 123, 456]
N_SPLITS = 5


def load_dataset() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset missing: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    # derive EyeRobo and auto-refractor pre-dilation SE (spherical equivalent = SPH + CYL/2)
    df["eyerobo_pre_SE"] = df["eyerobo_pre_SPH"] + 0.5 * df["eyerobo_pre_CYL"]
    df["auto_pre_SE"] = df["auto_pre_SPH"] + 0.5 * df["auto_pre_CYL"]
    return df


def make_binary_labels(df: pd.DataFrame, threshold: float) -> np.ndarray:
    """Return 1 if cycloplegic SE is at or below threshold (i.e. worse than / more myopic than cutoff)."""
    return (df["target_SE"].values <= threshold).astype(int)


def patient_aware_folds(df: pd.DataFrame, n_splits: int, seed: int):
    """GroupKFold on patient_id - no leakage between OD/OS of same child."""
    rng = np.random.default_rng(seed)
    # GroupKFold is deterministic; we simulate seed by shuffling group order
    patients = df["patient_id"].values
    unique_patients = np.array(sorted(df["patient_id"].unique()))
    rng.shuffle(unique_patients)
    patient_to_shuffled_idx = {p: i for i, p in enumerate(unique_patients)}
    shuffled_groups = np.array([patient_to_shuffled_idx[p] for p in patients])
    gkf = GroupKFold(n_splits=n_splits)
    for train_idx, test_idx in gkf.split(df, groups=shuffled_groups):
        yield train_idx, test_idx


def compute_classification_metrics(y_true: np.ndarray, y_pred_binary: np.ndarray,
                                    y_prob: np.ndarray | None = None) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
    def safe_div(a, b): return a / b if b > 0 else float("nan")
    sens = safe_div(tp, tp + fn)
    spec = safe_div(tn, tn + fp)
    ppv = safe_div(tp, tp + fp)
    npv = safe_div(tn, tn + fn)
    youden_j = sens + spec - 1 if (not np.isnan(sens) and not np.isnan(spec)) else float("nan")
    lr_pos = safe_div(sens, 1 - spec) if spec < 1 else float("inf")
    lr_neg = safe_div(1 - sens, spec) if spec > 0 else float("nan")
    metrics = {
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "sens": float(sens),
        "spec": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "youden_j": float(youden_j),
        "lr_pos": float(lr_pos) if np.isfinite(lr_pos) else float("inf"),
        "lr_neg": float(lr_neg),
        "prevalence": float((tp + fn) / (tp + tn + fp + fn)),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics["auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["auc"] = float("nan")
    return metrics


def youden_optimal_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Returns the score threshold that maximizes sens + spec - 1."""
    fpr, tpr, thr = roc_curve(y_true, y_score)
    j = tpr - fpr
    best_idx = int(np.argmax(j))
    return float(thr[best_idx])


def bootstrap_metric_ci(y_true: np.ndarray, y_score: np.ndarray, metric_fn,
                        n_resamples: int = 2000, alpha: float = 0.05,
                        seed: int = 42) -> Tuple[float, float, float]:
    """Paired-sample bootstrap CI. metric_fn(y_true, y_score) -> scalar."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = metric_fn(y_true, y_score)
    boot_vals = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        yb, sb = y_true[idx], y_score[idx]
        if len(np.unique(yb)) < 2:
            continue
        try:
            boot_vals.append(metric_fn(yb, sb))
        except Exception:
            continue
    if not boot_vals:
        return point, float("nan"), float("nan")
    lo = float(np.quantile(boot_vals, alpha / 2))
    hi = float(np.quantile(boot_vals, 1 - alpha / 2))
    return point, lo, hi


def net_benefit_curve(y_true: np.ndarray, y_prob: np.ndarray,
                       thresholds: Iterable[float] | None = None) -> Dict[str, np.ndarray]:
    """Vickers & Elkin (2006) decision curve: NB = (TP/n) - (FP/n) * (pt/(1-pt))."""
    if thresholds is None:
        thresholds = np.arange(0.05, 0.85, 0.05)
    thresholds = np.asarray(list(thresholds))
    n = len(y_true)
    nb_model = []
    nb_all = []
    nb_none = []
    prevalence = float(np.mean(y_true))
    for pt in thresholds:
        pred_pos = (y_prob >= pt)
        tp = int(np.sum(pred_pos & (y_true == 1)))
        fp = int(np.sum(pred_pos & (y_true == 0)))
        nb = (tp / n) - (fp / n) * (pt / max(1 - pt, 1e-12))
        nb_model.append(nb)
        # refer-all strategy: TP=prevalence, FP=1-prevalence
        nb_all.append(prevalence - (1 - prevalence) * (pt / max(1 - pt, 1e-12)))
        nb_none.append(0.0)
    return {
        "thresholds": thresholds,
        "nb_model": np.asarray(nb_model),
        "nb_all": np.asarray(nb_all),
        "nb_none": np.asarray(nb_none),
        "prevalence": prevalence,
    }


def age_band(age: float) -> str:
    if age < 10:
        return "6-9"
    if age < 15:
        return "10-14"
    return "15-18"


def severity_band(se: float) -> str:
    if se > -0.5:
        return "emmetropia"
    if se > -3.0:
        return "mild"
    if se > -6.0:
        return "moderate"
    return "high"


def filter_eligible(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Return rows where all required features and target_SE are present and finite."""
    need = ["target_SE", "patient_id"] + list(feature_cols)
    mask = df[need].notna().all(axis=1)
    sub = df.loc[mask].reset_index(drop=True)
    return sub


def print_metric(name: str, value: float) -> None:
    """Standardized output line - parsed by run_experiment.py."""
    print(f"{name}: {value:.6f}")
