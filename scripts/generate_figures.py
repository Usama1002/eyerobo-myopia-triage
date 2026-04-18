"""Generate publication figures for the EyeRobo myopia referral triage study.

Figures:
  fig1_roc.png/pdf - ROC curves EyeRobo vs AR at three thresholds
  fig2_dca.png/pdf - Decision curve analysis at the any-myopia threshold
  fig3_age_subgroup.png/pdf - Age-stratified sensitivity/specificity bars
  fig4_confusion.png/pdf - Confusion matrices at Youden-optimal cutoff (primary scenario)

Reads experiments/comprehensive_results.json.
Writes to assets/ as both PNG (300 dpi) and PDF.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

# Reproduce the OOF predictions from experiment.py for figure generation
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from prepare import (
    THRESHOLDS, FEATURE_SETS, SEEDS, N_SPLITS,
    load_dataset, make_binary_labels, patient_aware_folds,
    youden_optimal_threshold, age_band,
)
from experiment import eval_threshold_rule, eval_ml_classifier

RESULTS_JSON = ROOT / "experiments" / "comprehensive_results.json"
FIG_DIR = ROOT / "assets"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clinical palette
PALETTE = {
    "EyeRobo": "#C8553D",  # coral-red
    "AR": "#1F4E5F",       # deep teal
    "biometry": "#D4A017", # gold
    "TabPFN": "#6B3FA0",   # purple
    "grey": "#6B6B6B",
    "light_grey": "#D9D9D9",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.linewidth": 0.9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig, name: str) -> None:
    out_png = FIG_DIR / f"{name}.png"
    out_pdf = FIG_DIR / f"{name}.pdf"
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Wrote {out_png.name} and {out_pdf.name}")
    plt.close(fig)


def rerun_to_get_oof(df):
    """Recompute OOF predictions needed for ROC/DCA plotting (seed 42, single seed for figures)."""
    oof = {}
    for t_name in ["T1_any_myopia", "T2_moderate_myopia", "T3_high_myopia"]:
        t = THRESHOLDS[t_name]
        m, y, s, b = eval_threshold_rule(df, "eyerobo_pre_SE", t, seed=42)
        oof[f"EyeRobo_{t_name}"] = {"y": y, "score": s, "binary": b, "metrics": m}
        m, y, s, b = eval_threshold_rule(df, "auto_pre_SE", t, seed=42)
        oof[f"AR_{t_name}"] = {"y": y, "score": s, "binary": b, "metrics": m}
    # TabPFN + biometry at T1 for DCA overlay
    m, y, s, b = eval_ml_classifier(df, FEATURE_SETS["D_TabPFN_EyeRobo_biometry"], THRESHOLDS["T1_any_myopia"], seed=42)
    oof["EyeRobo_biometry_T1"] = {"y": y, "score": s, "binary": b, "metrics": m}
    return oof


# ------------------- Fig 1: ROC at three thresholds -------------------

def fig1_roc(oof):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
    thr_names = ["T1_any_myopia", "T2_moderate_myopia", "T3_high_myopia"]
    thr_labels = [
        "Any myopia (SE $\\leq$ -0.50 D)",
        "Moderate myopia (SE $\\leq$ -3.00 D)",
        "High myopia (SE $\\leq$ -6.00 D)",
    ]

    for ax, t_name, t_label in zip(axs, thr_names, thr_labels):
        er = oof[f"EyeRobo_{t_name}"]
        ar = oof[f"AR_{t_name}"]
        if len(np.unique(er["y"])) > 1:
            fpr_er, tpr_er, _ = roc_curve(er["y"], er["score"])
            auc_er = roc_auc_score(er["y"], er["score"])
            ax.plot(fpr_er, tpr_er, color=PALETTE["EyeRobo"], lw=2.0, label=f"EyeRobo  AUC={auc_er:.3f}")
        if len(np.unique(ar["y"])) > 1:
            fpr_ar, tpr_ar, _ = roc_curve(ar["y"], ar["score"])
            auc_ar = roc_auc_score(ar["y"], ar["score"])
            ax.plot(fpr_ar, tpr_ar, color=PALETTE["AR"], lw=2.0, label=f"AR-1  AUC={auc_ar:.3f}")

        ax.plot([0, 1], [0, 1], color=PALETTE["grey"], ls="--", lw=0.8)
        ax.set_xlabel("1 - Specificity")
        ax.set_ylabel("Sensitivity")
        ax.set_title(t_label, fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right", frameon=False)
        ax.grid(False)

    save_fig(fig, "fig1_roc")


# ------------------- Fig 2: DCA at T1 -------------------

def _net_benefit_at_pt(tp, fp, n, pt):
    return (tp / n) - (fp / n) * (pt / max(1 - pt, 1e-12))


def fig2_dca(results, oof):
    """Proper DCA: threshold-rule binary classifier = fixed operating point;
    TabPFN = probabilistic, varied threshold."""
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    pts = np.arange(0.05, 0.85, 0.01)

    # Default strategies
    prevalence_er = float(np.mean(oof["EyeRobo_T1_any_myopia"]["y"]))
    nb_all = prevalence_er - (1 - prevalence_er) * (pts / np.maximum(1 - pts, 1e-12))
    nb_none = np.zeros_like(pts)
    ax.plot(pts, nb_all, color=PALETTE["grey"], ls=":", lw=1.2, label="Refer all")
    ax.plot(pts, nb_none, color=PALETTE["grey"], ls="--", lw=1.0, label="Refer none")

    # Threshold rules at their fixed operating points (step functions)
    for key, color, label in [
        ("EyeRobo_T1_any_myopia", PALETTE["EyeRobo"], "EyeRobo threshold rule"),
        ("AR_T1_any_myopia", PALETTE["AR"], "AR-1 threshold rule"),
    ]:
        d = oof[key]
        y = d["y"].astype(int)
        b = d["binary"].astype(int)
        n = len(y)
        tp = int(np.sum((y == 1) & (b == 1)))
        fp = int(np.sum((y == 0) & (b == 1)))
        nb = np.array([_net_benefit_at_pt(tp, fp, n, pt) for pt in pts])
        ax.plot(pts, nb, color=color, lw=2.0, label=label)

    # EyeRobo TabPFN classifier - probabilistic, sweep threshold
    if "EyeRobo_biometry_T1" in oof:
        d = oof["EyeRobo_biometry_T1"]
        y = d["y"].astype(int)
        s = d["score"].astype(float)
        n = len(y)
        nb_ml = []
        for pt in pts:
            pred = (s >= pt).astype(int)
            tp = int(np.sum(pred & (y == 1)))
            fp = int(np.sum(pred & (y == 0)))
            nb_ml.append(_net_benefit_at_pt(tp, fp, n, pt))
        ax.plot(pts, nb_ml, color=PALETTE["TabPFN"], lw=2.2, label="EyeRobo + IOL + TabPFN")

    ax.set_xlabel("Threshold probability ($p_t$)")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve analysis at SE $\\leq$ -0.50 D")
    ax.set_xlim(0.05, 0.8)
    ax.set_ylim(-0.05, max(prevalence_er + 0.05, 1.0))
    ax.axhline(0, color="black", lw=0.5)
    ax.legend(loc="lower left", frameon=False, ncol=1)
    save_fig(fig, "fig2_dca")


# ------------------- Fig 3: Age subgroup -------------------

def fig3_age_subgroup(results):
    age_sub_er = results["subgroups"]["age_band_EyeRobo_T1_any_myopia"]
    age_sub_ar = results["subgroups"]["age_band_AR_T1_any_myopia"]
    ordered_bands = ["6-9", "10-14", "15-18"]
    ns = [age_sub_er[b]["n"] for b in ordered_bands]
    band_labels = [f"{b} yr\n(n={n})" for b, n in zip(ordered_bands, ns)]

    er_sens = [age_sub_er[b]["sens"] for b in ordered_bands]
    er_spec = [age_sub_er[b]["spec"] for b in ordered_bands]
    ar_sens = [age_sub_ar[b]["sens"] for b in ordered_bands]
    ar_spec = [age_sub_ar[b]["spec"] for b in ordered_bands]

    fig, axs = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
    x = np.arange(len(ordered_bands))
    width = 0.36

    def _bar_panel(ax, er_vals, ar_vals, metric_name, target):
        b1 = ax.bar(x - width/2, er_vals, width, color=PALETTE["EyeRobo"],
                    edgecolor="white", linewidth=0.8, label="EyeRobo")
        b2 = ax.bar(x + width/2, ar_vals, width, color=PALETTE["AR"],
                    edgecolor="white", linewidth=0.8, label="AR-1")
        ax.axhline(target, color=PALETTE["grey"], ls="--", lw=1.0, zorder=0)
        for bars, vals in [(b1, er_vals), (b2, ar_vals)]:
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, v + 0.008,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(band_labels)
        ax.set_ylabel(metric_name)
        ax.set_ylim(0.60, 1.06)
        ax.set_xlim(-0.55, len(ordered_bands) - 0.45)
        ax.set_title(metric_name, fontsize=11, pad=8)
        ax.grid(axis="y", lw=0.4, color=PALETTE["light_grey"], zorder=0)
        ax.set_axisbelow(True)

    _bar_panel(axs[0], er_sens, ar_sens, "Sensitivity", 0.90)
    _bar_panel(axs[1], er_spec, ar_spec, "Specificity", 0.70)

    # Shared legend, centered below
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=PALETTE["EyeRobo"], edgecolor="white", linewidth=0.8),
        plt.Rectangle((0, 0), 1, 1, facecolor=PALETTE["AR"], edgecolor="white", linewidth=0.8),
    ]
    fig.legend(handles, ["EyeRobo Vision Screener", "AR-1 autorefractor"],
               loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=2, frameon=False, fontsize=10)
    plt.subplots_adjust(wspace=0.16, bottom=0.20)
    save_fig(fig, "fig3_age_subgroup")


# ------------------- Fig 4: Confusion matrices -------------------

def fig4_confusion(oof):
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.2))
    plt.subplots_adjust(wspace=0.55)
    for ax, key, title, color in zip(
        axs,
        ["EyeRobo_T1_any_myopia", "AR_T1_any_myopia"],
        ["EyeRobo threshold rule", "AR-1 threshold rule"],
        [PALETTE["EyeRobo"], PALETTE["AR"]],
    ):
        d = oof[key]
        cm = confusion_matrix(d["y"], d["binary"], labels=[0, 1])
        im = ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max())
        n = cm.sum()
        for i in range(2):
            for j in range(2):
                pct = cm[i, j] / n * 100
                ax.text(j, i, f"{int(cm[i, j])}\n({pct:.1f}%)",
                        ha="center", va="center",
                        color="white" if cm[i, j] > cm.max()/2 else "black",
                        fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["No refer", "Refer"])
        ax.set_yticklabels(["Not myopic", "Myopic"])
        ax.set_xlabel("Screening decision", labelpad=6)
        ax.set_ylabel("Cycloplegic truth", labelpad=10)
        ax.set_title(title, fontsize=10, pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(1.8)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
    save_fig(fig, "fig4_confusion")


# Make confusion matrices use the correct oof key scheme
# Remap for clarity
def adapt_oof_for_fig4(oof):
    return {
        "EyeRobo_T1_any_myopia": oof["EyeRobo_T1_any_myopia"],
        "AR_T1_any_myopia": oof["AR_T1_any_myopia"],
    }


def main():
    df = load_dataset()
    with open(RESULTS_JSON) as f:
        results = json.load(f)
    oof = rerun_to_get_oof(df)

    fig1_roc(oof)
    fig2_dca(results, oof)
    fig3_age_subgroup(results)
    fig4_confusion(adapt_oof_for_fig4(oof))


if __name__ == "__main__":
    main()
