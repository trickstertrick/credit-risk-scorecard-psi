"""Publication-grade visualizations for Credit Risk Scorecard & PSI/CSI Drift Monitor."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.drift import PSIResult
from src.scorecard import compute_ece, compute_ks_statistic


NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": LIGHT_BG,
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def plot_iv_ranking(iv_table: pd.DataFrame, output_path: Path) -> None:
    """Save horizontal bar chart of feature Information Values with Siddiqi thresholds."""
    _apply_clean_style()
    df = iv_table.sort_values("iv", ascending=True).reset_index(drop=True)

    colors = []
    for _, row in df.iterrows():
        iv_val = float(row["iv"])
        if iv_val < 0.02:
            colors.append("#94A3B8")
        elif iv_val < 0.10:
            colors.append(AMBER)
        elif iv_val < 0.30:
            colors.append(TEAL)
        else:
            colors.append(NAVY)

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=300)
    bars = ax.barh(df["feature"], df["iv"], color=colors, edgecolor="white", height=0.65)

    ax.axvline(0.02, color=CRIMSON, linestyle="--", linewidth=1.2, label="Drop Threshold (0.02)")
    ax.axvline(0.10, color=AMBER, linestyle=":", linewidth=1.3, label="Medium Power (0.10)")
    ax.axvline(0.30, color=NAVY, linestyle="-.", linewidth=1.2, label="Strong Power (0.30)")

    max_iv = max(float(df["iv"].max()), 0.35)
    for bar, (_, row) in zip(bars, df.iterrows()):
        val = float(row["iv"])
        tag = "DROP" if not bool(row["selected"]) else f"{val:.3f}"
        ax.text(
            val + max_iv * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f} ({tag})" if not bool(row["selected"]) else f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#1E293B",
            fontweight="bold" if val >= 0.10 else "normal",
        )

    ax.set_xlim(0, max_iv * 1.24)
    ax.set_xlabel("Information Value (IV) — Computed Strictly on Dev-Train")
    ax.set_title("Feature Predictive Power & IV Selection (Monotonic WoE Binning)")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_ks_curves(
    splits_eval: Dict[str, Dict[str, np.ndarray]],
    metrics_by_split: Dict[str, Dict[str, float]],
    output_path: Path,
) -> None:
    """Save side-by-side ROC curves (Dev Holdout, OOT, Stressed) and OOT KS separation chart."""
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)

    style_map = {
        "dev_holdout": ("Dev Holdout (In-Time)", NAVY, "-"),
        "oot": ("OOT Validation (2024)", TEAL, "-"),
        "stressed": ("Macro-Stressed (2025)", CRIMSON, "--"),
    }

    # Left Panel: ROC Curves
    for key, (label, color, ls) in style_map.items():
        y_true = splits_eval[key]["y_true"]
        y_prob = splits_eval[key]["y_prob"]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        m = metrics_by_split[key]
        ax1.plot(
            fpr,
            tpr,
            color=color,
            linestyle=ls,
            linewidth=2.1,
            label=f"{label}: AUC={m['roc_auc']:.4f} | Gini={m['gini']:.4f}",
        )

    ax1.plot([0, 1], [0, 1], color=SLATE, linestyle=":", linewidth=1.2, label="Random (AUC=0.5000)")
    ax1.set_xlabel("False Positive Rate (Cumulative Good Share)")
    ax1.set_ylabel("True Positive Rate (Cumulative Bad Share)")
    ax1.set_title("ROC Discrimination Across Origination Vintages")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right Panel: OOT Kolmogorov-Smirnov (KS) Curve
    y_oot = splits_eval["oot"]["y_true"]
    p_oot = splits_eval["oot"]["y_prob"]
    ks_val, _ = compute_ks_statistic(y_oot, p_oot)

    order = np.argsort(-p_oot)
    y_sorted = y_oot[order]
    n_total = len(y_sorted)
    pct_pop = np.arange(1, n_total + 1) / float(n_total)
    cum_bad = np.cumsum(y_sorted == 1) / max(float(np.sum(y_sorted == 1)), 1.0)
    cum_good = np.cumsum(y_sorted == 0) / max(float(np.sum(y_sorted == 0)), 1.0)

    diff = cum_bad - cum_good
    ks_idx = int(np.argmax(diff))

    ax2.plot(pct_pop, cum_bad, color=CRIMSON, linewidth=2.1, label="Cumulative Bads (Defaults)")
    ax2.plot(pct_pop, cum_good, color=NAVY, linewidth=2.1, label="Cumulative Goods (Non-Defaults)")
    ax2.vlines(
        pct_pop[ks_idx],
        cum_good[ks_idx],
        cum_bad[ks_idx],
        color=AMBER,
        linestyle="--",
        linewidth=2.2,
        label=f"Max KS = {ks_val:.4f} at top {pct_pop[ks_idx]*100:.1f}% risk",
    )
    ax2.scatter(
        [pct_pop[ks_idx], pct_pop[ks_idx]],
        [cum_good[ks_idx], cum_bad[ks_idx]],
        color=AMBER,
        zorder=5,
        s=42,
    )
    ax2.annotate(
        f"KS = {ks_val:.4f}",
        xy=(pct_pop[ks_idx], (cum_bad[ks_idx] + cum_good[ks_idx]) / 2.0),
        xytext=(min(pct_pop[ks_idx] + 0.14, 0.72), (cum_bad[ks_idx] + cum_good[ks_idx]) / 2.0 - 0.08),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4),
        fontsize=9.5,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF3C7", edgecolor=AMBER),
    )

    ax2.set_xlabel("Population Ranked by Predicted Risk (Highest PD -> Lowest PD)")
    ax2.set_ylabel("Cumulative Distribution Share")
    ax2.set_title("OOT Validation Kolmogorov-Smirnov (KS) Separation")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_curve(
    splits_eval: Dict[str, Dict[str, np.ndarray]],
    metrics_by_split: Dict[str, Dict[str, float]],
    output_path: Path,
) -> None:
    """Save reliability diagram comparing predicted PD vs. observed default rate across deciles."""
    _apply_clean_style()
    fig, ax = plt.subplots(figsize=(8.8, 5.6), dpi=300)

    style_map = {
        "dev_holdout": ("Dev Holdout", NAVY, "o", "-"),
        "oot": ("OOT Validation", TEAL, "s", "-"),
        "stressed": ("Macro-Stressed (Unrecalibrated)", CRIMSON, "^", "--"),
    }

    max_val = 0.05
    for key, (label, color, marker, ls) in style_map.items():
        y_true = splits_eval[key]["y_true"]
        y_prob = splits_eval[key]["y_prob"]
        _, cal_df = compute_ece(y_true, y_prob, n_bins=10)
        m = metrics_by_split[key]
        max_val = max(
            max_val,
            float(cal_df["mean_pred_pd"].max()),
            float(cal_df["observed_dr"].max()),
        )
        ax.plot(
            cal_df["mean_pred_pd"],
            cal_df["observed_dr"],
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=6,
            color=color,
            label=(
                f"{label} | Brier={m['brier_score']:.4f}, "
                f"ECE={m['ece']:.4f}, HL p={m['hosmer_lemeshow_pvalue']:.3f}"
            ),
        )

    upper = min(max_val * 1.12, 1.0)
    ax.plot([0, upper], [0, upper], color=SLATE, linestyle=":", linewidth=1.5, label="Perfect Calibration (45°)")

    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("Mean Predicted 12-Month PD (Decile Bins)")
    ax.set_ylabel("Observed 12-Month Default Rate")
    ax.set_title("PD Scorecard Calibration & Macro-Stress Under-Prediction Diagnostic")
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_psi_score_drift(
    dev_scores: np.ndarray,
    oot_scores: np.ndarray,
    stressed_scores: np.ndarray,
    psi_oot: PSIResult,
    psi_stressed: PSIResult,
    csi_oot: pd.DataFrame,
    csi_stressed: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save 2-panel Model Drift Monitor: Score PSI distributions + Feature CSI comparison."""
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    # Left Panel: Score distribution shift across vintages
    all_scores = np.concatenate([dev_scores, oot_scores, stressed_scores])
    lo, hi = float(np.percentile(all_scores, 0.5)), float(np.percentile(all_scores, 99.5))
    bins = np.linspace(lo, hi, 32)

    ax1.hist(
        dev_scores,
        bins=bins,
        density=True,
        alpha=0.35,
        color=NAVY,
        edgecolor=NAVY,
        linewidth=0.8,
        label=f"Dev-Train Reference (mean={np.mean(dev_scores):.1f})",
    )
    ax1.hist(
        oot_scores,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2.2,
        color=TEAL,
        label=f"OOT 2024 (mean={np.mean(oot_scores):.1f}) — PSI={psi_oot.psi:.4f} [{psi_oot.status.upper()}]",
    )
    ax1.hist(
        stressed_scores,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2.3,
        linestyle="--",
        color=CRIMSON,
        label=f"Stressed 2025 (mean={np.mean(stressed_scores):.1f}) — PSI={psi_stressed.psi:.4f} [{psi_stressed.status.upper()}]",
    )

    ax1.axvline(np.mean(dev_scores), color=NAVY, linestyle=":", linewidth=1.2)
    ax1.axvline(np.mean(stressed_scores), color=CRIMSON, linestyle=":", linewidth=1.2)
    _, y_hi = ax1.get_ylim()
    ax1.set_ylim(0, y_hi * 1.28)
    ax1.set_xlabel("PDO Credit Score (PDO=20, Base=600 @ 50:1 Odds)")
    ax1.set_ylabel("Density")
    ax1.set_title("Score Distribution Shift & Population Stability Index (PSI)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right Panel: Feature CSI comparison (OOT vs Stressed)
    merged = (
        csi_stressed[["feature", "csi"]]
        .rename(columns={"csi": "csi_stressed"})
        .merge(
            csi_oot[["feature", "csi"]].rename(columns={"csi": "csi_oot"}),
            on="feature",
            how="left",
        )
        .sort_values("csi_stressed", ascending=True)
        .reset_index(drop=True)
    )

    y_pos = np.arange(len(merged))
    bar_h = 0.36
    ax2.barh(
        y_pos - bar_h / 2,
        merged["csi_oot"],
        height=bar_h,
        color=TEAL,
        label="OOT vs. Dev-Train (Stable)",
    )
    ax2.barh(
        y_pos + bar_h / 2,
        merged["csi_stressed"],
        height=bar_h,
        color=CRIMSON,
        label="Macro-Stressed vs. Dev-Train",
    )

    ax2.axvline(0.10, color=AMBER, linestyle="--", linewidth=1.3, label="Amber Alert (0.10)")
    ax2.axvline(0.25, color="#7F1D1D", linestyle="-.", linewidth=1.4, label="Red Alert (0.25)")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(merged["feature"])
    ax2.set_xlabel("Characteristic Stability Index (CSI)")
    ax2.set_title("Input Feature Drift Attribution (CSI)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
