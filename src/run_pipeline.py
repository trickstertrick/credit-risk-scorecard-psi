"""End-to-end Credit Risk Scorecard & PSI/CSI Drift Monitoring pipeline.

Runs deterministically (seed=42), fits WoE/IV, PD Scorecard, and LGD strictly on
`dev_train` (zero leakage), evaluates across `dev_train`, `dev_holdout`, `oot`, and
`stressed`, computes PSI/CSI drift alerts, saves `outputs/metrics.json`, CSV tables,
and publication-grade figures in `outputs/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data_generator import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    generate_multi_vintage_portfolio,
)
from src.drift import compute_csi, compute_psi
from src.scorecard import (
    LGDModel,
    PDScorecard,
    compute_expected_loss_summary,
    evaluate_pd_model,
)
from src.visualize import (
    plot_calibration_curve,
    plot_iv_ranking,
    plot_psi_score_drift,
    plot_roc_ks_curves,
)
from src.woe_iv import WoEBinner


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"


def run_full_pipeline(
    seed: int = 42,
    save_outputs: bool = True,
    outputs_dir: Path = OUTPUTS_DIR,
) -> Dict[str, Any]:
    """Execute the full credit risk modeling, EL estimation, and drift pipeline."""
    # 1. Generate deterministic multi-vintage retail loan portfolio
    vintages = generate_multi_vintage_portfolio(seed=seed)
    dev_train = vintages["dev_train"]
    dev_holdout = vintages["dev_holdout"]
    oot = vintages["oot"]
    stressed = vintages["stressed"]

    # 2. Fit Monotonic WoE/IV strictly on dev_train (zero leakage)
    binner = WoEBinner(
        max_bins=8,
        min_bins=2,
        min_bin_pct=0.05,
        smoothing=0.5,
        iv_threshold=0.02,
        enforce_monotonic=True,
    )
    binner.fit(
        dev_train[FEATURE_COLUMNS],
        dev_train["default_12m"],
        categorical_features=CATEGORICAL_FEATURES,
    )
    iv_table = binner.get_iv_table()

    # 3. Fit PD Scorecard (PDO=20, Base=600 @ 50:1 odds) strictly on dev_train
    scorecard = PDScorecard(pdo=20.0, base_score=600.0, base_odds=50.0, C=1.0)
    scorecard.fit(dev_train[FEATURE_COLUMNS], dev_train["default_12m"], binner=binner)
    scorecard_table = scorecard.get_scorecard_table()

    # Verify exact point-table reconstruction identity on dev_holdout
    score_direct = scorecard.predict_score(dev_holdout[FEATURE_COLUMNS])
    score_points = scorecard.predict_score_from_points(dev_holdout[FEATURE_COLUMNS])
    max_point_recon_error = float(np.max(np.abs(score_direct - score_points)))

    # 4. Fit LGD Model strictly on defaulted loans in dev_train
    lgd_model = LGDModel(alpha=1.0)
    lgd_model.fit(dev_train)

    # 5. Evaluate PD, Score Distribution, and Expected Loss across all vintages
    split_metrics: Dict[str, Dict[str, Any]] = {}
    el_metrics: Dict[str, Dict[str, float]] = {}
    score_summaries: Dict[str, Dict[str, float]] = {}
    splits_eval: Dict[str, Dict[str, np.ndarray]] = {}
    scores_by_split: Dict[str, np.ndarray] = {}

    for name, df in vintages.items():
        pd_pred = scorecard.predict_pd(df[FEATURE_COLUMNS])
        score_pred = scorecard.predict_score(df[FEATURE_COLUMNS])
        lgd_pred = lgd_model.predict(df)

        split_metrics[name] = evaluate_pd_model(df["default_12m"].to_numpy(), pd_pred)
        el_metrics[name] = compute_expected_loss_summary(df, pd_pred, lgd_pred)
        score_summaries[name] = {
            "mean_score": round(float(np.mean(score_pred)), 2),
            "std_score": round(float(np.std(score_pred)), 2),
            "p10_score": round(float(np.percentile(score_pred, 10)), 2),
            "median_score": round(float(np.median(score_pred)), 2),
            "p90_score": round(float(np.percentile(score_pred, 90)), 2),
        }
        splits_eval[name] = {
            "y_true": df["default_12m"].to_numpy(dtype=int),
            "y_prob": pd_pred,
        }
        scores_by_split[name] = score_pred

    # 6. Drift Monitoring: PSI on Scores & CSI on Selected Input Features
    psi_dev_holdout = compute_psi(scores_by_split["dev_train"], scores_by_split["dev_holdout"], n_bins=10)
    psi_oot = compute_psi(
        scores_by_split["dev_train"],
        scores_by_split["oot"],
        edges=psi_dev_holdout.edges,
    )
    psi_stressed = compute_psi(
        scores_by_split["dev_train"],
        scores_by_split["stressed"],
        edges=psi_dev_holdout.edges,
    )

    csi_oot, _ = compute_csi(binner, dev_train, oot)
    csi_stressed, _ = compute_csi(binner, dev_train, stressed)

    drift_report_df = (
        csi_stressed[["feature", "csi", "status", "max_bin_shift_pct"]]
        .rename(
            columns={
                "csi": "csi_stressed",
                "status": "status_stressed",
                "max_bin_shift_pct": "max_bin_shift_stressed",
            }
        )
        .merge(
            csi_oot[["feature", "csi", "status", "max_bin_shift_pct"]].rename(
                columns={
                    "csi": "csi_oot",
                    "status": "status_oot",
                    "max_bin_shift_pct": "max_bin_shift_oot",
                }
            ),
            on="feature",
            how="left",
        )
    )

    metrics_payload: Dict[str, Any] = {
        "config": {
            "seed": seed,
            "pdo": scorecard.pdo,
            "base_score": scorecard.base_score,
            "base_odds": scorecard.base_odds,
            "factor": round(scorecard.factor_, 6),
            "offset": round(scorecard.offset_, 6),
            "base_points": round(scorecard.base_points_, 4),
            "iv_threshold": binner.iv_threshold,
            "laplace_smoothing": binner.smoothing,
            "max_point_reconstruction_error": max_point_recon_error,
        },
        "feature_selection": {
            "n_candidate_features": len(FEATURE_COLUMNS),
            "n_selected_features": len(binner.selected_features_),
            "selected_features": list(binner.selected_features_),
            "dropped_features": [
                f for f in FEATURE_COLUMNS if f not in binner.selected_features_
            ],
            "iv_ranking": iv_table.to_dict(orient="records"),
        },
        "pd_validation": split_metrics,
        "score_distributions": score_summaries,
        "expected_loss": el_metrics,
        "drift_monitoring": {
            "psi_dev_holdout": {
                "psi": psi_dev_holdout.psi,
                "status": psi_dev_holdout.status,
                "status_label": psi_dev_holdout.status_label,
            },
            "psi_oot": {
                "psi": psi_oot.psi,
                "status": psi_oot.status,
                "status_label": psi_oot.status_label,
            },
            "psi_stressed": {
                "psi": psi_stressed.psi,
                "status": psi_stressed.status,
                "status_label": psi_stressed.status_label,
            },
            "csi_oot": csi_oot.to_dict(orient="records"),
            "csi_stressed": csi_stressed.to_dict(orient="records"),
            "n_red_features_oot": int((csi_oot["status"] == "red").sum()),
            "n_amber_features_oot": int((csi_oot["status"] == "amber").sum()),
            "n_red_features_stressed": int((csi_stressed["status"] == "red").sum()),
            "n_amber_features_stressed": int((csi_stressed["status"] == "amber").sum()),
        },
    }

    if save_outputs:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        fig_dir = outputs_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)

        with open(outputs_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)

        iv_table.to_csv(outputs_dir / "iv_table.csv", index=False)
        scorecard_table.drop(columns=["points_exact"]).to_csv(
            outputs_dir / "scorecard_points.csv", index=False
        )
        drift_report_df.to_csv(outputs_dir / "drift_report.csv", index=False)

        plot_iv_ranking(iv_table, fig_dir / "iv_ranking.png")
        plot_roc_ks_curves(splits_eval, split_metrics, fig_dir / "roc_ks_curves.png")
        plot_calibration_curve(splits_eval, split_metrics, fig_dir / "calibration_curve.png")
        plot_psi_score_drift(
            dev_scores=scores_by_split["dev_train"],
            oot_scores=scores_by_split["oot"],
            stressed_scores=scores_by_split["stressed"],
            psi_oot=psi_oot,
            psi_stressed=psi_stressed,
            csi_oot=csi_oot,
            csi_stressed=csi_stressed,
            output_path=fig_dir / "psi_score_drift.png",
        )

    return {
        "metrics": metrics_payload,
        "vintages": vintages,
        "binner": binner,
        "scorecard": scorecard,
        "lgd_model": lgd_model,
        "scores_by_split": scores_by_split,
        "psi_oot": psi_oot,
        "psi_stressed": psi_stressed,
        "csi_oot": csi_oot,
        "csi_stressed": csi_stressed,
    }


if __name__ == "__main__":
    result = run_full_pipeline(seed=42, save_outputs=True)
    m = result["metrics"]
    print("=== Credit Risk Scorecard & PSI Drift Pipeline Complete ===")
    print(
        f"Selected {m['feature_selection']['n_selected_features']}/"
        f"{m['feature_selection']['n_candidate_features']} features "
        f"(dropped: {m['feature_selection']['dropped_features']})"
    )
    for split in ("dev_train", "dev_holdout", "oot", "stressed"):
        pm = m["pd_validation"][split]
        el = m["expected_loss"][split]
        print(
            f"[{split:11s}] AUC={pm['roc_auc']:.4f} | Gini={pm['gini']:.4f} | "
            f"KS={pm['ks_stat']:.4f} | Brier={pm['brier_score']:.4f} | "
            f"ECE={pm['ece']:.4f} | HL p={pm['hosmer_lemeshow_pvalue']:.4f} | "
            f"EL=${el['total_expected_loss']:,.0f} vs Realized=${el['total_realized_loss']:,.0f}"
        )
    dm = m["drift_monitoring"]
    print(
        f"PSI (OOT): {dm['psi_oot']['psi']:.4f} [{dm['psi_oot']['status']}] | "
        f"PSI (Stressed): {dm['psi_stressed']['psi']:.4f} [{dm['psi_stressed']['status']}]"
    )
