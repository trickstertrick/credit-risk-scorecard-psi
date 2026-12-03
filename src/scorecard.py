"""PD Credit Scorecard (PDO Scaling), Calibration Diagnostics & Expected Loss (EL).

Implements:
  - Logistic Regression PD model fit strictly on WoE-encoded selected training features.
  - Industry-standard Points-to-Double-the-Odds (PDO) scorecard scaling:
        Factor = PDO / ln(2)
        Offset = BaseScore - Factor * ln(BaseOdds)
        Score  = Offset + Factor * ln(Odds_Good_to_Bad)
               = Offset - Factor * logit(PD)
    Default banking calibration: PDO = 20, BaseScore = 600 at 50:1 Good:Bad odds.
  - Additive per-feature bin point decomposition matching the exact model score.
  - Rigorous PD discrimination & calibration validation:
        ROC-AUC, Gini (2*AUC - 1), Kolmogorov-Smirnov (KS) statistic,
        Brier Score, Expected Calibration Error (ECE), Hosmer-Lemeshow test.
  - Collateral-driven LGD model and Portfolio Expected Loss (EL = PD * LGD * EAD).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from src.woe_iv import WoEBinner


def pd_to_score(
    pd_prob: np.ndarray | float,
    pdo: float = 20.0,
    base_score: float = 600.0,
    base_odds: float = 50.0,
) -> np.ndarray | float:
    """Convert Probability of Default (PD) to PDO credit score."""
    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    p = np.clip(np.asarray(pd_prob, dtype=float), 1e-9, 1.0 - 1e-9)
    log_odds_good_bad = np.log((1.0 - p) / p)
    scores = offset + factor * log_odds_good_bad
    if np.ndim(pd_prob) == 0:
        return float(scores)
    return scores


def odds_to_score(
    good_to_bad_odds: float,
    pdo: float = 20.0,
    base_score: float = 600.0,
    base_odds: float = 50.0,
) -> float:
    """Convert Good:Bad odds directly to PDO credit score."""
    if good_to_bad_odds <= 0:
        raise ValueError("good_to_bad_odds must be strictly positive")
    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    return float(offset + factor * np.log(good_to_bad_odds))


def assign_risk_grade(score: float) -> str:
    """Map a PDO credit score (centered around 600 @ 50:1) to an internal risk grade."""
    if score >= 620:
        return "AAA (Prime)"
    if score >= 590:
        return "AA (Low Risk)"
    if score >= 560:
        return "A (Good)"
    if score >= 530:
        return "BBB (Standard)"
    if score >= 500:
        return "BB (Subprime)"
    if score >= 470:
        return "B (High Risk)"
    return "CCC/D (Watchlist)"


class PDScorecard:
    """WoE Logistic Regression PD Scorecard with exact PDO points scaling."""

    def __init__(
        self,
        pdo: float = 20.0,
        base_score: float = 600.0,
        base_odds: float = 50.0,
        C: float = 1.0,
    ) -> None:
        self.pdo = float(pdo)
        self.base_score = float(base_score)
        self.base_odds = float(base_odds)
        self.C = float(C)

        self.factor_: float = self.pdo / np.log(2.0)
        self.offset_: float = self.base_score - self.factor_ * np.log(self.base_odds)

        self.model_: Optional[LogisticRegression] = None
        self.binner_: Optional[WoEBinner] = None
        self.features_: List[str] = []
        self.intercept_: float = 0.0
        self.coefficients_: Dict[str, float] = {}
        self.base_points_: float = 0.0
        self.scorecard_table_: Optional[pd.DataFrame] = None
        self.is_fitted_: bool = False

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Sequence[int],
        binner: WoEBinner,
    ) -> "PDScorecard":
        """Fit Logistic Regression on train-only WoE features and build PDO points table."""
        if not binner.is_fitted_:
            raise RuntimeError("WoEBinner must be fitted on training data before fitting PDScorecard")

        self.binner_ = binner
        self.features_ = list(binner.selected_features_)
        if not self.features_:
            raise ValueError("No features passed the IV selection threshold")

        X_woe = binner.transform(X_train, selected_only=True)
        y_arr = np.asarray(y_train, dtype=int)

        self.model_ = LogisticRegression(
            C=self.C,
            solver="lbfgs",
            max_iter=1000,
        )
        self.model_.fit(X_woe[self.features_], y_arr)

        self.intercept_ = float(self.model_.intercept_[0])
        coefs = self.model_.coef_[0]
        self.coefficients_ = {
            feat: float(c) for feat, c in zip(self.features_, coefs)
        }
        # Score = Offset - Factor * (beta_0 + sum_j beta_j * WoE_j)
        #       = BasePoints + sum_j (-Factor * beta_j * WoE_j)
        self.base_points_ = float(self.offset_ - self.factor_ * self.intercept_)
        self.scorecard_table_ = self._build_scorecard_table()
        self.is_fitted_ = True
        return self

    def _build_scorecard_table(self) -> pd.DataFrame:
        assert self.binner_ is not None
        rows = []
        for feat in self.features_:
            fb = self.binner_.binnings_[feat]
            coef = self.coefficients_[feat]
            summary = fb.summary_table.copy()
            # Use exact unrounded WoE from woe_map for exact point reconstruction
            exact_woes = summary["bin"].map(fb.woe_map).to_numpy(dtype=float)
            exact_pts = -self.factor_ * coef * exact_woes
            summary["coefficient"] = round(coef, 6)
            summary["points_exact"] = exact_pts
            summary["points"] = np.round(exact_pts, 2)
            summary["points_rounded"] = np.round(exact_pts).astype(int)
            rows.append(summary)

        table = pd.concat(rows, ignore_index=True)
        cols = [
            "feature",
            "bin",
            "count",
            "pct_total",
            "good",
            "bad",
            "bad_rate",
            "woe",
            "iv_contribution",
            "coefficient",
            "points_exact",
            "points",
            "points_rounded",
        ]
        return table[cols]

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        """Predict calibrated 12-month Probability of Default."""
        if not self.is_fitted_ or self.model_ is None or self.binner_ is None:
            raise RuntimeError("PDScorecard must be fitted before calling predict_pd")
        X_woe = self.binner_.transform(X, selected_only=True)
        return self.model_.predict_proba(X_woe[self.features_])[:, 1]

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Compute exact PDO credit score from logistic log-odds."""
        if not self.is_fitted_ or self.model_ is None or self.binner_ is None:
            raise RuntimeError("PDScorecard must be fitted before calling predict_score")
        X_woe = self.binner_.transform(X, selected_only=True)
        logit_bad = self.model_.decision_function(X_woe[self.features_])
        return self.offset_ - self.factor_ * logit_bad

    def predict_score_from_points(self, X: pd.DataFrame) -> np.ndarray:
        """Compute PDO credit score by summing BasePoints + bin points from scorecard table."""
        if not self.is_fitted_ or self.binner_ is None or self.scorecard_table_ is None:
            raise RuntimeError("PDScorecard must be fitted before calling predict_score_from_points")
        binned = self.binner_.assign_bins(X, features=self.features_)
        scores = np.full(len(X), self.base_points_, dtype=float)
        for feat in self.features_:
            sub = self.scorecard_table_.loc[self.scorecard_table_["feature"] == feat]
            pts_map = dict(zip(sub["bin"], sub["points_exact"]))
            scores += binned[feat].map(pts_map).fillna(0.0).to_numpy(dtype=float)
        return scores

    def score_applicant(self, applicant: Dict[str, Any]) -> Dict[str, Any]:
        """Score a single borrower and return feature-by-feature point decomposition."""
        if not self.is_fitted_ or self.binner_ is None or self.scorecard_table_ is None:
            raise RuntimeError("PDScorecard must be fitted first")

        row_df = pd.DataFrame([applicant])
        pd_val = float(self.predict_pd(row_df)[0])
        score_val = float(self.predict_score(row_df)[0])
        binned = self.binner_.assign_bins(row_df, features=self.features_)

        breakdown = []
        for feat in self.features_:
            bin_lbl = str(binned[feat].iloc[0])
            fb = self.binner_.binnings_[feat]
            woe_val = float(fb.woe_map.get(bin_lbl, 0.0))
            pts = float(-self.factor_ * self.coefficients_[feat] * woe_val)
            breakdown.append(
                {
                    "feature": feat,
                    "input_value": applicant.get(feat),
                    "assigned_bin": bin_lbl,
                    "woe": round(woe_val, 4),
                    "points": round(pts, 2),
                }
            )

        return {
            "credit_score": round(score_val, 1),
            "base_points": round(self.base_points_, 2),
            "predicted_pd": round(pd_val, 6),
            "good_to_bad_odds": round((1.0 - pd_val) / max(pd_val, 1e-9), 2),
            "risk_grade": assign_risk_grade(score_val),
            "breakdown": breakdown,
        }

    def get_scorecard_table(self) -> pd.DataFrame:
        if not self.is_fitted_ or self.scorecard_table_ is None:
            raise RuntimeError("PDScorecard is not fitted yet")
        return self.scorecard_table_.copy()


class LGDModel:
    """Interpretable collateral-driven Loss Given Default (LGD) regression model.

    Fit strictly on defaulted loans (`default_12m == 1`) from the development training set.
    """

    LGD_FEATURES = ["collateral_ratio", "dti_ratio", "loan_to_income"]

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.model_: Optional[Ridge] = None
        self.is_fitted_: bool = False

    def fit(self, dev_train_df: pd.DataFrame) -> "LGDModel":
        defaults = dev_train_df.loc[dev_train_df["default_12m"] == 1]
        if len(defaults) < 10:
            raise ValueError("Need at least 10 defaulted loans in dev_train to fit LGDModel")
        X = defaults[self.LGD_FEATURES].to_numpy(dtype=float)
        y = defaults["realized_lgd"].to_numpy(dtype=float)
        self.model_ = Ridge(alpha=self.alpha)
        self.model_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_ or self.model_ is None:
            raise RuntimeError("LGDModel must be fitted before predict")
        X = df[self.LGD_FEATURES].to_numpy(dtype=float)
        preds = self.model_.predict(X)
        return np.clip(preds, 0.05, 0.95)


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Compute Kolmogorov-Smirnov (KS) statistic and threshold from ROC curve."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    diff = tpr - fpr
    idx = int(np.argmax(diff))
    return float(diff[idx]), float(thresholds[idx])


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> Tuple[float, pd.DataFrame]:
    """Compute quantile-binned Expected Calibration Error (ECE) and calibration table."""
    df_cal = pd.DataFrame({"y": y_true.astype(float), "p": y_prob.astype(float)})
    df_cal["bin"] = pd.qcut(df_cal["p"], q=n_bins, duplicates="drop")
    grouped = (
        df_cal.groupby("bin", observed=True)
        .agg(
            count=("y", "size"),
            mean_pred_pd=("p", "mean"),
            observed_dr=("y", "mean"),
            n_defaults=("y", "sum"),
        )
        .reset_index()
    )
    n_total = float(len(df_cal))
    grouped["abs_diff"] = np.abs(grouped["observed_dr"] - grouped["mean_pred_pd"])
    ece = float(np.sum((grouped["count"] / n_total) * grouped["abs_diff"]))
    return ece, grouped


def hosmer_lemeshow_test(
    y_true: np.ndarray, y_prob: np.ndarray, n_groups: int = 10
) -> Dict[str, float]:
    """Perform the Hosmer-Lemeshow goodness-of-fit test on deciles of predicted PD."""
    df_hl = pd.DataFrame({"y": y_true.astype(float), "p": np.clip(y_prob, 1e-9, 1.0 - 1e-9)})
    df_hl["group"] = pd.qcut(df_hl["p"], q=n_groups, duplicates="drop")
    agg = df_hl.groupby("group", observed=True).agg(
        n=("y", "size"),
        obs_bad=("y", "sum"),
        exp_bad=("p", "sum"),
    )
    obs_good = agg["n"] - agg["obs_bad"]
    exp_good = agg["n"] - agg["exp_bad"]

    # Guard denominators against exact zero
    exp_bad_safe = np.maximum(agg["exp_bad"].to_numpy(dtype=float), 1e-9)
    exp_good_safe = np.maximum(exp_good.to_numpy(dtype=float), 1e-9)

    stat = float(
        np.sum((agg["obs_bad"].to_numpy(dtype=float) - exp_bad_safe) ** 2 / exp_bad_safe)
        + np.sum((obs_good.to_numpy(dtype=float) - exp_good_safe) ** 2 / exp_good_safe)
    )
    g = len(agg)
    dof = max(g - 2, 1)
    pvalue = float(chi2.sf(stat, df=dof))
    return {
        "stat": stat,
        "pvalue": pvalue,
        "df": int(dof),
        "n_groups": int(g),
    }


def evaluate_pd_model(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins_ece: int = 10,
    n_groups_hl: int = 10,
) -> Dict[str, Any]:
    """Compute comprehensive banking PD discrimination and calibration diagnostics."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)

    auc = float(roc_auc_score(y_arr, p_arr))
    gini = float(2.0 * auc - 1.0)
    ks_stat, ks_thresh = compute_ks_statistic(y_arr, p_arr)
    brier = float(brier_score_loss(y_arr, p_arr))
    ece, _ = compute_ece(y_arr, p_arr, n_bins=n_bins_ece)
    hl = hosmer_lemeshow_test(y_arr, p_arr, n_groups=n_groups_hl)

    mean_pd = float(np.mean(p_arr))
    obs_dr = float(np.mean(y_arr))
    cal_ratio = float(mean_pd / obs_dr) if obs_dr > 0 else float("nan")

    return {
        "n_samples": int(len(y_arr)),
        "n_defaults": int(np.sum(y_arr)),
        "observed_default_rate": round(obs_dr, 6),
        "mean_predicted_pd": round(mean_pd, 6),
        "calibration_ratio": round(cal_ratio, 4),
        "roc_auc": round(auc, 6),
        "gini": round(gini, 6),
        "ks_stat": round(ks_stat, 6),
        "ks_threshold": round(ks_thresh, 6),
        "brier_score": round(brier, 6),
        "ece": round(ece, 6),
        "hosmer_lemeshow_stat": round(hl["stat"], 4),
        "hosmer_lemeshow_pvalue": round(hl["pvalue"], 6),
        "hosmer_lemeshow_df": hl["df"],
    }


def compute_expected_loss_summary(
    df: pd.DataFrame,
    pd_pred: Sequence[float],
    lgd_pred: Sequence[float],
) -> Dict[str, float]:
    """Compute portfolio Expected Loss (EL = PD * LGD * EAD) vs. Realized Loss."""
    p = np.asarray(pd_pred, dtype=float)
    lgd = np.asarray(lgd_pred, dtype=float)
    ead = df["ead"].to_numpy(dtype=float)
    y = df["default_12m"].to_numpy(dtype=float)
    realized_lgd = df["realized_lgd"].to_numpy(dtype=float)

    el_per_loan = p * lgd * ead
    realized_loss_per_loan = y * realized_lgd * ead

    total_ead = float(np.sum(ead))
    total_el = float(np.sum(el_per_loan))
    total_realized = float(np.sum(realized_loss_per_loan))

    default_mask = y == 1
    mean_realized_lgd_def = (
        float(np.mean(realized_lgd[default_mask])) if np.any(default_mask) else 0.0
    )

    return {
        "total_ead": round(total_ead, 2),
        "total_expected_loss": round(total_el, 2),
        "total_realized_loss": round(total_realized, 2),
        "expected_loss_rate": round(total_el / max(total_ead, 1e-9), 6),
        "realized_loss_rate": round(total_realized / max(total_ead, 1e-9), 6),
        "el_coverage_ratio": round(
            total_el / max(total_realized, 1e-9), 4
        ),
        "mean_predicted_lgd": round(float(np.mean(lgd)), 4),
        "mean_realized_lgd_defaults": round(mean_realized_lgd_def, 4),
    }
