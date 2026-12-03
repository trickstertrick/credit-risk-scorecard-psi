"""Weight of Evidence (WoE), Information Value (IV) & Monotonic Binning.

Implements industry-standard Basel / retail banking WoE and IV transformations:
  - Laplace-smoothed Good/Bad event distributions (default smoothing alpha = 0.5)
  - Convention: WoE_i = ln(p_good_i / p_bad_i), where Good = (y == 0), Bad = (y == 1)
    so higher WoE corresponds to lower default risk (safer borrower).
  - Information Value: IV = sum_i (p_good_i - p_bad_i) * WoE_i >= 0 (guaranteed by Gibbs' inequality).
  - Monotonic optimal binning for numeric features (quantile initialization + minimum bin
    share enforcement + iterative adjacent-bin pooling until bad rates are monotonic).
  - Strict train-only fitting (zero data leakage): bin edges and WoE mappings are learned
    exclusively in `fit(X_train, y_train)` and frozen for `transform(X)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def classify_iv_strength(iv: float) -> str:
    """Classify predictive power of a feature using Siddiqi's IV benchmarks."""
    if iv < 0.02:
        return "Unpredictive (Drop)"
    if iv < 0.10:
        return "Weak"
    if iv < 0.30:
        return "Medium"
    if iv < 0.50:
        return "Strong"
    return "Very Strong (Check Leakage)"


def compute_woe_iv_from_counts(
    good_counts: np.ndarray,
    bad_counts: np.ndarray,
    smoothing: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute Laplace-smoothed WoE, bin-level IV contributions, and total IV.

    Parameters
    ----------
    good_counts : np.ndarray
        Number of non-defaults (y == 0) per bin.
    bad_counts : np.ndarray
        Number of defaults (y == 1) per bin.
    smoothing : float, default=0.5
        Laplace smoothing pseudo-count added to each bin's Good and Bad counts.

    Returns
    -------
    woe : np.ndarray
        Weight of Evidence per bin: ln(p_good / p_bad).
    iv_contrib : np.ndarray
        Per-bin IV contribution: (p_good - p_bad) * WoE (>= 0).
    total_iv : float
        Sum of per-bin IV contributions (>= 0).
    """
    if smoothing < 0:
        raise ValueError("smoothing must be non-negative")

    g = np.asarray(good_counts, dtype=float)
    b = np.asarray(bad_counts, dtype=float)
    if g.shape != b.shape or g.ndim != 1 or len(g) == 0:
        raise ValueError("good_counts and bad_counts must be non-empty 1D arrays of equal shape")
    if np.any(g < 0) or np.any(b < 0):
        raise ValueError("Counts must be non-negative")

    k = len(g)
    total_g = float(g.sum())
    total_b = float(b.sum())
    if total_g + k * smoothing <= 0 or total_b + k * smoothing <= 0:
        raise ValueError("Total smoothed Good and Bad counts must be strictly positive")

    p_good = (g + smoothing) / (total_g + k * smoothing)
    p_bad = (b + smoothing) / (total_b + k * smoothing)

    # Guard against 0/0 only when smoothing == 0
    eps = 1e-12
    p_good_safe = np.clip(p_good, eps, 1.0)
    p_bad_safe = np.clip(p_bad, eps, 1.0)

    woe = np.log(p_good_safe / p_bad_safe)
    iv_contrib = (p_good - p_bad) * woe
    # Numerical guard for tiny -0.0 floating point artifacts
    iv_contrib = np.maximum(iv_contrib, 0.0)
    total_iv = float(np.sum(iv_contrib))
    return woe, iv_contrib, total_iv


def _format_interval(left: float, right: float) -> str:
    left_s = "-inf" if np.isneginf(left) else f"{left:.4g}"
    right_s = "+inf" if np.isposinf(right) else f"{right:.4g}"
    return f"({left_s}, {right_s}]"


@dataclass
class FeatureBinning:
    """Frozen binning specification & WoE lookup table for a single feature."""

    feature: str
    is_categorical: bool
    bin_edges: Optional[np.ndarray]  # shape (K+1,) for numeric, None for categorical
    bin_labels: List[str]
    woe_map: Dict[str, float]
    iv: float
    monotonic_direction: str  # 'increasing', 'decreasing', or 'categorical'
    is_monotonic: bool
    summary_table: pd.DataFrame = field(repr=False)


class WoEBinner:
    """Zero-leakage monotonic Weight of Evidence (WoE) & Information Value (IV) transformer.

    Parameters
    ----------
    max_bins : int, default=8
        Maximum initial quantile bins for numeric features before monotonic merging.
    min_bins : int, default=2
        Minimum number of bins retained during merging (unless feature is constant).
    min_bin_pct : float, default=0.05
        Minimum share of training observations required in each numeric bin.
    smoothing : float, default=0.5
        Laplace smoothing parameter for WoE and IV estimation.
    iv_threshold : float, default=0.02
        Minimum Information Value required for feature selection.
    enforce_monotonic : bool, default=True
        If True, iteratively pools adjacent numeric bins until bad rates are monotonic.
    """

    def __init__(
        self,
        max_bins: int = 8,
        min_bins: int = 2,
        min_bin_pct: float = 0.05,
        smoothing: float = 0.5,
        iv_threshold: float = 0.02,
        enforce_monotonic: bool = True,
    ) -> None:
        self.max_bins = max_bins
        self.min_bins = min_bins
        self.min_bin_pct = min_bin_pct
        self.smoothing = smoothing
        self.iv_threshold = iv_threshold
        self.enforce_monotonic = enforce_monotonic

        self.binnings_: Dict[str, FeatureBinning] = {}
        self.feature_names_: List[str] = []
        self.selected_features_: List[str] = []
        self.iv_table_: Optional[pd.DataFrame] = None
        self.is_fitted_: bool = False

    def fit(
        self,
        X: pd.DataFrame,
        y: Sequence[int],
        categorical_features: Optional[Sequence[str]] = None,
    ) -> "WoEBinner":
        """Fit monotonic bin edges and WoE maps strictly on training data (X, y)."""
        y_arr = np.asarray(y, dtype=int)
        if len(X) != len(y_arr):
            raise ValueError("X and y must have identical number of rows")
        if set(np.unique(y_arr)) - {0, 1}:
            raise ValueError("y must be binary (0 = Good, 1 = Bad)")

        cat_set = set(categorical_features or [])
        self.feature_names_ = list(X.columns)
        self.binnings_ = {}

        iv_rows = []
        for col in self.feature_names_:
            is_cat = (
                col in cat_set
                or pd.api.types.is_object_dtype(X[col])
                or pd.api.types.is_string_dtype(X[col])
                or isinstance(X[col].dtype, pd.CategoricalDtype)
            )
            if is_cat:
                fb = self._fit_categorical(col, X[col], y_arr)
            else:
                fb = self._fit_numeric(col, X[col].to_numpy(dtype=float), y_arr)
            self.binnings_[col] = fb
            iv_rows.append(
                {
                    "feature": col,
                    "type": "categorical" if is_cat else "numeric",
                    "n_bins": len(fb.bin_labels),
                    "iv": round(fb.iv, 6),
                    "strength": classify_iv_strength(fb.iv),
                    "monotonic_direction": fb.monotonic_direction,
                    "is_monotonic": fb.is_monotonic,
                    "selected": fb.iv >= self.iv_threshold,
                }
            )

        self.iv_table_ = (
            pd.DataFrame(iv_rows)
            .sort_values("iv", ascending=False)
            .reset_index(drop=True)
        )
        self.selected_features_ = self.iv_table_.loc[
            self.iv_table_["selected"], "feature"
        ].tolist()
        self.is_fitted_ = True
        return self

    def _compute_numeric_bin_stats(
        self, x: np.ndarray, y: np.ndarray, edges: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute total, good, and bad counts per numeric bin defined by `edges`."""
        # np.digitize with right=True places x in bin i where edges[i] < x <= edges[i+1]
        bin_idx = np.digitize(x, edges[1:-1], right=True)
        k = len(edges) - 1
        totals = np.bincount(bin_idx, minlength=k).astype(float)
        bads = np.bincount(bin_idx, weights=y, minlength=k).astype(float)
        goods = totals - bads
        return totals, goods, bads

    def _fit_numeric(self, feature: str, x: np.ndarray, y: np.ndarray) -> FeatureBinning:
        n = len(x)
        valid_mask = ~np.isnan(x)
        x_valid = x[valid_mask]
        y_valid = y[valid_mask]

        x_min = float(np.min(x_valid))
        x_max = float(np.max(x_valid))

        if x_min == x_max:
            edges = np.array([-np.inf, np.inf], dtype=float)
        else:
            quantiles = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
            interior = np.unique(np.quantile(x_valid, quantiles))
            # Exclude edges >= x_max (would create empty rightmost bin under right=True)
            interior = interior[(interior >= x_min) & (interior < x_max)]
            if len(interior) == 0:
                interior = np.array([(x_min + x_max) / 2.0])
            edges = np.concatenate(([-np.inf], interior, [np.inf]))

        # Step 1: Enforce min_bin_pct by merging undersized bins with nearest neighbor
        min_count = max(1.0, self.min_bin_pct * len(x_valid))
        while len(edges) - 1 > self.min_bins:
            totals, _, bads = self._compute_numeric_bin_stats(x_valid, y_valid, edges)
            if np.all(totals >= min_count):
                break
            idx = int(np.argmin(totals))
            k = len(totals)
            rates = (bads + self.smoothing) / (totals + 2.0 * self.smoothing)
            if idx == 0:
                drop_edge = 1
            elif idx == k - 1:
                drop_edge = k - 1
            else:
                # Merge with neighbor having closer bad rate
                if abs(rates[idx] - rates[idx - 1]) <= abs(rates[idx] - rates[idx + 1]):
                    drop_edge = idx
                else:
                    drop_edge = idx + 1
            edges = np.delete(edges, drop_edge)

        # Step 2: Enforce monotonic bad rate (and therefore monotonic WoE)
        corr, _ = spearmanr(x_valid, y_valid)
        if np.isnan(corr):
            corr = 0.0
        increasing_bad_rate = bool(corr >= 0.0)

        if self.enforce_monotonic:
            while len(edges) - 1 > self.min_bins:
                totals, _, bads = self._compute_numeric_bin_stats(x_valid, y_valid, edges)
                rates = (bads + self.smoothing) / (totals + 2.0 * self.smoothing)
                diffs = np.diff(rates)
                if increasing_bad_rate:
                    violations = np.where(diffs < -1e-12)[0]
                else:
                    violations = np.where(diffs > 1e-12)[0]

                if len(violations) == 0:
                    break

                # Pool the violating adjacent pair with smallest combined sample size
                # to preserve high-signal bins while eliminating inversion
                pair_sizes = totals[violations] + totals[violations + 1]
                v_idx = int(violations[int(np.argmin(pair_sizes))])
                edges = np.delete(edges, v_idx + 1)

        totals, goods, bads = self._compute_numeric_bin_stats(x_valid, y_valid, edges)
        woe, iv_contrib, total_iv = compute_woe_iv_from_counts(
            goods, bads, smoothing=self.smoothing
        )

        # Verify actual monotonicity of smoothed bad rates
        rates = (bads + self.smoothing) / (totals + 2.0 * self.smoothing)
        diffs = np.diff(rates)
        if len(diffs) == 0:
            is_mono = True
            direction = "constant"
        elif np.all(diffs >= -1e-12):
            is_mono = True
            direction = "increasing_risk"
        elif np.all(diffs <= 1e-12):
            is_mono = True
            direction = "decreasing_risk"
        else:
            is_mono = False
            direction = "non_monotonic"

        labels = [_format_interval(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
        woe_map = {lbl: float(w) for lbl, w in zip(labels, woe)}

        summary = pd.DataFrame(
            {
                "feature": feature,
                "bin": labels,
                "count": totals.astype(int),
                "pct_total": np.round(totals / max(n, 1), 6),
                "good": goods.astype(int),
                "bad": bads.astype(int),
                "bad_rate": np.round(np.divide(bads, np.maximum(totals, 1.0)), 6),
                "woe": np.round(woe, 6),
                "iv_contribution": np.round(iv_contrib, 6),
            }
        )

        return FeatureBinning(
            feature=feature,
            is_categorical=False,
            bin_edges=edges,
            bin_labels=labels,
            woe_map=woe_map,
            iv=total_iv,
            monotonic_direction=direction,
            is_monotonic=is_mono,
            summary_table=summary,
        )

    def _fit_categorical(
        self, feature: str, s: pd.Series, y: np.ndarray
    ) -> FeatureBinning:
        s_clean = s.astype(str).fillna("MISSING")
        categories = sorted(s_clean.unique().tolist())

        goods = []
        bads = []
        totals = []
        for cat in categories:
            mask = (s_clean == cat).to_numpy()
            t = float(mask.sum())
            b = float(y[mask].sum())
            totals.append(t)
            bads.append(b)
            goods.append(t - b)

        totals_arr = np.asarray(totals, dtype=float)
        goods_arr = np.asarray(goods, dtype=float)
        bads_arr = np.asarray(bads, dtype=float)

        woe, iv_contrib, total_iv = compute_woe_iv_from_counts(
            goods_arr, bads_arr, smoothing=self.smoothing
        )

        # Sort summary table by WoE ascending (highest risk first) for clean presentation
        order = np.argsort(woe)
        labels = [categories[i] for i in order]
        woe_sorted = woe[order]
        iv_sorted = iv_contrib[order]
        totals_sorted = totals_arr[order]
        goods_sorted = goods_arr[order]
        bads_sorted = bads_arr[order]

        woe_map = {lbl: float(w) for lbl, w in zip(labels, woe_sorted)}
        n = len(s_clean)

        summary = pd.DataFrame(
            {
                "feature": feature,
                "bin": labels,
                "count": totals_sorted.astype(int),
                "pct_total": np.round(totals_sorted / max(n, 1), 6),
                "good": goods_sorted.astype(int),
                "bad": bads_sorted.astype(int),
                "bad_rate": np.round(
                    np.divide(bads_sorted, np.maximum(totals_sorted, 1.0)), 6
                ),
                "woe": np.round(woe_sorted, 6),
                "iv_contribution": np.round(iv_sorted, 6),
            }
        )

        return FeatureBinning(
            feature=feature,
            is_categorical=True,
            bin_edges=None,
            bin_labels=labels,
            woe_map=woe_map,
            iv=total_iv,
            monotonic_direction="categorical",
            is_monotonic=True,
            summary_table=summary,
        )

    def assign_bins(self, X: pd.DataFrame, features: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """Map raw feature values to their frozen bin labels without modifying fitted state."""
        if not self.is_fitted_:
            raise RuntimeError("WoEBinner must be fitted before calling assign_bins")

        cols = list(features) if features is not None else self.feature_names_
        out = pd.DataFrame(index=X.index)

        for col in cols:
            fb = self.binnings_[col]
            if fb.is_categorical:
                s = X[col].astype(str).fillna("MISSING")
                out[col] = s.where(s.isin(fb.woe_map), other="UNSEEN")
            else:
                vals = X[col].to_numpy(dtype=float)
                edges = fb.bin_edges
                assert edges is not None
                bin_idx = np.digitize(vals, edges[1:-1], right=True)
                label_arr = np.asarray(fb.bin_labels, dtype=object)
                assigned = label_arr[bin_idx]
                if np.any(np.isnan(vals)):
                    assigned = np.where(np.isnan(vals), "MISSING", assigned)
                out[col] = assigned

        return out

    def transform(
        self,
        X: pd.DataFrame,
        selected_only: bool = True,
    ) -> pd.DataFrame:
        """Transform raw features into WoE-encoded features using frozen training mappings."""
        if not self.is_fitted_:
            raise RuntimeError("WoEBinner must be fitted before calling transform")

        cols = self.selected_features_ if selected_only else self.feature_names_
        binned = self.assign_bins(X, features=cols)
        woe_df = pd.DataFrame(index=X.index)

        for col in cols:
            fb = self.binnings_[col]
            # Unseen categories or missing values safely map to neutral WoE = 0.0
            woe_df[col] = binned[col].map(fb.woe_map).fillna(0.0).astype(float)

        return woe_df

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Sequence[int],
        categorical_features: Optional[Sequence[str]] = None,
        selected_only: bool = True,
    ) -> pd.DataFrame:
        """Fit on (X, y) and return WoE-transformed DataFrame."""
        self.fit(X, y, categorical_features=categorical_features)
        return self.transform(X, selected_only=selected_only)

    def get_iv_table(self) -> pd.DataFrame:
        """Return feature-level IV ranking and selection table."""
        if not self.is_fitted_ or self.iv_table_ is None:
            raise RuntimeError("WoEBinner is not fitted yet")
        return self.iv_table_.copy()

    def get_binning_summary(self, feature: str) -> pd.DataFrame:
        """Return bin-level WoE/IV diagnostic table for a specific feature."""
        if not self.is_fitted_:
            raise RuntimeError("WoEBinner is not fitted yet")
        if feature not in self.binnings_:
            raise KeyError(f"Unknown feature: {feature}")
        return self.binnings_[feature].summary_table.copy()
