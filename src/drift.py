"""Model Drift Monitoring: Population Stability Index (PSI) & Characteristic Stability Index (CSI).

Implements standard banking model risk management (SR 11-7 / Basel) stability indices:
    PSI / CSI = sum_b (Actual_b - Expected_b) * ln(Actual_b / Expected_b)

Industry Traffic-Light Thresholds:
    - Green  (< 0.10): No significant population shift
    - Amber  (0.10 - 0.25): Moderate shift — investigate driver characteristics
    - Red    (>= 0.25): Significant drift — trigger recalibration / redevelopment
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.woe_iv import WoEBinner


PSI_GREEN_MAX = 0.10
PSI_AMBER_MAX = 0.25


def classify_stability(value: float) -> Tuple[str, str]:
    """Return traffic-light status ('green'|'amber'|'red') and human-readable label."""
    if value < PSI_GREEN_MAX:
        return "green", "Stable (< 0.10)"
    if value < PSI_AMBER_MAX:
        return "amber", "Moderate Shift (0.10 - 0.25)"
    return "red", "Significant Drift (>= 0.25)"


def _psi_from_proportions(
    expected_pct: np.ndarray,
    actual_pct: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, float]:
    """Compute per-bin and total PSI/CSI from normalized expected and actual bin shares.

    Exact zero shares are floored to `eps` only when needed so `ln(0)` is avoided while
    guaranteeing PSI == 0.0 identically when expected_pct == actual_pct.
    """
    e = np.asarray(expected_pct, dtype=float)
    a = np.asarray(actual_pct, dtype=float)
    if e.shape != a.shape:
        raise ValueError("expected_pct and actual_pct must have the same shape")

    # Fast exact identity check so identical distributions always produce 0.0
    if np.allclose(e, a, rtol=0.0, atol=1e-15):
        zeros = np.zeros_like(e, dtype=float)
        return zeros, 0.0

    e_safe = np.where(e <= 0.0, eps, e)
    a_safe = np.where(a <= 0.0, eps, a)
    contrib = (a_safe - e_safe) * np.log(a_safe / e_safe)
    contrib = np.maximum(contrib, 0.0)
    return contrib, float(np.sum(contrib))


def _format_score_bin(left: float, right: float) -> str:
    l_s = "-inf" if np.isneginf(left) else f"{left:.1f}"
    r_s = "+inf" if np.isposinf(right) else f"{right:.1f}"
    return f"({l_s}, {r_s}]"


@dataclass
class PSIResult:
    """Detailed PSI breakdown across score deciles."""

    psi: float
    status: str
    status_label: str
    edges: np.ndarray
    bin_table: pd.DataFrame


def compute_psi(
    expected_scores: Sequence[float],
    actual_scores: Sequence[float],
    n_bins: int = 10,
    edges: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> PSIResult:
    """Compute Population Stability Index (PSI) between reference and monitoring scores."""
    exp = np.asarray(expected_scores, dtype=float)
    act = np.asarray(actual_scores, dtype=float)
    if len(exp) == 0 or len(act) == 0:
        raise ValueError("expected_scores and actual_scores must be non-empty")

    if edges is None:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        interior = np.unique(np.quantile(exp, quantiles))
        exp_max = float(np.max(exp))
        interior = interior[interior < exp_max]
        edges = np.concatenate(([-np.inf], interior, [np.inf]))
    else:
        edges = np.asarray(edges, dtype=float)

    k = len(edges) - 1
    exp_idx = np.digitize(exp, edges[1:-1], right=True)
    act_idx = np.digitize(act, edges[1:-1], right=True)

    exp_counts = np.bincount(exp_idx, minlength=k).astype(float)
    act_counts = np.bincount(act_idx, minlength=k).astype(float)

    exp_pct = exp_counts / float(len(exp))
    act_pct = act_counts / float(len(act))

    contrib, total_psi = _psi_from_proportions(exp_pct, act_pct, eps=eps)
    status, status_label = classify_stability(total_psi)

    labels = [_format_score_bin(edges[i], edges[i + 1]) for i in range(k)]
    bin_table = pd.DataFrame(
        {
            "score_bin": labels,
            "expected_count": exp_counts.astype(int),
            "actual_count": act_counts.astype(int),
            "expected_pct": np.round(exp_pct, 6),
            "actual_pct": np.round(act_pct, 6),
            "pct_diff": np.round(act_pct - exp_pct, 6),
            "psi_contrib": np.round(contrib, 6),
        }
    )

    return PSIResult(
        psi=round(total_psi, 6),
        status=status,
        status_label=status_label,
        edges=edges,
        bin_table=bin_table,
    )


def compute_csi(
    binner: WoEBinner,
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: Optional[Sequence[str]] = None,
    eps: float = 1e-6,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Compute Characteristic Stability Index (CSI) per input feature using frozen WoE bins.

    Aligning CSI bins to the scorecard's frozen WoE bins ensures feature drift maps directly
    onto scorecard point stability.
    """
    if not binner.is_fitted_:
        raise RuntimeError("WoEBinner must be fitted before computing CSI")

    cols = list(features) if features is not None else list(binner.selected_features_)
    ref_binned = binner.assign_bins(reference_df, features=cols)
    cur_binned = binner.assign_bins(current_df, features=cols)

    summary_rows: List[Dict[str, object]] = []
    details: Dict[str, pd.DataFrame] = {}

    n_ref = float(len(reference_df))
    n_cur = float(len(current_df))

    for col in cols:
        fb = binner.binnings_[col]
        bins = list(fb.bin_labels)

        ref_vc = ref_binned[col].value_counts()
        cur_vc = cur_binned[col].value_counts()

        ref_counts = np.array([float(ref_vc.get(b, 0)) for b in bins], dtype=float)
        cur_counts = np.array([float(cur_vc.get(b, 0)) for b in bins], dtype=float)

        ref_pct = ref_counts / max(n_ref, 1.0)
        cur_pct = cur_counts / max(n_cur, 1.0)

        contrib, total_csi = _psi_from_proportions(ref_pct, cur_pct, eps=eps)
        status, status_label = classify_stability(total_csi)

        detail_df = pd.DataFrame(
            {
                "bin": bins,
                "expected_count": ref_counts.astype(int),
                "actual_count": cur_counts.astype(int),
                "expected_pct": np.round(ref_pct, 6),
                "actual_pct": np.round(cur_pct, 6),
                "pct_diff": np.round(cur_pct - ref_pct, 6),
                "csi_contrib": np.round(contrib, 6),
            }
        )
        details[col] = detail_df

        summary_rows.append(
            {
                "feature": col,
                "n_bins": len(bins),
                "csi": round(total_csi, 6),
                "status": status,
                "status_label": status_label,
                "max_bin_shift_pct": round(float(np.max(np.abs(cur_pct - ref_pct))), 6),
            }
        )

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values("csi", ascending=False)
        .reset_index(drop=True)
    )
    return summary_df, details
