"""Unit tests for Weight of Evidence (WoE), Information Value (IV), monotonic binning, and zero leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_generator import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    generate_multi_vintage_portfolio,
)
from src.woe_iv import WoEBinner, classify_iv_strength, compute_woe_iv_from_counts


def test_woe_iv_exact_hand_calculation_with_laplace_smoothing() -> None:
    """Verify Laplace-smoothed WoE and IV match closed-form hand calculation."""
    goods = np.array([90, 50, 10], dtype=float)
    bads = np.array([5, 15, 30], dtype=float)
    alpha = 0.5
    k = 3

    expected_pg = (goods + alpha) / (goods.sum() + k * alpha)
    expected_pb = (bads + alpha) / (bads.sum() + k * alpha)
    expected_woe = np.log(expected_pg / expected_pb)
    expected_iv_contrib = (expected_pg - expected_pb) * expected_woe
    expected_total_iv = float(expected_iv_contrib.sum())

    woe, iv_contrib, total_iv = compute_woe_iv_from_counts(goods, bads, smoothing=alpha)

    np.testing.assert_allclose(woe, expected_woe, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(iv_contrib, expected_iv_contrib, rtol=1e-12, atol=1e-12)
    assert total_iv == pytest.approx(expected_total_iv, rel=1e-12)
    assert total_iv > 0.0
    # Monotonically decreasing WoE as bad rate increases
    assert woe[0] > woe[1] > woe[2]


def test_iv_non_negativity_and_zero_for_identical_distributions() -> None:
    """IV must always be >= 0 (Gibbs' inequality) and == 0 when Good/Bad proportions match."""
    goods = np.array([100, 200, 300], dtype=float)
    bads = np.array([10, 20, 30], dtype=float)  # exact 10:1 ratio in every bin

    woe, iv_contrib, total_iv = compute_woe_iv_from_counts(goods, bads, smoothing=0.0)
    np.testing.assert_allclose(woe, 0.0, atol=1e-12)
    np.testing.assert_allclose(iv_contrib, 0.0, atol=1e-12)
    assert total_iv == pytest.approx(0.0, abs=1e-12)

    # Randomized stress test for non-negativity across 100 random tables
    rng = np.random.default_rng(123)
    for _ in range(100):
        g = rng.integers(0, 500, size=6)
        b = rng.integers(0, 100, size=6)
        _, contrib, total = compute_woe_iv_from_counts(g, b, smoothing=0.5)
        assert np.all(contrib >= 0.0)
        assert total >= 0.0


def test_monotonic_binning_guarantee_on_credit_portfolio() -> None:
    """All numeric features fitted with enforce_monotonic=True must have monotonic bad rates/WoE."""
    vintages = generate_multi_vintage_portfolio(seed=42)
    dev_train = vintages["dev_train"]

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
    assert np.all(iv_table["iv"] >= 0.0)
    assert np.all(iv_table["is_monotonic"])
    # Pure noise feature should be dropped by IV < 0.02
    assert "application_day_of_month" not in binner.selected_features_
    assert "credit_utilization" in binner.selected_features_
    assert "dti_ratio" in binner.selected_features_

    for feat, fb in binner.binnings_.items():
        if not fb.is_categorical:
            woe_vals = fb.summary_table["woe"].to_numpy()
            diffs = np.diff(woe_vals)
            assert np.all(diffs >= -1e-6) or np.all(diffs <= 1e-6), (
                f"Feature {feat} WoE is not monotonic: {woe_vals}"
            )


def test_zero_leakage_train_only_woe_fitting() -> None:
    """Transforming OOT/mutated data must NEVER alter bin edges or WoE maps fitted on dev_train."""
    vintages = generate_multi_vintage_portfolio(seed=42)
    dev_train = vintages["dev_train"]
    oot = vintages["oot"].copy()

    binner = WoEBinner().fit(
        dev_train[FEATURE_COLUMNS],
        dev_train["default_12m"],
        categorical_features=CATEGORICAL_FEATURES,
    )

    # Snapshot fitted edges and WoE maps immediately after train-only fit
    edges_before = {
        k: (None if v.bin_edges is None else v.bin_edges.copy())
        for k, v in binner.binnings_.items()
    }
    woe_maps_before = {k: dict(v.woe_map) for k, v in binner.binnings_.items()}
    selected_before = list(binner.selected_features_)

    # Mutate OOT wildly (extreme values, unseen category, NaN) and transform
    oot_mutated = oot[FEATURE_COLUMNS].copy()
    oot_mutated.loc[0, "dti_ratio"] = 999.0
    oot_mutated.loc[1, "annual_income"] = -5000.0
    oot_mutated.loc[2, "home_ownership"] = "UNKNOWN_TENURE"
    oot_mutated.loc[3, "credit_utilization"] = np.nan

    transformed = binner.transform(oot_mutated)
    assert not transformed.isna().any().any()
    assert transformed.loc[2, "home_ownership"] == 0.0
    assert transformed.loc[3, "credit_utilization"] == 0.0

    # Verify fitted state is byte-for-byte unchanged
    assert binner.selected_features_ == selected_before
    for k, fb in binner.binnings_.items():
        assert fb.woe_map == woe_maps_before[k]
        if edges_before[k] is None:
            assert fb.bin_edges is None
        else:
            np.testing.assert_array_equal(fb.bin_edges, edges_before[k])


def test_classify_iv_strength_bands() -> None:
    assert "Drop" in classify_iv_strength(0.01)
    assert classify_iv_strength(0.05) == "Weak"
    assert classify_iv_strength(0.18) == "Medium"
    assert classify_iv_strength(0.35) == "Strong"
    assert "Very Strong" in classify_iv_strength(0.65)
