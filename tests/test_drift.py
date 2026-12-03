"""Unit tests for PSI and CSI model drift detection."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_generator import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    generate_multi_vintage_portfolio,
)
from src.drift import classify_stability, compute_csi, compute_psi
from src.scorecard import PDScorecard
from src.woe_iv import WoEBinner


def test_psi_is_exactly_zero_for_identical_distributions() -> None:
    """PSI of a score distribution against itself must equal 0.0 identically."""
    rng = np.random.default_rng(7)
    scores = rng.normal(loc=590.0, scale=30.0, size=5_000)

    res = compute_psi(scores, scores, n_bins=10)
    assert res.psi == 0.0
    assert res.status == "green"
    assert np.all(res.bin_table["psi_contrib"].to_numpy() == 0.0)


def test_psi_triggers_red_alert_under_synthetic_shift() -> None:
    """Controlled mean shift of 1.5 SD must trigger PSI >= 0.25 (Red alert)."""
    rng = np.random.default_rng(42)
    ref_scores = rng.normal(loc=600.0, scale=30.0, size=5_000)
    stable_scores = rng.normal(loc=600.5, scale=30.0, size=5_000)
    shifted_scores = rng.normal(loc=555.0, scale=30.0, size=5_000)

    res_stable = compute_psi(ref_scores, stable_scores, n_bins=10)
    res_shifted = compute_psi(ref_scores, shifted_scores, edges=res_stable.edges)

    assert res_stable.psi < 0.10
    assert res_stable.status == "green"
    assert res_shifted.psi >= 0.25
    assert res_shifted.status == "red"


def test_portfolio_psi_and_csi_oot_green_vs_stressed_red() -> None:
    """Portfolio OOT vintage must be Green (PSI < 0.10) and Stressed must be Red (PSI >= 0.25)."""
    vintages = generate_multi_vintage_portfolio(seed=42)
    dev_train = vintages["dev_train"]
    oot = vintages["oot"]
    stressed = vintages["stressed"]

    binner = WoEBinner().fit(
        dev_train[FEATURE_COLUMNS],
        dev_train["default_12m"],
        categorical_features=CATEGORICAL_FEATURES,
    )
    sc = PDScorecard().fit(dev_train[FEATURE_COLUMNS], dev_train["default_12m"], binner=binner)

    dev_scores = sc.predict_score(dev_train[FEATURE_COLUMNS])
    oot_scores = sc.predict_score(oot[FEATURE_COLUMNS])
    stressed_scores = sc.predict_score(stressed[FEATURE_COLUMNS])

    psi_oot = compute_psi(dev_scores, oot_scores, n_bins=10)
    psi_stressed = compute_psi(dev_scores, stressed_scores, edges=psi_oot.edges)

    assert psi_oot.psi < 0.10
    assert psi_oot.status == "green"
    assert psi_stressed.psi >= 0.25
    assert psi_stressed.status == "red"

    # CSI checks: OOT all green; Stressed flags shifted features (dti_ratio, credit_utilization)
    csi_oot, _ = compute_csi(binner, dev_train, oot)
    csi_stressed, _ = compute_csi(binner, dev_train, stressed)

    assert (csi_oot["status"] == "green").all()
    assert (csi_stressed["status"] == "red").sum() >= 2
    dti_row = csi_stressed.loc[csi_stressed["feature"] == "dti_ratio"].iloc[0]
    util_row = csi_stressed.loc[csi_stressed["feature"] == "credit_utilization"].iloc[0]
    assert dti_row["csi"] >= 0.25 and dti_row["status"] == "red"
    assert util_row["csi"] >= 0.25 and util_row["status"] == "red"


def test_traffic_light_thresholds() -> None:
    assert classify_stability(0.0)[0] == "green"
    assert classify_stability(0.0999)[0] == "green"
    assert classify_stability(0.10)[0] == "amber"
    assert classify_stability(0.2499)[0] == "amber"
    assert classify_stability(0.25)[0] == "red"
    assert classify_stability(1.20)[0] == "red"
