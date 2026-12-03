"""Unit tests for PDO scorecard scaling, PD validation metrics, and Expected Loss."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_generator import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    generate_multi_vintage_portfolio,
)
from src.scorecard import (
    LGDModel,
    PDScorecard,
    compute_expected_loss_summary,
    evaluate_pd_model,
    odds_to_score,
    pd_to_score,
)
from src.woe_iv import WoEBinner


def test_pdo_scaling_exact_identities() -> None:
    """Verify PDO = 20, Base Score = 600 @ 50:1 Good:Bad odds scaling identities."""
    # Exact base point
    assert odds_to_score(50.0, pdo=20.0, base_score=600.0, base_odds=50.0) == pytest.approx(
        600.0, abs=1e-12
    )
    # Doubling odds (+100%) adds exactly +PDO (+20 points)
    assert odds_to_score(100.0, pdo=20.0, base_score=600.0, base_odds=50.0) == pytest.approx(
        620.0, abs=1e-12
    )
    # Quadrupling odds adds +2*PDO (+40 points)
    assert odds_to_score(200.0, pdo=20.0, base_score=600.0, base_odds=50.0) == pytest.approx(
        640.0, abs=1e-12
    )
    # Halving odds (-50%) subtracts exactly -PDO (-20 points)
    assert odds_to_score(25.0, pdo=20.0, base_score=600.0, base_odds=50.0) == pytest.approx(
        580.0, abs=1e-12
    )

    # PD -> Score consistency: odds = 50:1 corresponds to PD = 1 / 51
    pd_at_50 = 1.0 / 51.0
    pd_at_100 = 1.0 / 101.0
    assert pd_to_score(pd_at_50, pdo=20.0, base_score=600.0, base_odds=50.0) == pytest.approx(
        600.0, abs=1e-10
    )
    assert pd_to_score(pd_at_100, pdo=20.0, base_score=600.0, base_odds=50.0) == pytest.approx(
        620.0, abs=1e-10
    )


def test_scorecard_additive_points_match_log_odds_score() -> None:
    """Sum of BasePoints + feature bin points must equal direct PDO logistic score exactly."""
    vintages = generate_multi_vintage_portfolio(seed=42)
    dev_train = vintages["dev_train"]
    oot = vintages["oot"]

    binner = WoEBinner().fit(
        dev_train[FEATURE_COLUMNS],
        dev_train["default_12m"],
        categorical_features=CATEGORICAL_FEATURES,
    )
    sc = PDScorecard(pdo=20.0, base_score=600.0, base_odds=50.0).fit(
        dev_train[FEATURE_COLUMNS], dev_train["default_12m"], binner=binner
    )

    direct_scores = sc.predict_score(oot[FEATURE_COLUMNS])
    point_scores = sc.predict_score_from_points(oot[FEATURE_COLUMNS])
    proba_scores = pd_to_score(sc.predict_pd(oot[FEATURE_COLUMNS]), pdo=20.0, base_score=600.0, base_odds=50.0)

    np.testing.assert_allclose(direct_scores, point_scores, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(direct_scores, proba_scores, rtol=1e-8, atol=1e-8)

    # Higher credit score must strictly correspond to lower PD
    order = np.argsort(direct_scores)
    sorted_pds = sc.predict_pd(oot[FEATURE_COLUMNS])[order]
    assert np.all(np.diff(sorted_pds) <= 1e-12)


def test_pd_validation_metric_bounds_and_gini_identity() -> None:
    """Verify ROC-AUC, Gini = 2*AUC - 1, KS, Brier, ECE, and Hosmer-Lemeshow bounds."""
    vintages = generate_multi_vintage_portfolio(seed=42)
    dev_train = vintages["dev_train"]
    oot = vintages["oot"]

    binner = WoEBinner().fit(
        dev_train[FEATURE_COLUMNS],
        dev_train["default_12m"],
        categorical_features=CATEGORICAL_FEATURES,
    )
    sc = PDScorecard().fit(dev_train[FEATURE_COLUMNS], dev_train["default_12m"], binner=binner)
    p_oot = sc.predict_pd(oot[FEATURE_COLUMNS])
    m = evaluate_pd_model(oot["default_12m"].to_numpy(), p_oot)

    assert 0.5 < m["roc_auc"] <= 1.0
    assert m["gini"] == pytest.approx(2.0 * m["roc_auc"] - 1.0, abs=1e-5)
    assert 0.0 <= m["ks_stat"] <= 1.0
    assert 0.0 <= m["brier_score"] <= 1.0
    assert 0.0 <= m["ece"] <= 1.0
    assert 0.0 <= m["hosmer_lemeshow_pvalue"] <= 1.0
    assert m["hosmer_lemeshow_stat"] >= 0.0
    # Well-calibrated OOT model should pass Hosmer-Lemeshow at 5% significance
    assert m["hosmer_lemeshow_pvalue"] > 0.05


def test_expected_loss_identity_and_lgd_bounds() -> None:
    """Verify EL = sum(PD * LGD * EAD) exactly and predicted LGD lies in (0, 1)."""
    vintages = generate_multi_vintage_portfolio(seed=42)
    dev_train = vintages["dev_train"]
    oot = vintages["oot"]

    binner = WoEBinner().fit(
        dev_train[FEATURE_COLUMNS],
        dev_train["default_12m"],
        categorical_features=CATEGORICAL_FEATURES,
    )
    sc = PDScorecard().fit(dev_train[FEATURE_COLUMNS], dev_train["default_12m"], binner=binner)
    lgd_model = LGDModel().fit(dev_train)

    pd_pred = sc.predict_pd(oot[FEATURE_COLUMNS])
    lgd_pred = lgd_model.predict(oot)

    assert np.all((lgd_pred >= 0.05) & (lgd_pred <= 0.95))

    summary = compute_expected_loss_summary(oot, pd_pred, lgd_pred)
    manual_el = float(np.sum(pd_pred * lgd_pred * oot["ead"].to_numpy()))
    assert summary["total_expected_loss"] == pytest.approx(manual_el, abs=0.02)
    assert summary["total_expected_loss"] > 0.0
    assert summary["total_realized_loss"] > 0.0
