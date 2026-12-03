"""Deterministic multi-vintage retail credit portfolio generator.

Generates three origination vintages with realistic credit underwriting features,
correlated 12-month default outcomes, and collateral-driven Loss Given Default (LGD):
  1. Development (Dev, 2023Q1-2023Q4): split strictly into Dev-Train (80%) and
     Dev-Holdout (20%) for zero-leakage scorecard development and in-time validation.
  2. Out-of-Time Validation (OOT, 2024Q1-2024Q2): stable macro regime with minor
     natural sampling variation (expected PSI < 0.10, Green).
  3. Macro-Stressed Monitoring (Stressed, 2025Q1-2025Q2): controlled macroeconomic
     deterioration (higher DTI, elevated revolving utilization, income compression,
     more recent inquiries/delinquencies, and downturn LGD uplift) so PSI >= 0.25 (Red)
     and CSI drift alerts trigger meaningfully.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "annual_income",
    "dti_ratio",
    "credit_utilization",
    "delinq_24m",
    "credit_age_months",
    "recent_inquiries_6m",
    "loan_to_income",
    "employment_years",
    "home_ownership",
    "application_day_of_month",  # intentionally unpredictive noise feature for IV selection
]

NUMERIC_FEATURES = [
    "annual_income",
    "dti_ratio",
    "credit_utilization",
    "delinq_24m",
    "credit_age_months",
    "recent_inquiries_6m",
    "loan_to_income",
    "employment_years",
    "application_day_of_month",
]

CATEGORICAL_FEATURES = ["home_ownership"]


@dataclass(frozen=True)
class VintageShiftConfig:
    """Controlled covariate & macro stress parameters for a portfolio vintage."""

    name: str
    vintage_label: str
    n_samples: int
    income_multiplier: float = 1.0
    dti_shift: float = 0.0
    utilization_shift: float = 0.0
    delinq_rate_multiplier: float = 1.0
    inquiries_shift: float = 0.0
    credit_age_shift: float = 0.0
    macro_log_odds_shock: float = 0.0
    lgd_downturn_add: float = 0.0


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def generate_vintage(
    cfg: VintageShiftConfig,
    seed: int = 42,
    start_id: int = 1,
) -> pd.DataFrame:
    """Generate a single deterministic credit origination vintage."""
    rng = np.random.default_rng(seed)
    n = cfg.n_samples

    # 1. Borrower financial & credit bureau features
    annual_income = (
        np.exp(rng.normal(loc=np.log(62_000.0), scale=0.45, size=n))
        * cfg.income_multiplier
    )
    annual_income = np.clip(annual_income, 18_000.0, 350_000.0)

    # Debt-to-income ratio (Beta scaled to [0.04, 0.72]) + shift
    dti_base = rng.beta(a=2.8, b=5.6, size=n) * 0.68 + 0.04
    dti_ratio = np.clip(dti_base + cfg.dti_shift, 0.02, 0.85)

    # Revolving credit utilization (positively correlated with DTI)
    util_latent = 0.45 * (dti_ratio - 0.25) + rng.normal(0.0, 0.22, size=n) + 0.36
    credit_utilization = np.clip(util_latent + cfg.utilization_shift, 0.01, 0.99)

    # Credit history age in months (positively correlated with income)
    age_mean = 95.0 + 25.0 * np.log(annual_income / 60_000.0) + cfg.credit_age_shift
    credit_age_months = np.clip(
        rng.normal(loc=age_mean, scale=48.0, size=n), 6.0, 360.0
    ).round(0)

    # Employment tenure in years (bounded by credit age roughly)
    emp_raw = rng.gamma(shape=2.2, scale=3.2, size=n)
    employment_years = np.clip(emp_raw, 0.0, 35.0).round(1)

    # 30+ DPD delinquencies in last 24 months (zero-inflated / overdispersed count)
    delinq_lambda = (
        (0.22 + 0.55 * np.maximum(credit_utilization - 0.45, 0.0) + 0.35 * np.maximum(dti_ratio - 0.35, 0.0))
        * cfg.delinq_rate_multiplier
    )
    delinq_24m = np.minimum(rng.poisson(lam=np.clip(delinq_lambda, 0.05, 5.0)), 6)

    # Hard credit inquiries in last 6 months
    inq_lambda = np.clip(0.85 + 1.2 * np.maximum(credit_utilization - 0.5, 0.0) + cfg.inquiries_shift, 0.1, 6.0)
    recent_inquiries_6m = np.minimum(rng.poisson(lam=inq_lambda), 8)

    # Home ownership (higher income & older credit -> higher mortgage/own rate)
    home_score = 0.65 * np.log(annual_income / 55_000.0) + 0.008 * (credit_age_months - 90.0)
    p_rent = _sigmoid(-0.20 - home_score)
    p_own = (1.0 - p_rent) * 0.28
    u_home = rng.random(n)
    home_ownership = np.where(
        u_home < p_rent,
        "RENT",
        np.where(u_home < p_rent + p_own, "OWN", "MORTGAGE"),
    )

    # Loan amount, Exposure at Default (EAD), and Loan-to-Income
    loan_amount = np.clip(
        annual_income * rng.uniform(0.08, 0.42, size=n), 2_500.0, 60_000.0
    ).round(2)
    loan_to_income = np.clip(loan_amount / annual_income, 0.02, 1.20)
    ccf = rng.uniform(0.90, 1.00, size=n)  # Credit Conversion Factor
    ead = (loan_amount * ccf).round(2)

    # Collateral ratio (0 for unsecured ~55% of book, 0.3-1.1 for partially/fully secured)
    is_secured = rng.random(n) < np.where(home_ownership == "RENT", 0.30, 0.55)
    collateral_ratio = np.where(
        is_secured,
        np.clip(rng.normal(loc=0.68, scale=0.18, size=n), 0.15, 1.15),
        0.0,
    ).round(3)

    # Pure noise feature (should have IV < 0.02 and be excluded by IV screening)
    application_day_of_month = rng.integers(1, 29, size=n)

    # 2. True 12-month Probability of Default (structural logistic DGP)
    home_effect = np.where(
        home_ownership == "RENT",
        0.34,
        np.where(home_ownership == "MORTGAGE", -0.10, -0.26),
    )

    log_odds = (
        -3.55
        - 0.72 * np.log(annual_income / 60_000.0)
        + 3.15 * (dti_ratio - 0.28)
        + 2.45 * (credit_utilization - 0.40)
        + 0.68 * delinq_24m
        - 0.0068 * (credit_age_months - 100.0)
        + 0.28 * (recent_inquiries_6m - 1.0)
        + 1.35 * (loan_to_income - 0.25)
        - 0.055 * (employment_years - 6.0)
        + home_effect
        + cfg.macro_log_odds_shock
    )
    true_pd = _sigmoid(log_odds)
    default_12m = rng.binomial(n=1, p=true_pd)

    # 3. True & Realized Loss Given Default (LGD)
    # Higher collateral coverage reduces LGD; macro stress increases downturn LGD.
    expected_lgd_mean = np.clip(
        0.62 - 0.38 * collateral_ratio + 0.08 * np.maximum(dti_ratio - 0.40, 0.0) + cfg.lgd_downturn_add,
        0.12,
        0.92,
    )
    # Beta distribution parameterized by mean and concentration kappa=18
    kappa = 18.0
    alpha_lgd = np.clip(expected_lgd_mean * kappa, 0.5, 50.0)
    beta_lgd = np.clip((1.0 - expected_lgd_mean) * kappa, 0.5, 50.0)
    realized_lgd = np.clip(rng.beta(alpha_lgd, beta_lgd), 0.05, 0.98).round(4)

    realized_loss = (default_12m * realized_lgd * ead).round(2)

    df = pd.DataFrame(
        {
            "loan_id": np.arange(start_id, start_id + n, dtype=int),
            "vintage_group": cfg.name,
            "origination_vintage": cfg.vintage_label,
            "annual_income": annual_income.round(2),
            "dti_ratio": dti_ratio.round(4),
            "credit_utilization": credit_utilization.round(4),
            "delinq_24m": delinq_24m.astype(int),
            "credit_age_months": credit_age_months.astype(int),
            "recent_inquiries_6m": recent_inquiries_6m.astype(int),
            "loan_amount": loan_amount,
            "loan_to_income": loan_to_income.round(4),
            "employment_years": employment_years,
            "home_ownership": home_ownership,
            "application_day_of_month": application_day_of_month.astype(int),
            "collateral_ratio": collateral_ratio,
            "ead": ead,
            "true_pd": true_pd.round(6),
            "default_12m": default_12m.astype(int),
            "realized_lgd": realized_lgd,
            "realized_loss": realized_loss,
        }
    )
    return df


def generate_multi_vintage_portfolio(
    seed: int = 42,
    n_dev: int = 12_000,
    n_oot: int = 4_000,
    n_stressed: int = 4_000,
    dev_train_frac: float = 0.80,
) -> Dict[str, pd.DataFrame]:
    """Generate Development (Train + Holdout), OOT, and Macro-Stressed vintages.

    Returns a dict with keys:
      - 'dev_train': in-time development training sample (strictly used for fitting)
      - 'dev_holdout': in-time development holdout sample (in-time validation)
      - 'oot': out-of-time validation sample (stable regime)
      - 'stressed': macro-stressed monitoring sample (controlled covariate shift)
    """
    dev_cfg = VintageShiftConfig(
        name="dev",
        vintage_label="2023Q1-Q4",
        n_samples=n_dev,
    )
    oot_cfg = VintageShiftConfig(
        name="oot",
        vintage_label="2024Q1-Q2",
        n_samples=n_oot,
        income_multiplier=1.01,
        dti_shift=0.005,
        utilization_shift=0.008,
        delinq_rate_multiplier=1.02,
        inquiries_shift=0.04,
        credit_age_shift=1.0,
        macro_log_odds_shock=0.0,
        lgd_downturn_add=0.005,
    )
    stressed_cfg = VintageShiftConfig(
        name="stressed",
        vintage_label="2025Q1-Q2",
        n_samples=n_stressed,
        income_multiplier=0.84,
        dti_shift=0.095,
        utilization_shift=0.145,
        delinq_rate_multiplier=1.55,
        inquiries_shift=0.75,
        credit_age_shift=-10.0,
        macro_log_odds_shock=0.22,
        lgd_downturn_add=0.09,
    )

    dev_df = generate_vintage(dev_cfg, seed=seed, start_id=1)
    oot_df = generate_vintage(oot_cfg, seed=seed + 101, start_id=1 + n_dev)
    stressed_df = generate_vintage(
        stressed_cfg, seed=seed + 202, start_id=1 + n_dev + n_oot
    )

    # Stratified deterministic split of Dev into dev_train and dev_holdout
    rng = np.random.default_rng(seed + 17)
    train_idx = []
    holdout_idx = []
    for label in (0, 1):
        cls_idx = rng.permutation(dev_df.index[dev_df["default_12m"] == label].to_numpy())
        cut = int(round(len(cls_idx) * dev_train_frac))
        train_idx.append(cls_idx[:cut])
        holdout_idx.append(cls_idx[cut:])

    train_idx_all = np.sort(np.concatenate(train_idx))
    holdout_idx_all = np.sort(np.concatenate(holdout_idx))

    dev_train = dev_df.loc[train_idx_all].reset_index(drop=True)
    dev_holdout = dev_df.loc[holdout_idx_all].reset_index(drop=True)

    return {
        "dev_train": dev_train,
        "dev_holdout": dev_holdout,
        "oot": oot_df,
        "stressed": stressed_df,
    }


def generate_custom_stress_vintage(
    n_samples: int = 4_000,
    income_multiplier: float = 0.85,
    dti_shift: float = 0.08,
    utilization_shift: float = 0.12,
    delinq_rate_multiplier: float = 1.40,
    inquiries_shift: float = 0.50,
    lgd_downturn_add: float = 0.08,
    seed: int = 999,
) -> pd.DataFrame:
    """Generate a custom stressed vintage for interactive Streamlit stress testing."""
    cfg = VintageShiftConfig(
        name="custom_stress",
        vintage_label="Custom Stress",
        n_samples=n_samples,
        income_multiplier=income_multiplier,
        dti_shift=dti_shift,
        utilization_shift=utilization_shift,
        delinq_rate_multiplier=delinq_rate_multiplier,
        inquiries_shift=inquiries_shift,
        credit_age_shift=-6.0,
        macro_log_odds_shock=0.15,
        lgd_downturn_add=lgd_downturn_add,
    )
    return generate_vintage(cfg, seed=seed, start_id=100_000)
