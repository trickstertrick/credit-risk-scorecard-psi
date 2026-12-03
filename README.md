# Credit Risk Scorecard (WoE/IV, PD–LGD–Expected Loss) & PSI/CSI Model Drift Monitor

An end-to-end, Basel/SR 11-7–aligned **retail credit risk modeling and model risk management (MRM)** workbench built in Python. The project implements monotonic **Weight of Evidence (WoE)** binning, **Information Value (IV)** feature screening, a **Points-to-Double-the-Odds (PDO)** Probability of Default (PD) scorecard, collateral-driven **Loss Given Default (LGD)** & **Expected Loss ($\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}$)** estimation, and automated **Population Stability Index (PSI)** / **Characteristic Stability Index (CSI)** drift monitoring across multi-vintage credit portfolios.

---

## Business & Statistical Objectives

1. **Zero-Leakage Development & Multi-Vintage Validation**: Simulate a deterministic (`seed=42`) 20,000-loan retail credit portfolio spanning **Development (2023Q1–Q4, split 80/20 into Dev-Train & Dev-Holdout)**, **Out-of-Time Validation (2024Q1–Q2)**, and a **Macro-Stressed Monitoring vintage (2025Q1–Q2)** with controlled macroeconomic deterioration (higher DTI, higher revolving utilization, lower income, elevated inquiries/delinquencies, and downturn LGD uplift).
2. **Interpretable Monotonic WoE / IV Transformation**: Fit Laplace-smoothed ($\alpha = 0.5$) WoE mappings and monotonic numeric bins strictly on `dev_train`, automatically rejecting unpredictive noise features ($\text{IV} < 0.02$).
3. **Industry-Standard PDO Credit Scorecard**: Calibrate a Logistic Regression PD model on WoE features and convert log-odds into an additive scorecard point table (**PDO = 20**, **Base Score = 600 at 50:1 Good:Bad odds**; $\text{Factor} = 28.853901$, $\text{Offset} = 487.122876$, $\text{Base Points} = 571.5213$).
4. **Portfolio Expected Loss & Calibration Diagnostics**: Validate both discrimination (**ROC-AUC, Gini, KS**) and probability calibration (**Brier Score, ECE, Hosmer-Lemeshow goodness-of-fit test**), and quantify Expected Loss vs. Realized Loss across normal and stressed macro regimes.
5. **Automated Drift Monitoring (PSI & CSI)**: Track score stability (PSI) and feature-level drift attribution (CSI) under standard banking traffic-light thresholds (**Green** $< 0.10$, **Amber** $0.10\text{–}0.25$, **Red** $\ge 0.25$).

---

## Mathematical Highlights

- **Laplace-Smoothed Weight of Evidence & Information Value**:
  $$p_i^{\text{good}} = \frac{G_i + \alpha}{G + K\alpha}, \qquad p_i^{\text{bad}} = \frac{B_i + \alpha}{B + K\alpha}$$
  $$\text{WoE}_i = \ln\!\left(\frac{p_i^{\text{good}}}{p_i^{\text{bad}}}\right), \qquad \text{IV} = \sum_{i=1}^{K} \left(p_i^{\text{good}} - p_i^{\text{bad}}\right)\text{WoE}_i \ge 0$$
- **PDO Scorecard Scaling & Additive Point Decomposition**:
  $$\text{Factor} = \frac{\text{PDO}}{\ln 2}, \qquad \text{Offset} = \text{BaseScore} - \text{Factor}\cdot\ln(\text{BaseOdds})$$
  $$\text{Score}(x) = \underbrace{\left(\text{Offset} - \text{Factor}\cdot\beta_0\right)}_{\text{BasePoints}} + \sum_{j=1}^{p} \underbrace{\left(-\text{Factor}\cdot\beta_j\cdot\text{WoE}_{j,b(x_j)}\right)}_{\text{Points}_{j,b}}$$
  Point-table reconstruction matches the direct logistic log-odds score to machine precision (max absolute error $= 3.41 \times 10^{-13}$).
- **Expected Loss**:
  $$\text{EL} = \sum_{i=1}^{N} \widehat{\text{PD}}_i \times \widehat{\text{LGD}}_i \times \text{EAD}_i$$
- **Population & Characteristic Stability Index (PSI / CSI)**:
  $$\text{PSI} = \sum_{b=1}^{B} \left(A_b - E_b\right)\ln\!\left(\frac{A_b}{E_b}\right)$$

---

## Verified Results (`outputs/metrics.json`, `seed=42`)

### 1. Feature Selection & Information Value (Fit Strictly on `dev_train`, $n = 9{,}600$)

9 of 10 candidate features pass the $\text{IV} \ge 0.02$ threshold, with 100% monotonic risk ordering across all numeric features; the pure noise feature `application_day_of_month` ($\text{IV} = 0.004075$) is automatically dropped.

| Rank | Feature | Type | Bins | IV | Predictive Power | Monotonic Direction | Selected |
|---:|---|---|---:|---:|---|---|---|
| 1 | `credit_utilization` | numeric | 8 | `0.3927` | Strong | `increasing_risk` | Yes |
| 2 | `dti_ratio` | numeric | 8 | `0.2360` | Medium | `increasing_risk` | Yes |
| 3 | `credit_age_months` | numeric | 7 | `0.2080` | Medium | `decreasing_risk` | Yes |
| 4 | `delinq_24m` | numeric | 2 | `0.1760` | Medium | `increasing_risk` | Yes |
| 5 | `annual_income` | numeric | 6 | `0.1343` | Medium | `decreasing_risk` | Yes |
| 6 | `recent_inquiries_6m` | numeric | 4 | `0.1189` | Medium | `increasing_risk` | Yes |
| 7 | `home_ownership` | categorical | 3 | `0.0977` | Weak | `categorical` | Yes |
| 8 | `employment_years` | numeric | 5 | `0.0739` | Weak | `decreasing_risk` | Yes |
| 9 | `loan_to_income` | numeric | 5 | `0.0201` | Weak | `increasing_risk` | Yes |
| 10 | `application_day_of_month` | numeric | 4 | `0.0041` | Unpredictive (Drop) | `decreasing_risk` | **No** |

![Information Value Ranking](outputs/figures/iv_ranking.png)

### 2. PD Discrimination & Calibration Validation Across Vintages

| Vintage | Loans ($N$) | Defaults | Obs. DR | Mean Pred. PD | ROC-AUC | Gini | KS | Brier | ECE | HL $\chi^2$ (df=8) | HL $p$-value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev-Train (2023)** | 9,600 | 488 | 5.08% | 5.08% | `0.7864` | `0.5728` | `0.4327` | `0.0444` | `0.0061` | 9.5523 | `0.2979` |
| **Dev-Holdout (2023)** | 2,400 | 122 | 5.08% | 4.91% | `0.7483` | `0.4965` | `0.3833` | `0.0447` | `0.0074` | 7.9975 | `0.4337` |
| **OOT Validation (2024)** | 4,000 | 202 | 5.05% | 4.96% | `0.7408` | `0.4816` | `0.3780` | `0.0448` | `0.0086` | 14.0023 | `0.0817` |
| **Macro-Stressed (2025)** | 4,000 | 725 | 18.13% | 14.13% | `0.7853` | `0.5705` | `0.4447` | `0.1251` | `0.0399` | 68.7013 | `0.0000` |

- **In-Time & OOT Calibration**: Both Dev-Holdout ($p = 0.4337$) and OOT ($p = 0.0817$) pass the Hosmer-Lemeshow goodness-of-fit test at $\alpha = 0.05$ with low Expected Calibration Error ($\text{ECE} \le 0.0086$).
- **Macro-Stress Breakdown**: Under the 2025 stressed regime, rank-ordering remains strong ($\text{AUC} = 0.7853$), but unrecalibrated through-the-cycle PD under-predicts the 18.13% observed default rate ($\text{calibration ratio} = 0.7797$, $\text{HL } p < 0.0001$), illustrating why macro-overlay recalibration is essential.

![ROC and KS Curves](outputs/figures/roc_ks_curves.png)
![Calibration Curve](outputs/figures/calibration_curve.png)

### 3. Expected Loss ($\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}$) Portfolio Comparison

| Vintage | Mean Score | Total EAD | Predicted EL | Realized Loss | EL Rate | Realized Loss Rate | EL Coverage | Mean Pred. LGD | Realized Default LGD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev-Train** | 586.89 | $155,394,494.76 | $3,612,695.26 | $3,587,188.81 | 2.32% | 2.31% | 100.71% | 49.70% | 50.69% |
| **Dev-Holdout** | 587.77 | $38,101,324.05 | $870,077.47 | $898,900.14 | 2.28% | 2.36% | 96.79% | 49.40% | 52.56% |
| **OOT Validation** | 587.17 | $65,899,395.11 | $1,509,885.90 | $1,549,247.65 | 2.29% | 2.35% | 97.46% | 49.97% | 54.27% |
| **Macro-Stressed** | 550.60 | $54,242,765.53 | $3,593,923.28 | $5,451,320.48 | 6.63% | 10.05% | 65.93% | 50.49% | 60.58% |

On normal vintages (Dev-Holdout and OOT), predicted Expected Loss tracks realized credit losses within ~2.5–3.2% (`96.79%` and `97.46%` coverage). Under the macro-stressed regime, simultaneous PD shock and downturn LGD expansion (`60.58%` realized vs. `50.49%` predicted) create a **$1.86M reserve shortfall** (`65.93%` coverage), demonstrating the practical value of Basel downturn LGD and IFRS 9 forward-looking macro adjustments.

### 4. Population & Characteristic Stability Monitoring (PSI / CSI)

- **Score PSI (vs. Dev-Train Reference)**:
  - **Dev-Holdout**: `0.005285` — **GREEN** (Stable $< 0.10$)
  - **OOT Validation (2024)**: `0.002250` — **GREEN** (Stable $< 0.10$, `0` Red / `0` Amber CSI features)
  - **Macro-Stressed (2025)**: `1.199184` — **RED** (Significant Drift $\ge 0.25$, mean score drops `-36.29` pts from `586.89` to `550.60`)
- **Macro-Stressed Feature CSI Attribution**:
  - **Red Alert ($\ge 0.25$, 3 features)**: `dti_ratio` (`1.2089`), `credit_utilization` (`0.6560`), `recent_inquiries_6m` (`0.4706`)
  - **Amber Alert ($0.10\text{–}0.25$, 2 features)**: `delinq_24m` (`0.1293`), `annual_income` (`0.1270`)
  - **Green ($< 0.10$, 4 features)**: `credit_age_months` (`0.0714`), `home_ownership` (`0.0103`), `employment_years` (`0.0035`), `loan_to_income` (`0.0008`)

![PSI Score Drift and CSI Feature Attribution](outputs/figures/psi_score_drift.png)

---

## Project Structure

```text
credit-risk-scorecard-psi/
├── app.py                        # Interactive Streamlit Credit Scorecard & PSI Drift Monitor
├── requirements.txt
├── src/
│   ├── data_generator.py         # Deterministic (seed=42) multi-vintage credit portfolio generator
│   ├── woe_iv.py                 # Monotonic WoE binning, Laplace smoothing, IV ranking (zero-leakage)
│   ├── scorecard.py              # PD Logistic Scorecard (PDO=20, Base=600@50:1), calibration & EL/LGD
│   ├── drift.py                  # PSI & CSI stability engine with Green/Amber/Red thresholds
│   ├── visualize.py              # Publication-grade figures (IV, ROC/KS, Calibration, PSI/CSI)
│   └── run_pipeline.py           # End-to-end deterministic runner exporting metrics.json, CSVs & PNGs
├── outputs/
│   ├── metrics.json              # Full verified metrics payload
│   ├── iv_table.csv              # Feature IV selection & monotonicity table
│   ├── scorecard_points.csv      # Complete additive PDO scorecard points table
│   ├── drift_report.csv          # OOT vs. Stressed CSI comparison table
│   └── figures/                  # Generated 300-DPI PNG charts
└── tests/
    ├── test_woe_iv.py            # Hand-verified WoE/IV math, non-negativity, monotonicity, zero leakage
    ├── test_scorecard.py         # PDO scaling identities, additive point reconstruction, metric bounds, EL
    ├── test_drift.py             # PSI=0 identity, synthetic & portfolio shift alerts, CSI attribution
    └── test_pipeline.py          # Deterministic reproducibility, output integrity & app syntax checks
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the end-to-end deterministic pipeline (regenerates outputs/metrics.json, CSVs & figures)
python -m src.run_pipeline

# 3. Run the automated verification suite
pytest -v

# 4. Launch the interactive Streamlit Credit Scorecard & Drift Monitor
streamlit run app.py
```
