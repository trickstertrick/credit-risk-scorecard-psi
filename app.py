"""Interactive Credit Risk Scorecard (WoE/IV, PD-LGD-EL) & PSI/CSI Drift Monitor.

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import FEATURE_COLUMNS, generate_custom_stress_vintage
from src.drift import compute_csi, compute_psi
from src.run_pipeline import run_full_pipeline
from src.scorecard import compute_ece, compute_expected_loss_summary, evaluate_pd_model


st.set_page_config(
    page_title="Credit Risk Scorecard & PSI Drift Monitor",
    page_icon="🏦",
    layout="wide",
)


@st.cache_resource(show_spinner="Fitting zero-leakage WoE/IV Scorecard & LGD models...")
def load_pipeline_artifacts() -> Dict[str, Any]:
    return run_full_pipeline(seed=42, save_outputs=False)


def _status_badge(status: str, value: float) -> str:
    if status == "green":
        return f"🟢 GREEN ({value:.4f} — Stable)"
    if status == "amber":
        return f"🟡 AMBER ({value:.4f} — Moderate Shift)"
    return f"🔴 RED ({value:.4f} — Significant Drift)"


def main() -> None:
    st.title("🏦 Credit Risk Scorecard (WoE/IV, PD–LGD–EL) & PSI Drift Monitor")
    st.caption(
        "Basel / Retail Banking Risk Workbench · Monotonic WoE Binning · PDO=20 (Base 600 @ 50:1 Odds) · "
        "Zero-Leakage Train-Only Calibration · PSI/CSI Population Stability Monitoring"
    )

    artifacts = load_pipeline_artifacts()
    metrics = artifacts["metrics"]
    vintages = artifacts["vintages"]
    binner = artifacts["binner"]
    scorecard = artifacts["scorecard"]
    lgd_model = artifacts["lgd_model"]
    scores_by_split = artifacts["scores_by_split"]
    psi_oot = artifacts["psi_oot"]
    psi_stressed = artifacts["psi_stressed"]
    csi_oot = artifacts["csi_oot"]
    csi_stressed = artifacts["csi_stressed"]

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Portfolio & Expected Loss",
            "🧮 WoE / IV & PDO Scorecard",
            "👤 Live Applicant Scorer",
            "🚨 PSI / CSI Drift & Stress Simulator",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: PORTFOLIO OVERVIEW, VALIDATION & EXPECTED LOSS
    # -------------------------------------------------------------------------
    with tab1:
        oot_pd = metrics["pd_validation"]["oot"]
        oot_el = metrics["expected_loss"]["oot"]
        str_el = metrics["expected_loss"]["stressed"]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("OOT ROC-AUC", f"{oot_pd['roc_auc']:.4f}", f"Gini {oot_pd['gini']:.4f}")
        c2.metric("OOT KS Statistic", f"{oot_pd['ks_stat']:.4f}", f"ECE {oot_pd['ece']:.4f}")
        c3.metric("OOT HL p-value", f"{oot_pd['hosmer_lemeshow_pvalue']:.4f}", "Calibrated (>0.05)")
        c4.metric(
            "OOT Expected Loss",
            f"${oot_el['total_expected_loss']:,.0f}",
            f"Coverage {oot_el['el_coverage_ratio']*100:.1f}%",
        )
        c5.metric(
            "Stressed EL Shortfall",
            f"${str_el['total_realized_loss'] - str_el['total_expected_loss']:,.0f}",
            f"Coverage {str_el['el_coverage_ratio']*100:.1f}%",
            delta_color="inverse",
        )

        st.subheader("Multi-Vintage PD Validation & Expected Loss Comparison")
        rows = []
        label_map = {
            "dev_train": "Dev-Train (2023, Fit)",
            "dev_holdout": "Dev-Holdout (2023, In-Time)",
            "oot": "OOT Validation (2024)",
            "stressed": "Macro-Stressed (2025)",
        }
        for key, label in label_map.items():
            pm = metrics["pd_validation"][key]
            el = metrics["expected_loss"][key]
            sc = metrics["score_distributions"][key]
            rows.append(
                {
                    "Vintage": label,
                    "Loans": pm["n_samples"],
                    "Obs DR": f"{pm['observed_default_rate']*100:.2f}%",
                    "Pred PD": f"{pm['mean_predicted_pd']*100:.2f}%",
                    "ROC-AUC": pm["roc_auc"],
                    "Gini": pm["gini"],
                    "KS": pm["ks_stat"],
                    "Brier": pm["brier_score"],
                    "ECE": pm["ece"],
                    "HL p-val": pm["hosmer_lemeshow_pvalue"],
                    "Mean Score": sc["mean_score"],
                    "Predicted EL ($)": el["total_expected_loss"],
                    "Realized Loss ($)": el["total_realized_loss"],
                    "EL Coverage": f"{el['el_coverage_ratio']*100:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**Predicted EL vs. Realized Loss by Vintage**")
            el_plot_df = pd.DataFrame(
                [
                    {
                        "Vintage": label_map[k],
                        "Type": "Predicted Expected Loss",
                        "Amount ($M)": metrics["expected_loss"][k]["total_expected_loss"] / 1e6,
                    }
                    for k in ("dev_holdout", "oot", "stressed")
                ]
                + [
                    {
                        "Vintage": label_map[k],
                        "Type": "Realized Loss",
                        "Amount ($M)": metrics["expected_loss"][k]["total_realized_loss"] / 1e6,
                    }
                    for k in ("dev_holdout", "oot", "stressed")
                ]
            )
            fig_el = px.bar(
                el_plot_df,
                x="Vintage",
                y="Amount ($M)",
                color="Type",
                barmode="group",
                color_discrete_map={
                    "Predicted Expected Loss": "#1B365D",
                    "Realized Loss": "#B91C1C",
                },
            )
            fig_el.update_layout(height=360, margin=dict(t=20, b=20))
            st.plotly_chart(fig_el, use_container_width=True)

        with col_r:
            st.markdown("**Reliability Diagram (Predicted PD vs. Observed Default Rate)**")
            fig_cal = go.Figure()
            for key, color in (("dev_holdout", "#1B365D"), ("oot", "#0F766E"), ("stressed", "#B91C1C")):
                df_v = vintages[key]
                p_v = scorecard.predict_pd(df_v[FEATURE_COLUMNS])
                _, cal_df = compute_ece(df_v["default_12m"].to_numpy(), p_v, n_bins=10)
                fig_cal.add_trace(
                    go.Scatter(
                        x=cal_df["mean_pred_pd"],
                        y=cal_df["observed_dr"],
                        mode="lines+markers",
                        name=label_map[key],
                        line=dict(color=color, width=2.2),
                    )
                )
            fig_cal.add_trace(
                go.Scatter(
                    x=[0, 0.55],
                    y=[0, 0.55],
                    mode="lines",
                    name="Perfect Calibration",
                    line=dict(color="#64748B", dash="dot"),
                )
            )
            fig_cal.update_layout(
                xaxis_title="Mean Predicted PD (Decile)",
                yaxis_title="Observed Default Rate",
                height=360,
                margin=dict(t=20, b=20),
            )
            st.plotly_chart(fig_cal, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 2: WOE / IV & PDO SCORECARD POINTS TABLE
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader("Information Value (IV) Feature Selection & Monotonic WoE Binning")
        iv_df = binner.get_iv_table()

        col_iv_l, col_iv_r = st.columns([1.2, 1.0])
        with col_iv_l:
            fig_iv = px.bar(
                iv_df.sort_values("iv", ascending=True),
                x="iv",
                y="feature",
                orientation="h",
                color="selected",
                color_discrete_map={True: "#0F766E", False: "#94A3B8"},
                text_auto=".4f",
            )
            fig_iv.add_vline(x=0.02, line_dash="dash", line_color="#B91C1C")
            fig_iv.add_vline(x=0.10, line_dash="dot", line_color="#D97706")
            fig_iv.add_vline(x=0.30, line_dash="dashdot", line_color="#1B365D")
            fig_iv.update_layout(
                height=400,
                xaxis_title="Information Value (IV)",
                yaxis_title="",
                showlegend=False,
                margin=dict(t=20, b=20),
            )
            st.plotly_chart(fig_iv, use_container_width=True)
        with col_iv_r:
            st.dataframe(iv_df, use_container_width=True, hide_index=True, height=400)

        st.subheader("Bin-Level WoE & PDO Scorecard Points Inspector")
        selected_feat = st.selectbox("Select scorecard feature", options=scorecard.features_)
        sc_table = scorecard.get_scorecard_table()
        feat_tbl = sc_table.loc[sc_table["feature"] == selected_feat].drop(columns=["points_exact"])

        c_b1, c_b2 = st.columns([1.1, 1.0])
        with c_b1:
            fig_woe = go.Figure()
            fig_woe.add_trace(
                go.Bar(
                    x=feat_tbl["bin"],
                    y=feat_tbl["woe"],
                    name="WoE",
                    marker_color=["#0F766E" if w >= 0 else "#B91C1C" for w in feat_tbl["woe"]],
                )
            )
            fig_woe.add_trace(
                go.Scatter(
                    x=feat_tbl["bin"],
                    y=feat_tbl["bad_rate"],
                    name="Bad Rate",
                    yaxis="y2",
                    mode="lines+markers",
                    line=dict(color="#1B365D", width=2.5),
                )
            )
            fig_woe.update_layout(
                title=f"Monotonic WoE & Bad Rate — {selected_feat}",
                yaxis=dict(title="Weight of Evidence (WoE)"),
                yaxis2=dict(title="Observed Bad Rate", overlaying="y", side="right", tickformat=".1%"),
                height=360,
                margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig_woe, use_container_width=True)
        with c_b2:
            st.info(
                f"**PDO Scaling Formula**: PDO = {scorecard.pdo:.0f}, "
                f"Base Score = {scorecard.base_score:.0f} @ {scorecard.base_odds:.0f}:1 odds → "
                f"Factor = {scorecard.factor_:.4f}, Offset = {scorecard.offset_:.2f}, "
                f"**Base Points = {scorecard.base_points_:.2f}**"
            )
            st.dataframe(feat_tbl, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 3: LIVE APPLICANT CREDIT SCORER
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader("Interactive Retail Borrower Underwriting & EL Calculator")
        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            annual_income = st.slider("Annual Income ($)", 20_000, 250_000, 72_000, step=2_000)
            dti_ratio = st.slider("Debt-to-Income Ratio (DTI)", 0.05, 0.75, 0.24, step=0.01)
            credit_util = st.slider("Revolving Credit Utilization", 0.02, 0.98, 0.32, step=0.01)
        with col_in2:
            delinq_24m = st.selectbox("30+ DPD Delinquencies (24m)", [0, 1, 2, 3, 4], index=0)
            credit_age = st.slider("Credit History Age (Months)", 12, 300, 110, step=6)
            inquiries_6m = st.slider("Hard Credit Inquiries (6m)", 0, 6, 1, step=1)
        with col_in3:
            loan_amount = st.slider("Requested Loan Amount ($)", 3_000, 50_000, 15_000, step=1_000)
            emp_years = st.slider("Employment Tenure (Years)", 0.0, 30.0, 7.0, step=0.5)
            home_own = st.selectbox("Home Ownership", ["MORTGAGE", "OWN", "RENT"], index=0)
            collateral_ratio = st.slider("Collateral Coverage Ratio", 0.0, 1.1, 0.50, step=0.05)

        applicant = {
            "annual_income": float(annual_income),
            "dti_ratio": float(dti_ratio),
            "credit_utilization": float(credit_util),
            "delinq_24m": int(delinq_24m),
            "credit_age_months": int(credit_age),
            "recent_inquiries_6m": int(inquiries_6m),
            "loan_to_income": float(loan_amount) / float(annual_income),
            "employment_years": float(emp_years),
            "home_ownership": home_own,
            "application_day_of_month": 15,
            "collateral_ratio": float(collateral_ratio),
        }
        scored = scorecard.score_applicant(applicant)
        pred_lgd = float(lgd_model.predict(pd.DataFrame([applicant]))[0])
        ead = float(loan_amount) * 0.95
        expected_loss = scored["predicted_pd"] * pred_lgd * ead

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("PDO Credit Score", f"{scored['credit_score']:.1f}", scored["risk_grade"])
        m2.metric("12-Month PD", f"{scored['predicted_pd']*100:.2f}%", f"Odds {scored['good_to_bad_odds']:.1f}:1")
        m3.metric("Predicted LGD", f"{pred_lgd*100:.1f}%", f"Collateral {collateral_ratio*100:.0f}%")
        m4.metric("Exposure (EAD)", f"${ead:,.0f}")
        m5.metric("Expected Loss (EL)", f"${expected_loss:,.2f}", f"{expected_loss/ead*100:.2f}% of EAD")

        bd_df = pd.DataFrame(scored["breakdown"]).sort_values("points", ascending=True)
        fig_pts = px.bar(
            bd_df,
            x="points",
            y="feature",
            orientation="h",
            color=bd_df["points"] >= 0,
            color_discrete_map={True: "#0F766E", False: "#B91C1C"},
            text_auto="+.1f",
            title=f"Scorecard Point Attribution (Base Points = {scored['base_points']:.1f})",
        )
        fig_pts.update_layout(showlegend=False, height=360, xaxis_title="Points Impact", yaxis_title="")
        st.plotly_chart(fig_pts, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 4: PSI / CSI MODEL DRIFT MONITOR & INTERACTIVE STRESS SIMULATOR
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader("Population Stability Index (PSI) & Characteristic Stability Index (CSI)")
        col_d1, col_d2 = st.columns(2)
        col_d1.markdown(f"**OOT 2024 vs. Dev-Train:** {_status_badge(psi_oot.status, psi_oot.psi)}")
        col_d2.markdown(
            f"**Macro-Stressed 2025 vs. Dev-Train:** {_status_badge(psi_stressed.status, psi_stressed.psi)}"
        )

        st.markdown("#### Interactive Macro-Stress Drift Simulator")
        s1, s2, s3, s4 = st.columns(4)
        sim_dti = s1.slider("DTI Macro Shift (+pp)", 0.00, 0.15, 0.08, step=0.01)
        sim_util = s2.slider("Utilization Shift (+pp)", 0.00, 0.20, 0.12, step=0.01)
        sim_inc = s3.slider("Income Shock Multiplier", 0.70, 1.05, 0.88, step=0.02)
        sim_delinq = s4.slider("Delinquency Rate Multiplier", 1.00, 2.00, 1.40, step=0.05)

        sim_df = generate_custom_stress_vintage(
            n_samples=4_000,
            income_multiplier=sim_inc,
            dti_shift=sim_dti,
            utilization_shift=sim_util,
            delinq_rate_multiplier=sim_delinq,
            seed=999,
        )
        sim_scores = scorecard.predict_score(sim_df[FEATURE_COLUMNS])
        sim_pd = scorecard.predict_pd(sim_df[FEATURE_COLUMNS])
        sim_lgd = lgd_model.predict(sim_df)
        sim_psi = compute_psi(scores_by_split["dev_train"], sim_scores, edges=psi_oot.edges)
        sim_csi, _ = compute_csi(binner, vintages["dev_train"], sim_df)
        sim_eval = evaluate_pd_model(sim_df["default_12m"].to_numpy(), sim_pd)
        sim_el = compute_expected_loss_summary(sim_df, sim_pd, sim_lgd)

        st.info(
            f"**Simulated Stress Scenario:** Score PSI = {_status_badge(sim_psi.status, sim_psi.psi)} | "
            f"Observed DR = {sim_eval['observed_default_rate']*100:.2f}% vs. Pred PD = {sim_eval['mean_predicted_pd']*100:.2f}% | "
            f"Predicted EL = ${sim_el['total_expected_loss']:,.0f} vs. Realized Loss = ${sim_el['total_realized_loss']:,.0f}"
        )

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            fig_dist = go.Figure()
            fig_dist.add_trace(
                go.Histogram(
                    x=scores_by_split["dev_train"],
                    histnorm="probability density",
                    name="Dev-Train Reference",
                    opacity=0.55,
                    marker_color="#1B365D",
                )
            )
            fig_dist.add_trace(
                go.Histogram(
                    x=sim_scores,
                    histnorm="probability density",
                    name=f"Simulated Vintage (PSI={sim_psi.psi:.4f})",
                    opacity=0.55,
                    marker_color="#B91C1C" if sim_psi.status == "red" else "#0F766E",
                )
            )
            fig_dist.update_layout(
                barmode="overlay",
                title="Reference vs. Simulated Score Distribution",
                xaxis_title="PDO Credit Score",
                yaxis_title="Density",
                height=370,
                margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        with col_p2:
            fig_csi = px.bar(
                sim_csi.sort_values("csi", ascending=True),
                x="csi",
                y="feature",
                orientation="h",
                color="status",
                color_discrete_map={"green": "#0F766E", "amber": "#D97706", "red": "#B91C1C"},
                text_auto=".3f",
                title="Feature Characteristic Stability Index (CSI)",
            )
            fig_csi.add_vline(x=0.10, line_dash="dash", line_color="#D97706")
            fig_csi.add_vline(x=0.25, line_dash="dashdot", line_color="#B91C1C")
            fig_csi.update_layout(height=370, xaxis_title="CSI", yaxis_title="", margin=dict(t=40, b=20))
            st.plotly_chart(fig_csi, use_container_width=True)

        with st.expander("View Precomputed OOT vs. Stressed CSI Comparison Table"):
            st.dataframe(
                csi_stressed[["feature", "csi", "status"]].rename(
                    columns={"csi": "CSI (Stressed)", "status": "Status (Stressed)"}
                ).merge(
                    csi_oot[["feature", "csi", "status"]].rename(
                        columns={"csi": "CSI (OOT)", "status": "Status (OOT)"}
                    ),
                    on="feature",
                ),
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
