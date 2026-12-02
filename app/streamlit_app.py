"""
NeuroPredict AI - Alzheimer's Disease Analysis System
Interactive Medical Research Dashboard built with Streamlit & Plotly.

Pages:
1. Home Dashboard
2. Dataset Explorer
3. Alzheimer's Prediction
4. Longitudinal Analysis
5. Model Performance
6. About Project
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    load_cross_sectional_data,
    load_longitudinal_data,
)
from src.predict import predict_cognitive_status


st.set_page_config(
    page_title="NeuroPredict AI | Alzheimer's Analysis System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Custom medical research theme styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .main {
        background-color: #f6f9fc;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f2942 0%, #163a5f 100%);
        color: #ffffff;
    }
    section[data-testid="stSidebar"] * {
        color: #e8f1f8 !important;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f2942 0%, #1b4f72 60%, #117a65 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 24px rgba(15, 41, 66, 0.14);
    }
    .hero-banner h1 {
        color: #ffffff;
        margin: 0;
        font-size: 1.95rem;
        font-weight: 700;
    }
    .hero-banner p {
        color: #d6eaf8;
        margin-top: 0.5rem;
        margin-bottom: 0;
        font-size: 1.0rem;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #1b4f72;
        border-radius: 10px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .metric-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.25rem;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.2rem;
    }
    .disclaimer-box {
        background-color: #fff8e6;
        border-left: 5px solid #d97706;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        color: #78350f;
        font-size: 0.92rem;
        margin-top: 1rem;
    }
    .section-header {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0f2942;
        border-bottom: 2px solid #cbd5e1;
        padding-bottom: 0.35rem;
        margin-top: 1.2rem;
        margin-bottom: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_app_data():
    """Load processed datasets and evaluation outputs with caching."""
    raw_long = load_longitudinal_data()
    raw_cross = load_cross_sectional_data()
    final_df = pd.read_csv(PROCESSED_DATA_DIR / "final_dataset.csv")
    prog_df = pd.read_csv(PROCESSED_DATA_DIR / "subject_progression.csv")
    comp_df = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    mri_comp_df = pd.read_csv(RESULTS_DIR / "mri_only_comparison.csv")
    conv_df = pd.read_csv(RESULTS_DIR / "conversion_experiment.csv")
    imp_df = pd.read_csv(RESULTS_DIR / "feature_importance.csv")
    mri_imp_df = pd.read_csv(RESULTS_DIR / "mri_only_feature_importance.csv")
    with open(RESULTS_DIR / "evaluation_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    return {
        "raw_long": raw_long,
        "raw_cross": raw_cross,
        "final_df": final_df,
        "prog_df": prog_df,
        "comp_df": comp_df,
        "mri_comp_df": mri_comp_df,
        "conv_df": conv_df,
        "imp_df": imp_df,
        "mri_imp_df": mri_imp_df,
        "summary": summary,
    }


def render_metric_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


try:
    data = load_app_data()
except Exception as exc:
    st.error(
        f"Required processed data or trained model files are missing or failed to load: {exc}. "
        "Please run `python -m src.evaluate` first."
    )
    st.stop()

final_df = data["final_df"]
prog_df = data["prog_df"]
comp_df = data["comp_df"]
mri_comp_df = data["mri_comp_df"]
conv_df = data["conv_df"]
imp_df = data["imp_df"]
mri_imp_df = data["mri_imp_df"]
summary = data["summary"]
raw_cross = data["raw_cross"]

# Sidebar Navigation
with st.sidebar:
    st.markdown("## 🧠 NeuroPredict AI")
    st.caption("Alzheimer's MRI & Clinical Analysis System")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        [
            "🏠 Home Dashboard",
            "🔍 Dataset Explorer",
            "🩺 Alzheimer's Prediction",
            "📈 Longitudinal Analysis",
            "📊 Model Performance",
            "ℹ️ About Project",
        ],
    )
    st.markdown("---")
    st.markdown("**Dataset:** OASIS-2 Longitudinal (Kaggle)")
    st.markdown(f"**Participants:** {final_df['Subject ID'].nunique()}")
    st.markdown(f"**MRI Visits:** {len(final_df)}")
    st.markdown(f"**Best Model:** {summary['best_model_name']}")
    st.caption("Research & educational prototype only. Not for clinical diagnosis.")


# ==============================================================================
# PAGE 1: HOME DASHBOARD
# ==============================================================================
if page == "🏠 Home Dashboard":
    st.markdown(
        """
        <div class="hero-banner">
            <h1>NeuroPredict AI — Alzheimer's Disease Analysis System</h1>
            <p>
                Predicting Alzheimer's cognitive status and analyzing longitudinal brain atrophy
                from OASIS-2 structural MRI measurements and clinical assessments.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    best_metrics = summary["best_model_metrics"]
    mri_best = summary["mri_only_best_metrics"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            "Unique Participants",
            f"{final_df['Subject ID'].nunique()}",
            "OASIS-2 Longitudinal Cohort",
        )
    with c2:
        render_metric_card(
            "Total MRI Visits",
            f"{len(final_df)}",
            f"Visits 1 to {int(final_df['Visit'].max())} | +436 OASIS-1 cross-sectional",
        )
    with c3:
        render_metric_card(
            "Best Clinical + MRI F1",
            f"{best_metrics['F1-Score']*100:.1f}%",
            f"{summary['best_model_name']} | AUC {best_metrics['ROC-AUC']:.3f}",
        )
    with c4:
        render_metric_card(
            "MRI-Only F1 (No MMSE)",
            f"{mri_best['F1-Score']*100:.1f}%",
            f"{summary['mri_only_best_model_name']} | AUC {mri_best['ROC-AUC']:.3f}",
        )

    st.markdown('<div class="section-header">Cohort Overview & Diagnostic Breakdown</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        grp_counts = final_df["Group"].value_counts().reset_index()
        grp_counts.columns = ["Group", "Visits"]
        fig_grp = px.pie(
            grp_counts,
            names="Group",
            values="Visits",
            hole=0.45,
            color="Group",
            color_discrete_map={"Nondemented": "#1f77b4", "Demented": "#d62728", "Converted": "#ff9f1c"},
            title="Visit Distribution by OASIS-2 Subject Group",
        )
        fig_grp.update_layout(height=360, margin=dict(t=45, b=10, l=10, r=10))
        st.plotly_chart(fig_grp, width="stretch")

    with col_right:
        fig_scatter = px.scatter(
            final_df,
            x="Age",
            y="nWBV",
            color="Diagnosis_Label",
            size="eTIV",
            hover_data=["Subject ID", "Visit", "MMSE", "CDR", "Group"],
            color_discrete_map={"Nondemented (CDR = 0)": "#1f77b4", "Impaired (CDR >= 0.5)": "#d62728"},
            title="Normalized Whole Brain Volume (nWBV) vs Age",
        )
        fig_scatter.update_layout(height=360, margin=dict(t=45, b=10, l=10, r=10))
        st.plotly_chart(fig_scatter, width="stretch")

    st.markdown('<div class="section-header">Key Features & Model Summary</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns([1.15, 1])
    with col_a:
        st.markdown("**Model Benchmark (Participant-Grouped Holdout Test Split)**")
        st.dataframe(
            comp_df[["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "CV_F1_Mean"]],
            width="stretch",
            hide_index=True,
        )
    with col_b:
        st.markdown("**Available Predictive Features (OASIS-2)**")
        feat_info = pd.DataFrame(
            {
                "Feature": ["Age", "M/F", "EDUC", "SES", "MMSE", "eTIV", "nWBV", "ASF", "Visit / MR Delay"],
                "Domain": [
                    "Demographics",
                    "Demographics",
                    "Demographics",
                    "Socioeconomic",
                    "Cognitive Test",
                    "MRI Morphometry",
                    "MRI Morphometry",
                    "MRI Morphometry",
                    "Longitudinal",
                ],
                "Description": [
                    "Participant age at scan (years)",
                    "Sex (Male / Female)",
                    "Years of education",
                    "Hollingshead socioeconomic status (1–5)",
                    "Mini-Mental State Examination (0–30)",
                    "Estimated Total Intracranial Volume",
                    "Normalized Whole Brain Volume",
                    "Atlas Scaling Factor",
                    "Visit number & days since baseline scan",
                ],
            }
        )
        st.dataframe(feat_info, width="stretch", hide_index=True)


# ==============================================================================
# PAGE 2: DATASET EXPLORER
# ==============================================================================
elif page == "🔍 Dataset Explorer":
    st.markdown('<div class="section-header">OASIS Dataset Explorer</div>', unsafe_allow_html=True)
    dataset_choice = st.radio(
        "Select Dataset to Inspect",
        ["OASIS-2 Longitudinal (Primary: 373 visits, 150 subjects)", "OASIS-1 Cross-Sectional (Supplementary: 436 subjects)"],
        horizontal=True,
    )

    if "OASIS-2" in dataset_choice:
        df_view = final_df.copy()
        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            selected_groups = st.multiselect(
                "Filter by Group",
                options=sorted(df_view["Group"].unique()),
                default=sorted(df_view["Group"].unique()),
            )
        with f_col2:
            selected_sex = st.multiselect(
                "Filter by Sex",
                options=sorted(df_view["M/F"].unique()),
                default=sorted(df_view["M/F"].unique()),
            )
        with f_col3:
            age_range = st.slider(
                "Age Range",
                int(df_view["Age"].min()),
                int(df_view["Age"].max()),
                (int(df_view["Age"].min()), int(df_view["Age"].max())),
            )

        filtered = df_view[
            df_view["Group"].isin(selected_groups)
            & df_view["M/F"].isin(selected_sex)
            & df_view["Age"].between(age_range[0], age_range[1])
        ]

        search_id = st.text_input("Search by Subject ID (e.g., OAS2_0018)", "").strip()
        if search_id:
            filtered = filtered[filtered["Subject ID"].str.contains(search_id, case=False, na=False)]

        st.write(f"Showing **{len(filtered)}** records across **{filtered['Subject ID'].nunique()}** participants.")
        default_cols = ["Subject ID", "MRI ID", "Group", "Visit", "MR Delay", "M/F", "Age", "EDUC", "SES", "MMSE", "CDR", "eTIV", "nWBV", "ASF"]
        chosen_cols = st.multiselect("Columns to display", options=list(filtered.columns), default=default_cols)
        st.dataframe(filtered[chosen_cols], width="stretch", height=320)

        tab1, tab2, tab3 = st.tabs(["Distributions", "Missing Values & Summary Stats", "Correlations"])
        with tab1:
            feature_to_plot = st.selectbox("Select Numerical Feature", ["Age", "MMSE", "nWBV", "eTIV", "ASF", "EDUC", "CDR"])
            c1, c2 = st.columns(2)
            with c1:
                fig_hist = px.histogram(
                    filtered,
                    x=feature_to_plot,
                    color="Diagnosis_Label",
                    barmode="overlay",
                    marginal="box",
                    title=f"{feature_to_plot} Distribution by Cognitive Status",
                    color_discrete_map={"Nondemented (CDR = 0)": "#1f77b4", "Impaired (CDR >= 0.5)": "#d62728"},
                )
                st.plotly_chart(fig_hist, width="stretch")
            with c2:
                fig_box = px.box(
                    filtered,
                    x="Group",
                    y=feature_to_plot,
                    color="Group",
                    points="all",
                    title=f"{feature_to_plot} across Subject Groups",
                )
                st.plotly_chart(fig_box, width="stretch")

        with tab2:
            raw_long = data["raw_long"]
            miss_df = pd.DataFrame(
                {
                    "Column": raw_long.columns,
                    "Missing_Count": raw_long.isna().sum().values,
                    "Missing_Pct": np.round(raw_long.isna().mean().values * 100, 2),
                    "Dtype": raw_long.dtypes.astype(str).values,
                }
            )
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Raw OASIS-2 Missing Value Audit**")
                st.dataframe(miss_df, width="stretch", hide_index=True)
            with c2:
                st.markdown("**Summary Statistics**")
                st.dataframe(
                    filtered[["Age", "EDUC", "SES", "MMSE", "CDR", "eTIV", "nWBV", "ASF"]].describe().round(3),
                    width="stretch",
                )

        with tab3:
            num_cols = ["Visit", "MR Delay", "Sex_Encoded", "Age", "EDUC", "SES", "MMSE", "CDR", "eTIV", "nWBV", "ASF"]
            corr = filtered[num_cols].corr().round(2)
            fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Feature Correlation Heatmap")
            fig_corr.update_layout(height=550)
            st.plotly_chart(fig_corr, width="stretch")

    else:
        st.info(
            "OASIS-1 Cross-Sectional (`oasis_cross-sectional.csv`) contains 436 single-visit subjects "
            "(235 older adults with CDR/MMSE/Educ assessments and 201 younger adults aged 18–59 without cognitive scores)."
        )
        st.dataframe(raw_cross, width="stretch", height=340)
        labeled_cross = raw_cross.dropna(subset=["CDR"]).copy()
        labeled_cross["Status"] = np.where(labeled_cross["CDR"] > 0, "Impaired (CDR>=0.5)", "Nondemented (CDR=0)")
        c1, c2 = st.columns(2)
        with c1:
            fig_c1 = px.scatter(labeled_cross, x="Age", y="nWBV", color="Status", title="OASIS-1: Age vs nWBV (n=235 labeled)")
            st.plotly_chart(fig_c1, width="stretch")
        with c2:
            fig_c2 = px.box(labeled_cross, x="Status", y="MMSE", color="Status", title="OASIS-1: MMSE by CDR Status")
            st.plotly_chart(fig_c2, width="stretch")


# ==============================================================================
# PAGE 3: ALZHEIMER'S PREDICTION
# ==============================================================================
elif page == "🩺 Alzheimer's Prediction":
    st.markdown('<div class="section-header">Cognitive Status Screening Predictor</div>', unsafe_allow_html=True)
    st.write(
        "Enter structural MRI measurements and clinical parameters from a participant visit. "
        "You may choose between the **Clinical + MRI Model** (includes MMSE, excludes CDR) or the "
        "**MRI + Demographics Only Model** (excludes both MMSE and CDR to evaluate structural MRI alone)."
    )

    mode = st.radio(
        "Prediction Mode",
        ["Clinical + MRI Model (Includes MMSE)", "MRI + Demographics Only (No Cognitive Scores)"],
        horizontal=True,
    )
    use_mri_only = "MRI + Demographics Only" in mode

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age (years)", min_value=50, max_value=105, value=78, step=1)
            sex = st.selectbox("Sex (M/F)", ["F", "M"])
            educ = st.number_input("Education (years)", min_value=1, max_value=25, value=14, step=1)
            ses = st.selectbox("Socioeconomic Status (SES, 1=Highest, 5=Lowest)", [1, 2, 3, 4, 5], index=1)
        with col2:
            visit = st.number_input("Visit Number", min_value=1, max_value=10, value=1, step=1)
            mr_delay = st.number_input("MR Delay (days since Visit 1)", min_value=0, max_value=4000, value=0, step=30)
            if not use_mri_only:
                mmse = st.slider("MMSE Score (0–30)", min_value=0, max_value=30, value=27, step=1)
            else:
                mmse = np.nan
                st.info("MMSE excluded in MRI-Only mode.")
        with col3:
            etiv = st.number_input("eTIV (Estimated Total Intracranial Volume)", min_value=1000, max_value=2200, value=1480, step=10)
            nwbv = st.slider("nWBV (Normalized Whole Brain Volume)", min_value=0.600, max_value=0.860, value=0.720, step=0.002, format="%.3f")
            asf = st.slider("ASF (Atlas Scaling Factor)", min_value=0.850, max_value=1.600, value=1.180, step=0.010, format="%.3f")

        submitted = st.form_submit_button("Run Cognitive Status Prediction", type="primary", width="stretch")

    if submitted:
        input_payload = {
            "Visit": float(visit),
            "MR Delay": float(mr_delay),
            "Sex_Encoded": 1.0 if sex == "M" else 0.0,
            "Age": float(age),
            "EDUC": float(educ),
            "SES": float(ses),
            "MMSE": float(mmse) if not use_mri_only else np.nan,
            "eTIV": float(etiv),
            "nWBV": float(nwbv),
            "ASF": float(asf),
        }
        with st.spinner("Running preprocessing pipeline and model inference..."):
            result = predict_cognitive_status(input_payload, use_mri_only=use_mri_only)

        res_c1, res_c2 = st.columns([1.1, 1])
        with res_c1:
            if result["predicted_class"] == 1:
                st.error(f"### Prediction: {result['predicted_label']}")
            else:
                st.success(f"### Prediction: {result['predicted_label']}")

            st.write(f"**Model Used:** `{result['model_type']}`")
            prob_df = pd.DataFrame(
                {
                    "Class": ["Nondemented Pattern (CDR = 0)", "Impaired Pattern (CDR >= 0.5)"],
                    "Probability": [result["probability_normal"], result["probability_impaired"]],
                }
            )
            fig_prob = px.bar(
                prob_df,
                x="Probability",
                y="Class",
                orientation="h",
                range_x=[0, 1],
                text=[f"{p*100:.1f}%" for p in prob_df["Probability"]],
                color="Class",
                color_discrete_map={
                    "Nondemented Pattern (CDR = 0)": "#1f77b4",
                    "Impaired Pattern (CDR >= 0.5)": "#d62728",
                },
                title="Class Probability Breakdown",
            )
            fig_prob.update_layout(height=250, showlegend=False)
            st.plotly_chart(fig_prob, width="stretch")

        with res_c2:
            active_imp = mri_imp_df if use_mri_only else imp_df
            fig_imp = px.bar(
                active_imp.sort_values("Importance", ascending=True),
                x="Importance",
                y="Feature",
                orientation="h",
                title=f"Global Feature Importance ({active_imp['Source'].iloc[0]})",
                color="Importance",
                color_continuous_scale="Teal",
            )
            fig_imp.update_layout(height=320, coloraxis_showscale=False)
            st.plotly_chart(fig_imp, width="stretch")

        st.markdown("**Submitted Feature Summary**")
        st.dataframe(pd.DataFrame([input_payload]), width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Medical & Scientific Disclaimer:</strong> This tool outputs a statistical research classification
            trained on 373 OASIS-2 MRI visits (150 participants). It is <strong>NOT</strong> a clinical diagnosis and
            does <strong>NOT</strong> replace neurological evaluation. Furthermore, single-visit classification detects
            current cognitive impairment patterns rather than serving as a validated forecast of future disease conversion.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# PAGE 4: LONGITUDINAL ANALYSIS
# ==============================================================================
elif page == "📈 Longitudinal Analysis":
    st.markdown('<div class="section-header">Longitudinal Disease Progression & Brain Atrophy Analysis</div>', unsafe_allow_html=True)

    st.info(
        "OASIS-2 tracks 150 participants across 2–5 MRI visits. Notably, **14 participants** are labeled `Converted` "
        "(13 transitioned from CDR=0 at baseline to CDR=0.5 at follow-up; 1 shifted from CDR=0.5 to 0). "
        "Below we analyze cohort trajectories and inspect individual participant progressions."
    )

    tab_cohort, tab_subj, tab_conv = st.tabs(
        ["Cohort Trajectories", "Participant Visit Explorer", "Baseline-to-Conversion Experiment"]
    )

    with tab_cohort:
        c1, c2 = st.columns(2)
        with c1:
            mean_traj = (
                final_df.groupby(["Group", "Visit"], as_index=False)[["MMSE", "nWBV", "CDR"]]
                .mean()
            )
            fig_mmse = px.line(
                mean_traj,
                x="Visit",
                y="MMSE",
                color="Group",
                markers=True,
                title="Mean MMSE Trajectory Across Visits by Group",
                color_discrete_map={"Nondemented": "#1f77b4", "Demented": "#d62728", "Converted": "#ff9f1c"},
            )
            st.plotly_chart(fig_mmse, width="stretch")
        with c2:
            fig_nwbv = px.line(
                mean_traj,
                x="Visit",
                y="nWBV",
                color="Group",
                markers=True,
                title="Mean Normalized Whole Brain Volume (nWBV) Trajectory",
                color_discrete_map={"Nondemented": "#1f77b4", "Demented": "#d62728", "Converted": "#ff9f1c"},
            )
            st.plotly_chart(fig_nwbv, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            fig_cdr = px.line(
                mean_traj,
                x="Visit",
                y="CDR",
                color="Group",
                markers=True,
                title="Mean Clinical Dementia Rating (CDR) Across Visits",
                color_discrete_map={"Nondemented": "#1f77b4", "Demented": "#d62728", "Converted": "#ff9f1c"},
            )
            st.plotly_chart(fig_cdr, width="stretch")
        with c4:
            multi = prog_df[prog_df["Follow_Up_Years"] > 0.1]
            fig_rate = px.box(
                multi,
                x="Group",
                y="nWBV_Annual_Rate",
                color="Group",
                points="all",
                title="Annualized Brain Volume Atrophy Rate (ΔnWBV / Year)",
                color_discrete_map={"Nondemented": "#1f77b4", "Demented": "#d62728", "Converted": "#ff9f1c"},
            )
            st.plotly_chart(fig_rate, width="stretch")

    with tab_subj:
        filter_conv = st.checkbox("Show only Converted / Transitioned participants", value=True)
        if filter_conv:
            eligible_ids = sorted(final_df[final_df["Group"] == "Converted"]["Subject ID"].unique())
        else:
            eligible_ids = sorted(final_df["Subject ID"].unique())

        selected_subj = st.selectbox("Select Participant ID", eligible_ids)
        subj_visits = final_df[final_df["Subject ID"] == selected_subj].sort_values("Visit")
        subj_prog = prog_df[prog_df["Subject ID"] == selected_subj].iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Subject Group", str(subj_prog["Group"]), f"Sex: {subj_prog['M/F']} | EDUC: {int(subj_prog['EDUC'])} yrs")
        with m2:
            render_metric_card("Follow-Up Span", f"{subj_prog['Follow_Up_Years']} yrs", f"{int(subj_prog['Total_Visits'])} MRI Visits")
        with m3:
            render_metric_card("CDR Change", f"{subj_prog['Baseline_CDR']} → {subj_prog['Final_CDR']}", f"ΔCDR: {subj_prog['CDR_Total_Change']:+.1f}")
        with m4:
            render_metric_card("nWBV Change", f"{subj_prog['nWBV_Total_Change']:+.4f}", f"Rate: {subj_prog['nWBV_Annual_Rate']:+.4f}/yr")

        c1, c2 = st.columns(2)
        with c1:
            fig_s1 = px.line(subj_visits, x="MR Delay", y="nWBV", markers=True, title=f"{selected_subj}: Brain Volume (nWBV) vs MR Delay (Days)")
            st.plotly_chart(fig_s1, width="stretch")
        with c2:
            fig_s2 = px.line(subj_visits, x="MR Delay", y=["MMSE", "CDR"], markers=True, title=f"{selected_subj}: MMSE & CDR vs MR Delay (Days)")
            st.plotly_chart(fig_s2, width="stretch")

        st.dataframe(
            subj_visits[["Subject ID", "MRI ID", "Visit", "MR Delay", "Age", "MMSE", "CDR", "nWBV", "eTIV", "ASF", "nWBV_Change_From_Baseline"]],
            width="stretch",
            hide_index=True,
        )

    with tab_conv:
        conv_meta = summary["conversion_experiment_meta"]
        st.markdown(
            f"**Future Conversion Prediction Experiment:** Among **{conv_meta['eligible_baseline_normal_subjects']}** "
            f"participants who were cognitively normal (`CDR = 0`) at Baseline Visit 1 and returned for follow-up scans, "
            f"**{conv_meta['converters_count']}** converted to `CDR >= 0.5` while **{conv_meta['stable_nondemented_count']}** "
            f"remained stable. Using *only Visit 1 baseline features* (5-fold Stratified CV):"
        )
        st.dataframe(conv_df, width="stretch", hide_index=True)
        st.warning(
            f"Limitation: Only {conv_meta['converters_count']} baseline-normal participants recorded CDR >= 0.5 during follow-up "
            "(including 13 subjects in the OASIS-2 `Converted` group who transitioned from CDR=0 to CDR=0.5, plus 2 `Nondemented` "
            "subjects with a transient 0.5 reading), which limits statistical power for predicting future conversion from single "
            "baseline MRI measurements alone. Larger longitudinal cohorts (ADNI, OASIS-3) are needed for robust progression forecasting."
        )


# ==============================================================================
# PAGE 5: MODEL PERFORMANCE
# ==============================================================================
elif page == "📊 Model Performance":
    st.markdown('<div class="section-header">Machine Learning Model Evaluation & Leakage Comparison</div>', unsafe_allow_html=True)

    exp_choice = st.radio(
        "Select Experiment",
        ["Experiment 1: Clinical + MRI Features (No CDR)", "Experiment 2: Structural MRI + Demographics Only (No MMSE/CDR)"],
        horizontal=True,
    )

    if "Experiment 1" in exp_choice:
        active_df = comp_df
        active_rocs = summary["roc_curves"]
        active_cms = summary["confusion_matrices"]
        active_imp = imp_df
        active_best = summary["best_model_name"]
    else:
        active_df = mri_comp_df
        active_rocs = summary["mri_only_roc_curves"]
        active_cms = summary["mri_only_confusion_matrices"]
        active_imp = mri_imp_df
        active_best = summary["mri_only_best_model_name"]

    st.dataframe(active_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        melted = active_df.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bar = px.bar(
            melted,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            range_y=[0, 1.05],
            title="Model Comparison on Participant-Grouped Holdout Test Split",
        )
        st.plotly_chart(fig_bar, width="stretch")

    with c2:
        fig_roc = go.Figure()
        for m_name, roc in active_rocs.items():
            fig_roc.add_trace(
                go.Scatter(
                    x=roc["fpr"],
                    y=roc["tpr"],
                    mode="lines",
                    name=f"{m_name} (AUC={roc['auc']:.3f})",
                    line=dict(width=2.5),
                )
            )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash", color="gray"))
        )
        fig_roc.update_layout(
            title="ROC Curves (Held-Out Test Participants)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=420,
        )
        st.plotly_chart(fig_roc, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        selected_cm_model = st.selectbox("Select Model for Confusion Matrix", list(active_cms.keys()), index=list(active_cms.keys()).index(active_best))
        cm = np.array(active_cms[selected_cm_model])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            x=["Pred: Nondemented (0)", "Pred: Impaired (1)"],
            y=["True: Nondemented (0)", "True: Impaired (1)"],
            title=f"Confusion Matrix — {selected_cm_model}",
        )
        st.plotly_chart(fig_cm, width="stretch")

    with c4:
        fig_imp = px.bar(
            active_imp.sort_values("Importance", ascending=True),
            x="Importance",
            y="Feature",
            orientation="h",
            title=f"Feature Importance ({active_imp['Source'].iloc[0]})",
            color="Importance",
            color_continuous_scale="Viridis",
        )
        fig_imp.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_imp, width="stretch")

    st.info(
        "**Why compare Experiment 1 vs Experiment 2?** `MMSE` is a cognitive screening test strongly correlated with `CDR` "
        "(used to define cognitive impairment). Comparing Experiment 1 (with MMSE) against Experiment 2 (structural MRI + "
        "demographics only) reveals how much predictive signal comes from brain morphometry (`nWBV`, `eTIV`, `ASF`) versus cognitive testing."
    )


# ==============================================================================
# PAGE 6: ABOUT PROJECT
# ==============================================================================
elif page == "ℹ️ About Project":
    st.markdown('<div class="section-header">About NeuroPredict AI</div>', unsafe_allow_html=True)
    st.markdown(
        """
        ### Project Title
        **Predicting Alzheimer's Disease Progression Using Longitudinal MRI Brain Measurements and Clinical Data**

        ### Problem Statement
        Alzheimer's disease is a progressive neurodegenerative disorder where structural brain atrophy begins years before
        severe clinical symptoms. Early detection of cognitive impairment and longitudinal tracking of brain volume loss
        are essential for patient care and clinical trial enrollment.

        ### Dataset Reality & Distinction
        - **Primary Dataset:** Kaggle OASIS Longitudinal MRI dataset (`oasis_longitudinal.csv`, OASIS-2), containing
          **373 MRI visit records** from **150 unique participants** aged 60–96 (2–5 visits per participant).
        - **Supplementary Dataset:** Kaggle OASIS Cross-Sectional dataset (`oasis_cross-sectional.csv`, OASIS-1), containing
          **436 single-visit records**.
        - **Data Type:** Derived tabular structural MRI morphometry (`eTIV`, `nWBV`, `ASF`) and clinical/demographic scores
          (`MMSE`, `CDR`, `Age`, `EDUC`, `SES`), **not** raw 3D MRI NIfTI images or PET scans.

        ### Methodology & Anti-Leakage Safeguards
        1. **Participant-Level Splitting:** `StratifiedGroupKFold` grouped by `Subject ID` ensures zero overlap of participants
           between training and testing sets.
        2. **Leak-Free Pipelines:** Median imputation (`SimpleImputer`) and feature scaling (`StandardScaler`) are fitted
           strictly inside training folds.
        3. **Target Leakage Prevention:** `CDR` (which defines impairment) and retrospective subject-level `Group` are excluded
           from classification inputs; Experiment 2 further removes `MMSE` to measure pure MRI + demographic signal.
        4. **Distinction Between Classification & Progression:** Cross-visit impairment classification (`CDR >= 0.5`) is
           explicitly separated from baseline-to-follow-up future conversion prediction (`n = 13` converters).

        ### Technology Stack
        Python 3.14, Pandas, NumPy, Scikit-learn, XGBoost, Joblib, Matplotlib, Seaborn, Plotly, and Streamlit.

        ### Limitations & Future Scope
        - Small sample size (150 participants; 14 `Converted` subjects) limits generalizability and future conversion power.
        - Future work: Integrating **ADNI** and **OASIS-3** cohorts, raw 3D MRI/PET image preprocessing with 3D CNNs,
          MCI-to-AD survival/time-to-conversion modeling, and SHAP explainability.
        """
    )
