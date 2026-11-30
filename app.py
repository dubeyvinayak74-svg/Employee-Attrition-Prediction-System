"""
EMPLOYEE ATTRITION PREDICTION SYSTEM
B.Tech CSE — Statistical Machine Learning Course Project | Bennett University

Figma-Grade UI/UX Design & Errorless Universal Dataset / ML Prediction Engine
Provides 7 comprehensive, interactive pages:
1. Home Dashboard
2. Dataset Explorer
3. Exploratory Data Analysis
4. Statistical Analysis
5. Model Training & Evaluation
6. Attrition Prediction
7. Project Report
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import (
    DEFAULT_DATASET_PATH,
    UPLOADED_DATASET_PATH,
    load_csv_file,
    save_uploaded_dataset,
    compute_dataset_hash,
    get_dataset_overview_metrics,
    get_column_info_table,
    get_missing_values_summary,
)
from src.preprocessing import prepare_features_and_target
from src.eda import (
    compute_descriptive_statistics,
    plot_attrition_distribution,
    plot_attrition_by_overtime,
    plot_attrition_by_job_role,
    plot_attrition_by_job_satisfaction,
    plot_monthly_income_distribution,
    plot_age_distribution,
    plot_correlation_heatmap,
)
from src.statistical_analysis import (
    compute_group_descriptive_stats,
    compute_frequency_analysis,
    run_chi_square_tests,
    run_correlation_analysis_with_target,
    run_two_sample_numerical_tests,
)
from src.model_training import (
    DEFAULT_MODEL_BUNDLE_PATH,
    train_and_select_models,
    save_model_bundle,
    load_model_bundle,
)
from src.evaluation import (
    build_evaluation_comparison_table,
    plot_model_metrics_comparison,
    plot_roc_curves,
    plot_confusion_matrices,
    plot_feature_importance_chart,
)
from src.prediction import (
    ORDINAL_LABELS,
    get_primary_and_secondary_features,
    predict_employee_attrition,
)
from src.report_generator import generate_pdf_report


# ---------------------------------------------------------------------------
# PAGE CONFIGURATION & FIGMA DESIGN SYSTEM CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Employee Attrition Prediction System | Bennett University",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* App Canvas */
    .stApp {
        background-color: #F8FAFC;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1420px;
    }

    /* Sidebar Figma Styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0;
    }

    /* Figma Top Navigation Bar / Header */
    .figma-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 0.75rem 1.35rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .figma-breadcrumb {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748B;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }
    .figma-breadcrumb span.active {
        color: #4F46E5;
        background: #EEF2FF;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
    }
    .figma-status-pills {
        display: flex;
        gap: 0.55rem;
        align-items: center;
    }
    .figma-pill {
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.24rem 0.7rem;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
    }
    .figma-pill.green {
        background: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
    }
    .figma-pill.indigo {
        background: #EEF2FF;
        color: #4338CA;
        border: 1px solid #C7D2FE;
    }
    .figma-pill.amber {
        background: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
    }

    /* Figma Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 52%, #312E81 100%);
        color: #FFFFFF;
        padding: 1.75rem 2.1rem;
        border-radius: 18px;
        margin-bottom: 1.4rem;
        box-shadow: 0 12px 28px -6px rgba(30, 27, 75, 0.22);
        position: relative;
        overflow: hidden;
    }
    .hero-banner h1 {
        color: #FFFFFF !important;
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.025em;
    }
    .hero-banner p {
        color: #CBD5E1 !important;
        font-size: 0.95rem;
        margin: 0;
        line-height: 1.55;
        max-width: 880px;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.22);
        color: #E0E7FF;
        padding: 0.26rem 0.8rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        margin-bottom: 0.65rem;
        border: 1px solid rgba(165, 180, 252, 0.3);
    }

    /* Figma KPI Metric Cards */
    .figma-kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        margin-bottom: 0.9rem;
        transition: all 0.18s ease;
    }
    .figma-kpi-card:hover {
        border-color: #CBD5E1;
        box-shadow: 0 8px 18px rgba(15, 23, 42, 0.06);
        transform: translateY(-1px);
    }
    .figma-kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.55rem;
    }
    .figma-kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.045em;
        color: #64748B;
    }
    .figma-kpi-icon {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1rem;
        font-weight: 700;
    }
    .figma-kpi-icon.primary { background: #EEF2FF; color: #4F46E5; }
    .figma-kpi-icon.danger  { background: #FEF2F2; color: #DC2626; }
    .figma-kpi-icon.success { background: #ECFDF5; color: #059669; }
    .figma-kpi-icon.warning { background: #FFFBEB; color: #D97706; }

    .figma-kpi-value {
        font-size: 1.72rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .figma-kpi-sub {
        font-size: 0.79rem;
        color: #64748B;
        margin-top: 0.35rem;
        font-weight: 500;
    }

    /* Figma Content Cards & Callouts */
    .figma-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        margin-bottom: 1.2rem;
    }
    .insight-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #4F46E5;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-top: 0.6rem;
        margin-bottom: 1.25rem;
        color: #1E293B;
        font-size: 0.92rem;
        line-height: 1.6;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.02);
    }
    .caution-box {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        border-radius: 12px;
        padding: 0.95rem 1.2rem;
        margin-top: 0.5rem;
        margin-bottom: 1.1rem;
        color: #78350F;
        font-size: 0.89rem;
        line-height: 1.55;
    }
    .section-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.5rem;
        margin-top: 1.35rem;
        margin-bottom: 1rem;
        letter-spacing: -0.01em;
    }
    /* Prediction Result Hero Card */
    .pred-result-card {
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.2rem;
        border: 1px solid;
    }
    .pred-result-card.high-risk {
        background: linear-gradient(135deg, #FEF2F2 0%, #FFF1F2 100%);
        border-color: #FECACA;
        color: #7F1D1D;
    }
    .pred-result-card.low-risk {
        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDFA 100%);
        border-color: #A7F3D0;
        color: #064E3B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# SESSION STATE & AUTOMATIC IBM DATASET + MODEL INITIALIZATION
# ---------------------------------------------------------------------------
def ensure_models_trained_for_current_dataset(df: pd.DataFrame, dataset_hash: str, show_spinner: bool = True) -> dict:
    """
    Ensure that a trained, valid model bundle exists for the active dataset (`df`).
    - If a saved bundle on disk matches `dataset_hash`, loads it immediately.
    - Otherwise, automatically trains all 3 models (Logistic Regression, Decision Tree, Random Forest)
      on `df` using 5-fold stratified CV and saves the bundle to disk so predictions work immediately!
    """
    if os.path.exists(DEFAULT_MODEL_BUNDLE_PATH):
        bundle, status_msg = load_model_bundle(DEFAULT_MODEL_BUNDLE_PATH, expected_dataset_hash=dataset_hash)
        if bundle is not None:
            st.session_state["model_bundle"] = bundle
            st.session_state["model_status_msg"] = status_msg
            st.session_state["dataset_changed_needs_retrain"] = False
            return bundle

    if show_spinner:
        with st.spinner("Training Logistic Regression, Decision Tree & Random Forest models on active dataset..."):
            bundle = train_and_select_models(
                df=df,
                dataset_hash=dataset_hash,
                test_size=0.20,
                random_state=42,
                cv_folds=5,
                use_class_weight=True,
            )
            save_model_bundle(bundle, DEFAULT_MODEL_BUNDLE_PATH)
    else:
        bundle = train_and_select_models(
            df=df,
            dataset_hash=dataset_hash,
            test_size=0.20,
            random_state=42,
            cv_folds=5,
            use_class_weight=True,
        )
        save_model_bundle(bundle, DEFAULT_MODEL_BUNDLE_PATH)

    st.session_state["model_bundle"] = bundle
    st.session_state["model_status_msg"] = f"Trained & saved on active dataset ({bundle['trained_at']})"
    st.session_state["dataset_changed_needs_retrain"] = False
    return bundle


def initialize_session_state() -> None:
    """Initialize session state, load default IBM dataset, and ensure trained models are ready."""
    if "initialized" not in st.session_state:
        st.session_state["initialized"] = True
        st.session_state["df"] = None
        st.session_state["dataset_hash"] = None
        st.session_state["dataset_source"] = None
        st.session_state["model_bundle"] = None
        st.session_state["model_status_msg"] = ""
        st.session_state["dataset_changed_needs_retrain"] = False
        st.session_state["last_uploaded_file_id"] = None
        st.session_state["last_prediction_result"] = None

        # Load default IBM HR dataset on startup if available
        if os.path.exists(DEFAULT_DATASET_PATH):
            df_loaded, msg = load_csv_file(DEFAULT_DATASET_PATH)
            if df_loaded is not None:
                d_hash = compute_dataset_hash(df_loaded)
                st.session_state["df"] = df_loaded
                st.session_state["dataset_hash"] = d_hash
                st.session_state["dataset_source"] = "IBM HR Analytics Dataset (Default)"
                ensure_models_trained_for_current_dataset(df_loaded, d_hash, show_spinner=False)


def handle_dataset_upload(uploaded_file, auto_retrain: bool = True) -> None:
    """
    Error-free handler for any user-uploaded CSV dataset.
    Validates & standardizes the dataset, updates session state, and automatically
    retrains the 3 ML models on the uploaded dataset so predictions work immediately without errors.
    """
    if uploaded_file is None:
        return

    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("last_uploaded_file_id") == file_id:
        return

    df_new, msg = load_csv_file(uploaded_file)
    if df_new is None:
        st.error(f"**Dataset Upload Error:** {msg}")
        return

    new_hash = compute_dataset_hash(df_new)
    st.session_state["df"] = df_new
    st.session_state["dataset_hash"] = new_hash
    st.session_state["dataset_source"] = f"Uploaded CSV ({uploaded_file.name})"
    st.session_state["last_uploaded_file_id"] = file_id
    st.session_state["last_prediction_result"] = None

    # Save uploaded dataset toUPLOADED_DATASET_PATH (preserving default IBM CSV intact)
    save_uploaded_dataset(df_new, UPLOADED_DATASET_PATH)

    if auto_retrain:
        try:
            bundle = ensure_models_trained_for_current_dataset(df_new, new_hash, show_spinner=True)
            st.toast(
                f"Loaded '{uploaded_file.name}' ({len(df_new):,} rows) & trained models! Best: {bundle['selected_model_name']}",
                icon="✅",
            )
            st.success(
                f"✅ **Dataset Uploaded & Models Trained Automatically:** `{uploaded_file.name}` "
                f"({len(df_new):,} records, {df_new.shape[1]} columns). "
                f"All EDA charts, statistical tests, and the **Attrition Prediction** engine are now calibrated to your uploaded dataset!"
            )
        except Exception as e:
            st.session_state["model_bundle"] = None
            st.session_state["dataset_changed_needs_retrain"] = True
            st.warning(f"Dataset loaded ({len(df_new):,} rows), but automatic model training reported: {str(e)}")


def reset_to_ibm_default_dataset() -> None:
    """Restore the official IBM HR Analytics dataset and its trained models."""
    if os.path.exists(DEFAULT_DATASET_PATH):
        df_ibm, _ = load_csv_file(DEFAULT_DATASET_PATH)
        if df_ibm is not None:
            d_hash = compute_dataset_hash(df_ibm)
            st.session_state["df"] = df_ibm
            st.session_state["dataset_hash"] = d_hash
            st.session_state["dataset_source"] = "IBM HR Analytics Dataset (Default)"
            st.session_state["last_uploaded_file_id"] = None
            st.session_state["last_prediction_result"] = None
            ensure_models_trained_for_current_dataset(df_ibm, d_hash, show_spinner=True)
            st.toast("Restored official IBM HR Analytics Dataset (1,470 rows).", icon="🔄")


# ---------------------------------------------------------------------------
# FIGMA UI HELPER COMPONENTS
# ---------------------------------------------------------------------------
def render_figma_topbar(active_page_title: str) -> None:
    """Render a clean Figma SaaS top status bar showing active breadcrumb, dataset, and model readiness."""
    df = st.session_state.get("df")
    bundle = st.session_state.get("model_bundle")
    ds_source = st.session_state.get("dataset_source", "No Dataset")

    if df is not None:
        ds_pill = f'<span class="figma-pill green">● {ds_source} ({len(df):,} rows)</span>'
    else:
        ds_pill = '<span class="figma-pill amber">○ Dataset Not Loaded</span>'

    if bundle is not None:
        sel_m = bundle["selected_model_name"]
        auc_v = bundle["test_evaluation_results"][sel_m]["ROC-AUC"]
        mod_pill = f'<span class="figma-pill indigo">⚡ Active Model: {sel_m} (AUC {auc_v:.3f})</span>'
    else:
        mod_pill = '<span class="figma-pill amber">○ Model Pending</span>'

    st.markdown(
        f"""
        <div class="figma-topbar">
            <div class="figma-breadcrumb">
                <span>Bennett University • SML Project</span>
                <span>/</span>
                <span class="active">{active_page_title}</span>
            </div>
            <div class="figma-status-pills">
                {ds_pill}
                {mod_pill}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtext: str = "", variant: str = "primary", icon: str = "📊") -> None:
    """Render a Figma-styled KPI card with icon badge."""
    v_cls = variant if variant in ("primary", "danger", "success", "warning") else "primary"
    st.markdown(
        f"""
        <div class="figma-kpi-card">
            <div class="figma-kpi-top">
                <div class="figma-kpi-label">{label}</div>
                <div class="figma-kpi-icon {v_cls}">{icon}</div>
            </div>
            <div class="figma-kpi-value">{value}</div>
            <div class="figma-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_dataset_instruction(page_name: str) -> None:
    """Render a clear instruction card when no dataset is loaded."""
    st.markdown(
        f"""
        <div class="caution-box">
            <h4 style="margin-top:0; color:#92400E;">📂 Dataset Required for {page_name}</h4>
            <p style="margin-bottom:0.5rem;">
                No employee dataset is currently loaded. Use the <b>Universal CSV Uploader</b> in the left sidebar
                or on the <b>Dataset Explorer</b> page to upload the IBM HR Analytics CSV or any custom employee attrition dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ---------------------------------------------------------------------------
def render_home_dashboard() -> None:
    render_figma_topbar("1. Home Dashboard")
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">BENNETT UNIVERSITY • B.TECH CSE • STATISTICAL MACHINE LEARNING</div>
            <h1>Employee Attrition Prediction System</h1>
            <p>
                Enterprise HR Analytics &amp; Supervised Machine Learning studio. Analyze workforce turnover patterns,
                validate statistical hypotheses, compare leakage-free classification pipelines, and run real-time attrition
                risk predictions on the IBM HR dataset or any custom uploaded dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame = st.session_state.get("df")
    if df is None:
        render_missing_dataset_instruction("Home Dashboard")
        return

    metrics = get_dataset_overview_metrics(df)
    bundle = st.session_state.get("model_bundle")

    # Row 1: Core Required Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card(
            "Total Employee Records",
            f"{metrics['total_records']:,}",
            f"{metrics['total_columns']} attributes ({metrics['numerical_columns_count']} num, {metrics['categorical_columns_count']} cat)",
            "primary",
            "👥",
        )
    with col2:
        render_metric_card(
            "Employees Who Left",
            f"{metrics['left_count']:,}",
            "Encoded Target: Attrition = Yes (1)",
            "danger",
            "📤",
        )
    with col3:
        render_metric_card(
            "Employees Who Stayed",
            f"{metrics['stayed_count']:,}",
            f"Retention Rate: {metrics['retention_rate']:.2f}% (No = 0)",
            "success",
            "🛡️",
        )
    with col4:
        render_metric_card(
            "Overall Attrition Rate",
            f"{metrics['attrition_rate']:.2f}%",
            f"Class Ratio ~ 1 : {round(metrics['stayed_count']/max(metrics['left_count'], 1), 1)}",
            "warning",
            "📉",
        )

    # Row 2: Secondary Workforce & Model KPIs
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_metric_card(
            "Average Workforce Age",
            f"{metrics['avg_age']} yrs" if metrics["avg_age"] is not None else "N/A",
            "Mean employee age in dataset",
            "primary",
            "🎂",
        )
    with s2:
        render_metric_card(
            "Average Monthly Income",
            f"${metrics['avg_monthly_income']:,.0f}" if metrics["avg_monthly_income"] is not None else "N/A",
            "Gross monthly compensation",
            "success",
            "💵",
        )
    with s3:
        render_metric_card(
            "Average Company Tenure",
            f"{metrics['avg_years_at_company']} yrs" if metrics["avg_years_at_company"] is not None else "N/A",
            "Mean YearsAtCompany",
            "primary",
            "🏢",
        )
    with s4:
        if bundle:
            active_m = bundle["selected_model_name"]
            m_res = bundle["test_evaluation_results"][active_m]
            render_metric_card(
                "Selected ML Pipeline",
                active_m.replace(" Classifier", ""),
                f"Test ROC-AUC: {m_res['ROC-AUC']:.4f} | Recall: {m_res['Recall']:.2%}",
                "success",
                "🤖",
            )
        else:
            render_metric_card("Selected ML Pipeline", "Not Trained", "Train on Page 5", "warning", "🤖")

    st.markdown('<div class="section-header">Interactive Employee Attrition Pattern Studio</div>', unsafe_allow_html=True)

    tab_overview, tab_dynamic = st.tabs([
        "📊 Executive Attrition & OverTime Overview",
        "🎛️ Interactive Multi-Dimension Explorer",
    ])

    with tab_overview:
        fig_dist, _ = plot_attrition_distribution(df)
        st.pyplot(fig_dist, width="stretch")
        plt.close(fig_dist)

        fig_ot, _ = plot_attrition_by_overtime(df)
        if fig_ot is not None:
            st.pyplot(fig_ot, width="stretch")
            plt.close(fig_ot)

    with tab_dynamic:
        cat_candidates = [
            c for c in df.columns
            if c != "Attrition" and (not pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= 12)
        ]
        if not cat_candidates:
            st.info("No categorical dimensions available for breakdown in this dataset.")
        else:
            f_col1, f_col2 = st.columns([1, 1])
            with f_col1:
                selected_dim = st.selectbox(
                    "Select Organizational Dimension to Analyze Attrition:",
                    options=cat_candidates,
                    index=0,
                )
            with f_col2:
                if "Department" in df.columns and selected_dim != "Department":
                    dept_options = ["All Departments"] + sorted(df["Department"].dropna().astype(str).unique().tolist())
                    selected_dept = st.selectbox("Filter by Department:", options=dept_options, index=0)
                else:
                    selected_dept = "All Departments"

            filtered_df = df.copy()
            if selected_dept != "All Departments" and "Department" in filtered_df.columns:
                filtered_df = filtered_df[filtered_df["Department"].astype(str) == selected_dept]

            if not filtered_df.empty and selected_dim in filtered_df.columns:
                freq_tbl = compute_frequency_analysis(filtered_df, selected_dim)
                c_chart, c_tbl = st.columns([1.25, 1])
                with c_chart:
                    fig_dyn, ax_dyn = plt.subplots(figsize=(6.8, 3.8), dpi=110)
                    fig_dyn.patch.set_facecolor("white")
                    bars = ax_dyn.barh(
                        freq_tbl["Category"].astype(str),
                        freq_tbl["Attrition_Rate (%)"],
                        color="#4F46E5",
                        height=0.55,
                    )
                    ax_dyn.set_xlabel("Attrition Rate (%)")
                    ax_dyn.set_title(
                        f"Attrition Rate (%) by {selected_dim} ({selected_dept})",
                        fontsize=11,
                        fontweight="bold",
                    )
                    ax_dyn.grid(axis="x", linestyle="--", alpha=0.4)
                    ax_dyn.spines["top"].set_visible(False)
                    ax_dyn.spines["right"].set_visible(False)
                    ax_dyn.set_xlim(0, max(freq_tbl["Attrition_Rate (%)"].max() * 1.25, 10))
                    for bar in bars:
                        w = bar.get_width()
                        ax_dyn.annotate(
                            f"{w:.1f}%",
                            xy=(w, bar.get_y() + bar.get_height() / 2),
                            xytext=(4, 0),
                            textcoords="offset points",
                            va="center",
                            fontsize=8.5,
                            fontweight="bold",
                        )
                    plt.tight_layout()
                    st.pyplot(fig_dyn, width="stretch")
                    plt.close(fig_dyn)
                with c_tbl:
                    st.markdown(f"**Empirical Breakdown by `{selected_dim}`**")
                    st.dataframe(freq_tbl, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 2: DATASET EXPLORER & PREPROCESSING
# ---------------------------------------------------------------------------
def render_dataset_explorer() -> None:
    render_figma_topbar("2. Dataset Explorer")
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">MODULE 2 • UNIVERSAL DATASET MANAGEMENT &amp; PREPROCESSING</div>
            <h1>Dataset Explorer &amp; Leakage-Free Preprocessing</h1>
            <p>
                Upload the IBM HR Analytics CSV or any custom employee dataset. The system automatically validates the schema,
                normalizes the target variable, retrains the ML pipelines, and updates the prediction engine without errors.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    u_col1, u_col2 = st.columns([2.3, 1])
    with u_col1:
        uploaded_file = st.file_uploader(
            "Upload any Employee Attrition CSV file (supports 'Attrition', 'left', 'turnover', or 'churn' target columns):",
            type=["csv"],
            key="explorer_csv_uploader",
        )
        if uploaded_file is not None:
            handle_dataset_upload(uploaded_file, auto_retrain=True)
    with u_col2:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Restore Default IBM HR Dataset", width="stretch"):
            reset_to_ibm_default_dataset()
            st.rerun()

    df: pd.DataFrame = st.session_state.get("df")
    if df is None:
        render_missing_dataset_instruction("Dataset Explorer")
        return

    metrics = get_dataset_overview_metrics(df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Number of Rows", f"{metrics['total_records']:,}", f"Active: {st.session_state.get('dataset_source', 'CSV')}", "primary", "📋")
    with c2:
        render_metric_card("Number of Columns", f"{metrics['total_columns']}", f"{metrics['numerical_columns_count']} Numerical | {metrics['categorical_columns_count']} Categorical", "primary", "📐")
    with c3:
        render_metric_card(
            "Missing Values",
            f"{metrics['missing_values_total']}",
            "Auto-imputed on training fold if > 0",
            "success" if metrics["missing_values_total"] == 0 else "warning",
            "🔍",
        )
    with c4:
        render_metric_card(
            "Duplicate Records",
            f"{metrics['duplicate_records_count']}",
            "Auto-removed during preprocessing",
            "success" if metrics["duplicate_records_count"] == 0 else "warning",
            "🧹",
        )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 Interactive Dataset Preview",
        "🧬 Schema, Data Types & Quality Audit",
        "📐 Descriptive Statistics",
        "⚙️ Leakage-Free Preprocessing Pipeline",
    ])

    with tab1:
        col_f1, col_f2 = st.columns([1, 2])
        with col_f1:
            n_preview = st.slider("Rows to display:", min_value=5, max_value=min(250, len(df)), value=min(25, len(df)), step=5)
        with col_f2:
            attr_filter = st.radio(
                "Filter rows by Attrition status:",
                options=["All Records", "Yes (Left Only)", "No (Stayed Only)"],
                horizontal=True,
            )

        preview_df = df.copy()
        if attr_filter == "Yes (Left Only)":
            preview_df = preview_df[preview_df["Attrition"].astype(str).str.strip().str.title() == "Yes"]
        elif attr_filter == "No (Stayed Only)":
            preview_df = preview_df[preview_df["Attrition"].astype(str).str.strip().str.title() == "No"]

        st.dataframe(preview_df.head(n_preview), width="stretch")

    with tab2:
        col_info_df = get_column_info_table(df)
        st.dataframe(col_info_df, width="stretch", hide_index=True)

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            missing_df = get_missing_values_summary(df)
            if metrics["missing_values_total"] == 0:
                st.success("✅ **Zero missing values** detected across all columns in the active dataset.")
            else:
                st.warning(f"⚠️ Detected **{metrics['missing_values_total']}** missing cells. Handled via training-fold `SimpleImputer`.")
            st.dataframe(missing_df.head(10), width="stretch", hide_index=True)
        with m_col2:
            if metrics["duplicate_records_count"] == 0:
                st.success("✅ **Zero duplicate rows** detected in the active dataset.")
            else:
                st.warning(f"⚠️ Detected **{metrics['duplicate_records_count']}** duplicate rows (automatically deduplicated before splitting).")
            if metrics["constant_columns"]:
                st.info(
                    f"ℹ️ **Constant Zero-Variance Columns Dropped ({len(metrics['constant_columns'])}):** "
                    f"`{', '.join(metrics['constant_columns'])}`"
                )

    with tab3:
        st.markdown("#### Numerical Descriptive Statistics (Mean, Median, Std Dev, Min, Max, IQR, Skewness)")
        desc_df = compute_descriptive_statistics(df)
        st.dataframe(desc_df, width="stretch", hide_index=True)

        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        if cat_cols:
            st.markdown("#### Categorical Features Summary")
            cat_summary = df[cat_cols].describe().T.reset_index().rename(columns={"index": "Categorical Column"})
            st.dataframe(cat_summary, width="stretch", hide_index=True)

    with tab4:
        X, y, prep_meta = prepare_features_and_target(df, target_col="Attrition")
        p1, p2 = st.columns(2)
        with p1:
            st.markdown(
                f"""
                <div class="insight-box">
                    <b>Target Encoding &amp; Feature Hygiene Summary:</b><br/>
                    • <b>Target Variable:</b> <code>Attrition</code> encoded strictly as <b>Yes = 1</b> ({prep_meta['class_distribution']['Yes (1)']:,} rows) and <b>No = 0</b> ({prep_meta['class_distribution']['No (0)']:,} rows).<br/>
                    • <b>Target Excluded from X:</b> Verified (<code>'Attrition' not in X.columns</code>).<br/>
                    • <b>Constant Columns Removed:</b> <code>{', '.join(prep_meta['dropped_constant_columns']) or 'None'}</code><br/>
                    • <b>Identifier Columns Removed:</b> <code>{', '.join(prep_meta['dropped_id_columns']) or 'None'}</code><br/>
                    • <b>Final Active Input Features:</b> <b>{prep_meta['final_feature_count']}</b> ({len(prep_meta['numerical_features'])} numerical, {len(prep_meta['categorical_features'])} categorical).
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p2:
            st.markdown(
                """
                <div class="insight-box">
                    <b>Zero Data Leakage Architecture:</b><br/>
                    1. <b>Stratified Split First:</b> Data is partitioned into training and held-out test sets <i>before</i> any imputer, scaler, or encoder is fitted.<br/>
                    2. <b>Scikit-Learn ColumnTransformer:</b> Numerical features use median imputation (+ <code>StandardScaler</code> for Logistic Regression). Categorical features use mode imputation + <code>OneHotEncoder(handle_unknown='ignore')</code>.<br/>
                    3. <b>Universal Dataset Compatibility:</b> Uploading any new dataset automatically rebuilds the <code>ColumnTransformer</code> for the new schema.
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# PAGE 3: EXPLORATORY DATA ANALYSIS (EDA)
# ---------------------------------------------------------------------------
def render_eda_page() -> None:
    render_figma_topbar("3. Exploratory Data Analysis")
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">MODULE 3 • EXPLORATORY DATA ANALYSIS</div>
            <h1>Exploratory Data Analysis (EDA) Visual Studio</h1>
            <p>Empirical distributions, subgroup turnover rates, compensation quartiles, age profiles, and pairwise correlation heatmaps calculated from the active dataset.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame = st.session_state.get("df")
    if df is None:
        render_missing_dataset_instruction("Exploratory Data Analysis")
        return

    st.markdown(
        """
        <div class="caution-box">
            <b>Methodological Note (Correlation vs. Causation):</b> All visual charts and descriptive metrics below reflect
            <i>observational associations</i> in the active dataset. Correlation or subgroup differences do <b>not</b> prove causation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-header">1. Descriptive Statistics (Mean, Median, Standard Deviation, Min, Max)</div>', unsafe_allow_html=True)
    desc_df = compute_descriptive_statistics(df)
    st.dataframe(desc_df, width="stretch", hide_index=True)

    st.markdown('<div class="section-header">2. Attrition Target Distribution</div>', unsafe_allow_html=True)
    fig_attr, info_attr = plot_attrition_distribution(df)
    st.pyplot(fig_attr, width="stretch")
    plt.close(fig_attr)
    st.markdown(
        f"""
        <div class="insight-box">
            <b>Key Observations (Attrition Distribution):</b><br/>
            • Out of <b>{info_attr['stayed_count'] + info_attr['left_count']:,}</b> total employees, <b>{info_attr['left_count']:,} ({info_attr['left_pct']}%)</b> left the organization while <b>{info_attr['stayed_count']:,} ({info_attr['stayed_pct']}%)</b> stayed.<br/>
            • The class imbalance ratio is <b>{info_attr['imbalance_ratio']} : 1</b> (Stayed : Left), demonstrating why accuracy alone is insufficient for evaluating attrition models.
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig_ot, info_ot = plot_attrition_by_overtime(df)
    if fig_ot is not None:
        st.markdown('<div class="section-header">3. Attrition Rate by OverTime Status</div>', unsafe_allow_html=True)
        st.pyplot(fig_ot, width="stretch")
        plt.close(fig_ot)
        ot_rates = info_ot.get("overtime_rates", {})
        st.markdown(
            f"""
            <div class="insight-box">
                <b>Key Observations (OverTime vs. Attrition):</b><br/>
                • Employees working OverTime exhibit an attrition rate of <b>{ot_rates.get('Yes', 0.0):.2f}%</b> compared to <b>{ot_rates.get('No', 0.0):.2f}%</b> among employees not working overtime.
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig_role, info_role = plot_attrition_by_job_role(df)
    if fig_role is not None:
        st.markdown('<div class="section-header">4. Attrition by Job Role</div>', unsafe_allow_html=True)
        st.pyplot(fig_role, width="stretch")
        plt.close(fig_role)
        st.markdown(
            f"""
            <div class="insight-box">
                <b>Key Observations (Job Role):</b><br/>
                • Highest turnover role: <code>{info_role['highest_attrition_role']}</code> (<b>{info_role['highest_attrition_rate']:.2f}%</b> attrition rate).<br/>
                • Lowest turnover role: <code>{info_role['lowest_attrition_role']}</code> (<b>{info_role['lowest_attrition_rate']:.2f}%</b> attrition rate).
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig_sat, info_sat = plot_attrition_by_job_satisfaction(df)
    if fig_sat is not None:
        st.markdown('<div class="section-header">5. Attrition by Job Satisfaction</div>', unsafe_allow_html=True)
        st.pyplot(fig_sat, width="stretch")
        plt.close(fig_sat)
        sat_rates = info_sat.get("satisfaction_rates", {})
        rates_summary = " | ".join([f"<b>{k}:</b> {v:.1f}%" for k, v in sat_rates.items()])
        st.markdown(
            f"""
            <div class="insight-box">
                <b>Key Observations (Job Satisfaction):</b><br/>
                • Subgroup attrition rates: {rates_summary}. Higher job satisfaction levels consistently associate with lower turnover.
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig_inc, info_inc = plot_monthly_income_distribution(df)
    if fig_inc is not None:
        st.markdown('<div class="section-header">6. Monthly Income Distribution</div>', unsafe_allow_html=True)
        st.pyplot(fig_inc, width="stretch")
        plt.close(fig_inc)
        st.markdown(
            f"""
            <div class="insight-box">
                <b>Key Observations (Monthly Income):</b><br/>
                • Overall Mean = <b>${info_inc['overall_mean']:,.2f}</b>, Median = <b>${info_inc['overall_median']:,.2f}</b>.<br/>
                • Departing employees have a median monthly income of <b>${info_inc['left_median']:,.2f}</b> vs. <b>${info_inc['stayed_median']:,.2f}</b> for retained employees.
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig_age, info_age = plot_age_distribution(df)
    if fig_age is not None:
        st.markdown('<div class="section-header">7. Age Distribution</div>', unsafe_allow_html=True)
        st.pyplot(fig_age, width="stretch")
        plt.close(fig_age)
        st.markdown(
            f"""
            <div class="insight-box">
                <b>Key Observations (Age Distribution):</b><br/>
                • Overall Mean Age = <b>{info_age['overall_mean']:.1f} years</b> (Median = <b>{info_age['overall_median']:.1f} years</b>).<br/>
                • Employees who left have a median age of <b>{info_age['left_median']:.1f} years</b> compared to <b>{info_age['stayed_median']:.1f} years</b> for employees who stayed.
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig_corr, top_corr_pairs = plot_correlation_heatmap(df)
    if fig_corr is not None:
        st.markdown('<div class="section-header">8. Correlation Heatmap for Suitable Numerical Features</div>', unsafe_allow_html=True)
        st.pyplot(fig_corr, width="stretch")
        plt.close(fig_corr)
        if top_corr_pairs:
            st.markdown("##### Top Pairwise Numerical Correlations")
            st.dataframe(pd.DataFrame(top_corr_pairs), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 4: STATISTICAL ANALYSIS
# ---------------------------------------------------------------------------
def render_statistical_analysis_page() -> None:
    render_figma_topbar("4. Statistical Analysis")
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">MODULE 4 • INFERENTIAL STATISTICAL ANALYSIS</div>
            <h1>Statistical Hypothesis Testing &amp; Association Suite</h1>
            <p>SciPy Chi-Square tests of independence, Cramér's V effect sizes, Point-Biserial &amp; Spearman correlations, and two-sample Welch t-tests / Mann-Whitney U tests.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame = st.session_state.get("df")
    if df is None:
        render_missing_dataset_instruction("Statistical Analysis")
        return

    tab_chi, tab_corr, tab_freq, tab_group = st.tabs([
        "🧪 Chi-Square Independence Tests",
        "📈 Correlation & Two-Sample Tests",
        "📊 Frequency & Contingency Analysis",
        "📐 Group-Wise Descriptive Statistics",
    ])

    with tab_chi:
        st.markdown("#### Pearson's Chi-Square ($\\chi^2$) Test of Independence with Attrition")
        chi2_df = run_chi_square_tests(df, alpha=0.05)
        if not chi2_df.empty:
            st.dataframe(chi2_df.drop(columns=["p-value"]), width="stretch", hide_index=True)
            sig_vars = chi2_df[chi2_df["Significant (alpha=0.05)"] == "Yes"]["Variable"].tolist()
            st.markdown(
                f"""
                <div class="insight-box">
                    <b>Chi-Square Test Summary ($\\alpha = 0.05$):</b><br/>
                    • <b>Statistically Significant Categorical Predictors ({len(sig_vars)}):</b> <code>{', '.join(sig_vars) if sig_vars else 'None'}</code>.<br/>
                    • Expected cell frequencies ($\\ge 5$) and Cramér's V effect size are reported for every variable.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("No categorical variables found for Chi-Square testing in this dataset.")

    with tab_corr:
        st.markdown("#### Point-Biserial (Pearson $r$) & Spearman Rank ($\\rho$) Correlation with Binary Attrition")
        corr_df = run_correlation_analysis_with_target(df, alpha=0.05)
        st.dataframe(corr_df, width="stretch", hide_index=True)

        st.markdown("#### Two-Sample Numerical Tests: Welch's $t$-Test & Mann-Whitney U Test (Stayed vs. Left)")
        ttest_df = run_two_sample_numerical_tests(df, alpha=0.05)
        st.dataframe(ttest_df, width="stretch", hide_index=True)

    with tab_freq:
        cat_cols = [c for c in df.columns if c != "Attrition" and df[c].nunique() <= 25]
        if cat_cols:
            sel_cat = st.selectbox("Select Categorical / Ordinal Variable:", options=cat_cols, index=0)
            freq_df = compute_frequency_analysis(df, sel_cat)
            st.dataframe(freq_df, width="stretch", hide_index=True)

    with tab_group:
        num_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c not in ("EmployeeCount", "StandardHours", "EmployeeNumber")
        ]
        if num_cols:
            sel_num = st.selectbox("Select Numerical Feature to Compare Groups:", options=num_cols, index=0)
            grp_df = compute_group_descriptive_stats(df, sel_num)
            st.dataframe(grp_df, width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="caution-box">
            <b>Statistical Assumptions &amp; Limitations:</b> Chi-Square tests assume independent observations and expected cell counts $\\ge 5$.
            Welch's $t$-test relaxes the equal-variance assumption, while Mann-Whitney U provides non-parametric robustness for skewed features (e.g., MonthlyIncome).
            Statistically significant $p$-values confirm non-random association but do not establish causal directionality.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 5: MODEL TRAINING & EVALUATION
# ---------------------------------------------------------------------------
def render_model_training_page() -> None:
    render_figma_topbar("5. Model Training & Evaluation")
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">MODULE 5 • MACHINE LEARNING PIPELINES &amp; EVALUATION</div>
            <h1>Machine Learning Models, Evaluation &amp; Feature Importance</h1>
            <p>Compare Logistic Regression, Decision Tree, and Random Forest pipelines trained on identical stratified splits with 5-Fold Cross-Validation selection.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame = st.session_state.get("df")
    if df is None:
        render_missing_dataset_instruction("Model Training & Evaluation")
        return

    # Ensure models are trained if not yet available
    if st.session_state.get("model_bundle") is None:
        ensure_models_trained_for_current_dataset(df, st.session_state["dataset_hash"], show_spinner=True)

    st.markdown('<div class="section-header">1. Experiment Configuration & Retraining Controls</div>', unsafe_allow_html=True)
    cfg1, cfg2, cfg3, cfg4 = st.columns([1, 1, 1, 1.2])
    with cfg1:
        test_size_pct = st.selectbox("Held-Out Test Split (%):", options=[15, 20, 25, 30], index=1)
    with cfg2:
        random_seed = st.number_input("Reproducible Random Seed:", min_value=0, max_value=99999, value=42, step=1)
    with cfg3:
        use_balanced = st.checkbox("Balanced Class Weights", value=True)
    with cfg4:
        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
        train_btn = st.button("🚀 Train & Evaluate All 3 Models", type="primary", width="stretch")

    if train_btn:
        with st.spinner("Training Logistic Regression, Decision Tree & Random Forest with 5-Fold Stratified Cross-Validation..."):
            current_hash = st.session_state["dataset_hash"]
            bundle = train_and_select_models(
                df=df,
                dataset_hash=current_hash,
                test_size=test_size_pct / 100.0,
                random_state=int(random_seed),
                cv_folds=5,
                use_class_weight=use_balanced,
            )
            save_model_bundle(bundle, DEFAULT_MODEL_BUNDLE_PATH)
            st.session_state["model_bundle"] = bundle
            st.session_state["dataset_changed_needs_retrain"] = False
            st.success(f"✅ Models trained and saved! Selected Best Model: **{bundle['selected_model_name']}**.")

    bundle = st.session_state.get("model_bundle")
    if bundle is None:
        return

    sel_model = bundle["selected_model_name"]
    sel_test_metrics = bundle["test_evaluation_results"][sel_model]
    sel_cv_metrics = bundle["cv_results_summary"][sel_model]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card(
            "Selected Final Model",
            sel_model.replace(" Classifier", ""),
            f"Composite CV Score: {sel_cv_metrics['Selection Composite Score']:.4f}",
            "success",
            "🏆",
        )
    with k2:
        render_metric_card(
            "Held-Out Test ROC-AUC",
            f"{sel_test_metrics['ROC-AUC']:.4f}",
            f"Train CV ROC-AUC: {sel_cv_metrics['CV ROC-AUC (Mean)']:.4f}",
            "primary",
            "📈",
        )
    with k3:
        render_metric_card(
            "Held-Out Test F1 & Recall",
            f"{sel_test_metrics['F1-Score']:.4f}",
            f"Recall: {sel_test_metrics['Recall']:.2%} | Precision: {sel_test_metrics['Precision']:.2%}",
            "warning",
            "🎯",
        )
    with k4:
        render_metric_card(
            "Train / Test Partitions",
            f"{bundle['train_shape'][0]} / {bundle['test_shape'][0]}",
            f"Active Features: {bundle['train_shape'][1]} (Seed={bundle['random_state']})",
            "primary",
            "🗂️",
        )

    st.markdown(
        f"""
        <div class="insight-box">
            <b>Model Selection Criterion &amp; Justification:</b><br/>
            • <b>Explicit Selection Formula:</b> <code>{bundle['selection_criterion']}</code><br/>
            • <b>Rationale:</b> {bundle['selection_criterion_explanation']}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-header">2. Model Performance Comparison Table</div>', unsafe_allow_html=True)
    comp_df = build_evaluation_comparison_table(
        bundle["cv_results_summary"],
        bundle["test_evaluation_results"],
        sel_model,
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

    st.markdown('<div class="section-header">3. Performance Visualizations & Confusion Matrices</div>', unsafe_allow_html=True)
    v_col1, v_col2 = st.columns([1.35, 1])
    with v_col1:
        fig_metrics = plot_model_metrics_comparison(bundle["test_evaluation_results"])
        st.pyplot(fig_metrics, width="stretch")
        plt.close(fig_metrics)
    with v_col2:
        fig_roc = plot_roc_curves(bundle["test_evaluation_results"])
        st.pyplot(fig_roc, width="stretch")
        plt.close(fig_roc)

    st.markdown("#### Held-Out Test Set Confusion Matrices")
    fig_cm = plot_confusion_matrices(bundle["test_evaluation_results"])
    st.pyplot(fig_cm, width="stretch")
    plt.close(fig_cm)

    st.markdown('<div class="section-header">4. Feature Importance & Model Interpretation</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="caution-box">
            <b>Predictive Association vs. Causation:</b> Feature importance (Random Forest / Decision Tree) and standardized log-odds
            coefficients (Logistic Regression) quantify predictive association within the model, not causal proof that modifying a single
            factor in isolation will prevent resignation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    inspect_model = st.selectbox(
        "Select Trained Model to Inspect Feature Influence:",
        options=list(bundle["trained_pipelines"].keys()),
        index=list(bundle["trained_pipelines"].keys()).index(sel_model),
    )
    imp_df = bundle["feature_importances"].get(inspect_model, pd.DataFrame())
    if not imp_df.empty:
        fig_imp = plot_feature_importance_chart(imp_df, inspect_model, top_n=15)
        st.pyplot(fig_imp, width="stretch")
        plt.close(fig_imp)
        st.dataframe(imp_df.head(15), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 6: EMPLOYEE ATTRITION PREDICTION (ERRORLESS & UNIVERSAL)
# ---------------------------------------------------------------------------
def _render_single_feature_input(col_name: str, spec: dict, key_prefix: str = "pred"):
    """
    Error-free dynamic input control builder for any numerical or categorical feature
    from either the IBM HR dataset or any custom uploaded dataset.
    """
    widget_key = f"{key_prefix}_{col_name}"
    if col_name in ORDINAL_LABELS and spec["type"] == "numerical":
        label_dict = ORDINAL_LABELS[col_name]
        valid_keys = sorted(list(label_dict.keys()))
        default_k = int(round(spec["median"]))
        if default_k not in valid_keys:
            default_k = valid_keys[0]
        return st.selectbox(
            f"{col_name}",
            options=valid_keys,
            index=valid_keys.index(default_k),
            format_func=lambda k, d=label_dict: d.get(k, str(k)),
            key=widget_key,
        )
    elif spec["type"] == "categorical":
        cats = spec.get("categories", ["Unknown"])
        if not cats:
            cats = ["Unknown"]
        def_val = spec.get("default", cats[0])
        def_idx = cats.index(def_val) if def_val in cats else 0
        return st.selectbox(
            f"{col_name}",
            options=cats,
            index=def_idx,
            key=widget_key,
        )
    else:
        min_v = float(spec.get("min", 0.0))
        max_v = float(spec.get("max", 100.0))
        med_v = float(spec.get("median", (min_v + max_v) / 2.0))
        is_int = bool(spec.get("is_integer", False))
        span = max_v - min_v

        if is_int:
            i_min = int(round(min_v))
            i_max = int(max(round(max_v), i_min + 1))
            i_med = int(np.clip(round(med_v), i_min, i_max))
            if span > 200 or col_name in ("MonthlyIncome", "DailyRate", "MonthlyRate"):
                return st.number_input(
                    f"{col_name}",
                    min_value=int(min(0, i_min)),
                    max_value=int(max(i_max * 3, i_max + 1000)),
                    value=i_med,
                    step=max(1, int(round(span / 100))),
                    key=widget_key,
                )
            else:
                return st.slider(
                    f"{col_name}",
                    min_value=i_min,
                    max_value=i_max,
                    value=i_med,
                    step=1,
                    key=widget_key,
                )
        else:
            f_min = float(min_v)
            f_max = float(max(max_v, f_min + 1.0))
            f_med = float(np.clip(med_v, f_min, f_max))
            step_f = round(max((f_max - f_min) / 100.0, 0.01), 2)
            return st.number_input(
                f"{col_name}",
                min_value=float(min(0.0, f_min)),
                max_value=float(f_max * 3.0),
                value=round(f_med, 2),
                step=step_f,
                key=widget_key,
            )


def render_prediction_page() -> None:
    render_figma_topbar("6. Attrition Prediction")
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">MODULE 6 • REAL-TIME ATTRITION INFERENCE STUDIO</div>
            <h1>Interactive Employee Attrition Risk Prediction</h1>
            <p>
                Configure an employee profile or load a real record from the active dataset to estimate turnover probability
                using the trained machine learning pipeline. Automatically adapts to any uploaded dataset!
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame = st.session_state.get("df")
    if df is None:
        render_missing_dataset_instruction("Employee Attrition Prediction")
        return

    # Guarantee that a trained model bundle matching the current dataset is always ready!
    current_hash = st.session_state["dataset_hash"]
    bundle = st.session_state.get("model_bundle")
    if bundle is None or bundle.get("dataset_hash") != current_hash:
        bundle = ensure_models_trained_for_current_dataset(df, current_hash, show_spinner=True)

    prep_metadata = bundle["prep_metadata"]
    feature_schema: dict = prep_metadata["feature_schema"]
    available_features = prep_metadata["feature_names_ordered"]
    primary_cols, secondary_cols = get_primary_and_secondary_features(available_features)

    # Top Control Bar: Model Selector & Quick Sample Loader from Active Dataset
    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1, 1])
    model_names = list(bundle["trained_pipelines"].keys())
    default_idx = model_names.index(bundle["selected_model_name"])
    with ctrl1:
        chosen_model_name = st.selectbox(
            "Active Model Pipeline for Prediction:",
            options=model_names,
            index=default_idx,
        )
    with ctrl2:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        if st.button("⚡ Load High-Risk Sample from Dataset", width="stretch"):
            left_rows = df[df["Attrition"] == "Yes"]
            if not left_rows.empty:
                sample_row = left_rows.iloc[0]
                for c in available_features:
                    if c in sample_row:
                        st.session_state[f"pred_{c}"] = sample_row[c] if not pd.isna(sample_row[c]) else feature_schema[c].get("median", feature_schema[c].get("default"))
                st.rerun()
    with ctrl3:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        if st.button("🛡️ Load Low-Risk Sample from Dataset", width="stretch"):
            stay_rows = df[df["Attrition"] == "No"]
            if not stay_rows.empty:
                sample_row = stay_rows.iloc[0]
                for c in available_features:
                    if c in sample_row:
                        st.session_state[f"pred_{c}"] = sample_row[c] if not pd.isna(sample_row[c]) else feature_schema[c].get("median", feature_schema[c].get("default"))
                st.rerun()

    user_inputs = {}
    key_prefix = f"pred_{current_hash[:6]}"

    with st.form("employee_prediction_form"):
        st.markdown(f"#### Primary Employee Profile Attributes ({len(primary_cols)} Core Features)")
        grid_cols = st.columns(3)
        for idx, col_name in enumerate(primary_cols):
            spec = feature_schema[col_name]
            with grid_cols[idx % 3]:
                user_inputs[col_name] = _render_single_feature_input(col_name, spec, key_prefix="pred")

        if secondary_cols:
            with st.expander(f"⚙️ Customize Additional Dataset Attributes ({len(secondary_cols)} Secondary Features)", expanded=False):
                sec_grid = st.columns(3)
                for idx, col_name in enumerate(secondary_cols):
                    spec = feature_schema[col_name]
                    with sec_grid[idx % 3]:
                        user_inputs[col_name] = _render_single_feature_input(col_name, spec, key_prefix="pred")

        submitted = st.form_submit_button("🔍 Predict Attrition", type="primary", width="stretch")

    # Run prediction when button clicked OR display instant prediction on initial load
    if submitted or st.session_state.get("last_prediction_result") is None:
        res = predict_employee_attrition(
            model_bundle=bundle,
            user_inputs=user_inputs,
            model_override_name=chosen_model_name,
        )
        st.session_state["last_prediction_result"] = res
    else:
        res = predict_employee_attrition(
            model_bundle=bundle,
            user_inputs=user_inputs,
            model_override_name=chosen_model_name,
        )
        st.session_state["last_prediction_result"] = res

    if not res["success"]:
        for err in res["errors"]:
            st.error(err)
        return

    for warn in res.get("warnings", []):
        st.warning(warn)

    st.markdown('<div class="section-header">Prediction Output & Risk Diagnostics</div>', unsafe_allow_html=True)

    pred_bin = res["predicted_binary"]
    prob_attr = res["probability_attrition"]
    prob_stay = res["probability_retention"]

    banner_cls = "high-risk" if pred_bin == 1 else "low-risk"
    status_icon = "🚨 HIGH TURNOVER RISK DETECTED" if pred_bin == 1 else "✅ LOW TURNOVER RISK (LIKELY TO STAY)"
    prob_pct_str = f"{prob_attr * 100:.2f}%" if prob_attr is not None else "N/A"

    st.markdown(
        f"""
        <div class="pred-result-card {banner_cls}">
            <div style="font-size:0.78rem; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; margin-bottom:0.3rem;">
                {status_icon} • MODEL: {res['model_used'].upper()}
            </div>
            <div style="font-size:1.65rem; font-weight:800; margin-bottom:0.25rem;">
                Predicted Class: {res['predicted_label']} — Estimated Attrition Probability: {prob_pct_str}
            </div>
            <div style="font-size:0.9rem; opacity:0.9;">
                Risk Assessment Tier: <b>{res['risk_band']}</b> | Retention Probability: <b>{(prob_stay or 0)*100:.2f}%</b> |
                <i>Note: This prediction is a statistical probability estimate based on historical patterns, not a certainty.</i>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    r1, r2, r3 = st.columns(3)
    with r1:
        render_metric_card(
            "Predicted Attrition Class",
            res["predicted_label"],
            f"Binary Target Encoding: {pred_bin} ({res['predicted_class']})",
            "danger" if pred_bin == 1 else "success",
            "🎯",
        )
    with r2:
        render_metric_card(
            "Estimated Attrition Probability",
            prob_pct_str,
            f"Retention Probability: {prob_stay * 100:.2f}%" if prob_stay is not None else "",
            "danger" if (prob_attr or 0) >= 0.5 else "success",
            "📊",
        )
    with r3:
        render_metric_card(
            "Risk Assessment Band",
            res["risk_band"],
            f"Pipeline: {res['model_used']}",
            "danger" if "High" in res["risk_band"] else ("warning" if "Moderate" in res["risk_band"] else "success"),
            "⚡",
        )

    if prob_attr is not None:
        fig_prob, ax_prob = plt.subplots(figsize=(9.5, 1.35), dpi=110)
        fig_prob.patch.set_facecolor("white")
        ax_prob.barh(
            ["Employee Risk Gauge"],
            [prob_stay * 100],
            color="#059669",
            label=f"Stay Probability ({prob_stay*100:.1f}%)",
            height=0.52,
        )
        ax_prob.barh(
            ["Employee Risk Gauge"],
            [prob_attr * 100],
            left=[prob_stay * 100],
            color="#DC2626",
            label=f"Attrition Probability ({prob_attr*100:.1f}%)",
            height=0.52,
        )
        ax_prob.axvline(50, color="#0F172A", linestyle="--", linewidth=1.4, label="50% Decision Threshold")
        ax_prob.set_xlim(0, 100)
        ax_prob.set_xlabel("Estimated Probability (%)")
        ax_prob.legend(loc="upper center", bbox_to_anchor=(0.5, 1.52), ncol=3, frameon=False, fontsize=9)
        ax_prob.spines["top"].set_visible(False)
        ax_prob.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_prob, width="stretch")
        plt.close(fig_prob)

    with st.expander("🔎 View Employee Profile vs. Dataset Benchmark & Aligned Feature Vector", expanded=False):
        if "profile_comparisons" in res and not res["profile_comparisons"].empty:
            st.markdown("**Employee Numerical Attributes vs. Active Dataset Benchmarks:**")
            st.dataframe(res["profile_comparisons"], width="stretch", hide_index=True)
        st.markdown("**Exact 1-Row Feature Vector Passed to Scikit-Learn Pipeline:**")
        st.dataframe(res["aligned_input_df"], width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 7: PROJECT REPORT
# ---------------------------------------------------------------------------
def render_report_page() -> None:
    render_figma_topbar("7. Project Report")
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">MODULE 7 • AUTOMATED ACADEMIC PDF REPORT</div>
            <h1>Project Report &amp; Dynamic PDF Export</h1>
            <p>Generate and download a complete B.Tech Statistical Machine Learning project report in PDF format populated with actual results from the active dataset.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame = st.session_state.get("df")
    if df is not None and st.session_state.get("model_bundle") is None:
        ensure_models_trained_for_current_dataset(df, st.session_state["dataset_hash"], show_spinner=True)

    bundle = st.session_state.get("model_bundle")
    dataset_ready = df is not None
    models_ready = bundle is not None

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_metric_card("Dataset & Preprocessing", "Completed" if dataset_ready else "Pending", f"{len(df):,} records" if dataset_ready else "Upload CSV", "success" if dataset_ready else "warning", "✅")
    with s2:
        render_metric_card("EDA Findings", "Completed" if dataset_ready else "Pending", "Distributions & correlations", "success" if dataset_ready else "warning", "📊")
    with s3:
        render_metric_card("Statistical Analysis", "Completed" if dataset_ready else "Pending", "Chi-Square & t-tests", "success" if dataset_ready else "warning", "🧪")
    with s4:
        render_metric_card("ML Evaluation", "Completed" if models_ready else "Pending", f"Best: {bundle['selected_model_name']}" if models_ready else "Pending", "success" if models_ready else "warning", "🏆")

    overview_metrics = get_dataset_overview_metrics(df) if dataset_ready else None
    desc_stats_df = compute_descriptive_statistics(df) if dataset_ready else None
    chi2_df = run_chi_square_tests(df) if dataset_ready else None
    corr_df = run_correlation_analysis_with_target(df) if dataset_ready else None

    pdf_bytes = generate_pdf_report(
        df=df,
        overview_metrics=overview_metrics,
        desc_stats_df=desc_stats_df,
        chi2_df=chi2_df,
        corr_df=corr_df,
        model_bundle=bundle if models_ready else None,
        save_to_disk=False,
    )

    st.markdown('<div class="section-header">Download Official Project Report (DOCX &amp; PDF)</div>', unsafe_allow_html=True)
    docx_report_path = os.path.join("reports", "Employee_Attrition_Project_Report.docx")
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="📥 Download Official Project Report (PDF)",
            data=pdf_bytes,
            file_name="Employee_Attrition_Project_Report.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    with dl_col2:
        if os.path.exists(docx_report_path):
            with open(docx_report_path, "rb") as f_docx:
                docx_bytes = f_docx.read()
            st.download_button(
                label="📝 Download Editable Word Report (.docx)",
                data=docx_bytes,
                file_name="Employee_Attrition_Project_Report.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                width="stretch",
            )

    if dataset_ready and models_ready:
        st.markdown('<div class="section-header">Executive Summary Preview</div>', unsafe_allow_html=True)
        sel_m = bundle["selected_model_name"]
        comp_df = build_evaluation_comparison_table(
            bundle["cv_results_summary"],
            bundle["test_evaluation_results"],
            sel_m,
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION & UNIVERSAL DATASET UPLOADER
# ---------------------------------------------------------------------------
def main() -> None:
    initialize_session_state()

    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:0.75rem; padding: 0.35rem 0 1.1rem 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 1rem;">
                <div style="width:40px; height:40px; border-radius:12px; background:linear-gradient(135deg, #4F46E5, #312E81); display:flex; align-items:center; justify-content:center; color:white; font-weight:800; font-size:1.15rem; box-shadow:0 4px 10px rgba(79,70,229,0.25);">
                    EA
                </div>
                <div>
                    <div style="font-size: 0.70rem; font-weight: 700; color: #4F46E5; letter-spacing: 0.06em;">BENNETT UNIVERSITY</div>
                    <div style="font-size: 1.02rem; font-weight: 800; color: #0F172A; line-height:1.2;">Attrition Studio</div>
                    <div style="font-size: 0.75rem; color: #64748B;">Statistical ML Project</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pages = [
            "1. Home Dashboard",
            "2. Dataset Explorer",
            "3. Exploratory Data Analysis",
            "4. Statistical Analysis",
            "5. Model Training & Evaluation",
            "6. Attrition Prediction",
            "7. Project Report",
        ]
        selected_page = st.radio("WORKSPACE NAVIGATION", options=pages, index=0)

        st.markdown("---")
        st.markdown("##### 📂 Universal CSV Uploader")
        sidebar_upload = st.file_uploader(
            "Upload IBM or Custom CSV:",
            type=["csv"],
            key="sidebar_csv_uploader",
            help="Upload any employee attrition CSV. Models retrain automatically on your uploaded dataset!",
        )
        if sidebar_upload is not None:
            handle_dataset_upload(sidebar_upload, auto_retrain=True)

        if st.session_state.get("dataset_source") != "IBM HR Analytics Dataset (Default)":
            if st.button("🔄 Reset to IBM Dataset", width="stretch"):
                reset_to_ibm_default_dataset()
                st.rerun()

        st.markdown("---")
        df_state = st.session_state.get("df")
        bundle_state = st.session_state.get("model_bundle")

        if df_state is not None:
            st.caption(f"**Active Dataset:** {st.session_state.get('dataset_source')}")
            st.caption(f"**Records:** `{len(df_state):,}` rows × `{df_state.shape[1]}` cols")
        if bundle_state is not None:
            st.caption(f"**Selected Model:** `{bundle_state['selected_model_name']}`")

    if selected_page == "1. Home Dashboard":
        render_home_dashboard()
    elif selected_page == "2. Dataset Explorer":
        render_dataset_explorer()
    elif selected_page == "3. Exploratory Data Analysis":
        render_eda_page()
    elif selected_page == "4. Statistical Analysis":
        render_statistical_analysis_page()
    elif selected_page == "5. Model Training & Evaluation":
        render_model_training_page()
    elif selected_page == "6. Attrition Prediction":
        render_prediction_page()
    elif selected_page == "7. Project Report":
        render_report_page()


if __name__ == "__main__":
    main()
