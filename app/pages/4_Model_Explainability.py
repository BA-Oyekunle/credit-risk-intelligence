
"""
Credit Risk Intelligence
Model Explainability Dashboard

Displays existing SHAP analysis outputs and feature importance.
Does not retrain or modify the existing model.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPLAINABILITY_DIR = PROJECT_ROOT / "reports" / "explainability"

INDIVIDUAL_DIR = (
    EXPLAINABILITY_DIR / "individual_explanations"
)


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .section-description {
        color: #808495;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PAGE HEADER
# ============================================================

st.markdown(
    '<div class="main-header">Model Explainability</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="section-description">
    Understand how the XGBoost credit-risk model uses borrower
    characteristics to generate default-risk predictions.
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()


# ============================================================
# LOAD EXISTING REPORT
# ============================================================

report_path = (
    EXPLAINABILITY_DIR / "explainability_report.md"
)

if report_path.exists():

    report_text = report_path.read_text(
        encoding="utf-8"
    )

else:
    report_text = None
    st.warning("Explainability report was not found.")


# ============================================================
# MODEL INFORMATION
# ============================================================

st.subheader("Explainability Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Underlying Model",
        "XGBoost",
    )

with col2:
    st.metric(
        "Explanation Observations",
        "5,000",
    )

with col3:
    st.metric(
        "Transformed Features",
        "88",
    )

st.markdown(
    """
    **Explainability technique:** SHAP (SHapley Additive
    exPlanations) using TreeExplainer.

    SHAP assigns each transformed feature a contribution to
    the model's prediction relative to a baseline output.
    """
)

st.divider()


# ============================================================
# LOAD FEATURE IMPORTANCE DATA
# ============================================================

shap_csv = EXPLAINABILITY_DIR / "feature_importance.csv"

xgb_csv = (
    EXPLAINABILITY_DIR / "xgboost_feature_importance.csv"
)

shap_df = None
xgb_df = None

if shap_csv.exists():

    try:
        shap_df = pd.read_csv(shap_csv)
    except Exception as error:
        st.error(f"Could not load SHAP importance data: {error}")

if xgb_csv.exists():

    try:
        xgb_df = pd.read_csv(xgb_csv)
    except Exception as error:
        st.error(f"Could not load XGBoost importance data: {error}")


# ============================================================
# GLOBAL SHAP FEATURE IMPORTANCE
# ============================================================

st.subheader("Global Feature Importance")

st.markdown(
    """
    Mean absolute SHAP measures the average magnitude of a
    feature's contribution to the model output.

    Higher values indicate greater average influence on the
    model's predictions. They do not indicate whether a feature
    increases or decreases default risk.
    """
)

if shap_df is not None and not shap_df.empty:

    shap_top = shap_df.sort_values(
        "mean_absolute_shap",
        ascending=False,
    ).head(10)

    chart_data = shap_top[
        ["feature", "mean_absolute_shap"]
    ].set_index("feature")

    st.markdown("### Top 10 SHAP Features")

    st.bar_chart(
        chart_data,
        horizontal=True,
    )

    st.dataframe(
        shap_top,
        width="stretch",
        hide_index=True,
    )

else:
    st.warning(
        "SHAP feature importance CSV is unavailable."
    )


# ============================================================
# SHAP SUMMARY PLOT
# ============================================================

st.divider()

st.subheader("SHAP Summary Plot")

st.markdown(
    """
    The SHAP summary plot shows the distribution and direction
    of feature contributions across the explanation sample.

    - Positive SHAP values push the model output towards the
      Charged Off class.
    - Negative SHAP values push the model output away from the
      Charged Off class.
    - Each point represents an observation.
    """
)

summary_plot = EXPLAINABILITY_DIR / "shap_summary.png"

if summary_plot.exists():

    st.image(
        str(summary_plot),
        caption="SHAP Summary Plot — 5,000 explanation observations",
        width="stretch",
    )

else:
    st.warning("SHAP summary plot was not found.")


# ============================================================
# SHAP BAR PLOT
# ============================================================

st.subheader("SHAP Global Importance Plot")

bar_plot = EXPLAINABILITY_DIR / "shap_bar.png"

if bar_plot.exists():

    st.image(
        str(bar_plot),
        caption="Global SHAP Feature Importance",
        width="stretch",
    )

else:
    st.warning("SHAP bar plot was not found.")


# ============================================================
# XGBOOST FEATURE IMPORTANCE
# ============================================================

st.divider()

st.subheader("XGBoost Native Feature Importance")

st.markdown(
    """
    XGBoost also provides its own feature-importance measure.
    This offers a complementary view of the variables used by
    the trained model.

    Native XGBoost importance and SHAP importance measure
    different aspects of model behaviour and should not be
    interpreted as interchangeable.
    """
)

if xgb_df is not None and not xgb_df.empty:

    xgb_top = xgb_df.sort_values(
        "xgboost_importance",
        ascending=False,
    ).head(10)

    st.bar_chart(
        xgb_top.set_index("feature")[
            ["xgboost_importance"]
        ],
        horizontal=True,
    )

    st.dataframe(
        xgb_top,
        width="stretch",
        hide_index=True,
    )

else:
    st.warning(
        "XGBoost feature importance CSV is unavailable."
    )


# ============================================================
# SHAP DEPENDENCE ANALYSIS
# ============================================================

st.divider()

st.subheader("Feature Dependence Analysis")

st.markdown(
    """
    Dependence plots help explore how the contribution of
    individual features changes across observations.
    """
)

dependence_plots = [
    (
        "Application Type — JOINT",
        "dependence_1_categorical__application_type_JOINT.png",
    ),
    (
        "Purpose — Small Business",
        "dependence_2_categorical__purpose_small_business.png",
    ),
    (
        "Interest Rate",
        "dependence_3_numeric__int_rate.png",
    ),
]

for title, filename in dependence_plots:

    plot_path = EXPLAINABILITY_DIR / filename

    if plot_path.exists():

        with st.expander(title):

            st.image(
                str(plot_path),
                caption=title,
                width="stretch",
            )


# ============================================================
# INDIVIDUAL BORROWER EXPLANATIONS
# ============================================================


st.divider()

st.subheader("Individual Borrower Explanations")

st.markdown(
    """
    SHAP waterfall plots provide local explanations of individual
    predictions by showing how feature contributions move the
    model output away from its baseline.
    """
)

high_risk_plot = (
    INDIVIDUAL_DIR / "highest_risk_waterfall.png"
)

low_risk_plot = (
    INDIVIDUAL_DIR / "lowest_risk_waterfall.png"
)

available_plots = (
    high_risk_plot.exists()
    and low_risk_plot.exists()
)

if available_plots:

    high_risk_col, low_risk_col = st.columns(2)

    with high_risk_col:

        st.markdown("### Highest Risk Example")

        st.image(
            str(high_risk_plot),
            caption="Individual SHAP explanation - highest risk example",
            width="stretch",
        )

    with low_risk_col:

        st.markdown("### Lowest Risk Example")

        st.image(
            str(low_risk_plot),
            caption="Individual SHAP explanation - lowest risk example",
            width="stretch",
        )

else:

    st.info(
        "Individual borrower level explanation artifacts "
        "are not included in this public deployment. "
        "The global SHAP analysis and feature explanations "
        "above remain available."
    )



# ============================================================
# INDIVIDUAL EXPLANATION DATA
# ============================================================

st.markdown("### Individual Explanation Data")

high_risk_csv = (
    INDIVIDUAL_DIR / "highest_risk_borrower.csv"
)

low_risk_csv = (
    INDIVIDUAL_DIR / "lowest_risk_borrower.csv"
)

data_col1, data_col2 = st.columns(2)

with data_col1:

    st.markdown("**Highest-Risk Example Data**")

    if high_risk_csv.exists():

        high_data = pd.read_csv(high_risk_csv)

        st.dataframe(
            high_data,
            width="stretch",
            hide_index=True,
        )

with data_col2:

    st.markdown("**Lowest-Risk Example Data**")

    if low_risk_csv.exists():

        low_data = pd.read_csv(low_risk_csv)

        st.dataframe(
            low_data,
            width="stretch",
            hide_index=True,
        )


# ============================================================
# INTERPRETATION AND LIMITATIONS
# ============================================================

st.divider()

st.subheader("Interpretation and Limitations")

st.markdown(
    """
    **How to interpret these explanations**

    1. SHAP values explain contributions to the XGBoost raw
       model output (margin).
    2. They are not contributions to calibrated default
       probabilities.
    3. Mean absolute SHAP measures contribution magnitude,
       not direction.
    4. Correlated features can share or redistribute
       importance.
    5. Feature contributions describe model behaviour;
       they do not establish causal relationships.

    **Important limitations**

    - The explanations were generated from a stratified
      sample of the original dataset.
    - Feature importance may vary across samples.
    - SHAP does not replace independent model validation.
    - These explanations do not constitute a fairness audit.
    """
)

# ============================================================
# REPORT ACCESS
# ============================================================

if report_text:

    with st.expander("Read the Complete Explainability Report"):

        st.markdown(report_text)

st.caption(
    "Credit Risk Intelligence | SHAP Model Explainability"
)
