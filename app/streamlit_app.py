
from pathlib import Path

import streamlit as st


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="Credit Risk Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# APPLICATION STYLING
# ============================================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .main-header {
            font-size: 2.4rem;
            font-weight: 750;
            margin-bottom: 0.2rem;
        }

        .sub-header {
            font-size: 1.05rem;
            opacity: 0.75;
            margin-bottom: 1.5rem;
        }

        .section-header {
            font-size: 1.35rem;
            font-weight: 650;
            margin-top: 1.2rem;
        }

        .disclaimer {
            font-size: 0.85rem;
            opacity: 0.75;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("Credit Risk")
    st.caption("Intelligence Platform")

    st.divider()

    st.markdown("### Navigation")

    st.page_link(
        "streamlit_app.py",
        label="Executive Overview",
        icon="🏠",
    )

    st.page_link(
        "pages/1_Borrower_Assessment.py",
        label="Borrower Assessment",
        icon="👤",
    )

    st.page_link(
        "pages/2_Risk_Analysis.py",
        label="Risk Analysis",
        icon="📈",
    )

    st.page_link(
        "pages/3_Expected_Loss.py",
        label="Expected Loss",
        icon="💰",
    )

    st.page_link(
        "pages/4_Model_Explainability.py",
        label="Model Explainability",
        icon="🔍",
    )

    st.page_link(
        "pages/5_Model_Performance.py",
        label="Model Performance",
        icon="📊",
    )

    st.page_link(
        "pages/6_About.py",
        label="About",
        icon="ℹ️",
    )

    st.divider()

    st.caption("Credit Risk Intelligence")
    st.caption("End-to-End Machine Learning Platform")


# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

st.markdown(
    '<div class="main-header">Credit Risk Intelligence</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="sub-header">
        End-to-End Loan Default Prediction and Risk Scoring System
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

st.markdown(
    """
    ## Executive Overview

    Credit Risk Intelligence is a machine learning-based decision
    support platform designed to estimate borrower default risk,
    generate interpretable risk scores, and support structured
    credit risk assessment.

    The platform applies a calibrated XGBoost classification model
    to estimate the probability that a borrower will default on a
    loan obligation.
    """
)

# ============================================================
# KEY PLATFORM CAPABILITIES
# ============================================================

st.markdown(
    '<div class="section-header">Platform Capabilities</div>',
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Model",
        value="XGBoost",
    )
    st.caption("Gradient-boosted tree classification.")

with col2:
    st.metric(
        label="Calibration",
        value="Platt Scaling",
    )
    st.caption("Probability calibration.")

with col3:
    st.metric(
        label="Risk Score",
        value="0–100",
    )
    st.caption("Higher scores indicate lower predicted default risk.")


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

st.markdown(
    '<div class="section-header">Model Architecture</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    The platform follows an end-to-end machine learning workflow:
    """
)

st.code(
    """
    Borrower Financial and Credit Information
                    |
                    v
          Feature Preprocessing
                    |
                    v
             XGBoost Model
                    |
                    v
          Raw Default Probability
                    |
                    v
             Platt Scaling
                    |
                    v
        Calibrated Default Probability
                    |
                    v
          Credit Risk Scoring
                    |
          +---------+---------+
          |                   |
          v                   v
      Risk Grading      Review Recommendation
          |                   |
          +---------+---------+
                    |
                    v
          Optional Expected Loss
    """,
    language="text",
)

# ============================================================
# RISK ASSESSMENT FRAMEWORK
# ============================================================

st.markdown(
    '<div class="section-header">Risk Assessment Framework</div>',
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Probability of Default")
    st.latex(r"PD = P(Y=1\\mid X)")
    st.write(
        "Estimates the probability that a borrower will "
        "be classified as Charged Off."
    )

    st.markdown("#### Risk Score")
    st.latex(r"Risk\\ Score = 100(1-PD)")
    st.write(
        "Transforms calibrated default probability into "
        "a 0–100 risk score."
    )

with col2:
    st.markdown("#### Expected Loss")
    st.latex(r"EL = PD \\times EAD \\times LGD")
    st.write(
        "Estimates expected credit loss when exposure "
        "and loss-given-default assumptions are supplied."
    )

    st.markdown("#### Review Recommendation")
    st.write(
        "Uses the configured reference threshold to "
        "distinguish standard review from enhanced review."
    )


# ============================================================
# RISK GRADING
# ============================================================

st.markdown(
    '<div class="section-header">Risk Grading Framework</div>',
    unsafe_allow_html=True,
)

risk_grades = {
    "Grade": ["A", "B", "C", "D", "E"],
    "Risk Score": [
        "90–100",
        "80–89.99",
        "70–79.99",
        "60–69.99",
        "0–59.99",
    ],
    "Description": [
        "Lowest predicted default risk",
        "Low predicted default risk",
        "Moderate predicted default risk",
        "Elevated predicted default risk",
        "High predicted default risk",
    ],
}

st.dataframe(
    risk_grades,
    width="stretch",
    hide_index=True,
)


# ============================================================
# IMPORTANT DISCLAIMER
# ============================================================

st.divider()

st.markdown("### Important Information")

st.markdown(
    """
    This platform provides machine learning-based credit risk
    estimates and decision support.

    Its risk grades and review recommendations are illustrative
    and should not be interpreted as legally binding lending
    decisions.

    Automatic loan approval and rejection are disabled.

    Expected loss estimates depend on supplied assumptions.
    The original loan amount, when used, is only an exposure
    proxy and does not represent actual outstanding exposure
    at default.
    """
)

st.caption(
    "Credit Risk Intelligence | Machine Learning Decision Support"
)
