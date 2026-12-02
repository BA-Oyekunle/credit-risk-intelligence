
"""
Credit Risk Intelligence
Risk Analysis Dashboard

Uses existing risk-scoring and decision-engine modules.
Does not modify the trained model or risk policy.
"""

import sys
from pathlib import Path

import streamlit as st


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.risk_scoring.risk_score import calculate_risk_score
from src.risk_scoring.risk_grading import (
    assign_risk_grade,
    load_risk_policy,
)
from src.risk_scoring.decision_engine import generate_decision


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

    .risk-card {
        padding: 18px;
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 10px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD RISK POLICY
# ============================================================

try:
    policy = load_risk_policy()
    decision_policy = policy["decision_policy"]
    risk_grades = policy["risk_grades"]

    reference_threshold = float(
        decision_policy["reference_threshold"]
    )

except Exception as error:
    st.error(f"Unable to load risk policy: {error}")
    st.stop()


# ============================================================
# PAGE HEADER
# ============================================================

st.markdown(
    '<div class="main-header">Risk Analysis</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="section-description">
    Explore borrower default probabilities, risk scores,
    risk classifications and review recommendations.
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()


# ============================================================
# RISK SCORING METHODOLOGY
# ============================================================

st.subheader("Risk Scoring Methodology")

st.markdown(
    """
    The Credit Risk Intelligence platform converts a borrower's
    calibrated probability of default into an interpretable
    risk score.

    A higher risk score represents a lower predicted
    probability of default.
    """
)

st.latex(r"\text{Risk Score} = 100 \times (1 - PD)")

st.caption(
    "PD represents the calibrated probability of default."
)

st.divider()


# ============================================================
# INTERACTIVE RISK SIMULATOR
# ============================================================

st.subheader("Interactive Risk Simulator")

st.write(
    "Adjust the probability of default to see how the "
    "risk-scoring and decision engines respond."
)

probability_of_default = st.number_input(
    "Probability of Default (PD)",
    min_value=0.0,
    max_value=1.0,
    value=reference_threshold,
    step=0.001,
    format="%.6f",
    help="Enter a probability between 0 and 1.",
)

# Existing risk-scoring functions
risk_score = calculate_risk_score(
    probability_of_default
)

risk_grade = assign_risk_grade(risk_score)

decision = generate_decision(
    probability_of_default
)

recommendation = decision["recommendation"]


# ============================================================
# RISK RESULTS
# ============================================================

st.markdown("### Risk Assessment Results")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Probability of Default",
        f"{probability_of_default:.2%}",
    )

with col2:
    st.metric(
        "Risk Score",
        f"{risk_score:.2f}/100",
    )

with col3:
    st.metric(
        "Risk Grade",
        risk_grade["grade"],
    )

with col4:
    st.metric(
        "Review Recommendation",
        recommendation.replace("_", " ").title(),
    )


# ============================================================
# RISK SCORE INTERPRETATION
# ============================================================

st.markdown("### Risk Score Interpretation")

st.progress(
    risk_score / 100,
    text=f"Risk Score: {risk_score:.2f}/100",
)

st.info(
    risk_grade["description"]
)

st.markdown(
    f"""
    **Interpretation**

    - Calibrated PD: {probability_of_default:.4%}
    - Risk score: {risk_score:.2f}
    - Risk grade: {risk_grade["grade"]}
    - Classification: {risk_grade["description"]}
    """
)


# ============================================================
# DECISION ENGINE
# ============================================================

st.divider()

st.subheader("Decision Engine Analysis")

threshold_col1, threshold_col2 = st.columns(2)

with threshold_col1:
    st.metric(
        "Reference PD Threshold",
        f"{reference_threshold:.4%}",
    )

with threshold_col2:
    st.metric(
        "Current PD vs Threshold",
        (
            "At or Above"
            if probability_of_default >= reference_threshold
            else "Below"
        ),
    )

if recommendation == "ENHANCED_REVIEW":
    st.warning(
        "ENHANCED REVIEW: The predicted probability of default "
        "meets or exceeds the configured reference threshold."
    )

else:
    st.success(
        "STANDARD REVIEW: The predicted probability of default "
        "is below the configured reference threshold."
    )

st.write(decision["explanation"])

st.caption(
    "The reference threshold is a recall-oriented F2 threshold "
    "selected during model validation. It is not a universal "
    "lending-policy threshold."
)


# ============================================================
# RISK GRADE POLICY
# ============================================================

st.divider()

st.subheader("Risk Grade Classification")

st.write(
    "The following classification boundaries are loaded "
    "directly from the project's risk policy configuration."
)

grade_table = []

for grade in risk_grades:
    grade_table.append(
        {
            "Risk Grade": grade["grade"],
            "Minimum Score": grade["minimum_score"],
            "Maximum Score": grade["maximum_score"],
            "Description": grade["description"],
        }
    )

st.dataframe(
    grade_table,
    width="stretch",
    hide_index=True,
)


# ============================================================
# DECISION POLICY
# ============================================================

st.subheader("Decision Policy Controls")

control_col1, control_col2 = st.columns(2)

with control_col1:
    st.write("Automatic Approval")
    if decision_policy["automatic_approval_enabled"]:
        st.success("Enabled")
    else:
        st.info("Disabled")

with control_col2:
    st.write("Automatic Rejection")
    if decision_policy["automatic_rejection_enabled"]:
        st.success("Enabled")
    else:
        st.info("Disabled")


# ============================================================
# DISCLAIMER
# ============================================================

st.divider()

st.subheader("Important Risk Policy Disclaimer")

st.markdown(
    """
    This risk-scoring framework is an analytical decision-support
    tool.

    - Risk scores represent model-derived estimates.
    - Risk grades are classifications defined by the project's
      configured policy.
    - Review recommendations are based on the configured
      probability-of-default threshold.
    - The platform does not automatically approve or reject
      loan applications.
    - Final lending decisions require appropriate human review,
      institutional policy and additional borrower information.
    """
)

st.caption(
    "Credit Risk Intelligence | Risk Analysis Module"
)
