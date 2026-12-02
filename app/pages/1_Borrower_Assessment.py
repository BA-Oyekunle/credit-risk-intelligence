
import sys
from pathlib import Path
from datetime import date

import streamlit as st


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.risk_scoring.borrower_assessment import assess_borrower


st.set_page_config(
    page_title="Borrower Assessment | Credit Risk Intelligence",
    page_icon="📋",
    layout="wide",
)


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>
    .page-heading {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .page-subtitle {
        color: #8492a6;
        margin-bottom: 1.5rem;
    }

    .result-card {
        padding: 1.2rem;
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        margin-bottom: 1rem;
    }

    .result-label {
        font-size: 0.85rem;
        color: #8492a6;
    }

    .result-value {
        font-size: 1.8rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PAGE HEADER
# ============================================================

st.markdown(
    '<div class="page-heading">Borrower Risk Assessment</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="page-subtitle">
    Evaluate an individual loan application using the calibrated
    credit-risk prediction pipeline.
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Enter the borrower's application and credit-profile information. "
    "The assessment produces a predicted probability of default, "
    "a risk score, a risk grade and a review recommendation."
)


# ============================================================
# BORROWER INPUT FORM
# ============================================================

with st.form("borrower_assessment_form"):

    st.subheader("1. Loan Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        loan_amnt = st.number_input(
            "Loan amount (USD)",
            min_value=500.0,
            max_value=100000.0,
            value=10000.0,
            step=500.0,
        )

    with col2:
        term_label = st.selectbox(
            "Loan term",
            ["36 months", "60 months"],
        )

    with col3:
        installment = st.number_input(
            "Monthly installment (USD)",
            min_value=1.0,
            value=350.0,
            step=10.0,
        )

    col1, col2 = st.columns(2)

    with col1:
        int_rate = st.number_input(
            "Interest rate (%)",
            min_value=0.0,
            max_value=40.0,
            value=12.0,
            step=0.1,
        )

    with col2:
        sub_grade = st.selectbox(
            "Loan sub-grade",
            [
                f"{letter}{number}"
                for letter in "ABCDEFG"
                for number in range(1, 6)
            ],
            index=5,
        )

    st.divider()

    st.subheader("2. Employment and Income")

    col1, col2 = st.columns(2)

    with col1:
        annual_inc = st.number_input(
            "Annual income (USD)",
            min_value=0.0,
            value=60000.0,
            step=1000.0,
        )

    with col2:
        emp_length = st.selectbox(
            "Employment length",
            [
                "1 year",
                "10+ years",
                "2 years",
                "3 years",
                "4 years",
                "5 years",
                "6 years",
                "7 years",
                "8 years",
                "9 years",
                "< 1 year",
            ],
            index=1,
        )

    col1, col2 = st.columns(2)

    with col1:
        home_ownership = st.selectbox(
            "Home ownership",
            ["MORTGAGE", "RENT", "OWN", "ANY", "NONE", "OTHER"],
        )

    with col2:
        verification_status = st.selectbox(
            "Income verification status",
            ["Not Verified", "Source Verified", "Verified"],
        )

    st.divider()

    st.subheader("3. Credit Profile")

    col1, col2, col3 = st.columns(3)

    with col1:
        dti = st.number_input(
            "Debt-to-income ratio (%)",
            min_value=0.0,
            max_value=100.0,
            value=18.0,
            step=0.5,
        )

    with col2:
        open_acc = st.number_input(
            "Open credit accounts",
            min_value=0,
            value=8,
            step=1,
        )

    with col3:
        total_acc = st.number_input(
            "Total credit accounts",
            min_value=0,
            value=18,
            step=1,
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        pub_rec = st.number_input(
            "Public derogatory records",
            min_value=0,
            value=0,
            step=1,
        )

    with col2:
        pub_rec_bankruptcies = st.number_input(
            "Public record bankruptcies",
            min_value=0,
            value=0,
            step=1,
        )

    with col3:
        mort_acc = st.number_input(
            "Mortgage accounts",
            min_value=0,
            value=1,
            step=1,
        )

    col1, col2 = st.columns(2)

    with col1:
        revol_bal = st.number_input(
            "Revolving balance (USD)",
            min_value=0.0,
            value=12000.0,
            step=500.0,
        )

    with col2:
        revol_util = st.number_input(
            "Revolving utilization (%)",
            min_value=0.0,
            max_value=150.0,
            value=45.0,
            step=1.0,
        )

    st.markdown("**Earliest credit line**")

    col1, col2 = st.columns(2)

    with col1:
        credit_month = st.selectbox(
            "Month",
            [
                "Jan", "Feb", "Mar", "Apr",
                "May", "Jun", "Jul", "Aug",
                "Sep", "Oct", "Nov", "Dec",
            ],
        )

    with col2:
        credit_year = st.number_input(
            "Year",
            min_value=1940,
            max_value=date.today().year,
            value=2010,
            step=1,
        )

    st.divider()

    st.subheader("4. Loan Purpose and Application Details")

    col1, col2 = st.columns(2)

    with col1:
        purpose = st.selectbox(
            "Loan purpose",
            [
                "debt_consolidation",
                "credit_card",
                "home_improvement",
                "major_purchase",
                "small_business",
                "car",
                "medical",
                "moving",
                "vacation",
                "wedding",
                "house",
                "educational",
                "renewable_energy",
                "other",
            ],
        )

    with col2:
        initial_list_status = st.selectbox(
            "Initial listing status",
            ["f", "w"],
            format_func=lambda x: (
                "Whole loan" if x == "w" else "Fractional"
            ),
        )

    col1, col2 = st.columns(2)

    with col1:
        application_type = st.selectbox(
            "Application type",
            ["INDIVIDUAL", "JOINT", "DIRECT_PAY"],
        )

    with col2:
        st.selectbox(
            "Assessment currency",
            ["USD"],
            disabled=True,
        )

    submitted = st.form_submit_button(
        "Run Borrower Assessment",
        type="primary",
        width="stretch",
    )


# ============================================================
# RUN ASSESSMENT
# ============================================================

if submitted:

    if annual_inc <= 0:
        st.error("Annual income must be greater than zero.")

    elif installment <= 0:
        st.error("Monthly installment must be greater than zero.")

    elif total_acc < open_acc:
        st.error(
            "Total credit accounts cannot be fewer than open accounts."
        )

    else:

        borrower_data = {
            "loan_amnt": float(loan_amnt),
            "term": (
                " 36 months"
                if term_label == "36 months"
                else " 60 months"
            ),
            "int_rate": float(int_rate),
            "installment": float(installment),
            "sub_grade": sub_grade,
            "emp_length": emp_length,
            "home_ownership": home_ownership,
            "annual_inc": float(annual_inc),
            "verification_status": verification_status,
            "purpose": purpose,
            "dti": float(dti),
            "earliest_cr_line": (
                f"{credit_month}-{int(credit_year)}"
            ),
            "open_acc": int(open_acc),
            "pub_rec": int(pub_rec),
            "revol_bal": float(revol_bal),
            "revol_util": float(revol_util),
            "total_acc": int(total_acc),
            "initial_list_status": initial_list_status,
            "application_type": application_type,
            "mort_acc": int(mort_acc),
            "pub_rec_bankruptcies": int(pub_rec_bankruptcies),
            "earliest_cr_year": int(credit_year),
        }

        try:
            with st.spinner(
                "Running calibrated credit-risk assessment..."
            ):
                result = assess_borrower(borrower_data)

            st.session_state["borrower_assessment_result"] = result

        except Exception as exc:
            st.error(
                "The assessment could not be completed. "
                "Review the error below."
            )
            st.exception(exc)


# ============================================================
# DISPLAY RESULTS
# ============================================================

result = st.session_state.get("borrower_assessment_result")

if result:

    st.divider()
    st.subheader("Assessment Results")

    borrower_risk = result.get("borrower_risk", {})
    decision = result.get("decision", {})
    risk_grade = borrower_risk.get("risk_grade", {})

    raw_pd = borrower_risk.get(
        "raw_probability_of_default"
    )

    calibrated_pd = borrower_risk.get(
        "calibrated_probability_of_default"
    )

    risk_score = borrower_risk.get("risk_score")

    grade = (
        risk_grade.get("grade", "N/A")
        if isinstance(risk_grade, dict)
        else str(risk_grade)
    )

    recommendation = decision.get(
        "recommendation",
        "N/A",
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Raw Probability of Default",
            f"{raw_pd:.2%}" if raw_pd is not None else "N/A",
        )

    with col2:
        st.metric(
            "Calibrated Probability of Default",
            (
                f"{calibrated_pd:.2%}"
                if calibrated_pd is not None
                else "N/A"
            ),
        )

    with col3:
        st.metric(
            "Credit Risk Score",
            (
                f"{risk_score:.2f}/100"
                if risk_score is not None
                else "N/A"
            ),
        )

    with col4:
        st.metric("Risk Grade", grade)

    st.markdown("### Review Recommendation")

    if recommendation == "ENHANCED_REVIEW":
        st.warning(
            "**Enhanced Review** — this application meets "
            "the model's reference threshold for enhanced review."
        )

    elif recommendation == "STANDARD_REVIEW":
        st.success(
            "**Standard Review** — this application is below "
            "the model's reference threshold for enhanced review."
        )

    else:
        st.info(f"Recommendation: {recommendation}")

    st.caption(
        "These are model-generated risk indicators, not a loan "
        "approval or rejection. Human review remains necessary."
    )

    with st.expander("Assessment details"):
        st.json(result)

    if st.button("Clear Assessment Results"):
        st.session_state.pop(
            "borrower_assessment_result",
            None,
        )
        st.rerun()

else:
    st.caption(
        "Complete the form and run an assessment to see the results."
    )


# ============================================================
# DISCLAIMER
# ============================================================

st.divider()

st.caption(
    "Credit Risk Intelligence is a portfolio demonstration. "
    "Predictions are estimates based on a historical lending dataset "
    "and should not be used as the sole basis for real lending decisions. "
    "Borrower inputs are not saved to a persistent assessment database."
)
