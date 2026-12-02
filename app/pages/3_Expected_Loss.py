
"""
Credit Risk Intelligence
Expected Loss Analysis Dashboard

Uses the existing expected-loss calculation module.
All monetary values are expressed in USD.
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

from src.risk_scoring.expected_loss import calculate_expected_loss


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Expected Loss | Credit Risk Intelligence",
    page_icon="💰",
    layout="wide",
)


# ============================================================
# STYLING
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
    '<div class="main-header">Expected Loss Analysis</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="section-description">
    Estimate potential credit losses using probability of default,
    exposure at default and loss given default.
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()


# ============================================================
# METHODOLOGY
# ============================================================

st.subheader("Expected Credit Loss Methodology")

st.write(
    """
    Expected Loss (EL) estimates the average potential financial
    loss associated with a credit exposure, based on the likelihood
    of default and the proportion of exposure expected to be lost.
    """
)

st.latex(
    r"\text{Expected Loss} = PD \times EAD \times LGD"
)

st.markdown(
    """
    **Model components**

    - **PD:** Probability of Default — likelihood that a borrower defaults.
    - **EAD:** Exposure at Default — estimated exposure when default occurs.
    - **LGD:** Loss Given Default — proportion of exposure lost if default occurs.
    """
)

st.divider()


# ============================================================
# INPUT SECTION
# ============================================================

st.subheader("Expected Loss Calculator")

st.write(
    "Enter the financial assumptions below to estimate expected loss."
)

with st.form("expected_loss_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        pd_percent = st.number_input(
            "Probability of Default (%)",
            min_value=0.0,
            max_value=100.0,
            value=11.7632,
            step=0.1,
            format="%.4f",
            help="Enter the probability of default as a percentage.",
        )

    with col2:
        ead = st.number_input(
            "Exposure Amount / Loan Amount Proxy (USD)",
            min_value=0.0,
            value=25000.0,
            step=500.0,
            format="%.2f",
            help=(
                "This calculator uses the amount entered as an "
                "exposure proxy, not verified outstanding EAD."
            ),
        )

    with col3:
        lgd_percent = st.number_input(
            "Loss Given Default (%)",
            min_value=0.0,
            max_value=100.0,
            value=45.0,
            step=1.0,
            format="%.2f",
            help="Enter the assumed proportion of exposure lost after default.",
        )

    submitted = st.form_submit_button(
        "Calculate Expected Loss",
        width="stretch",
    )


# ============================================================
# CALCULATION
# ============================================================

if submitted:

    pd = pd_percent / 100
    lgd = lgd_percent / 100

    try:

        result = calculate_expected_loss(
            probability_of_default=pd,
            exposure_at_default=ead,
            loss_given_default=lgd,
        )

        st.session_state["expected_loss_result"] = result

    except (ValueError, TypeError) as error:

        st.error(f"Calculation failed: {error}")


# ============================================================
# RESULTS
# ============================================================

if "expected_loss_result" in st.session_state:

    result = st.session_state["expected_loss_result"]

    st.divider()

    st.subheader("Expected Loss Results")

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric(
            "Estimated Expected Loss",
            f"${result['expected_loss_usd']:,.2f}",
        )

    with metric2:
        st.metric(
            "Exposure Amount",
            f"${result['exposure_at_default_proxy_usd']:,.2f}",
        )

    with metric3:
        st.metric(
            "Expected Loss / Exposure",
            (
                f"{(
                    result['expected_loss_usd']
                    / result['exposure_at_default_proxy_usd'] * 100
                ):.2f}%"
                if result["exposure_at_default_proxy_usd"] > 0
                else "N/A"
            ),
        )

    st.markdown("### Calculation Breakdown")

    breakdown = [
        {
            "Parameter": "Probability of Default",
            "Value": f"{result['probability_of_default']:.4%}",
        },
        {
            "Parameter": "Exposure Amount (USD)",
            "Value": f"${result['exposure_at_default_proxy_usd']:,.2f}",
        },
        {
            "Parameter": "Loss Given Default",
            "Value": f"{result['loss_given_default']:.2%}",
        },
        {
            "Parameter": "Calculation Method",
            "Value": result["method"],
        },
        {
            "Parameter": "Exposure Classification",
            "Value": result["exposure_type"],
        },
    ]

    st.dataframe(
        breakdown,
        width="stretch",
        hide_index=True,
    )

    st.success(
        f"Estimated expected loss: "
        f"${result['expected_loss_usd']:,.2f} USD"
    )

    st.caption(
        "This is an estimated expected loss, not an actual "
        "realized or recovered financial loss."
    )

    if result["exposure_at_default_proxy_usd"] > 0:

        st.markdown("### Financial Interpretation")

        st.write(
            f"""
            Under the assumptions entered, the estimated expected
            loss is **${result['expected_loss_usd']:,.2f}**.

            This represents approximately
            **{(
                result['expected_loss_usd']
                / result['exposure_at_default_proxy_usd'] * 100
            ):.2f}%** of the exposure amount used in this calculation.
            """
        )


# ============================================================
# IMPORTANT ASSUMPTIONS
# ============================================================

st.divider()

st.subheader("Assumptions and Limitations")

st.warning(
    """
    **Exposure proxy limitation**

    The original loan amount is not necessarily the outstanding
    exposure at the point of default. This calculator treats the
    entered amount as an exposure proxy, not actual EAD.
    """
)

st.markdown(
    """
    **Additional considerations**

    1. LGD is supplied by the user; it is not estimated by the current model.
    2. The calculator does not incorporate actual recoveries or collateral values.
    3. Expected loss is an estimate, not a prediction of an exact realized loss.
    4. All monetary outputs use USD.
    5. Results depend on the assumptions entered.
    """
)

st.caption(
    "Credit Risk Intelligence | Expected Loss Module"
)
