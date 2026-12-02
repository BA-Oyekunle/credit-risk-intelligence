
"""
Credit Risk Intelligence
Project Overview and Documentation
"""

import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="About | Credit Risk Intelligence",
    page_icon="📘",
    layout="wide",
)


# ============================================================
# PAGE HEADER
# ============================================================

st.title("About Credit Risk Intelligence")

st.markdown(
    """
    ### End to End Loan Default Prediction and Risk Scoring System

    Credit Risk Intelligence is an end to end machine learning
    project designed to estimate borrower default risk and
    demonstrate how predictive models can support financial
    risk assessment.

    The project combines statistical analysis, machine learning,
    probability calibration, risk scoring, explainability,
    and application development in a unified workflow.
    """
)

st.divider()


# ============================================================
# PROJECT PURPOSE
# ============================================================

st.header("1. Project Purpose")

st.markdown(
    """
    Financial institutions must assess the likelihood that
    borrowers will fail to meet their loan repayment obligations.

    Inadequate credit risk assessment can contribute to financial
    losses. At the same time, overly restrictive lending decisions
    can limit access to credit for borrowers who may be able to
    repay their loans.

    This project investigates how machine learning can estimate
    the probability of loan default and translate model outputs
    into interpretable risk information.

    The objective is to build a transparent analytical system
    that supports risk assessment and further human review,
    rather than automate lending decisions.
    """
)

st.divider()


# ============================================================
# PROJECT OBJECTIVES
# ============================================================

st.header("2. Project Objectives")

objectives = [
    "Investigate historical loan repayment patterns and default behaviour.",
    "Perform data validation, exploratory analysis, and feature engineering.",
    "Develop and compare machine learning classification models.",
    "Address class imbalance during model development.",
    "Optimize model hyperparameters using stratified cross-validation.",
    "Calibrate predicted default probabilities.",
    "Evaluate classification performance and probability quality.",
    "Develop a borrower risk scoring and grading framework.",
    "Implement a threshold-based review recommendation system.",
    "Estimate expected credit loss using PD, EAD, and LGD.",
    "Apply SHAP-based model explainability.",
    "Build an interactive application for borrower risk assessment.",
]

for objective in objectives:
    st.markdown(f"- {objective}")

st.divider()


# ============================================================
# END-TO-END WORKFLOW
# ============================================================

st.header("3. End to End Machine Learning Workflow")

workflow = [
    (
        "01 — Data Preparation",
        "Data ingestion, validation, cleaning, and preparation "
        "of the historical loan dataset.",
    ),
    (
        "02 — Exploratory Data Analysis",
        "Investigation of loan characteristics, repayment outcomes, "
        "class distribution, and potential risk indicators.",
    ),
    (
        "03 — Feature Engineering",
        "Preparation of numerical and categorical predictors, "
        "including credit-history features.",
    ),
    (
        "04 — Model Development",
        "Comparison of Logistic Regression, Random Forest, "
        "and XGBoost classification approaches.",
    ),
    (
        "05 — Hyperparameter Optimization",
        "RandomizedSearchCV with stratified cross-validation "
        "and average precision as the optimization metric.",
    ),
    (
        "06 — Probability Calibration",
        "Platt scaling using a separate calibration partition "
        "to improve the quality of predicted probabilities.",
    ),
    (
        "07 — Model Evaluation",
        "Held-out test evaluation using ROC-AUC, PR-AUC, "
        "precision, recall, F1, F2, Brier Score, and Log Loss.",
    ),
    (
        "08 — Risk Scoring",
        "Transformation of calibrated default probability into "
        "a borrower risk score and risk grade.",
    ),
    (
        "09 — Decision Support",
        "Application of a reference probability threshold "
        "to distinguish standard review from enhanced review.",
    ),
    (
        "10 — Explainability",
        "SHAP analysis to investigate the contribution of "
        "model features to predictions.",
    ),
    (
        "11 — Application Development",
        "Integration of the existing model and risk scoring "
        "components into an interactive Streamlit application.",
    ),
]

for heading, description in workflow:
    with st.expander(heading):
        st.write(description)

st.divider()


# ============================================================
# TECHNOLOGY STACK
# ============================================================

st.header("4. Technology Stack")

technology_groups = {
    "Programming and Data Analysis": [
        "Python",
        "Pandas",
        "NumPy",
        "SciPy",
        "Statsmodels",
    ],
    "Machine Learning": [
        "Scikit-learn",
        "XGBoost",
        "RandomizedSearchCV",
    ],
    "Explainable AI": [
        "SHAP",
    ],
    "Visualization and Reporting": [
        "Matplotlib",
        "Seaborn",
        "Pandas",
    ],
    "Application Development": [
        "Streamlit",
        "FastAPI",
    ],
    "Database and Data Access": [
        "PostgreSQL",
        "SQLAlchemy",
        "Psycopg",
    ],
    "Development and Testing": [
        "Git",
        "Pytest",
        "Docker",
    ],
}

columns = st.columns(2)

for index, (category, technologies) in enumerate(
    technology_groups.items()
):
    with columns[index % 2]:
        st.markdown(f"**{category}**")
        st.write(" · ".join(technologies))

st.caption(
    "The Streamlit application uses the existing model directly "
    "for inference. FastAPI and PostgreSQL are retained as "
    "separate project components."
)

st.divider()


# ============================================================
# MODEL AND EVALUATION
# ============================================================

st.header("5. Model Development and Evaluation")

st.markdown(
    """
    Three classification approaches were investigated:

    - Logistic Regression
    - Random Forest
    - XGBoost

    XGBoost was selected for the final predictive workflow after
    model comparison and hyperparameter optimization.

    The final workflow includes a separate probability calibration
    stage using Platt scaling.
    """
)

st.subheader("Held out Test Performance")

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

metric_col1.metric("ROC-AUC", "0.7228")
metric_col2.metric("PR-AUC", "0.3913")
metric_col3.metric("Default Recall", "86.92%")
metric_col4.metric("Brier Score", "0.1409")

st.markdown(
    """
    The displayed classification results use the selected
    recall oriented F2 reference threshold of approximately
    0.117632.

    The threshold was selected using a separate threshold selection
    partition and evaluated on the held-out test set.
    """
)

with st.expander("Why is the threshold below 0.50?"):
    st.markdown(
        """
        A default probability threshold of 0.50 can miss many
        borrowers who eventually default.

        The selected threshold of approximately 0.117632
        prioritises default-class recall. On the held-out test set,
        it achieved:

        - Default recall: 86.92%
        - Default precision: 25.65%
        - F2 score: 0.5882
        - Accuracy: 48.03%

        This increases the number of fully paid loans incorrectly
        flagged for review.

        The threshold therefore represents a recall-oriented
        review strategy, not an optimal threshold for every
        financial institution or lending objective.
        """
    )

st.divider()


# ============================================================
# RISK SCORING FRAMEWORK
# ============================================================

st.header("6. Borrower Risk Scoring Framework")

st.markdown(
    """
    The system converts calibrated probability of default (PD)
    into an inverse risk score.

    A higher score indicates lower predicted default risk.
    """
)

st.latex(r"\text{Risk Score} = 100 \times (1 - PD)")

risk_grades = {
    "Grade": ["A", "B", "C", "D", "E"],
    "Score Range": [
        "90–100",
        "80–89.99",
        "70–79.99",
        "60–69.99",
        "0–59.99",
    ],
    "Interpretation": [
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

st.caption(
    "These grades are illustrative project categories and "
    "are not a validated institutional credit rating system."
)

st.divider()


# ============================================================
# EXPECTED LOSS
# ============================================================

st.header("7. Expected Credit Loss")

st.markdown(
    """
    The project includes an expected loss calculator based on
    three credit risk components:
    """
)

st.latex(
    r"\text{Expected Loss} = PD \times EAD \times LGD"
)

st.markdown(
    """
    Where:

    - **PD:** Probability of Default.
    - **EAD:** Exposure at Default.
    - **LGD:** Loss Given Default.

    The historical dataset does not provide actual recovery
    amounts or outstanding exposure at default. Consequently,
    the original loan amount may be used as an explicitly
    labelled exposure proxy, while LGD is supplied by the user.

    The resulting expected loss is an illustrative estimate,
    not an observed or realized financial loss.
    """
)

st.divider()


# ============================================================
# MODEL EXPLAINABILITY
# ============================================================

st.header("8. Model Explainability")

st.markdown(
    """
    SHAP (SHapley Additive exPlanations) is used to investigate
    how individual features contribute to the XGBoost model output.

    The project includes:

    - Global feature importance.
    - SHAP summary plots.
    - Feature dependence analysis.
    - Individual borrower waterfall explanations.
    - Comparison with native XGBoost feature importance.

    SHAP values in the saved analysis represent contributions
    to the model's raw output margin. They are not calibrated
    probabilities of default.

    Feature contributions describe model behaviour and should
    not be interpreted as proof of causation.
    """
)

st.divider()


# ============================================================
# SYSTEM ARCHITECTURE
# ============================================================

st.header("9. Application Architecture")

st.markdown(
    """
    The project separates model development, risk-scoring logic,
    and application presentation into reusable components.
    """
)

architecture = [
    ("Historical Loan Data", "Data preparation and feature engineering"),
    ("Machine Learning Pipeline", "XGBoost default prediction"),
    ("Calibration Layer", "Platt scaling of predicted probabilities"),
    ("Risk Scoring Layer", "Risk score, grade, and review recommendation"),
    ("Expected Loss Layer", "PD × EAD × LGD calculation"),
    ("Explainability Layer", "SHAP-based model interpretation"),
    ("Streamlit Application", "Interactive borrower assessment and reporting"),
]

for index, (component, description) in enumerate(architecture, start=1):
    st.markdown(f"**{index}. {component}**")
    st.write(description)

st.caption(
    "FastAPI and PostgreSQL are included in the repository "
    "as separate API and database components."
)

st.divider()


# ============================================================
# LIMITATIONS AND RESPONSIBLE USE
# ============================================================

st.header("10. Limitations and Responsible Use")

st.markdown(
    """
    This project is an analytical demonstration built for portfolio purposes.
    It is not a production authorised lending system.

    Important limitations include:

    1. **Historical data:** Model performance reflects the
       historical dataset and may not generalise to other
       populations or economic conditions.

    2. **Class imbalance:** Default cases are less frequent than
       fully paid loans, making threshold selection important.

    3. **Probability calibration:** Calibration performance can
       change as borrower populations and economic conditions
       change.

    4. **Threshold selection:** The reference threshold reflects
       an F2-oriented objective, not a complete institutional
       financial cost or regulatory framework.

    5. **Exposure estimation:** Original loan amount is only a
       proxy for actual outstanding exposure.

    6. **Fairness:** SHAP explanations do not establish that
       a model is fair or free from discriminatory effects.

    7. **Model monitoring:** Production use would require
       ongoing monitoring, validation, drift detection,
       governance, and periodic retraining assessment.
    """
)

st.warning(
    """
    **Decision-support disclaimer**

    Model outputs are estimates, not guarantees of repayment.
    The application provides risk information and review
    recommendations. It does not automatically approve or reject
    loan applications.
    """
)

st.divider()


# ============================================================
# PROJECT SUMMARY
# ============================================================

st.header("11. Project Summary")

st.markdown(
    """
    Credit Risk Intelligence demonstrates an integrated data
    science workflow extending beyond model training.

    It brings together predictive modelling, probability
    calibration, threshold evaluation, risk scoring,
    expected loss estimation, explainable AI (XAI) and interactive
    application development.

    The project illustrates how machine learning outputs can
    be translated into structured risk information to support
    financial analysis and decision making.
    """
)

st.divider()


# ============================================================
# FOOTER
# ============================================================

st.caption(
    """
    Credit Risk Intelligence

    End to End Loan Default Prediction and Risk Scoring System

    Built with Python and machine learning.
    """
)
