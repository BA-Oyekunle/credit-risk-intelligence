
"""
Credit Risk Intelligence
Model Performance Dashboard

Displays saved held-out validation results.
No model retraining or modification occurs here.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Model Performance | Credit Risk Intelligence",
    page_icon="📈",
    layout="wide",
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PERFORMANCE_DIR = (
    PROJECT_ROOT / "reports" / "model_validation" / "performance"
)

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


# ============================================================
# LOAD VALIDATION METRICS
# ============================================================

METRICS_FILE = PERFORMANCE_DIR / "validation_metrics.json"


@st.cache_data
def load_metrics():
    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


try:
    metrics_data = load_metrics()
except Exception as error:
    st.error(f"Could not load validation metrics: {error}")
    st.stop()


models = metrics_data["models"]

original = models["Original XGBoost"]
calibrated_050 = models["Calibrated Model at 0.50"]
calibrated_f2 = models["Calibrated Model at F2 Threshold"]


# ============================================================
# PAGE HEADER
# ============================================================

st.title("Model Performance & Evaluation")

st.markdown(
    """
    This dashboard evaluates the credit default prediction model
    using held out test data.

    It presents classification performance, probability calibration,
    threshold selection, and the trade offs involved in identifying
    potentially defaulting borrowers.
    """
)

st.caption(
    f"Validation milestone: {metrics_data['milestone']} | "
    f"Validation date: {metrics_data['validation_date'][:10]}"
)

st.divider()


# ============================================================
# DATASET AND VALIDATION OVERVIEW
# ============================================================

st.subheader("1. Validation Overview")

split = metrics_data["split_information"]

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total observations",
    f"{split['total_observations']:,}"
)

col2.metric(
    "Model fitting",
    f"{split['model_fitting']:,}"
)

col3.metric(
    "Calibration",
    f"{split['calibration']:,}"
)

col4.metric(
    "Held-out test set",
    f"{split['test']:,}"
)

st.info(
    """
    The dataset was divided into separate model-fitting,
    calibration, threshold-selection, and held-out test partitions.
    The final performance results displayed here are from the
    held-out test partition.
    """
)

st.markdown(
    """
    **Prediction target:** `loan_status`

    **Positive class:** Charged Off

    **Negative class:** Fully Paid

    **Validation approach:** Stratified data splitting
    """
)

st.divider()


# ============================================================
# MODEL PERFORMANCE COMPARISON
# ============================================================

st.subheader("2. Model Performance Comparison")

comparison_data = pd.DataFrame(
    {
        "Original XGBoost": original,
        "Calibrated at 0.50": calibrated_050,
        "Calibrated at F2 threshold": calibrated_f2,
    }
)

comparison_metrics = [
    ("Accuracy", "accuracy"),
    ("ROC-AUC", "roc_auc"),
    ("PR-AUC", "pr_auc"),
    ("Default Precision", "precision_default"),
    ("Default Recall", "recall_default"),
    ("F1 Score", "f1"),
    ("F2 Score", "f2"),
    ("Brier Score", "brier_score"),
    ("Log Loss", "log_loss"),
    ("Specificity", "specificity"),
]

comparison_table = pd.DataFrame(
    {
        "Metric": [item[0] for item in comparison_metrics],
        "Original XGBoost": [
            original[item[1]] for item in comparison_metrics
        ],
        "Calibrated at 0.50": [
            calibrated_050[item[1]] for item in comparison_metrics
        ],
        "Calibrated at F2 threshold": [
            calibrated_f2[item[1]] for item in comparison_metrics
        ],
    }
)

numeric_columns = comparison_table.columns[1:]

st.dataframe(
    comparison_table.style.format(
        {column: "{:.4f}" for column in numeric_columns}
    ),
    width="stretch",
    hide_index=True,
)

st.caption(
    "For Brier Score and Log Loss, lower values indicate better "
    "probability quality. For the other displayed metrics, "
    "higher values generally indicate better performance."
)

st.divider()


# ============================================================
# CLASSIFICATION METRICS AT THE SELECTED THRESHOLD
# ============================================================

st.subheader("3. Selected Operating Threshold")

threshold = calibrated_f2["threshold"]

st.metric(
    "Reference F2 threshold",
    f"{threshold:.6f}"
)

st.markdown(
    f"""
    At this threshold, the model identifies a borrower as belonging
    to the potential default class when the calibrated probability
    of default is at least **{threshold:.2%}**.
    """
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Default Recall",
    f"{calibrated_f2['recall_default']:.2%}"
)

col2.metric(
    "Default Precision",
    f"{calibrated_f2['precision_default']:.2%}"
)

col3.metric(
    "F2 Score",
    f"{calibrated_f2['f2']:.4f}"
)

col4.metric(
    "Accuracy",
    f"{calibrated_f2['accuracy']:.2%}"
)

st.warning(
    """
    **Important trade-off:** The selected threshold prioritises
    detecting potential defaults. It captures more actual defaults
    but also classifies many fully paid loans as potential defaults.

    This threshold is a reference for enhanced review, not an
    automatic loan rejection or approval rule.
    """
)

st.divider()


# ============================================================
# CONFUSION MATRICES
# ============================================================

st.subheader("4. Confusion Matrix Analysis")

st.markdown(
    """
    A confusion matrix compares actual loan outcomes against
    the model's predicted outcomes.
    """
)

confusion_tabs = st.tabs(
    [
        "F2 Threshold",
        "Threshold 0.50",
        "Original XGBoost",
    ]
)

confusion_files = [
    (
        "Calibrated model — F2 threshold",
        "calibrated_model_at_f2_threshold_confusion_matrix.png",
        "calibrated_model_at_f2_threshold_confusion_matrix.csv",
    ),
    (
        "Calibrated model — 0.50 threshold",
        "calibrated_model_at_0.50_confusion_matrix.png",
        "calibrated_model_at_050_confusion_matrix.csv",
    ),
    (
        "Original XGBoost — 0.50 threshold",
        "original_xgboost_confusion_matrix.png",
        "original_xgboost_confusion_matrix.csv",
    ),
]

for tab, (label, image_name, csv_name) in zip(
    confusion_tabs, confusion_files
):
    with tab:
        st.markdown(f"**{label}**")

        image_path = PERFORMANCE_DIR / image_name
        csv_path = PERFORMANCE_DIR / csv_name

        if image_path.exists():
            st.image(str(image_path), width="stretch")
        else:
            st.warning(f"Image not found: {image_name}")

        if csv_path.exists():
            st.markdown("Confusion matrix values")
            st.dataframe(
                load_csv(csv_path),
                width="stretch",
                hide_index=True,
            )


st.markdown(
    """
    **Interpretation**

    - True Positive: A charged-off loan correctly identified.
    - True Negative: A fully paid loan correctly identified.
    - False Positive: A fully paid loan incorrectly flagged.
    - False Negative: A charged-off loan incorrectly classified
      as fully paid.
    """
)

st.divider()


# ============================================================
# CLASSIFICATION REPORTS
# ============================================================

st.subheader("5. Detailed Classification Reports")

report_options = {
    "Calibrated model — F2 threshold":
        "calibrated_model_at_f2_threshold_classification_report.csv",

    "Calibrated model — 0.50 threshold":
        "calibrated_model_at_050_classification_report.csv",

    "Original XGBoost":
        "original_xgboost_classification_report.csv",
}

selected_report = st.selectbox(
    "Select a classification report",
    list(report_options.keys()),
)

report_path = PERFORMANCE_DIR / report_options[selected_report]

if report_path.exists():
    st.dataframe(
        load_csv(report_path),
        width="stretch",
        hide_index=True,
    )
else:
    st.warning("The selected classification report was not found.")

st.divider()


# ============================================================
# ROC AND PRECISION-RECALL CURVES
# ============================================================

st.subheader("6. Classification Curve Analysis")

curve_col1, curve_col2 = st.columns(2)

with curve_col1:
    st.markdown("**ROC Curve**")

    roc_path = FIGURES_DIR / "calibrated_roc_curve.png"

    if roc_path.exists():
        st.image(str(roc_path), width="stretch")
    else:
        st.warning("Calibrated ROC curve not found.")

    st.metric(
        "ROC-AUC",
        f"{calibrated_f2['roc_auc']:.4f}"
    )

with curve_col2:
    st.markdown("**Precision–Recall Curve**")

    pr_path = FIGURES_DIR / "calibrated_precision_recall_curve.png"

    if pr_path.exists():
        st.image(str(pr_path), width="stretch")
    else:
        st.warning("Calibrated precision-recall curve not found.")

    st.metric(
        "PR-AUC",
        f"{calibrated_f2['pr_auc']:.4f}"
    )

st.divider()


# ============================================================
# PROBABILITY CALIBRATION
# ============================================================

st.subheader("7. Probability Calibration")

calibration_col1, calibration_col2 = st.columns(2)

with calibration_col1:
    st.markdown("**Calibration Curve**")

    calibration_path = FIGURES_DIR / "calibration_curve.png"

    if calibration_path.exists():
        st.image(
            str(calibration_path),
            width="stretch",
        )
    else:
        st.warning("Calibration curve not found.")

with calibration_col2:
    st.markdown("**Calibration Comparison**")

    comparison_path = PERFORMANCE_DIR / "calibration_comparison.png"

    if comparison_path.exists():
        st.image(
            str(comparison_path),
            width="stretch",
        )
    else:
        st.warning("Calibration comparison plot not found.")


st.markdown("**Probability Quality Metrics**")

cal_col1, cal_col2 = st.columns(2)

cal_col1.metric(
    "Original Brier Score",
    f"{original['brier_score']:.4f}"
)

cal_col2.metric(
    "Calibrated Brier Score",
    f"{calibrated_f2['brier_score']:.4f}",
    delta=(
        f"{calibrated_f2['brier_score'] - original['brier_score']:.4f}"
    ),
    delta_color="inverse",
)

cal_col1, cal_col2 = st.columns(2)

cal_col1.metric(
    "Original Log Loss",
    f"{original['log_loss']:.4f}"
)

cal_col2.metric(
    "Calibrated Log Loss",
    f"{calibrated_f2['log_loss']:.4f}",
    delta=(
        f"{calibrated_f2['log_loss'] - original['log_loss']:.4f}"
    ),
    delta_color="inverse",
)

st.success(
    """
    Calibration improved the quality of predicted default
    probabilities, as reflected in lower Brier Score and Log Loss.
    It did not materially improve the model's ranking ability,
    as measured by ROC-AUC and PR-AUC.
    """
)

st.divider()


# ============================================================
# EVALUATION LIMITATIONS
# ============================================================

st.subheader("8. Evaluation Considerations")

st.markdown(
    """
    **1. Class imbalance**

    Charged-off loans represent a minority class. Accuracy alone
    is therefore insufficient for evaluating the model.

    **2. Threshold dependence**

    Precision, recall, F1, F2, and accuracy depend on the selected
    classification threshold. ROC-AUC and PR-AUC evaluate ranking
    performance across thresholds.

    **3. Probability calibration**

    Calibration improves the reliability of predicted probabilities
    but does not guarantee that the model will rank borrowers better.

    **4. Decision-making**

    The reference threshold supports enhanced review. It does not
    establish a validated lending policy or justify automatic
    approval or rejection.

    **5. Financial interpretation**

    Expected loss calculations elsewhere in this application use
    user-supplied LGD and an exposure proxy when actual outstanding
    exposure data is unavailable.
    """
)

st.divider()


# ============================================================
# FOOTER
# ============================================================

st.caption(
    """
    Credit Risk Intelligence | Model Performance Dashboard

    Evaluation results are based on the saved Milestone 10
    held-out validation outputs. This dashboard does not retrain
    the model or modify model artifacts.
    """
)
