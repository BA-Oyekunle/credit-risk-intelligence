# Credit Risk Intelligence
### End-to-End Loan Default Prediction, Probability Calibration and Risk Scoring Platform

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Model%20Development-red)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B)](https://streamlit.io/)

**Live Application:** https://credit-risk-intelligence-baoyekunle.streamlit.app/

**GitHub Repository:** https://github.com/BA-Oyekunle/credit-risk-intelligence

---

## 1. Project Overview

Credit Risk Intelligence is an end to end machine learning and financial risk analytics platform developed to estimate borrower default probability, translate model predictions into interpretable risk scores, and support structured credit risk assessment.

The project demonstrates a complete data science workflow, progressing from data understanding and statistical analysis to predictive modelling, probability calibration, threshold optimization, model explainability and application deployment.

The platform combines predictive machine learning with financial risk concepts to demonstrate how model outputs can be translated into meaningful risk information.

Its interactive application allows users to assess hypothetical borrowers, examine risk classifications, estimate expected credit losses and explore model performance.

## 2. Business Problem

Financial institutions must evaluate the likelihood that borrowers will fail to meet their repayment obligations.

Inadequate credit risk assessment can increase loan losses, while excessively restrictive lending policies may limit access to credit for otherwise creditworthy borrowers.

This project explores how machine learning can support credit risk assessment by:

- Estimating the probability of loan default.
- Identifying borrower characteristics associated with default.
- Translating predicted probabilities into interpretable risk scores.
- Evaluating classification performance under class imbalance.
- Applying probability calibration.
- Examining the financial implications of classification errors.
- Supporting consistent, explainable risk assessment.

## 3. Project Objectives

1. Conduct structured exploratory and statistical analysis of historical loan data.
2. Develop predictive models for loan default classification.
3. Address class imbalance during model development.
4. Optimize model hyperparameters using cross-validation.
5. Calibrate predicted default probabilities.
6. Select decision thresholds based on classification objectives.
7. Develop a borrower risk-scoring and grading framework.
8. Estimate expected credit losses using financial assumptions.
9. Apply SHAP for model explainability.
10. Develop and deploy an interactive credit risk application.

## 4. Dataset

The project uses a LendingClub's historical loan dataset containing approximately:

- **396,030 observations**
- **27 original variables**
- **19.61% charged-off loans**
- **80.39% fully paid loans**

The target variable is `loan_status`, mapped as:

| Loan outcome | Target |
|---|---:|
| Fully Paid | 0 |
| Charged Off | 1 |

The dataset presents a binary classification problem with an imbalanced target distribution.

Data preparation includes data validation, missing-value assessment, exploratory analysis, feature engineering and preprocessing.

The derived feature `earliest_cr_year` is included in the modelling workflow.

Raw and processed datasets are excluded from the public Git repository.

## 5. Technical Methodology

### 5.1 Data Understanding and Exploratory Analysis

The analysis examines:

- Loan outcome distribution.
- Borrower characteristics.
- Loan amounts and interest rates.
- Credit history indicators.
- Relationships between borrower characteristics and loan default.
- Potential predictive features and data quality concerns.

### 5.2 Predictive Modelling

Three classification approaches were investigated:

- Logistic Regression
- Random Forest
- XGBoost

XGBoost was selected for further optimization.

Hyperparameter optimization was conducted using RandomizedSearchCV with stratified cross-validation, using average precision as the optimization metric.

Class imbalance was addressed during model development.

### 5.3 Probability Calibration

Predictive discrimination and probability reliability are different aspects of model quality.

The selected XGBoost model was calibrated using Platt Scaling with Logistic Regression.

The calibration workflow uses separate model fitting, calibration and threshold selection partitions to reduce information leakage.

Calibration performance was evaluated using:

- Brier Score
- Log Loss
- ROC-AUC
- PR-AUC

### 5.4 Decision Threshold Optimization

A reference threshold of **0.117632** was selected using an F2-oriented validation objective.

The F2 score gives greater importance to recall than precision.

This threshold is intended to identify a larger proportion of potentially defaulting borrowers, with the trade-off of increased false-positive classifications.

The threshold is therefore a risk-review reference rather than an automatic lending approval or rejection rule.

## 6. Model Performance

The calibrated XGBoost model was evaluated on a held-out test set.

### Calibrated Model Results

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 0.4803 |
| ROC-AUC | 0.7228 |
| PR-AUC | 0.3914 |
| Default Precision | 0.2565 |
| Default Recall | 0.8692 |
| Default F1-score | 0.3961 |
| Default F2-score | 0.5882 |
| Brier Score | 0.1409 |
| Log Loss | 0.4436 |

### Confusion Matrix

| | Predicted Fully Paid | Predicted Charged Off |
|---|---:|---:|
| Actual Fully Paid | 24,536 | 39,135 |
| Actual Charged Off | 2,032 | 13,503 |

### Interpretation

The model achieves a default recall of approximately 86.92% at the selected threshold.

This indicates that it identifies a substantial proportion of actual charged off loans.

However, the corresponding precision is approximately 25.65%, reflecting a high number of false-positive default classifications.

This trade off is important in financial risk management: identifying more potentially risky borrowers can increase the workload associated with additional reviews.

Probability calibration also improved the reliability of predicted probabilities, reducing:

- Brier Score from 0.237940 to 0.140942.
- Log Loss from 0.669264 to 0.443596.

The results demonstrate why model evaluation should consider probability reliability, classification performance and business implications rather than accuracy alone.

## 7. Credit Risk Scoring Framework

The project converts calibrated default probabilities into an interpretable credit risk score.

The scoring formula is:

**Risk Score = 100 × (1 − Probability of Default)**

Higher scores indicate lower predicted default risk.

### Risk Grades

| Grade | Risk Score | Interpretation |
|---|---:|---|
| A | 90–100 | Lowest predicted risk |
| B | 80–89.99 | Low predicted risk |
| C | 70–79.99 | Moderate predicted risk |
| D | 60–69.99 | Elevated predicted risk |
| E | 0–59.99 | High predicted risk |

These grades are illustrative analytical classifications and are not validated regulatory or institutional lending grades.

### Risk Review Recommendations

The decision engine uses the selected reference probability threshold to distinguish between:

- STANDARD_REVIEW
- ENHANCED_REVIEW

The platform does not automatically approve or reject loan applications.

## 8. Expected Credit Loss Estimation

The application includes an expected loss estimation framework.

The formula is:

**Expected Loss = Probability of Default × Exposure at Default × Loss Given Default**

Where:

- **PD:** Probability of Default.
- **EAD:** Exposure at Default.
- **LGD:** Loss Given Default.

Users can provide exposure and LGD assumptions to examine potential credit losses.

The dataset does not contain sufficient actual recovery or outstanding-principal information to establish observed realized losses.

Consequently, loan amount may be used as an explicitly identified exposure proxy.

Expected loss outputs are estimates based on user supplied assumptions, not observed financial losses.

All financial calculations are presented in USD.

## 9. Model Explainability

The project uses SHAP (SHapley Additive exPlanations) to examine how model features contribute to predictions.

The explainability analysis includes:

- Global feature importance.
- SHAP summary plots.
- Feature dependence analysis.
- Individual prediction explanation methodology.

These explanations help communicate the factors influencing model predictions and improve transparency around model behaviour.

## 10. Interactive Application

The application is deployed using Streamlit Community Cloud.

**Launch the application:**

https://credit-risk-intelligence-baoyekunle.streamlit.app/

### Application Modules

| Module | Functionality |
|---|---|
| Executive Overview | Project introduction and platform overview |
| Borrower Assessment | Interactive borrower risk assessment |
| Risk Analysis | Risk score, grade and recommendation analysis |
| Expected Loss | Financial loss estimation |
| Model Explainability | SHAP visualizations and feature contributions |
| Model Performance | Model evaluation metrics and performance charts |
| About | Technical information and project limitations |

### Application Architecture

The public application performs model inference within the Streamlit application environment using the saved calibrated model artifacts.

The repository also retains a FastAPI and PostgreSQL backend implementation for local API and database workflows. These services are not required by the current public Streamlit deployment.

## 11. Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Manipulation | Pandas, NumPy |
| Statistical Analysis | SciPy, Statsmodels |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Visualization | Matplotlib, Seaborn |
| Application Development | Streamlit |
| API Development | FastAPI |
| Database | PostgreSQL, SQLAlchemy |
| Testing | Pytest |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

## 12. Repository Structure

```text
Credit-Risk-Intelligence/
│
├── app/
│   ├── streamlit_app.py
│   └── pages/
│       ├── 1_Borrower_Assessment.py
│       ├── 2_Risk_Analysis.py
│       ├── 3_Expected_Loss.py
│       ├── 4_Model_Explainability.py
│       ├── 5_Model_Performance.py
│       └── 6_About.py
│
├── artifacts/
│   ├── best_model.pkl
│   ├── calibrated_credit_risk_model.pkl
│   └── model_metadata.json
│
├── configs/
│   └── risk_policy/
│
├── docs/
│
├── notebook/
│   └── 01_data_understanding.ipynb
│
├── reports/
│   ├── explainability/
│   ├── figures/
│   ├── findings/
│   └── model_validation/
│
├── src/
│   ├── api/
│   ├── credit_risk/
│   ├── data/
│   ├── database/
│   ├── evaluation/
│   ├── explainability/
│   ├── features/
│   ├── models/
│   └── risk_scoring/
│
├── tests/
├── requirements.txt
├── .python-version
├── .gitignore
└── README.md
```

## 13. Limitations and Responsible Use

This project is an analytical and portfolio demonstration, not a production-ready lending decision system.

Important limitations include:

- Historical data may not fully represent current borrower populations or lending conditions.
- Model predictions are subject to data quality and distribution changes.
- The selected threshold prioritizes recall at the expense of precision.
- Risk grades are illustrative and have not been validated against institutional lending policies.
- Expected loss estimates depend on user supplied LGD and EAD assumptions.
- Loan amount is only an exposure proxy when used in place of actual outstanding exposure.
- SHAP explanations describe model behaviour but do not establish causality.
- The model has not undergone institutional, regulatory, fairness or independent production validation.

Any real-world lending deployment would require additional validation, monitoring, governance, fairness assessment and human oversight.

## 14. Future Improvements

Potential extensions include:

- Model monitoring and data drift detection.
- Automated model performance reporting.
- Fairness and bias assessment.
- Champion-challenger model evaluation.
- API integration with external lending systems.
- More comprehensive financial loss modelling.
- Model versioning and experiment tracking.
- Production-grade authentication and access controls.

## 15. Project Outcome

Credit Risk Intelligence demonstrates the development of an end-to-end financial machine learning solution, integrating predictive modelling, probability calibration, threshold optimization, risk scoring, expected loss estimation, explainability and interactive deployment.

The project illustrates how data science and machine learning techniques can be translated into interpretable financial risk intelligence.

---

**Project:** Credit Risk Intelligence

**Application:** https://credit-risk-intelligence-baoyekunle.streamlit.app/

**Repository:** https://github.com/BA-Oyekunle/credit-risk-intelligence