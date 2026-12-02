# Credit Risk Intelligence

### End to End Loan Default Prediction and Risk Scoring System

## Overview

Credit Risk Intelligence is a machine learning project designed to investigate loan default risk and support data driven lending decisions.

The project follows an end to end data science workflow, including data ingestion, validation, statistical analysis, exploratory data analysis, feature engineering, predictive modeling, model evaluation, risk scoring, and deployment.

## Business Problem

Financial institutions face the challenge of identifying borrowers who may be unable to repay their loans.

Poor risk assessment can result in financial losses, while overly restrictive lending decisions may reduce access to credit for creditworthy borrowers.

## Objectives

- Analyze historical loan repayment behavior.
- Identify factors associated with default.
- Develop models to estimate loan default probability.
- Evaluate predictive performance using appropriate metrics.
- Develop a risk scoring framework.
- Explore lending decision strategies.
- Deploy a prediction API.
- Establish model monitoring practices.

## Project Structure

The project is organized into reusable source code, notebooks, data directories, tests, documentation, reports, and model artifacts.

## Technologies

Python, Pandas, NumPy, Scikit-learn, SciPy, Statsmodels, Matplotlib, Seaborn, Pytest, FastAPI, Git, and Docker.

## Advanced Modeling and Hyperparameter Optimization

Three classification approaches were investigated: Logistic Regression, Random Forest, and XGBoost.

Random Forest and XGBoost were trained using class-imbalance adjustments and evaluated using ROC-AUC, PR-AUC, precision, recall, and F1-score.

Hyperparameter optimization was performed using RandomizedSearchCV with three-fold stratified cross-validation, using average precision (PR-AUC) as the optimization metric.

### Selected Model: Tuned XGBoost

| Evaluation metric | Result |
|---|---:|
| ROC-AUC | 0.7233 |
| PR-AUC | 0.3923 |
| Default precision | 0.3421 |
| Default recall | 0.6052 |
| Default F1-score | 0.4371 |
| Accuracy | 0.6943 |

The selected model achieved a cross-validation PR-AUC of 0.3777.

The results demonstrate improved default identification compared with the initial Logistic Regression baseline, particularly in default-class recall.

The model remains subject to further probability calibration, decision-threshold optimization, feature-validity assessment, and explainability analysis before it can be considered suitable for a lending decision-support prototype.

