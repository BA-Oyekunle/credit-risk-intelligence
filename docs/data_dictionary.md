# Credit Risk Dataset Data Dictionary

## Dataset Overview

This dataset contains historical loan information
for the analysis of borrower characteristics,
loan attributes, and repayment outcomes.

## Variables

| Variable | Description | Type |
|---|---|---|
| loan_amnt | Loan amount | Numeric |
| term | Loan duration | Categorical |
| int_rate | Interest rate | Numeric |
| installment | Monthly installment | Numeric |
| grade | Loan grade | Categorical |
| sub_grade | Loan sub-grade | Categorical |
| emp_title | Borrower's job title | Text |
| emp_length | Employment duration | Categorical |
| home_ownership | Home ownership | Categorical |
| annual_inc | Annual income | Numeric |
| verification_status | Income verification status | Categorical |
| issue_d | Day&Month of issue | Date |
| purpose | Loan purpose | Categorical |
| dti | Debt-to-income ratio | Numeric |
| earliest_cr_line | Day the earliest credit line opened | Numeric |
| open_acc | Number of open credit accounts | Numeric |
| pub_rec | Number of derogatory public records | Numeric |
| revol_bal | Revolving credit balance | Numeric |
| revol_util | Revolving credit utilization | Numeric |
| total_acc | Total credit accounts | Numeric |
| loan_status | Loan outcome/status | Categorical |
| initial_list_status | Initial listing status of the loan | Categorical |
| application_type | individual or joint application | Categorical |
| mort_acc | Number of mortgage accounts | numeric |
| pub_rec_bankruptcies | Number of public record bankruptcies | numerical |
| address | Borrower's address | Text |

## Target Variable

The target variable will be derived from loan_status.

The default definition will be determined after
reviewing the available outcome categories.

## Data Quality Considerations

- Missing values
- Duplicate observations
- Incorrect data types
- Invalid numerical values
- Inconsistent categorical values
- Potential target leakage
- Unresolved loan outcomes
- Loan maturity