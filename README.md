# Loan-approval-prediction-Exploratory-data-analysis
# Loan Approval Prediction & EDA

A Jupyter Notebook workflow for inspecting, understanding, and preprocessing applicant loan data (`loan_data.csv`) ahead of machine learning and deep learning model training.

## Overview

- **Dataset size:** 45,000 rows × 14 columns (13 input features + 1 binary target `loan_status`)
- **Missing values:** None (`0` nulls across all columns)
- **Target distribution (`loan_status`):**
  - `0` (Rejected): 35,000 (**77.78%**)
  - `1` (Approved): 10,000 (**22.22%**)
- **Data quality notes:** Statistical summaries show extreme upper-tail values worth reviewing during outlier handling (e.g., `person_age` up to **144**, `person_emp_exp` up to **125**, `person_income` up to ~**7.20M**).

## Dataset Schema

| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| `person_age` | `float64` | Age of the loan applicant |
| `person_gender` | `object` | Gender of the applicant (`male`, `female`) |
| `person_education` | `object` | Highest educational qualification |
| `person_income` | `float64` | Annual income in USD |
| `person_emp_exp` | `int64` | Total years of employment experience |
| `person_home_ownership` | `object` | Type of home ownership (`RENT`, `MORTGAGE`, `OWN`, `OTHER`) |
| `loan_amnt` | `float64` | Total loan amount applied for |
| `loan_intent` | `object` | Purpose of taking the loan |
| `loan_int_rate` | `float64` | Interest rate applied to the loan |
| `loan_percent_income` | `float64` | Ratio of loan amount to annual income |
| `cb_person_cred_hist_length` | `float64` | Length of credit history in years |
| `credit_score` | `int64` | Applicant's credit score |
| `previous_loan_defaults_on_file` | `object` | Previous loan default history (`Yes`, `No`) |
| `loan_status` | `int64` | Target: `1` = Approved, `0` = Rejected |

## What the Notebook Covers

1. **Setup & Imports:** Installs and imports `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `tensorflow`/`keras`, `scipy`, and `joblib`.
2. **Dataset Inspection:** Loads `loan_data.csv`, checks shape, dtypes, summary statistics, and missing values.
3. **Feature Split & Cardinality:** Separates `X` and `y`, splits numerical (8) and categorical (5) features, and prints category counts and target balance.
4. **Preprocessing & EDA:** Re-checks nulls, configures plotting defaults, and generates histograms for numerical features plus bar/distribution charts for categorical features.

## Getting Started

1. Place `loan_data.csv` in the same directory as the notebook.
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn tensorflow joblib scipy
