# Customer Churn Prediction Dashboard

**🔗 Live Demo:** [arpita-churn-prediction.streamlit.app](https://arpita-churn-prediction.streamlit.app)

An end-to-end machine learning project that predicts customer churn risk for a telecom company and surfaces the key drivers behind it, wrapped in an interactive Streamlit dashboard.

## Business Problem

Customer churn directly impacts revenue — acquiring a new customer costs significantly more than retaining an existing one. This project builds a model to flag at-risk customers early, along with the specific factors driving their risk, so retention efforts can be targeted rather than broad.

## Dataset

- **Source:** [Telco Customer Churn Dataset (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers, 21 features (demographics, account info, services subscribed, billing details)
- **Target:** `Churn` (Yes/No)

## Approach

### 1. Data Cleaning
- Identified that `TotalCharges` was incorrectly typed as text (`object`) due to 11 rows containing blank strings instead of null values or zeros
- Converted `TotalCharges` to numeric and filled missing values with `0` (these were new customers with `tenure = 0`, so a $0 total made business sense)
- Dropped `customerID` — a unique identifier with no predictive value
- One-hot encoded all remaining categorical features (`Contract`, `PaymentMethod`, `InternetService`, etc.) using `pd.get_dummies()`

### 2. Modeling
Two models were trained and compared on a held-out 20% test set:

| Model | Accuracy | Churn Recall | Churn Precision |
|---|---|---|---|
| **Logistic Regression** (scaled) | **82.0%** | **0.60** | **0.69** |
| Random Forest | 78.6% | 0.44 | 0.64 |

**Logistic Regression was selected as the final model.** Despite Random Forest's reputation as a stronger default, it underperformed here — likely due to the class imbalance in this dataset (only ~27% of customers churned). Logistic Regression also has the added benefit of interpretable coefficients, which matter for a business audience trying to understand *why* a customer is at risk, not just *that* they are.

### 3. Key Findings

The strongest predictors of churn (by coefficient magnitude):

- **Tenure** (strongest driver, negative) — longer-tenured customers are far less likely to churn
- **Contract type** (negative) — two-year contracts significantly reduce churn risk vs. month-to-month
- **Fiber optic internet service** (positive) — associated with higher churn, possibly linked to pricing or service satisfaction
- **Total/Monthly charges** — higher lifetime spend correlates with slightly elevated churn risk

### 4. Dashboard

Built with Streamlit, the dashboard allows a user to:
- Input a hypothetical customer's tenure, charges, contract type, internet service, and billing preference
- See a live churn probability and prediction
- View the top features driving churn predictions overall
- **Try it live:** [arpita-churn-prediction.streamlit.app](https://arpita-churn-prediction.streamlit.app)

## Tech Stack

- **Python** — Pandas, NumPy
- **scikit-learn** — Logistic Regression, Random Forest, StandardScaler
- **Streamlit** — interactive dashboard
- **joblib** — model persistence

## How to Run

```bash
# Install dependencies
pip install pandas numpy scikit-learn streamlit joblib

# Run the dashboard
streamlit run app.py
```

## Files

- `churn_prediction.ipynb` — full analysis: cleaning, EDA, modeling, evaluation
- `app.py` — Streamlit dashboard
- `churn_model.pkl`, `scaler.pkl`, `feature_names.pkl` — saved model artifacts
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — dataset

## Possible Next Steps

- Address class imbalance with techniques like SMOTE or class weighting to improve churn recall
- Add SHAP values for individual-level prediction explanations
- Deploy the dashboard publicly
- ✅ Done — see live demo link above
