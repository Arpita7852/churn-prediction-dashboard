import streamlit as st
import pandas as pd
import joblib

# Load saved model, scaler, and feature names
model = joblib.load('churn_model.pkl')
scaler = joblib.load('scaler.pkl')
feature_names = joblib.load('feature_names.pkl')

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
st.title("📉 Customer Churn Prediction Dashboard")
st.write("Predict churn risk and explore what drives customer churn.")

# --- Sidebar: Customer input form ---
st.sidebar.header("Enter Customer Details")

tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", 0, 150, 70)
total_charges = st.sidebar.slider("Total Charges ($)", 0, 9000, 1000)
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])

# --- Build input row matching training features ---
input_dict = dict.fromkeys(feature_names, 0)
input_dict['tenure'] = tenure
input_dict['MonthlyCharges'] = monthly_charges
input_dict['TotalCharges'] = total_charges

if contract == "One year":
    input_dict['Contract_One year'] = 1
elif contract == "Two year":
    input_dict['Contract_Two year'] = 1

if internet_service == "Fiber optic":
    input_dict['InternetService_Fiber optic'] = 1
elif internet_service == "No":
    input_dict['InternetService_No'] = 1

if paperless_billing == "Yes":
    input_dict['PaperlessBilling_Yes'] = 1

input_df = pd.DataFrame([input_dict])[feature_names]
input_scaled = scaler.transform(input_df)

# --- Prediction ---
churn_prob = model.predict_proba(input_scaled)[0][1]
churn_pred = model.predict(input_scaled)[0]

col1, col2 = st.columns(2)
with col1:
    st.metric("Churn Probability", f"{churn_prob:.1%}")
with col2:
    st.metric("Prediction", "Likely to Churn" if churn_pred == 1 else "Likely to Stay")

st.divider()

# --- Feature importance chart ---
st.subheader("What Drives Churn? (Top Factors)")
coef_df = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': model.coef_[0]
}).sort_values('Coefficient', key=abs, ascending=False).head(10)

st.bar_chart(coef_df.set_index('Feature')['Coefficient'])