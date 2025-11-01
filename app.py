import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time

# Load model and scaler
model = joblib.load("best_churn_model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------------
# ✅ Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Churn Prediction",
    page_icon="🔥",
    layout="wide"
)

# -----------------------------
# ✅ Red + Black Theme
# -----------------------------
st.markdown("""
<style>

body {
    background-color: #0d0d0d;
}

/* Main page container */
.reportview-container .main .block-container{
    background-color: #0d0d0d;
    padding: 20px;
    border-radius: 10px;
}

/* Input labels */
label, .css-1y4p8pa, .css-1om1ktf {
    color: #ff4d4d !important;
    font-weight: 600;
}

/* Headings */
h1 { color: #ff3333 !important; font-weight: bold; }
h2, h3 { color: #ff4d4d !important; }

/* Buttons */
.stButton>button {
    background-color: #ff3333 !important;
    color: white !important;
    padding: 12px 25px;
    border-radius: 10px;
    font-size: 17px;
    font-weight:bold;
    border: none;
}

.stButton>button:hover {
    background-color: #cc0000 !important;
    color: black !important;
}

/* Result Boxes */
.success-box {
    background-color: #1a1a1a;
    border-left: 8px solid #33ff77;
    padding: 18px;
    border-radius: 8px;
    color: #b3ffcc;
}

.error-box {
    background-color: #1a1a1a;
    border-left: 8px solid #ff3333;
    padding: 18px;
    border-radius: 8px;
    color: #ffcccc;
}

/* Loader animation */
.loader {
  border: 6px solid #1a1a1a;
  border-top: 6px solid #ff3333;
  border-radius: 50%;
  width: 55px;
  height: 55px;
  animation: spin 0.9s linear infinite;
  margin: 0 auto;
  margin-top: 15px;
}

@keyframes spin {
  0% { transform: rotate(0deg); }
  100% { transform: rotate(360deg); }
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# ✅ Title
# -----------------------------
st.markdown("<h1 style='text-align:center;'>🔥 Customer Churn Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#ff9999;'>Fill in customer information below to predict churn.</p>", unsafe_allow_html=True)
st.markdown("---")


# -----------------------------
# ✅ CUSTOMER INFORMATION
# -----------------------------
st.markdown("## 🧍 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])

with col2:
    Partner = st.selectbox("Partner", ["Yes", "No"])
    Dependents = st.selectbox("Dependents", ["Yes", "No"])

with col3:
    PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
    InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

st.markdown("---")


# -----------------------------
# ✅ CONTRACT & BILLING
# -----------------------------
st.markdown("## 💳 Contract & Billing Details")

col4, col5, col6 = st.columns(3)

with col4:
    Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

with col5:
    PaymentMethod = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Credit card (automatic)"]
    )

with col6:
    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=12)

col7, col8 = st.columns(2)

with col7:
    MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, value=55.0)

with col8:
    TotalCharges = st.number_input("Total Charges", min_value=0.0, value=1000.0)

st.markdown("---")


# -----------------------------
# ✅ PREPARE INPUT DATA
# -----------------------------
input_data = {
    'SeniorCitizen': SeniorCitizen,
    'Partner': 1 if Partner == "Yes" else 0,
    'Dependents': 1 if Dependents == "Yes" else 0,
    'tenure': tenure,
    'PhoneService': 1 if PhoneService == "Yes" else 0,

    # Hidden fields set to zero
    'MultipleLines': 0,
    'OnlineSecurity': 0,
    'OnlineBackup': 0,
    'DeviceProtection': 0,
    'TechSupport': 0,
    'StreamingTV': 0,
    'StreamingMovies': 0,
    'PaperlessBilling': 0,

    'MonthlyCharges': MonthlyCharges,
    'TotalCharges': TotalCharges,

    # One-hot encodings
    'gender_Male': 1 if gender == "Male" else 0,
    'InternetService_Fiber optic': 1 if InternetService == "Fiber optic" else 0,
    'InternetService_No': 1 if InternetService == "No" else 0,
    'Contract_One year': 1 if Contract == "One year" else 0,
    'Contract_Two year': 1 if Contract == "Two year" else 0,
    'PaymentMethod_Credit card (automatic)': 1 if PaymentMethod == "Credit card (automatic)" else 0,
    'PaymentMethod_Electronic check': 1 if PaymentMethod == "Electronic check" else 0,
    'PaymentMethod_Mailed check': 1 if PaymentMethod == "Mailed check" else 0
}

required_cols = [
    'SeniorCitizen','Partner','Dependents','tenure','PhoneService','MultipleLines',
    'OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV',
    'StreamingMovies','PaperlessBilling','MonthlyCharges','TotalCharges','gender_Male',
    'InternetService_Fiber optic','InternetService_No','Contract_One year','Contract_Two year',
    'PaymentMethod_Credit card (automatic)','PaymentMethod_Electronic check','PaymentMethod_Mailed check'
]

df = pd.DataFrame([input_data])[required_cols]

df_scaled = scaler.transform(df)


# -----------------------------
# ✅ PREDICTION SECTION (FIXED SPINNER)
# -----------------------------
st.markdown("## 🔮 Churn Prediction")

# Create removable loader placeholder
loader_placeholder = st.empty()

if st.button("Predict"):

    # Display loader animation
    loader_placeholder.markdown("<div class='loader'></div>", unsafe_allow_html=True)

    with st.spinner("⏳ Analyzing customer behavior..."):
        time.sleep(2)

        pred = model.predict(df_scaled)[0]
        prob = model.predict_proba(df_scaled)[0][1]

    # ✅ Remove the loader completely
    loader_placeholder.empty()

    st.markdown("---")

    # Show result
    if pred == 1:
        st.markdown(
            f"<div class='error-box'><h3>⚠️ Customer Likely to CHURN</h3><p>Probability: {prob:.2f}</p></div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div class='success-box'><h3>✅ Customer Will NOT Churn</h3><p>Probability: {prob:.2f}</p></div>",
            unsafe_allow_html=True
        )
