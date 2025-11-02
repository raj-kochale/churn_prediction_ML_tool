import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time

# Load model and scaler
model = joblib.load("best_churn_model.pkl")
scaler = joblib.load("scaler.pkl")

# -------------------------------------------
# ✅ PAGE CONFIG
# -------------------------------------------
st.set_page_config(page_title="Customer Churn Prediction", page_icon="🔥", layout="wide")

# -------------------------------------------
# ✅ CUSTOM THEME (Fixed Title + Red/Black)
# -------------------------------------------
st.markdown("""
<style>

html, body, [class*="css"]  {
    padding-top: 0px !important;
}

/* Reduce the top padding so the title shows properly */
.block-container {
    padding-top: 40px !important;
    padding-bottom: 10px !important;
    padding-left: 30px !important;
    padding-right: 30px !important;
}

/* Title styling */
h1 {
    color: #ff3333 !important;
    font-size: 38px !important;
    margin-top: 0px !important;
    margin-bottom: 20px !important;
    text-align: center;
    padding-top: 5px !important; 
}

label { 
    color: #ff4d4d !important; 
    font-weight: 600;
}

/* Button Style */
.stButton>button {
    background-color: #ff3333 !important;
    color: #fff !important;
    padding: 10px 25px !important;
    font-size: 18px !important;
    border-radius: 10px !important;
    border: none;
}

.stButton>button:hover {
    background-color: #cc0000 !important;
}

/* Result Boxes */
.success-box, .error-box {
    background-color: #1a1a1a;
    padding: 15px;
    border-radius: 10px;
    margin-top: 20px;
}

.success-box { border-left: 10px solid #33ff77; color: #b3ffcc; }
.error-box { border-left: 10px solid #ff3333; color: #ffcccc; }

/* Loading Spinner */
.loader {
  border: 5px solid #1a1a1a;
  border-top: 5px solid #ff3333;
  border-radius: 50%;
  width: 40px;
  height: 40px;
  animation: spin 0.8s linear infinite;
  margin: 8px auto;
}

@keyframes spin {
  0% { transform: rotate(0deg);}
  100% { transform: rotate(360deg);}
}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------
# ✅ TITLE
# -------------------------------------------
st.markdown("<h1>🔥 Customer Churn Prediction</h1>", unsafe_allow_html=True)

# -------------------------------------------
# ✅ INPUT UI (Compact – No Scroll)
# -------------------------------------------

# ✅ ROW 1 (6 Inputs)
col1, col2, col3, col4, col5, col6 = st.columns(6)

with col1: gender = st.selectbox("Gender", ["Male", "Female"])
with col2: SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
with col3: Partner = st.selectbox("Partner", ["Yes", "No"])
with col4: Dependents = st.selectbox("Dependents", ["Yes", "No"])
with col5: PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
with col6: InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# ✅ ROW 2 (5 Inputs)
col7, col8, col9, col10, col11 = st.columns(5)

with col7: Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
with col8: PaymentMethod = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Credit card (automatic)"])
with col9: tenure = st.number_input("Tenure", min_value=0, max_value=72, value=12)
with col10: MonthlyCharges = st.number_input("Monthly Charges", 0.0, 500.0)
with col11: TotalCharges = st.number_input("Total Charges", 0.0, 5000.0)

# -------------------------------------------
# ✅ Prepare Data (Matches training columns)
# -------------------------------------------
input_data = {
    'SeniorCitizen': SeniorCitizen,
    'Partner': 1 if Partner == "Yes" else 0,
    'Dependents': 1 if Dependents == "Yes" else 0,
    'tenure': tenure,
    'PhoneService': 1 if PhoneService == "Yes" else 0,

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

    'gender_Male': 1 if gender == "Male" else 0,
    'InternetService_Fiber optic': 1 if InternetService == "Fiber optic" else 0,
    'InternetService_No': 1 if InternetService == "No" else 0,
    'Contract_One year': 1 if Contract == "One year" else 0,
    'Contract_Two year': 1 if Contract == "Two year" else 0,
    'PaymentMethod_Credit card (automatic)': 1 if PaymentMethod == "Credit card (automatic)" else 0,
    'PaymentMethod_Electronic check': 1 if PaymentMethod == "Electronic check" else 0,
    'PaymentMethod_Mailed check': 1 if PaymentMethod == "Mailed check" else 0
}

df = pd.DataFrame([input_data])
df = df[list(input_data.keys())]
df_scaled = scaler.transform(df)

# -------------------------------------------
# ✅ PREDICT BUTTON (Centered)
# -------------------------------------------
loader_placeholder = st.empty()

colA, colB, colC = st.columns([1, 2, 1])

with colB:
    if st.button("Predict", use_container_width=True):

        loader_placeholder.markdown("<div class='loader'></div>", unsafe_allow_html=True)

        with st.spinner("Analyzing customer pattern..."):
            time.sleep(1.5)
            prediction = model.predict(df_scaled)[0]
            probability = model.predict_proba(df_scaled)[0][1]

        loader_placeholder.empty()

        # Display result box
        if prediction == 1:
            st.markdown(
                f"<div class='error-box'><h3>⚠️ Customer Likely to CHURN</h3>"
                f"<p>Churn Probability: {probability:.2f}</p></div>", 
                unsafe_allow_html=True)
        else:
            st.markdown(
                f"<div class='success-box'><h3>✅ Customer Will NOT Churn</h3>"
                f"<p>Churn Probability: {probability:.2f}</p></div>", 
                unsafe_allow_html=True)
