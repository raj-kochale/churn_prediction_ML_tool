📌 Customer Churn Prediction (Telco Dataset)

This project predicts whether a telecom customer will churn (leave the service) using machine learning techniques.
It uses the Telco Customer Churn dataset and implements end-to-end steps including data preprocessing, model training, evaluation, and deployment using Streamlit.

✅ 📂 Project Overview

Customer churn is one of the biggest challenges in the telecom industry.
This project aims to build a classification model that identifies customers who are likely to discontinue services, enabling companies to take proactive retention actions.

This project also includes a fully deployed Streamlit Web App with a modern Red & Black theme and an animated loading screen.

✅ 🎯 Objectives

Analyze factors influencing customer churn

Build an efficient machine learning model to classify churners

Evaluate model performance using standard metrics

Deploy a user-friendly web app for real-time predictions

✅ 🧠 Machine Learning Workflow
1. Data Preprocessing

Handle missing values

Convert categorical features using One-Hot Encoding

Scale numerical features

Drop unnecessary columns

Prepare final feature set for modeling

2. Feature Engineering

Important features used:

Tenure

Monthly Charges

Total Charges

Contract type

Internet service

Payment method

Senior citizen, partner, dependents

3. Model Training

Models tested:

Logistic Regression

Random Forest

SVM

XGBoost

KNN

The best-performing model was saved using Joblib.

4. Evaluation (Test Set: 1103 customers)
Accuracy: 0.75  
Precision (Non-Churn): 0.80  
Recall (Non-Churn): 0.84  
Precision (Churn): 0.62  
Recall (Churn): 0.54  
F1 Score (Churn): 0.58


These results indicate the model performs well at identifying non-churners and moderately well at predicting churn customers.

✅ 🖥️ Streamlit Web App

A modern, responsive UI with:

✅ Red + Black theme
✅ Three-section layout
✅ Animated loading spinner
✅ Clean prediction result box
✅ Smooth user experience

Run Streamlit App Locally
streamlit run app.py

✅ 📦 Project Structure
📁 Customer-Churn-Prediction
│── app.py                   # Streamlit application
│── best_churn_model.pkl     # Trained machine learning model
│── scaler.pkl               # Standard scaler for input data
│── Customer-Churn.ipynb     # Notebook with end-to-end ML pipeline
│── Telco-Customer-Churn.csv # Dataset
│── README.md                # Project documentation

✅ 🛠️ Technologies Used

Python

Pandas

NumPy

Scikit-learn

Matplotlib / Seaborn

Streamlit

Joblib

✅ 📈 Results Summary

Dataset Size: 7044 rows

Test Dataset: 1103 customers

Final Model Accuracy: 75%

High-Churn Indicators:

Month-to-month contract

Fiber optic internet

Electronic check payments

Low tenure

✅ 🔮 Future Enhancements

Use advanced models like LightGBM or CatBoost

Apply SMOTE for better churn class balancing

Add dashboards for visual analytics

Deploy on Streamlit Cloud / AWS

Add customer segmentation using clustering

✅ ✅ Conclusion

This project provides an end-to-end solution for predicting telecom customer churn.
It combines machine learning, data processing, and web deployment into a complete, usable application that can assist businesses in reducing churn and improving customer retention.
