import streamlit as st
import pickle
import pandas as pd
import numpy as np

st.set_page_config(page_title="Loan Approval Predictor", layout="centered")

st.title("🏦 Bank Loan Approval Predictor")
st.write("Enter applicant details below to predict the likelihood of loan approval.")

# 1. Load your trained model
@st.cache_resource
def load_model():
    # Make sure this matches the filename you uploaded to GitHub
    with open('my_model.pkl', 'rb') as f:
        return pickle.load(f)

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading the model file: {e}")

# 2. Re-create the input fields to match your model's exact features
requested_amount = st.number_input("Requested Loan Amount ($)", min_value=0.0, value=25000.0, step=1000.0)
fico_score = st.slider("FICO Score", min_value=300, max_value=850, value=650)
monthly_income = st.number_input("Monthly Gross Income ($)", min_value=0.0, value=5000.0, step=100.0)
housing_payment = st.number_input("Monthly Housing Payment ($)", min_value=0.0, value=1200.0, step=50.0)
ever_bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", ["No", "Yes"])

lender = st.selectbox("Lender", ["A", "B", "C"])
reason = st.selectbox("Loan Reason", [
    "credit_card_refinancing", "home_improvement", "major_purchase", 
    "cover_an_unexpected_cost", "debt_conslidation", "other"
])
employment_status = st.selectbox("Employment Status", [
    "Employed", "Self-Employed", "Unemployed", "Retired"
])
employment_sector = st.selectbox("Employment Sector", [
    "information_technology", "finance", "healthcare", "education", 
    "manufacturing", "retail", "other"
])

if st.button("Predict Approval"):
    # Construct the input dictionary with exact column names from your X_train columns
    input_data = {
        'Requested_Loan_Amount': requested_amount,
        'FICO_score': fico_score,
        'Monthly_Gross_Income': monthly_income,
        'Monthly_Housing_Payment': housing_payment,
        'Ever_Bankrupt_or_Foreclose': 1 if ever_bankrupt == "Yes" else 0,
    }
    
    # Encode categorical fields to match get_dummies(drop_first=True) structure
    for r in ["credit_card_refinancing", "debt_conslidation", "home_improvement", "major_purchase", "other"]:
        input_data[f"Reason_{r}"] = (reason == r)
        
    for s in ["Self-Employed", "Unemployed", "Retired"]:
        input_data[f"Employment_Status_{s}"] = (employment_status == s)
        
    for sec in ["finance", "healthcare", "education", "manufacturing", "retail", "other"]:
        input_data[f"Employment_Sector_{sec}"] = (employment_sector == sec)
        
    input_data["Lender_B"] = (lender == "B")
    input_data["Lender_C"] = (lender == "C")
    
    # Convert inputs to a DataFrame with 1 row
    input_df = pd.DataFrame([input_data])
    
    # Ensure column order matches your scikit-learn training columns exactly
    if hasattr(model, 'feature_names_in_'):
        input_df = input_df[model.feature_names_in_]
        
    # Generate Prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    st.markdown("--- ")
    if prediction == 1:
        st.success(f"🎉 Approved! (Likelihood: {probability:.1%})")
    else:
        st.error(f"❌ Denied. (Likelihood of approval: {probability:.1%})")