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
    with open('my_model.pkl', 'rb') as f:
        return pickle.load(f)

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading the model file: {e}")

# 2. Input Fields
requested_amount = st.number_input("Requested Loan Amount ($)", min_value=0.0, value=25000.0, step=1000.0)
fico_score = st.slider("FICO Score", min_value=300, max_value=850, value=650)
monthly_income = st.number_input("Monthly Gross Income ($)", min_value=0.0, value=5000.0, step=100.0)
housing_payment = st.number_input("Monthly Housing Payment ($)", min_value=0.0, value=1200.0, step=50.0)
ever_bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", ["No", "Yes"])

lender = st.selectbox("Lender", ["A", "B", "C"])
reason = st.selectbox("Loan Reason", [
    "credit_card_refinancing", "debt_conslidation", 
    "home_improvement", "major_purchase", "other"
])
employment_status = st.selectbox("Employment Status", [
    "full_time", "part_time", "unemployed"
])
employment_sector = st.selectbox("Employment Sector", [
    "consumer_discretionary", "consumer_staples", "energy", 
    "financials", "health_care", "industrials", 
    "information_technology", "materials", "real_estate", 
    "utilities", "other"
])

if st.button("Predict Approval"):
    # Initialize dictionary with base numerical columns
    input_data = {
        'Requested_Loan_Amount': requested_amount,
        'FICO_score': fico_score,
        'Monthly_Gross_Income': monthly_income,
        'Monthly_Housing_Payment': housing_payment,
        'Ever_Bankrupt_or_Foreclose': 1 if ever_bankrupt == "Yes" else 0,
    }
    
    # Encode Loan Reason (excluding the baseline category if dropped during training)
    for r in ["credit_card_refinancing", "debt_conslidation", "home_improvement", "major_purchase", "other"]:
        input_data[f"Reason_{r}"] = 1 if reason == r else 0
        
    # Encode Employment Status (full_time is the baseline category)
    for s in ["part_time", "unemployed"]:
        input_data[f"Employment_Status_{s}"] = 1 if employment_status == s else 0
        
    # Encode Employment Sector (other acts as baseline)
    for sec in ["consumer_discretionary", "consumer_staples", "energy", "financials", "health_care", "industrials", "information_technology", "materials", "real_estate", "utilities"]:
        input_data[f"Employment_Sector_{sec}"] = 1 if employment_sector == sec else 0
        
    # Encode Lender (Lender A is the baseline)
    input_data["Lender_B"] = 1 if lender == "B" else 0
    input_data["Lender_C"] = 1 if lender == "C" else 0
    
    # Convert inputs to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Reorder columns to match model's expected feature order exactly
    expected_columns = [
        'Requested_Loan_Amount',
        'FICO_score',
        'Monthly_Gross_Income',
        'Monthly_Housing_Payment',
        'Ever_Bankrupt_or_Foreclose',
        'Reason_credit_card_refinancing',
        'Reason_debt_conslidation',
        'Reason_home_improvement',
        'Reason_major_purchase',
        'Reason_other',
        'Employment_Status_part_time',
        'Employment_Status_unemployed',
        'Employment_Sector_consumer_discretionary',
        'Employment_Sector_consumer_staples',
        'Employment_Sector_energy',
        'Employment_Sector_financials',
        'Employment_Sector_health_care',
        'Employment_Sector_industrials',
        'Employment_Sector_information_technology',
        'Employment_Sector_materials',
        'Employment_Sector_real_estate',
        'Employment_Sector_utilities',
        'Lender_B',
        'Lender_C'
    ]
    
    input_df = input_df[expected_columns]
    
    # Generate Prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    st.markdown("--- ")
    if prediction == 1:
        st.success(f"🎉 Approved! (Approval Probability: {probability:.1%})")
    else:
        st.error(f"❌ Denied. (Approval Probability: {probability:.1%})")
