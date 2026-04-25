import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Bank Prediction App")
st.title("🏦 Bank Term Deposit Prediction")

# =========================
# LOAD MODEL & COLUMNS
# =========================
try:
    model = pickle.load(open(r"E:\Project_GUVI\Final Project\BANK\model.pkl", "rb"))
    columns = pickle.load(open(r"E:\Project_GUVI\Final Project\BANK\columns.pkl", "rb"))
    st.success("Model loaded successfully")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# =========================
# USER INPUTS
# =========================

age = st.slider("Age", 18, 100, 30)
balance = st.number_input("Balance", 0, 100000, 1000)
campaign = st.slider("Campaign Contacts", 1, 50, 1)
pdays = st.number_input("Days since last contact (-1 = never)", -1, 500, -1)
previous = st.slider("Previous Contacts", 0, 50, 0)

job = st.selectbox("Job", [
    "admin.", "technician", "services", "management",
    "retired", "blue-collar", "unemployed", "entrepreneur",
    "housemaid", "self-employed", "student", "other"
])

marital = st.selectbox("Marital Status", ["single", "married", "divorced"])

education = st.selectbox("Education", ["primary", "secondary", "tertiary", "other"])

housing = st.selectbox("Housing Loan", ["yes", "no"])
loan = st.selectbox("Personal Loan", ["yes", "no"])
contact = st.selectbox("Contact Type", ["cellular", "telephone", "other"])

month = st.selectbox("Month", [
    "jan","feb","mar","apr","may","jun",
    "jul","aug","sep","oct","nov","dec"
])

# =========================
# PREDICTION
# =========================

if st.button("Predict"):

    # Create empty dataframe with correct columns
    input_df = pd.DataFrame(columns=columns)
    input_df.loc[0] = 0

    # Numerical features
    input_df["age"] = age
    input_df["balance"] = balance
    input_df["campaign"] = campaign
    input_df["pdays"] = pdays
    input_df["previous"] = previous

    # Education encoding
    edu_map = {'primary':1, 'secondary':2, 'tertiary':3, 'other':0}
    input_df["education"] = edu_map[education]

    # Safe one-hot encoding (avoids mismatch error)
    def safe_set(col):
        if col in input_df.columns:
            input_df[col] = 1

    safe_set(f"job_{job}")
    safe_set(f"marital_{marital}")
    safe_set(f"housing_{housing}")
    safe_set(f"loan_{loan}")
    safe_set(f"contact_{contact}")
    safe_set(f"month_{month}")

    # Prediction
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    # Output
    if pred == 1:
        st.success(f"✅ Customer WILL Subscribe (Probability: {prob:.2f})")
    else:
        st.error(f"❌ Customer will NOT Subscribe (Probability: {prob:.2f})")