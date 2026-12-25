from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"

st.set_page_config(page_title="Bank Churn Risk Scoring", layout="wide")
st.title("Bank Customer Churn Risk Scoring")

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["CustomerId", "Surname"]:
        if col in out.columns:
            out = out.drop(columns=[col])
    out["Balance_Salary_Ratio"] = out["Balance"] / (out["EstimatedSalary"] + 1.0)
    out["Product_Density"] = out["NumOfProducts"] / (out["Tenure"] + 1.0)
    out["Engagement_Product"] = out["IsActiveMember"] * out["NumOfProducts"]
    out["Age_Tenure"] = out["Age"] * (out["Tenure"] + 1.0)
    return out

if not MODEL_PATH.exists():
    st.error(f"Model not found at: {MODEL_PATH}")
    st.stop()

bundle = joblib.load(MODEL_PATH)
pipe = bundle["pipeline"]
st.caption(f"Active Model: {bundle.get('model_name', 'Unknown')}")

c1, c2, c3 = st.columns(3)
with c1:
    geo = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Female", "Male"])
    age = st.slider("Age", 18, 80, 42)
    tenure = st.slider("Tenure", 0, 10, 4)
with c2:
    credit = st.number_input("CreditScore", 350, 850, 650)
    balance = st.number_input("Balance", 0.0, 300000.0, 95000.0, step=5000.0)
    salary = st.number_input("EstimatedSalary", 10000.0, 250000.0, 85000.0, step=5000.0)
with c3:
    products = st.selectbox("NumOfProducts", [1, 2, 3, 4])
    card = st.selectbox("HasCrCard", [1, 0])
    active = st.selectbox("IsActiveMember", [1, 0])

threshold = st.slider("Risk Flag Threshold", 0.1, 0.9, 0.5, 0.05)

row = pd.DataFrame([{
    "CustomerId": 1, "Surname": "Sim", "CreditScore": credit, "Geography": geo,
    "Gender": gender, "Age": age, "Tenure": tenure, "Balance": balance,
    "NumOfProducts": products, "HasCrCard": card, "IsActiveMember": active,
    "EstimatedSalary": salary,
}])

prob = float(pipe.predict_proba(add_features(row))[:, 1][0])
flag = int(prob >= threshold)

m1, m2 = st.columns(2)
m1.metric("Churn Probability", f"{prob:.2%}")
m2.metric("Risk Flag (Exited)", f"{flag} ({'High Risk' if flag else 'Retained'})")
