"""
INSA Project - Churn Model Dashboard (Member 5: MLOps & UI)
Run locally with: streamlit run churn_dashboard.py

Requires: WA_Fn-UseC_-Telco-Customer-Churn.csv in the same folder as this script.
"""

import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Churn Retention Dashboard", layout="wide")

# ---------- CACHED DATA LOADING + PIPELINE ----------
# @st.cache_data / @st.cache_resource means this expensive work only runs ONCE,
# not every time you move a slider. Streamlit re-runs the whole script on every
# interaction, so caching is essential or the app would retrain the model constantly.

@st.cache_data
def load_and_clean_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.drop('customerID', axis=1)
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    df_encoded = pd.get_dummies(df, drop_first=True)
    return df_encoded


@st.cache_resource
def train_pipeline(df_encoded):
    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    model = xgb.XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        scale_pos_weight=scale_pos_weight, eval_metric='logloss', random_state=42
    )
    model.fit(X_train, y_train)

    calibrated_model = CalibratedClassifierCV(model, method='isotonic', cv=5)
    calibrated_model.fit(X_train, y_train)

    y_pred_proba_raw = model.predict_proba(X_test)[:, 1]
    y_pred_proba_cal = calibrated_model.predict_proba(X_test)[:, 1]

    brier_raw = brier_score_loss(y_test, y_pred_proba_raw)
    brier_cal = brier_score_loss(y_test, y_pred_proba_cal)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    return {
        "X_test": X_test, "y_test": y_test,
        "y_pred_proba_cal": y_pred_proba_cal,
        "brier_raw": brier_raw, "brier_cal": brier_cal,
        "shap_values": shap_values, "model": model
    }


# ---------- LOAD EVERYTHING (cached, runs once) ----------
df_encoded = load_and_clean_data()
pipeline = train_pipeline(df_encoded)

X_test = pipeline["X_test"]
y_test = pipeline["y_test"]
y_pred_proba_cal = pipeline["y_pred_proba_cal"]

# ---------- UI ----------
st.title("Customer Churn Retention Dashboard")
st.caption("Calibrated churn probabilities driving a top-K retention budget decision")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Model Trust Check")
    st.metric("Brier Score (Raw Model)", f"{pipeline['brier_raw']:.4f}")
    st.metric("Brier Score (Calibrated)", f"{pipeline['brier_cal']:.4f}",
               delta=f"{pipeline['brier_cal'] - pipeline['brier_raw']:.4f}", delta_color="inverse")

    st.subheader("Campaign Settings")
    top_k = st.slider("Number of customers to target (Top-K by risk)", 50, 1000, 200, step=50)
    discount_monthly = st.slider("Monthly discount offered ($)", 1, 20, 5)
    retention_success_rate = st.slider("Assumed retention success rate", 0.05, 0.60, 0.30, step=0.05)

with col2:
    # ---------- ROI SIMULATION (recalculates live as sliders move) ----------
    results = X_test.copy()
    results['churn_probability'] = y_pred_proba_cal
    results['monthly_charges'] = X_test['MonthlyCharges'].values
    results = results.sort_values('churn_probability', ascending=False).reset_index(drop=True)

    discount_cost_per_customer = discount_monthly * 12
    targeted = results.head(top_k).copy()
    targeted['annual_value'] = targeted['monthly_charges'] * 12
    targeted['expected_value_saved'] = (
        targeted['churn_probability'] * retention_success_rate * targeted['annual_value']
    ) - discount_cost_per_customer

    total_cost = top_k * discount_cost_per_customer
    total_profit = targeted['expected_value_saved'].sum()
    roi_pct = (total_profit / total_cost) * 100 if total_cost > 0 else 0

    st.subheader("Simulated Campaign Outcome")
    m1, m2, m3 = st.columns(3)
    m1.metric("Campaign Cost", f"${total_cost:,.0f}")
    m2.metric("Expected Net Profit", f"${total_profit:,.0f}")
    m3.metric("ROI", f"{roi_pct:.1f}%")

# ---------- SHAP SUMMARY PLOT ----------
st.subheader("Churn Drivers (SHAP)")
fig, ax = plt.subplots()
shap.summary_plot(pipeline["shap_values"], X_test, show=False)
st.pyplot(fig)
