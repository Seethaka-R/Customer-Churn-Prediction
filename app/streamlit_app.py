import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Churn Predictor", page_icon="📊", layout="wide")

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

PAYMENT_METHODS = {
    0: "Electronic check",
    1: "Mailed check",
    2: "Bank transfer (automatic)",
    3: "Credit card (automatic)",
}


@st.cache_resource
def load_artifacts():
    model = joblib.load("models/xgboost.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler


model, scaler = load_artifacts()

st.title("Customer Churn Prediction Dashboard")
st.markdown("Predict whether a customer will churn using the trained XGBoost model.")

col1, col2, col3 = st.columns(3)
with col1:
    gender = st.selectbox("Gender", [0, 1], format_func=lambda x: ["Female", "Male"][x])
    senior_citizen = st.selectbox(
        "Senior Citizen", [0, 1], format_func=lambda x: ["No", "Yes"][x]
    )
    partner = st.selectbox("Partner", [0, 1], format_func=lambda x: ["No", "Yes"][x])
    dependents = st.selectbox(
        "Dependents", [0, 1], format_func=lambda x: ["No", "Yes"][x]
    )
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 120.0, 60.0)
with col2:
    phone_service = st.selectbox(
        "Phone Service", [0, 1], format_func=lambda x: ["No", "Yes"][x]
    )
    multiple_lines = st.selectbox(
        "Multiple Lines",
        [0, 1, 2],
        format_func=lambda x: ["No phone service", "No", "Yes"][x],
    )
    internet_service = st.selectbox(
        "Internet Service",
        [0, 1, 2],
        format_func=lambda x: ["DSL", "Fiber optic", "No"][x],
    )
    online_security = st.selectbox(
        "Online Security",
        [0, 1, 2],
        format_func=lambda x: ["No internet service", "No", "Yes"][x],
    )
    online_backup = st.selectbox(
        "Online Backup",
        [0, 1, 2],
        format_func=lambda x: ["No internet service", "No", "Yes"][x],
    )
    device_protection = st.selectbox(
        "Device Protection",
        [0, 1, 2],
        format_func=lambda x: ["No internet service", "No", "Yes"][x],
    )
with col3:
    tech_support = st.selectbox(
        "Tech Support",
        [0, 1, 2],
        format_func=lambda x: ["No internet service", "No", "Yes"][x],
    )
    streaming_tv = st.selectbox(
        "Streaming TV",
        [0, 1, 2],
        format_func=lambda x: ["No internet service", "No", "Yes"][x],
    )
    streaming_movies = st.selectbox(
        "Streaming Movies",
        [0, 1, 2],
        format_func=lambda x: ["No internet service", "No", "Yes"][x],
    )
    contract = st.selectbox(
        "Contract",
        [0, 1, 2],
        format_func=lambda x: ["Month-to-month", "One year", "Two year"][x],
    )
    paperless_billing = st.selectbox(
        "Paperless Billing", [0, 1], format_func=lambda x: ["No", "Yes"][x]
    )
    payment_method = st.selectbox(
        "Payment Method", [0, 1, 2, 3], format_func=lambda x: PAYMENT_METHODS[x]
    )

total_charges = monthly_charges * tenure

if st.button("Predict Churn", type="primary"):
    feature_values = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    features = pd.DataFrame([feature_values], columns=FEATURE_COLUMNS)
    scaled = scaler.transform(features)
    prob = model.predict_proba(scaled)[0][1]
    pred = int(prob > 0.5)

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        if pred == 1:
            st.error(f"High Churn Risk: {prob:.1%} probability")
        else:
            st.success(f"Low Churn Risk: {prob:.1%} probability")
        st.metric("Churn Probability", f"{prob:.1%}")
        st.metric("Prediction", "Will Churn" if pred else "Will Stay")

    with col_r2:
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.barh(["Churn Risk"], [prob], color="#E24B4A" if prob > 0.5 else "#1D9E75")
        ax.set_xlim(0, 1)
        ax.axvline(0.5, color="gray", linestyle="--", lw=0.5)
        ax.set_xlabel("Probability")
        st.pyplot(fig, use_container_width=True)
