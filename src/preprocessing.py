import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler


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

CATEGORY_MAPPINGS = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "MultipleLines": {"No phone service": 0, "No": 1, "Yes": 2},
    "InternetService": {"DSL": 0, "Fiber optic": 1, "No": 2},
    "OnlineSecurity": {"No internet service": 0, "No": 1, "Yes": 2},
    "OnlineBackup": {"No internet service": 0, "No": 1, "Yes": 2},
    "DeviceProtection": {"No internet service": 0, "No": 1, "Yes": 2},
    "TechSupport": {"No internet service": 0, "No": 1, "Yes": 2},
    "StreamingTV": {"No internet service": 0, "No": 1, "Yes": 2},
    "StreamingMovies": {"No internet service": 0, "No": 1, "Yes": 2},
    "Contract": {"Month-to-month": 0, "One year": 1, "Two year": 2},
    "PaperlessBilling": {"No": 0, "Yes": 1},
    "PaymentMethod": {
        "Electronic check": 0,
        "Mailed check": 1,
        "Bank transfer (automatic)": 2,
        "Credit card (automatic)": 3,
    },
}


def load_and_clean(path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    return df


def encode_features(df):
    encoded = df.copy()
    encoded = encoded.drop(columns=["customerID"], errors="ignore")

    for column, mapping in CATEGORY_MAPPINGS.items():
        encoded[column] = encoded[column].map(mapping)

    encoded["Churn"] = encoded["Churn"].map({"No": 0, "Yes": 1})
    encoded = encoded.dropna(subset=FEATURE_COLUMNS + ["Churn"])

    return encoded


def scale_features(df):
    X = df[FEATURE_COLUMNS]
    y = df["Churn"].astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(FEATURE_COLUMNS, "models/feature_names.pkl")

    return X_scaled, y, FEATURE_COLUMNS
