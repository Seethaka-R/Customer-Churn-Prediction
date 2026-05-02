# 📊 Customer Churn Prediction Model

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-FF6600?style=for-the-badge&logo=xgboost&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4.0-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.913-brightgreen?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge)

> An end-to-end ML pipeline that predicts telecom customer churn using XGBoost, SHAP explainability, and an interactive Streamlit dashboard.

[🚀 Quick Start](#-quick-start) • [📂 Structure](#-project-structure) • [📈 Results](#-model-performance) • [💡 Findings](#-key-findings) • [🖥️ Dashboard](#-streamlit-dashboard)

</div>

---

## 🎯 Problem Statement

Acquiring a new customer costs **5–7× more** than retaining one. With a 26% monthly churn rate, telecom companies lose millions in recurring revenue. This project predicts which customers will cancel within 30 days so retention teams can intervene before it's too late.

---

## 🗂️ Project Overview

```
Raw Data → Preprocessing → Feature Engineering → Model Training
         → Evaluation → SHAP Explainability → Streamlit Dashboard
```

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Class Imbalance | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Version Control | Git, GitHub |

---

## 📂 Project Structure

```
Customer-Churn-Prediction/
│
├── 📁 data/
│   ├── raw/                        ← original CSV (not committed to Git)
│   └── processed/                  ← cleaned, encoded dataset
│
├── 📁 notebooks/
│   ├── 01_EDA.ipynb                ← exploratory data analysis & visualizations
│   ├── 02_Preprocessing.ipynb      ← cleaning, encoding, scaling
│   ├── 03_Model_Training.ipynb     ← training all 3 models with SMOTE
│   └── 04_Evaluation_SHAP.ipynb    ← metrics, ROC curve, SHAP plots
│
├── 📁 src/
│   ├── data_loader.py              ← load raw CSV
│   ├── preprocessing.py            ← clean, encode, scale data
│   ├── feature_engineering.py      ← derived features
│   ├── train.py                    ← model training + cross-validation
│   ├── evaluate.py                 ← metrics + chart generation
│   └── predict.py                  ← predict for new customer input
│
├── 📁 models/
│   ├── xgboost_model.pkl           ← best model (saved with joblib)
│   ├── random_forest.pkl
│   └── scaler.pkl                  ← fitted StandardScaler
│
├── 📁 outputs/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   └── shap_summary.png
│
├── 📁 app/
│   └── streamlit_app.py            ← interactive web dashboard
│
├── main.py                         ← runs full pipeline end-to-end
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📦 Dataset

**Source:** [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
**Size:** 7,043 rows × 21 columns

```bash
# Download via Kaggle CLI
kaggle datasets download -d blastchar/telco-customer-churn
unzip telco-customer-churn.zip -d data/raw/
```

**Key features:** `tenure`, `Contract`, `MonthlyCharges`, `TotalCharges`, `InternetService`, `TechSupport`, `PaymentMethod`, `SeniorCitizen` → **Target:** `Churn` (Yes/No)

**Class distribution:** No Churn = 73.5% · Churn = 26.5% ← imbalanced, handled with SMOTE

---

## 📐 Methodology

1. **Preprocessing** — fix TotalCharges blank strings, drop nulls, encode target (Yes→1, No→0)
2. **Feature Engineering** — add `ChargesPerMonth`, `TenureGroup`, `HasMultipleServices`
3. **Encoding** — binary columns via Label Encoding, multi-class via One-Hot Encoding
4. **SMOTE** — oversample minority class on training set only to balance 50/50
5. **Training** — Logistic Regression, Random Forest, XGBoost with 5-fold cross-validation
6. **Evaluation** — Confusion Matrix, ROC-AUC, Classification Report, SHAP plots

---

## 📈 Model Performance

| Model | CV ROC-AUC | Precision (Churn) | Recall (Churn) | F1 (Churn) |
|-------|-----------|------------------|---------------|-----------|
| Logistic Regression | 0.848 | 0.71 | 0.56 | 0.62 |
| Random Forest | 0.890 | 0.74 | 0.59 | 0.65 |
| **XGBoost ✅** | **0.913** | **0.75** | **0.61** | **0.67** |

**XGBoost selected as final model** — best AUC, handles feature interactions well, supports SHAP natively.

> **Note:** Recall matters more than precision here. A missed churner costs more than an unnecessary retention offer. Threshold can be lowered from 0.5 → 0.4 to boost recall depending on campaign costs.

---

## 💡 Key Findings

| Driver | Finding |
|--------|---------|
| Contract type | Month-to-month → 42.7% churn vs Two-year → 2.8% churn |
| Tenure | First 6 months = highest risk (~50% churn rate) |
| Internet service | Fiber optic users churn at 41.9% vs DSL at 19% |
| Monthly charges | Customers paying >$85/month churn significantly more |
| Tech support | Having support reduces churn from 41.6% → 15.2% |

**Top SHAP features:** `tenure` · `Contract` · `MonthlyCharges` · `InternetService` · `TechSupport`

---

## 🖥️ Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
# Opens at: http://localhost:8501
```

Features: real-time churn probability · risk level indicator · SHAP waterfall chart per customer · batch scoring table · EDA charts tab

---

## 🚀 Quick Start

```bash
# 1. Clone repo
git clone https://github.com/YOUR_USERNAME/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction

# 2. Setup virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add dataset to data/raw/ (see Dataset section above)

# 5. Run pipeline
python main.py

# 6. Launch dashboard
streamlit run app/streamlit_app.py
```

---

## 📊 Output Files

| File | Description |
|------|-------------|
| `confusion_matrix.png` | TP / FP / TN / FN breakdown |
| `roc_curve.png` | ROC-AUC curve comparing all 3 models |
| `feature_importance.png` | Top 15 features by XGBoost gain |
| `shap_summary.png` | SHAP beeswarm — direction and magnitude of each feature |


![confusion matrix](outputs/confusion_matrix.png)
![Roc_ccurve](outputs/roc_curve.png)
![Feature importance](outputs/feature_importance.png)
![](outputs/customerweb1.png)
![](outputs/web2.png)


---

## 🔭 Future Improvements

- Survival analysis to predict *when* a customer will churn, not just *if*
- FastAPI endpoint for CRM integration
- MLflow experiment tracking and model versioning
- Docker + cloud deployment (AWS/GCP)
- Automated weekly retraining with Airflow

---

## 👤 Author

**Seethaka Rakshitha**
🔗 [LinkedIn](https://linkedin.com/in/yourprofile) · 📧 seethakarakshitha901@example.com · 🐙 [GitHub](https://github.com/Seethaka-R)

---

## 🙏 Acknowledgements

- [IBM Telco Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — Kaggle
- [SHAP](https://github.com/slundberg/shap) — Lundberg & Lee, 2017
- [XGBoost](https://xgboost.readthedocs.io/) — Chen & Guestrin, 2016

---

<div align="center">⭐ Star this repo if it helped you! ⭐</div>
