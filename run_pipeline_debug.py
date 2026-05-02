from src.preprocessing import load_and_clean, encode_features, scale_features
from src.train import train_models
from src.evaluate import evaluate_model
import joblib

print('=== DEBUG RUN PIPELINE ===')

path = 'data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv'
print('Loading', path)
df = load_and_clean(path)
print('Loaded df shape:', df.shape)

df = encode_features(df)
print('Encoded. Columns:', df.shape[1])

X, y, feature_names = scale_features(df)
print('Scaled X shape:', X.shape, 'y shape:', y.shape)

results, X_test, y_test = train_models(X, y)
print('Training complete. Models saved in models/')

try:
    best_model = joblib.load('models/xgboost.pkl')
    print('Loaded best model from models/xgboost.pkl')
    evaluate_model(best_model, X_test, y_test, feature_names)
except Exception as e:
    print('Could not load or evaluate model:', e)

print('=== DEBUG RUN COMPLETE ===')