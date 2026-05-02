from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from imblearn.over_sampling import SMOTE
import joblib, numpy as np

def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # SMOTE to handle class imbalance
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)

    models = {
        'logistic': LogisticRegression(max_iter=1000, random_state=42),
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'xgboost': XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            eval_metric='logloss', random_state=42)
    }
    results = {}
    for name, model in models.items():
        model.fit(X_res, y_res)
        cv_score = cross_val_score(
            model, X_res, y_res, cv=5, scoring='roc_auc').mean()
        results[name] = {'model': model, 'cv_auc': cv_score}
        joblib.dump(model, f'models/{name}.pkl')
        print(f"{name}: CV AUC = {cv_score:.4f}")

    best = max(results, key=lambda k: results[k]['cv_auc'])
    print(f"\nBest model: {best}")
    return results, X_test, y_test
