from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model(model, X_test, y_test, feature_names):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    print("Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=['No Churn', 'Churn']))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Churn','Churn'],
                yticklabels=['No Churn','Churn'])
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('outputs/confusion_matrix.png', dpi=150)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6,4))
    plt.plot(fpr, tpr, label=f'AUC={roc_auc_score(y_test,y_prob):.3f}')
    plt.plot([0,1],[0,1],'--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(); plt.tight_layout()
    plt.savefig('outputs/roc_curve.png', dpi=150)
    plt.close()

    importances = getattr(model, "feature_importances_", None)
    if importances is not None:
        order = importances.argsort()[-12:]
        plt.figure(figsize=(7, 5))
        plt.barh([feature_names[i] for i in order], importances[order])
        plt.xlabel("Importance")
        plt.title("Top Feature Importances")
        plt.tight_layout()
        plt.savefig('outputs/feature_importance.png', dpi=150, bbox_inches='tight')
        plt.close()

    plt.close()
    print("Outputs saved to outputs/ folder")
