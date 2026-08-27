import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              confusion_matrix, roc_curve, roc_auc_score, classification_report)

sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 150
df = pd.read_csv('../data/titanic_clean.csv')

features = ['pclass','sex','age','sibsp','parch','fare','embarked','family_size','is_alone']
X = pd.get_dummies(df[features], columns=['sex','embarked'], drop_first=True)
y = df['survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Model 1: Logistic Regression
logreg = LogisticRegression(max_iter=1000, random_state=42)
logreg.fit(X_train_s, y_train)
y_pred_lr = logreg.predict(X_test_s)
y_proba_lr = logreg.predict_proba(X_test_s)[:,1]

# Model 2: Decision Tree (for comparison / discussion of overfitting)
tree = DecisionTreeClassifier(max_depth=4, random_state=42)
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)
y_proba_tree = tree.predict_proba(X_test)[:,1]

def metrics(y_true, y_pred):
    return dict(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred),
        recall=recall_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred)
    )

m_lr = metrics(y_test, y_pred_lr)
m_tree = metrics(y_test, y_pred_tree)
print("Logistic Regression:", m_lr)
print("Decision Tree:", m_tree)

# Feature importance (logistic regression coefficients)
coefs = pd.Series(logreg.coef_[0], index=X.columns).sort_values()
print("\nLogReg coefficients:\n", coefs)

# ---- Visualization 1: Confusion matrix (best model = logistic regression) ----
cm = confusion_matrix(y_test, y_pred_lr)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted: Died','Predicted: Survived'],
            yticklabels=['Actual: Died','Actual: Survived'])
plt.title(f"Confusion Matrix — Logistic Regression (Accuracy={m_lr['accuracy']:.2%})")
plt.tight_layout()
plt.savefig('charts/w4_confusion_matrix.png')
plt.close()

# ---- Visualization 2: ROC curve, both models ----
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_proba_lr)
fpr_tr, tpr_tr, _ = roc_curve(y_test, y_proba_tree)
auc_lr = roc_auc_score(y_test, y_proba_lr)
auc_tr = roc_auc_score(y_test, y_proba_tree)

plt.figure(figsize=(7,6))
plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC={auc_lr:.3f})', color='#3d5a80')
plt.plot(fpr_tr, tpr_tr, label=f'Decision Tree (AUC={auc_tr:.3f})', color='#e07a5f')
plt.plot([0,1],[0,1], linestyle='--', color='gray', label='Random guess')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('ROC Curve — Model Comparison')
plt.legend()
plt.tight_layout()
plt.savefig('charts/w4_roc_curve.png')
plt.close()

import json
summary = {
    'logistic_regression': {**m_lr, 'auc': float(auc_lr)},
    'decision_tree': {**m_tree, 'auc': float(auc_tr)},
    'top_coefficients': coefs.to_dict(),
    'train_size': len(X_train), 'test_size': len(X_test)
}
with open('week4_results.json','w') as f:
    json.dump(summary, f, indent=2, default=float)
print("\nWeek 4 charts + results saved.")
