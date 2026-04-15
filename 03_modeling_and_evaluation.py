import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve, PrecisionRecallDisplay
)

"""
03_modeling_and_evaluation.py: Model Training and Evaluation.
Phase: Modeling & Evaluation.

This script trains a baseline Logistic Regression and an advanced XGBoost model,
handling class imbalance through weighted penalties and evaluating performance 
using fraud-sensitive metrics (PR-AUC, Recall).
"""

# ------------------------------------------------------------------------------
# 1. Setup and Loading
# ------------------------------------------------------------------------------
DATA_DIR = "outputs/data/"
OUTPUT_DIR = "outputs/evaluation/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("--- Loading Processed Data ---")
X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).values.ravel()
y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).values.ravel()

# ------------------------------------------------------------------------------
# 2. Model 1: Logistic Regression (Baseline)
# ------------------------------------------------------------------------------
print("\n--- Training Model 1: Logistic Regression (Balanced) ---")
# class_weight='balanced' automatically adjusts weights inversely proportional 
# to class frequencies in the input data.
lr_model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr_model.fit(X_train, y_train)

# ------------------------------------------------------------------------------
# 3. Model 2: XGBoost (Advanced)
# ------------------------------------------------------------------------------
print("\n--- Training Model 2: XGBoost (Weighted) ---")
# scale_pos_weight is the ratio of number of negative class to the positive class.
# This helps the model pay more attention to the rare positive (fraud) cases.
num_negative = (y_train == 0).sum()
num_positive = (y_train == 1).sum()
scale_weight = num_negative / num_positive

xgb_model = XGBClassifier(
    scale_pos_weight=scale_weight,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)
xgb_model.fit(X_train, y_train)

# ------------------------------------------------------------------------------
# 4. Evaluation and Metrics
# ------------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    
    print(f"\nMetrics for {name}:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f} (Crucial for fraud detection)")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    print(f"  PR-AUC:    {pr_auc:.4f} (Average Precision)")
    
    return y_pred, y_proba

y_pred_lr, y_proba_lr = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
y_pred_xgb, y_proba_xgb = evaluate_model(xgb_model, X_test, y_test, "XGBoost")

# ------------------------------------------------------------------------------
# 5. Visualizations
# ------------------------------------------------------------------------------
print("\n--- Generating Visualizations ---")

# Side-by-Side Confusion Matrices
fig, ax = plt.subplots(1, 2, figsize=(16, 6))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred_lr, ax=ax[0], cmap='Blues', colorbar=False)
ax[0].set_title('Confusion Matrix: Logistic Regression')

ConfusionMatrixDisplay.from_predictions(y_test, y_pred_xgb, ax=ax[1], cmap='Greens', colorbar=False)
ax[1].set_title('Confusion Matrix: XGBoost')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"))
plt.close()

# Precision-Recall Curve (Overlayed)
plt.figure(figsize=(10, 7))
PrecisionRecallDisplay.from_predictions(y_test, y_proba_lr, name="Logistic Regression", ax=plt.gca(), color='blue')
PrecisionRecallDisplay.from_predictions(y_test, y_proba_xgb, name="XGBoost", ax=plt.gca(), color='green')
plt.title("Precision-Recall Curve Comparison")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.savefig(os.path.join(OUTPUT_DIR, "pr_curve_comparison.png"))
plt.close()

print(f"\nEvaluation plots saved to {OUTPUT_DIR}")
print("Modeling and Evaluation Complete.")
