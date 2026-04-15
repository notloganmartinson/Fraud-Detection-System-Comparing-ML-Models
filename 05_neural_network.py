import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score,
    ConfusionMatrixDisplay, PrecisionRecallDisplay
)

"""
05_neural_network.py: Triple Model Comparison & Final Evaluation.
Phase: Final Evaluation & Visualization.

This script trains all three models (LR, XGB, MLP) and generates 
consolidated visualizations to compare their performance in a single view.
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
# 2. Train All Models
# ------------------------------------------------------------------------------
print("\n--- Training All Models for Final Comparison ---")

# Model 1: Logistic Regression
lr_model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr_model.fit(X_train, y_train)

# Model 2: XGBoost
num_negative = (y_train == 0).sum()
num_positive = (y_train == 1).sum()
scale_weight = num_negative / num_positive
xgb_model = XGBClassifier(scale_pos_weight=scale_weight, eval_metric='logloss', random_state=42)
xgb_model.fit(X_train, y_train)

# Model 3: MLP (Neural Network)
mlp_model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42)
mlp_model.fit(X_train, y_train)

# ------------------------------------------------------------------------------
# 3. Evaluation & Metrics
# ------------------------------------------------------------------------------
models = {
    "Logistic Regression": lr_model,
    "XGBoost": xgb_model,
    "Neural Network (MLP)": mlp_model
}

results = []

for name, model in models.items():
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        "Model": name,
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "PR-AUC": average_precision_score(y_test, y_proba),
        "y_pred": y_pred,
        "y_proba": y_proba
    }
    results.append(metrics)

# Print Summary Table
print("\n" + "="*85)
print(f"{'Model':<25} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'PR-AUC':<10}")
print("-" * 85)
for res in results:
    print(f"{res['Model']:<25} | {res['Precision']:<10.4f} | {res['Recall']:<10.4f} | {res['F1-Score']:<10.4f} | {res['PR-AUC']:<10.4f}")
print("="*85)

# ------------------------------------------------------------------------------
# 4. Triple Comparison Visualizations
# ------------------------------------------------------------------------------
print("\n--- Generating Triple Comparison Visualizations ---")

# 1. Triple Confusion Matrices
fig, ax = plt.subplots(1, 3, figsize=(20, 6))
colors = ['Blues', 'Greens', 'Purples']

for i, res in enumerate(results):
    ConfusionMatrixDisplay.from_predictions(y_test, res['y_pred'], ax=ax[i], cmap=colors[i], colorbar=False)
    ax[i].set_title(f'CM: {res["Model"]}')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"))
plt.close()

# 2. Combined Precision-Recall Curve
plt.figure(figsize=(12, 8))
line_colors = ['blue', 'green', 'purple']

for i, res in enumerate(results):
    PrecisionRecallDisplay.from_predictions(
        y_test, res['y_proba'], name=res['Model'], ax=plt.gca(), color=line_colors[i]
    )

plt.title("Precision-Recall Curve: Triple Model Comparison")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.savefig(os.path.join(OUTPUT_DIR, "pr_curve_comparison.png"))
plt.close()

print(f"\nConsolidated plots saved to {OUTPUT_DIR}")
print("Final Evaluation Complete.")
