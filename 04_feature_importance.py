import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance

"""
04_feature_importance.py: Comparative Model Interpretability.
Phase: Post-Modeling Analysis.

This script compares feature importance between XGBoost and the Neural Network
using Permutation Importance, providing a model-agnostic way to see if both 
architectures rely on the same features.
"""

# ------------------------------------------------------------------------------
# 1. Setup and Data Loading
# ------------------------------------------------------------------------------
DATA_DIR = "outputs/data/"
OUTPUT_DIR = "outputs/evaluation/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("--- Loading Data ---")
X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).values.ravel()
# Using a small subsample of the test set for permutation importance (for speed)
X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).values.ravel()

# Subsample for faster permutation calculation
sub_size = 5000
X_sub = X_test.iloc[:sub_size]
y_sub = y_test[:sub_size]

# ------------------------------------------------------------------------------
# 2. Retrain Models
# ------------------------------------------------------------------------------
print("\n--- Training Models for Interpretability Comparison ---")

# XGBoost
num_neg = (y_train == 0).sum()
num_pos = (y_train == 1).sum()
xgb = XGBClassifier(scale_pos_weight=num_neg/num_pos, eval_metric='logloss', random_state=42)
xgb.fit(X_train, y_train)

# MLP
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42)
mlp.fit(X_train, y_train)

# ------------------------------------------------------------------------------
# 3. Calculate Permutation Importance (Model-Agnostic)
# ------------------------------------------------------------------------------
print("\n--- Calculating Permutation Importance (This may take a moment) ---")

def get_top_features(model, X, y, name):
    print(f"Calculating for {name}...")
    result = permutation_importance(model, X, y, n_repeats=5, random_state=42, n_jobs=-1)
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': result.importances_mean,
        'Model': name
    }).sort_values(by='Importance', ascending=False)
    return importance_df

xgb_imp = get_top_features(xgb, X_sub, y_sub, "XGBoost")
mlp_imp = get_top_features(mlp, X_sub, y_sub, "Neural Network")

# ------------------------------------------------------------------------------
# 4. Comparative Visualization
# ------------------------------------------------------------------------------
print("\n--- Generating Comparative Feature Importance Plot ---")

combined_imp = pd.concat([xgb_imp.head(10), mlp_imp.head(10)])

plt.figure(figsize=(14, 10))
sns.barplot(x='Importance', y='Feature', hue='Model', data=combined_imp, palette='magma')
plt.title('Top 10 Feature Importance Comparison: XGBoost vs. Neural Network')
plt.xlabel('Importance (Permutation Mean Drop in Accuracy/Score)')
plt.ylabel('Feature Name')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"))
plt.close()

print(f"\nComparative feature importance plot saved to {OUTPUT_DIR}")
print("Interpretability Comparison Complete.")
