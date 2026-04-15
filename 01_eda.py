import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

"""
01_eda.py: Exploratory Data Analysis for Credit Card Fraud Detection.
Phase: Data Understanding & Exploration.

This script analyzes the class imbalance, feature distributions, and 
correlations to inform preprocessing and model selection.
"""

# ------------------------------------------------------------------------------
# 1. Setup and Loading
# ------------------------------------------------------------------------------
OUTPUT_DIR = "outputs/eda/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_PATH = "creditcard.csv"

# Note: The Kaggle dataset contains transactions by European cardholders in Sept 2013.
# Features V1-V28 are PCA transformations; 'Time' and 'Amount' are original.
# 'Class' is the target (1 for fraud, 0 for valid).

try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"Error: '{DATA_PATH}' not found. Please ensure the dataset is in the current directory.")
    # For the sake of this script completion, we'll exit if data is missing
    exit(1)

# ------------------------------------------------------------------------------
# 2. Basic Dataset Statistics
# ------------------------------------------------------------------------------
print("--- Dataset Overview ---")
print(f"Total Samples: {df.shape[0]}")
print(f"Total Features: {df.shape[1] - 1} (excluding target)")
print(f"Target Variable: 'Class' (0 = Valid, 1 = Fraud)")

# Missing values check
missing_values = df.isnull().sum().sum()
print(f"Missing Values: {missing_values}")

# Identify Numerical vs. Categorical
# Most features in this dataset are numerical (float64) due to PCA.
num_features = df.select_dtypes(include=[np.number]).columns.tolist()
cat_features = df.select_dtypes(exclude=[np.number]).columns.tolist()
print(f"Numerical Features: {len(num_features)} (including Class)")
print(f"Categorical Features: {len(cat_features)}")

# ------------------------------------------------------------------------------
# 3. Class Distribution Analysis
# ------------------------------------------------------------------------------
print("\n--- Class Distribution ---")
class_counts = df['Class'].value_counts()
class_percentages = df['Class'].value_counts(normalize=True) * 100

for label, count in class_counts.items():
    status = "Fraud" if label == 1 else "Valid"
    print(f"{status} ({label}): {count} ({class_percentages[label]:.4f}%)")

print("\nObservation: Extreme class imbalance detected.")
print("Note: Accuracy is a misleading metric here. A model predicting all 0s would achieve ~99.8% accuracy.")

# Visualization: Class Imbalance
plt.figure(figsize=(8, 6))
sns.countplot(x='Class', data=df, palette='viridis')
plt.title('Class Distribution (0: Valid, 1: Fraud)')
plt.yscale('log') # Log scale for visibility of minority class
plt.ylabel('Count (Log Scale)')
plt.savefig(os.path.join(OUTPUT_DIR, 'class_imbalance.png'))
plt.close()

# ------------------------------------------------------------------------------
# 4. Feature Distribution Analysis (Time & Amount)
# ------------------------------------------------------------------------------
print("\n--- Feature Distributions ---")

# Time Distribution
plt.figure(figsize=(12, 6))
sns.histplot(data=df, x='Time', hue='Class', element='step', palette='coolwarm', kde=True)
plt.title('Distribution of Transaction Time (by Class)')
plt.xlabel('Time (Seconds from first transaction)')
plt.savefig(os.path.join(OUTPUT_DIR, 'time_distribution.png'))
plt.close()

# Amount Distribution (using log scale for visibility)
plt.figure(figsize=(12, 6))
df['Log_Amount'] = np.log1p(df['Amount']) # log1p(x) = log(1+x)
sns.histplot(data=df, x='Log_Amount', hue='Class', element='step', palette='coolwarm', kde=True)
plt.title('Distribution of Log-Transformed Amount (by Class)')
plt.xlabel('Log(Amount + 1)')
plt.savefig(os.path.join(OUTPUT_DIR, 'amount_distribution.png'))
plt.close()

# ------------------------------------------------------------------------------
# 5. Correlation Analysis
# ------------------------------------------------------------------------------
print("\n--- Correlation Heatmap ---")

# For large datasets, a subsample or a faster correlation method is preferred.
# Here we calculate correlation on the full set as features are limited (~30).
plt.figure(figsize=(16, 12))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, cmap='coolwarm', annot=False, fmt='.2f', linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_heatmap.png'))
plt.close()

print(f"\nAll visualizations saved to {OUTPUT_DIR}")
print("EDA Complete.")
