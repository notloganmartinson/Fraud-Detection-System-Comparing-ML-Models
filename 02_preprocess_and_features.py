import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

"""
02_preprocess_and_features.py: Feature Engineering and Data Preprocessing.
Phase: Data Preparation.

This script transforms raw data into model-ready features, handles outliers 
in the 'Amount' column, and performs a stratified split to maintain the 
rare fraud class ratio.
"""

# ------------------------------------------------------------------------------
# 1. Setup and Loading
# ------------------------------------------------------------------------------
DATA_PATH = "creditcard.csv"
OUTPUT_DIR = "outputs/data/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"Error: '{DATA_PATH}' not found. Please run the data download first.")
    exit(1)

# ------------------------------------------------------------------------------
# 2. Feature Engineering
# ------------------------------------------------------------------------------
print("--- Feature Engineering ---")

# Convert Time (seconds) to Hour of Day (0-23)
# 86400 seconds in a day, 3600 seconds in an hour
df['Hour_of_Day'] = (df['Time'] % 86400) / 3600

print(f"Created 'Hour_of_Day' feature from 'Time'.")

# ------------------------------------------------------------------------------
# 3. Scaling and Transformation
# ------------------------------------------------------------------------------
print("\n--- Scaling Features ---")

# RobustScaler is less sensitive to outliers (like extreme transaction amounts)
# than StandardScaler or MinMaxScaler.
rob_scaler = RobustScaler()

# Scale 'Amount' and the new 'Hour_of_Day'
df['Scaled_Amount'] = rob_scaler.fit_transform(df['Amount'].values.reshape(-1,1))
df['Scaled_Hour'] = rob_scaler.fit_transform(df['Hour_of_Day'].values.reshape(-1,1))

# Drop original 'Time' and 'Amount' (and temporary 'Hour_of_Day') to avoid redundancy
df.drop(['Time', 'Amount', 'Hour_of_Day'], axis=1, inplace=True)

print("Applied RobustScaler to 'Amount' and 'Hour_of_Day'.")

# ------------------------------------------------------------------------------
# 4. Data Splitting (Stratified)
# ------------------------------------------------------------------------------
print("\n--- Data Splitting ---")

X = df.drop('Class', axis=1)
y = df['Class']

# Stratify=y is CRITICAL for imbalanced datasets to ensure both sets 
# have the same percentage of fraud samples.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------------------------------------------------------
# 5. Export and Summary
# ------------------------------------------------------------------------------
print("\n--- Exporting Processed Data ---")

X_train.to_csv(os.path.join(OUTPUT_DIR, "X_train.csv"), index=False)
X_test.to_csv(os.path.join(OUTPUT_DIR, "X_test.csv"), index=False)
y_train.to_csv(os.path.join(OUTPUT_DIR, "y_train.csv"), index=False)
y_test.to_csv(os.path.join(OUTPUT_DIR, "y_test.csv"), index=False)

print(f"Files saved to {OUTPUT_DIR}")

# Summary Statistics
train_fraud_ratio = (y_train.value_counts(normalize=True)[1] * 100)
test_fraud_ratio = (y_test.value_counts(normalize=True)[1] * 100)

print("\n--- Final Summary ---")
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape:  {X_test.shape}")
print(f"Fraud Ratio (Train): {train_fraud_ratio:.4f}%")
print(f"Fraud Ratio (Test):  {test_fraud_ratio:.4f}%")
print("Preprocessing Complete.")
