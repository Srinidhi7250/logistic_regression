# ==========================================
# HEART DISEASE PREDICTION - TRAIN MODEL
# Logistic Regression
# ==========================================

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv("data/heart.csv")

print("Dataset loaded successfully!")
print(f"Dataset Shape: {df.shape}")

# ==========================================
# DATA VALIDATION
# ==========================================

print("\nChecking missing values...")

missing_values = df.isnull().sum()

if missing_values.sum() == 0:
    print("No missing values found.")
else:
    print("Missing values detected:")
    print(missing_values)

# ==========================================
# FEATURES & TARGET
# ==========================================

print("\nPreparing features and target...")

X = df.drop("target", axis=1)
y = df["target"]

print("Features selected successfully.")

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training Samples: {len(X_train)}")
print(f"Testing Samples: {len(X_test)}")

# ==========================================
# MODEL CREATION
# ==========================================

print("\nCreating Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    solver="liblinear"
)

# ==========================================
# MODEL TRAINING
# ==========================================

print("Training model...")

model.fit(X_train, y_train)

print("Model training completed!")

# ==========================================
# MODEL EVALUATION
# ==========================================

print("\nEvaluating model...")

train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

train_accuracy = accuracy_score(
    y_train,
    train_predictions
)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print("\n========== MODEL PERFORMANCE ==========")

print(f"Training Accuracy : {train_accuracy:.2f}")
print(f"Testing Accuracy  : {test_accuracy:.2f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions
    )
)

# ==========================================
# SAVE MODEL
# ==========================================

print("\nSaving model...")

os.makedirs("models", exist_ok=True)

model_path = "models/logistic_model.pkl"

joblib.dump(model, model_path)

print(f"Model saved successfully at:\n{model_path}")

print("\nProject training completed successfully!")