
import pandas as pd
import numpy as np
import joblib
import os
import time

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    balanced_accuracy_score,
    roc_auc_score
)

# --------------------------------
# 1. LOAD DATASET
# --------------------------------

df = pd.read_csv("data/vibration_data.csv")

X = df[["vibration"]]

# Convert labels for evaluation
y = df["status"].map({
    "Normal": 1,
    "Abnormal": -1
})

print("\n========== DATASET INFORMATION ==========")

print("Total records:", len(df))
print("Normal records:", sum(y == 1))
print("Abnormal records:", sum(y == -1))

# --------------------------------
# 2. TRAIN TEST SPLIT
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT ==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining distribution:")
print(y_train.value_counts())

print("\nTesting distribution:")
print(y_test.value_counts())

# --------------------------------
# 3. CREATE MODEL
# --------------------------------

model = IsolationForest(
    n_estimators=100,
    contamination=0.17,
    random_state=42
)

# --------------------------------
# 4. TRAIN MODEL
# --------------------------------

start_time = time.time()

model.fit(X_train)

training_time = time.time() - start_time

print("\nModel training completed!")

# --------------------------------
# 5. PREDICTION
# --------------------------------

start_time = time.time()

y_pred = model.predict(X_test)

inference_time = time.time() - start_time

# --------------------------------
# 6. PERFORMANCE METRICS
# --------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, pos_label=-1, zero_division=0
)

recall = recall_score(
    y_test, y_pred, pos_label=-1, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, pos_label=-1, zero_division=0
)

balanced_acc = balanced_accuracy_score(y_test, y_pred)

# --------------------------------
# 7. CONFUSION MATRIX
# --------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[1, -1]
)

tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0

# --------------------------------
# 8. ROC AUC
# --------------------------------

# Higher anomaly score means more abnormal
anomaly_scores = -model.decision_function(X_test)

y_binary = (y_test == -1).astype(int)

roc_auc = roc_auc_score(y_binary, anomaly_scores)

# --------------------------------
# 9. DISPLAY RESULTS
# --------------------------------

print("\n========== CONFUSION MATRIX ==========")

print("                 Predicted")
print("              Normal  Abnormal")
print(f"Actual Normal   {tn:4d}    {fp:4d}")
print(f"Actual Abnormal {fn:4d}    {tp:4d}")

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_test,
    y_pred,
    labels=[1, -1],
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

print("\n========== PERFORMANCE METRICS ==========")

print(f"Accuracy:          {accuracy * 100:.2f}%")
print(f"Precision:         {precision * 100:.2f}%")
print(f"Recall:            {recall * 100:.2f}%")
print(f"F1 Score:          {f1 * 100:.2f}%")
print(f"Specificity:       {specificity * 100:.2f}%")
print(f"Balanced Accuracy: {balanced_acc * 100:.2f}%")
print(f"ROC-AUC:           {roc_auc:.4f}")

print("\n========== COMPUTATION TIME ==========")

print(f"Training Time: {training_time:.6f} seconds")
print(f"Prediction Time: {inference_time:.6f} seconds")
print(f"Average Inference Time: "
      f"{inference_time / len(X_test) * 1000:.4f} ms/reading")

# --------------------------------
# 10. SAVE MODEL AND RESULTS
# --------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

joblib.dump(model, "models/evaluated_model.pkl")

results = pd.DataFrame([{
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "Specificity": specificity,
    "Balanced_Accuracy": balanced_acc,
    "ROC_AUC": roc_auc,
    "Training_Time": training_time,
    "Prediction_Time": inference_time
}])

results.to_csv("results/evaluation_results.csv", index=False)

print("\nModel saved: models/evaluated_model.pkl")
print("Results saved: results/evaluation_results.csv")
print("\nEvaluation completed successfully!")
