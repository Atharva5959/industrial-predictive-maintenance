
import os
import time
import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    balanced_accuracy_score
)

DATASET_PATH = "data/cwru_features.csv"
MODEL_PATH = "models/cwru_anomaly_model.pkl"
RESULT_PATH = "results/cwru_evaluation.csv"

FEATURES = [
    "rms",
    "std",
    "variance",
    "peak",
    "peak_to_peak",
    "crest_factor"
]

print("Loading dataset...")
df = pd.read_csv(DATASET_PATH)

# Split recordings independently within each class
train_parts = []
test_parts = []

for label in ["Normal", "Faulty"]:
    class_df = df[df["status"] == label]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(
            class_df,
            groups=class_df["source_file"]
        )
    )

    train_parts.append(class_df.iloc[train_idx])
    test_parts.append(class_df.iloc[test_idx])

train_df = pd.concat(train_parts)
test_df = pd.concat(test_parts)

# Verify recording separation
assert set(train_df["source_file"]).isdisjoint(
    set(test_df["source_file"])
)

X_train = train_df[FEATURES]
X_test = test_df[FEATURES]

y_test = test_df["status"].map({
    "Normal": 1,
    "Faulty": -1
})

normal_train = X_train[
    train_df["status"] == "Normal"
]

print("\nTraining distribution:")
print(train_df["status"].value_counts())

print("\nTesting distribution:")
print(test_df["status"].value_counts())

print("\nTraining recordings:",
      train_df["source_file"].nunique())

print("Testing recordings:",
      test_df["source_file"].nunique())

# Train Isolation Forest on healthy data only
model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Isolation Forest...")

start = time.time()
model.fit(normal_train)
training_time = time.time() - start

print("Training completed in:",
      round(training_time, 4), "seconds")

# Predict test data
start = time.time()
predictions = model.predict(X_test)
inference_time = time.time() - start

# Evaluation
accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions,
    pos_label=-1,
    zero_division=0
)

recall = recall_score(
    y_test, predictions,
    pos_label=-1,
    zero_division=0
)

f1 = f1_score(
    y_test, predictions,
    pos_label=-1,
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_test, predictions
)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[1, -1]
)

print("\n========== EVALUATION RESULTS ==========")
print(f"Accuracy:          {accuracy:.4f}")
print(f"Precision:         {precision:.4f}")
print(f"Recall:            {recall:.4f}")
print(f"F1 Score:          {f1:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")

print("\nConfusion Matrix")
print("Rows: Actual [Normal, Faulty]")
print("Columns: Predicted [Normal, Faulty]")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[1, -1],
    target_names=["Normal", "Faulty"],
    zero_division=0
))

print("\nTraining time:", round(training_time, 4), "seconds")
print("Inference time:", round(inference_time, 4), "seconds")
print(
    "Average per window:",
    round(inference_time / len(X_test) * 1000, 4),
    "ms"
)

# Save artifacts
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

joblib.dump(model, MODEL_PATH)

results = pd.DataFrame([{
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "balanced_accuracy": balanced_acc,
    "training_time_seconds": training_time,
    "inference_time_seconds": inference_time,
    "test_windows": len(X_test)
}])

results.to_csv(RESULT_PATH, index=False)

print("\nModel saved:", MODEL_PATH)
print("Results saved:", RESULT_PATH)

