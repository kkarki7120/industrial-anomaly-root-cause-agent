# Databricks notebook source

import sklearn
import mlflow
import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

print("scikit-learn:", sklearn.__version__)
print("MLflow:", mlflow.__version__)
print("Environment ready!")


# COMMAND ----------


# Cell 2: Load prepared datasets

TRAIN_TABLE = "workspace.gold.machine_ml_train"
TEST_TABLE = "workspace.gold.machine_ml_test"

NUMERIC_FEATURES = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temperature_delta_k",
    "mechanical_power_w",
    "thermal_load_ratio"
]

TARGET_COLUMN = "machine_failure"

# Load Delta tables
train_spark = spark.table(TRAIN_TABLE)
test_spark = spark.table(TEST_TABLE)

# Convert to Pandas for scikit-learn
train_pdf = train_spark.select(
    *NUMERIC_FEATURES, TARGET_COLUMN
).toPandas()

test_pdf = test_spark.select(
    *NUMERIC_FEATURES, TARGET_COLUMN
).toPandas()

# Train Isolation Forest only on normal training records
normal_train_pdf = train_pdf[
    train_pdf[TARGET_COLUMN] == 0
].copy()

# Separate features and actual test labels
X_train_normal = normal_train_pdf[NUMERIC_FEATURES]
X_test = test_pdf[NUMERIC_FEATURES]
y_test = test_pdf[TARGET_COLUMN].astype(int)

print("Training records (all):", len(train_pdf))
print("Normal training records:", len(X_train_normal))
print("Testing records:", len(X_test))

print("\nMissing values in training features:")
print(X_train_normal.isnull().sum())

print("\nMissing values in testing features:")
print(X_test.isnull().sum())

print("\nTest label distribution:")
print(y_test.value_counts().sort_index())


# COMMAND ----------


# Cell 3: Train Isolation Forest

RANDOM_SEED = 42

iso_model = IsolationForest(
    n_estimators=300,
    max_samples="auto",
    contamination="auto",
    random_state=RANDOM_SEED,
    n_jobs=-1
)

# Fit using normal training data only
iso_model.fit(X_train_normal)

# Calculate anomaly scores on normal training data
# Higher score = more anomalous
train_anomaly_scores = -iso_model.score_samples(
    X_train_normal
)

# Establish threshold using training data only
ANOMALY_PERCENTILE = 99

anomaly_threshold = np.percentile(
    train_anomaly_scores,
    ANOMALY_PERCENTILE
)

print("Isolation Forest training completed!")
print("Number of trees:", iso_model.n_estimators)
print("Training records:", len(X_train_normal))
print("Anomaly percentile:", ANOMALY_PERCENTILE)
print("Anomaly threshold:", anomaly_threshold)
print("Training anomaly score range:",
      train_anomaly_scores.min(),
      "to",
      train_anomaly_scores.max())


# COMMAND ----------


# Cell 4: Predict anomalies on test data

# Higher score means more anomalous
test_anomaly_scores = -iso_model.score_samples(X_test)

# Apply threshold learned from training data
y_pred = (
    test_anomaly_scores > anomaly_threshold
).astype(int)

# Create prediction results
results_pdf = test_pdf.copy()

results_pdf["anomaly_score"] = test_anomaly_scores
results_pdf["predicted_anomaly"] = y_pred

# Display prediction distribution
print("Prediction distribution:")
print(
    results_pdf["predicted_anomaly"]
    .value_counts()
    .sort_index()
)

print("\nActual vs predicted:")
print(
    pd.crosstab(
        results_pdf[TARGET_COLUMN],
        results_pdf["predicted_anomaly"],
        rownames=["Actual"],
        colnames=["Predicted"]
    )
)

print("\nSample predictions:")
display(
    results_pdf[
        NUMERIC_FEATURES[:3] +
        [TARGET_COLUMN, "anomaly_score", "predicted_anomaly"]
    ].head(10)
)


# COMMAND ----------


# Cell 5: Evaluate Isolation Forest

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    average_precision_score,
    roc_auc_score
)

# Classification metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

# Ranking metrics using continuous anomaly scores
pr_auc = average_precision_score(
    y_test, test_anomaly_scores
)

roc_auc = roc_auc_score(
    y_test, test_anomaly_scores
)

print("ISOLATION FOREST PERFORMANCE")
print("=" * 45)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Failure"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# COMMAND ----------


# Cell 6: Compare training-derived anomaly thresholds

threshold_percentiles = [95, 97, 98, 99, 99.5]

threshold_results = []

for percentile in threshold_percentiles:

    threshold = np.percentile(
        train_anomaly_scores,
        percentile
    )

    predictions = (
        test_anomaly_scores > threshold
    ).astype(int)

    threshold_results.append({
        "training_percentile": percentile,
        "threshold": threshold,
        "predicted_anomalies": int(predictions.sum()),
        "test_anomaly_rate": round(
            predictions.mean() * 100, 2
        )
    })

threshold_df = pd.DataFrame(threshold_results)

display(threshold_df)



# COMMAND ----------


# Cell 7: Evaluate threshold sensitivity

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

evaluation_results = []

for percentile in threshold_percentiles:

    threshold = np.percentile(
        train_anomaly_scores,
        percentile
    )

    predictions = (
        test_anomaly_scores > threshold
    ).astype(int)

    evaluation_results.append({
        "percentile": percentile,
        "threshold": round(float(threshold), 6),
        "predicted_anomalies": int(predictions.sum()),
        "true_positives": int(
            ((predictions == 1) & (y_test == 1)).sum()
        ),
        "false_positives": int(
            ((predictions == 1) & (y_test == 0)).sum()
        ),
        "false_negatives": int(
            ((predictions == 0) & (y_test == 1)).sum()
        ),
        "precision": round(
            precision_score(y_test, predictions, zero_division=0), 4
        ),
        "recall": round(
            recall_score(y_test, predictions, zero_division=0), 4
        ),
        "f1_score": round(
            f1_score(y_test, predictions, zero_division=0), 4
        )
    })

evaluation_df = pd.DataFrame(evaluation_results)

display(evaluation_df)


# COMMAND ----------


# Cell 8: Log baseline experiment in MLflow

# Restore original 99th-percentile baseline predictions
baseline_threshold = np.percentile(
    train_anomaly_scores, 99
)

baseline_predictions = (
    test_anomaly_scores > baseline_threshold
).astype(int)

# Calculate baseline metrics
baseline_precision = precision_score(
    y_test, baseline_predictions, zero_division=0
)

baseline_recall = recall_score(
    y_test, baseline_predictions, zero_division=0
)

baseline_f1 = f1_score(
    y_test, baseline_predictions, zero_division=0
)

baseline_accuracy = accuracy_score(
    y_test, baseline_predictions
)

baseline_pr_auc = average_precision_score(
    y_test, test_anomaly_scores
)

baseline_roc_auc = roc_auc_score(
    y_test, test_anomaly_scores
)

# Start MLflow run
with mlflow.start_run(run_name="isolation_forest_baseline"):

    mlflow.log_params({
        "algorithm": "IsolationForest",
        "n_estimators": 300,
        "max_samples": "auto",
        "contamination": "auto",
        "random_state": 42,
        "training_records": len(X_train_normal),
        "test_records": len(X_test),
        "threshold_percentile": 99
    })

    mlflow.log_metric(
        "anomaly_threshold", float(baseline_threshold)
    )
    mlflow.log_metric("accuracy", baseline_accuracy)
    mlflow.log_metric("precision", baseline_precision)
    mlflow.log_metric("recall", baseline_recall)
    mlflow.log_metric("f1_score", baseline_f1)
    mlflow.log_metric("pr_auc", baseline_pr_auc)
    mlflow.log_metric("roc_auc", baseline_roc_auc)

    # Save the trained model
    mlflow.sklearn.log_model(
        sk_model=iso_model,
        name="isolation_forest"
    )

    print("MLflow run completed!")
    print("Run ID:", mlflow.active_run().info.run_id)

print("\nBaseline metrics logged successfully.")


# COMMAND ----------

