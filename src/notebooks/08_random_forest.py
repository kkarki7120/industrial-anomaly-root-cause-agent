# Databricks notebook source

import pandas as pd
import numpy as np
import sklearn
import mlflow

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

RANDOM_SEED = 42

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

CATEGORICAL_FEATURES = ["type"]
TARGET_COLUMN = "machine_failure"

print("scikit-learn:", sklearn.__version__)
print("MLflow:", mlflow.__version__)
print("Configuration ready!")


# COMMAND ----------


# Cell 2: Load prepared datasets

train_spark = spark.table(TRAIN_TABLE)
test_spark = spark.table(TEST_TABLE)

selected_columns = (
    NUMERIC_FEATURES +
    CATEGORICAL_FEATURES +
    [TARGET_COLUMN]
)

train_pdf = train_spark.select(
    *selected_columns
).toPandas()

test_pdf = test_spark.select(
    *selected_columns
).toPandas()

# Separate features and target
X_train = train_pdf[
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
]

y_train = train_pdf[TARGET_COLUMN].astype(int)

X_test = test_pdf[
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
]

y_test = test_pdf[TARGET_COLUMN].astype(int)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

print("\nMissing values in training:")
print(X_train.isnull().sum())

print("\nMissing values in testing:")
print(X_test.isnull().sum())


# COMMAND ----------


# Cell 3: Preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            "passthrough",
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_FEATURES
        )
    ]
)

print("Preprocessing pipeline created!")
print("Numeric features:", len(NUMERIC_FEATURES))
print("Categorical features:", CATEGORICAL_FEATURES)


# COMMAND ----------


# Cell 4: Build and train Random Forest

rf_classifier = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=RANDOM_SEED,
    n_jobs=-1
)

# Combine preprocessing and classifier
rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", rf_classifier)
    ]
)

# Train using all labeled training records
rf_pipeline.fit(X_train, y_train)

print("Random Forest training completed!")
print("Training records:", len(X_train))
print("Number of trees:", rf_classifier.n_estimators)
print("Class weight:", rf_classifier.class_weight)
print("Random seed:", RANDOM_SEED)


# COMMAND ----------


# Cell 5: Predict machine failures

# Predicted probabilities for failure class
y_prob = rf_pipeline.predict_proba(X_test)[:, 1]

# Convert probabilities into binary predictions
y_pred = (y_prob >= 0.5).astype(int)

print("Predictions completed!")

print("\nPrediction distribution:")
print(pd.Series(y_pred).value_counts().sort_index())

print("\nActual vs predicted:")
print(
    pd.crosstab(
        y_test,
        y_pred,
        rownames=["Actual"],
        colnames=["Predicted"]
    )
)


# COMMAND ----------


# Cell 6: Random Forest evaluation

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

pr_auc = average_precision_score(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)

print("RANDOM FOREST PERFORMANCE")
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


# Cell 7: Compare Isolation Forest and Random Forest

model_comparison = pd.DataFrame([
    {
        "model": "Isolation Forest",
        "accuracy": 0.957,
        "precision": 0.235,
        "recall": 0.118,
        "f1_score": 0.157,
        "pr_auc": 0.220,
        "roc_auc": 0.885
    },
    {
        "model": "Random Forest",
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc
    }
])

display(model_comparison)


# COMMAND ----------


# Cell 8: Log Random Forest experiment in MLflow

with mlflow.start_run(run_name="random_forest_baseline"):

    mlflow.log_params({
        "algorithm": "RandomForestClassifier",
        "n_estimators": 300,
        "max_depth": "None",
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "random_state": RANDOM_SEED,
        "training_records": len(X_train),
        "test_records": len(X_test),
        "numeric_features": len(NUMERIC_FEATURES),
        "categorical_features": len(CATEGORICAL_FEATURES),
        "classification_threshold": 0.5
    })

    mlflow.log_metrics({
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc)
    })

    mlflow.sklearn.log_model(
        sk_model=rf_pipeline,
        name="random_forest"
    )

    rf_run_id = mlflow.active_run().info.run_id

print("Random Forest logged successfully!")
print("Run ID:", rf_run_id)


# COMMAND ----------


# Cell 9: Extract feature importance

feature_names = (
    rf_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importance_values = (
    rf_pipeline
    .named_steps["classifier"]
    .feature_importances_
)

feature_importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance_values
}).sort_values(
    "importance", ascending=False
)

display(feature_importance_df)

# Visualize feature importance
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance_df["feature"],
    feature_importance_df["importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.title("Random Forest - Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


# COMMAND ----------


# Log Random Forest experiment to MLflow

with mlflow.start_run(run_name="random_forest_baseline") as run:

    # Log model parameters
    mlflow.log_params({
        "algorithm": "RandomForestClassifier",
        "n_estimators": 300,
        "max_depth": "None",
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "random_state": RANDOM_SEED,
        "training_records": len(X_train),
        "test_records": len(X_test),
        "decision_threshold": 0.5,
        "numeric_features": len(NUMERIC_FEATURES),
        "categorical_features": len(CATEGORICAL_FEATURES)
    })

    # Log evaluation metrics
    mlflow.log_metrics({
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc
    })

    # Log feature importance
    mlflow.log_table(
        data=feature_importance_df,
        artifact_file="feature_importance.json"
    )

    # Log trained pipeline
    mlflow.sklearn.log_model(
        sk_model=rf_pipeline,
        name="random_forest"
    )

    print("Random Forest logged successfully!")
    print("Run ID:", run.info.run_id)
    print("Experiment ID:", run.info.experiment_id)


# COMMAND ----------


import matplotlib.pyplot as plt
import numpy as np

metrics = ["precision", "recall", "f1_score", "pr_auc", "roc_auc"]

comparison = model_comparison.set_index("model")[metrics]

ax = comparison.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

plt.title("Model Performance Comparison")
plt.xlabel("Model")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(title="Metrics")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# COMMAND ----------


from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    auc
)
import matplotlib.pyplot as plt

# Calculate Precision-Recall curve
pr_precision, pr_recall, pr_thresholds = (
    precision_recall_curve(y_test, y_prob)
)

# Calculate ROC curve
fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob)

# Plot Precision-Recall curve
plt.figure(figsize=(8, 5))
plt.plot(pr_recall, pr_precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Random Forest - Precision-Recall Curve")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Plot ROC curve
plt.figure(figsize=(8, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest - ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# COMMAND ----------


# Investigate incorrect Random Forest predictions

TEST_ANALYSIS_TABLE = "workspace.gold.machine_ml_test"

# Load test records with machine identifiers
test_analysis_pdf = (
    spark.table(TEST_ANALYSIS_TABLE)
    .select(
        "udi",
        *NUMERIC_FEATURES,
        *CATEGORICAL_FEATURES,
        TARGET_COLUMN
    )
    .orderBy("udi")
    .toPandas()
)

# Prepare features and actual labels
X_test_analysis = test_analysis_pdf[
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
]

y_test_analysis = test_analysis_pdf[TARGET_COLUMN].astype(int)

# Generate predictions using the trained pipeline
analysis_prob = rf_pipeline.predict_proba(
    X_test_analysis
)[:, 1]

analysis_pred = (analysis_prob >= 0.5).astype(int)

# Create an analysis DataFrame
error_analysis = test_analysis_pdf[
    ["udi"] + NUMERIC_FEATURES + CATEGORICAL_FEATURES
].copy()

error_analysis["actual"] = y_test_analysis.values
error_analysis["predicted"] = analysis_pred
error_analysis["failure_probability"] = analysis_prob

# Identify prediction categories
error_analysis["prediction_result"] = np.select(
    [
        (error_analysis["actual"] == 1) &
        (error_analysis["predicted"] == 1),

        (error_analysis["actual"] == 0) &
        (error_analysis["predicted"] == 0),

        (error_analysis["actual"] == 0) &
        (error_analysis["predicted"] == 1),

        (error_analysis["actual"] == 1) &
        (error_analysis["predicted"] == 0)
    ],
    [
        "True Positive",
        "True Negative",
        "False Positive",
        "False Negative"
    ],
    default="Unknown"
)

# Display missed failures
false_negatives = error_analysis[
    error_analysis["prediction_result"] == "False Negative"
].sort_values("failure_probability")

print("MISSED MACHINE FAILURES")
print("=" * 50)
print("Total missed failures:", len(false_negatives))

display(false_negatives)

# Display false alarms
false_positives = error_analysis[
    error_analysis["prediction_result"] == "False Positive"
].sort_values("failure_probability", ascending=False)

print("FALSE ALARMS")
print("=" * 50)
print("Total false alarms:", len(false_positives))

display(false_positives)


# COMMAND ----------


# Compare actual failures that were detected vs missed

actual_failures = error_analysis[
    error_analysis["actual"] == 1
].copy()

failure_comparison = (
    actual_failures
    .groupby("prediction_result")
    .agg(
        record_count=("udi", "count"),
        avg_rotational_speed=("rotational_speed_rpm", "mean"),
        avg_torque=("torque_nm", "mean"),
        avg_tool_wear=("tool_wear_min", "mean"),
        avg_mechanical_power=("mechanical_power_w", "mean"),
        avg_temperature_delta=("temperature_delta_k", "mean"),
        avg_failure_probability=("failure_probability", "mean")
    )
    .round(3)
)

display(failure_comparison)

# Compare machine type distribution
type_comparison = pd.crosstab(
    actual_failures["type"],
    actual_failures["prediction_result"]
)

display(type_comparison)

# Tool wear distribution among missed failures
print("Missed failures with tool wear above 200 minutes:",
      (false_negatives["tool_wear_min"] > 200).sum(),
      "out of", len(false_negatives))


# COMMAND ----------


# Retrospective failure-mode analysis
# Failure-mode columns are NOT used as model features.

gold_table = spark.table("workspace.gold.machine_features")

failure_mode_cols = [
    col for col in ["twf", "hdf", "pwf", "osf", "rnf"]
    if col in gold_table.columns
]

print("Available failure-mode columns:", failure_mode_cols)

if failure_mode_cols:
    failure_modes_pdf = (
        gold_table
        .select("udi", *failure_mode_cols)
        .toPandas()
    )

    # Join failure-mode labels to actual test failures
    failure_analysis = actual_failures.merge(
        failure_modes_pdf,
        on="udi",
        how="left",
        validate="one_to_one"
    )

    # Count each failure mode by prediction result
    for mode in failure_mode_cols:
        mode_summary = (
            failure_analysis
            .groupby("prediction_result")
            .agg(
                records=("udi", "count"),
                mode_cases=(mode, "sum")
            )
        )

        mode_summary["mode_percentage"] = (
            mode_summary["mode_cases"] /
            mode_summary["records"] * 100
        ).round(2)

        print(f"\nFailure mode: {mode}")
        display(mode_summary)

else:
    print("No failure-mode columns found in the Gold table.")


# COMMAND ----------


display(
    pd.crosstab(
        actual_failures["type"],
        actual_failures["prediction_result"],
        margins=True
    )
)


# COMMAND ----------


from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Split existing training data into training and validation
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Build a fresh Random Forest pipeline
validation_pipeline = Pipeline(
    steps=[
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("numeric", "passthrough", NUMERIC_FEATURES),
                ("categorical", OneHotEncoder(
                    handle_unknown="ignore"
                ), CATEGORICAL_FEATURES)
            ]
        )),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]
)

# Train only on the subtraining data
validation_pipeline.fit(X_subtrain, y_subtrain)

# Generate validation probabilities
val_prob = validation_pipeline.predict_proba(X_val)[:, 1]

# Evaluate multiple thresholds
threshold_results = []

for threshold in [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50
]:
    val_pred = (val_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, val_pred, labels=[0, 1]
    ).ravel()

    threshold_results.append({
        "threshold": threshold,
        "precision": precision_score(
            y_val, val_pred, zero_division=0
        ),
        "recall": recall_score(
            y_val, val_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_val, val_pred, zero_division=0
        ),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn
    })

threshold_df = pd.DataFrame(threshold_results)

display(threshold_df.round(4))

print("Subtraining records:", len(X_subtrain))
print("Validation records:", len(X_val))
print("Validation failures:", int(y_val.sum()))


# COMMAND ----------


# Final Random Forest model with provisional threshold

FINAL_THRESHOLD = 0.30

final_rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("numeric", "passthrough", NUMERIC_FEATURES),
                ("categorical", OneHotEncoder(
                    handle_unknown="ignore"
                ), CATEGORICAL_FEATURES)
            ]
        )),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]
)

# Train using the complete training dataset
final_rf_pipeline.fit(X_train, y_train)

# Predict probabilities on the held-out test set
final_test_prob = final_rf_pipeline.predict_proba(X_test)[:, 1]

# Apply the provisional threshold
final_test_pred = (
    final_test_prob >= FINAL_THRESHOLD
).astype(int)

# Evaluate
tn, fp, fn, tp = confusion_matrix(
    y_test, final_test_pred, labels=[0, 1]
).ravel()

print("FINAL RANDOM FOREST - THRESHOLD 0.30")
print("=" * 50)
print("Threshold:", FINAL_THRESHOLD)
print("True Positives:", tp)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Negatives:", tn)
print("Precision:", round(
    precision_score(y_test, final_test_pred, zero_division=0), 4
))
print("Recall:", round(
    recall_score(y_test, final_test_pred, zero_division=0), 4
))
print("F1 Score:", round(
    f1_score(y_test, final_test_pred, zero_division=0), 4
))
print("\nClassification Report:")
print(classification_report(
    y_test,
    final_test_pred,
    target_names=["Normal", "Failure"],
    zero_division=0
))


# COMMAND ----------


import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score

# Calculate final metrics
final_accuracy = accuracy_score(y_test, final_test_pred)
final_precision = precision_score(
    y_test, final_test_pred, zero_division=0
)
final_recall = recall_score(
    y_test, final_test_pred, zero_division=0
)
final_f1 = f1_score(
    y_test, final_test_pred, zero_division=0
)

with mlflow.start_run(
    run_name="random_forest_threshold_030"
) as run:

    # Log model configuration
    mlflow.log_params({
        "algorithm": "RandomForestClassifier",
        "n_estimators": 300,
        "max_depth": "None",
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "random_state": 42,
        "training_records": len(X_train),
        "test_records": len(X_test),
        "decision_threshold": FINAL_THRESHOLD,
        "threshold_selection": "validation_set",
        "numeric_features": len(NUMERIC_FEATURES),
        "categorical_features": len(CATEGORICAL_FEATURES)
    })

    # Log final test metrics
    mlflow.log_metrics({
        "accuracy": final_accuracy,
        "precision": final_precision,
        "recall": final_recall,
        "f1_score": final_f1,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn
    })

    # Log confusion matrix
    mlflow.log_dict(
        {
            "true_positive": int(tp),
            "false_positive": int(fp),
            "true_negative": int(tn),
            "false_negative": int(fn)
        },
        "evaluation/confusion_matrix.json"
    )

    # Log trained model pipeline
    mlflow.sklearn.log_model(
        sk_model=final_rf_pipeline,
        name="random_forest_threshold_030"
    )

    print("Tuned Random Forest logged successfully!")
    print("Run ID:", run.info.run_id)
    print("Experiment ID:", run.info.experiment_id)


# COMMAND ----------


import mlflow
import mlflow.sklearn

# Create a representative input example
input_example = X_train.head(5)

# Infer model signature
signature = mlflow.models.infer_signature(
    input_example,
    final_rf_pipeline.predict_proba(input_example)
)

print("Input signature:")
print(signature)


# COMMAND ----------


with mlflow.start_run(
    run_name="random_forest_threshold_030_signed"
) as run:

    mlflow.log_params({
        "algorithm": "RandomForestClassifier",
        "decision_threshold": FINAL_THRESHOLD,
        "threshold_selection": "validation_set"
    })

    mlflow.sklearn.log_model(
        sk_model=final_rf_pipeline,
        name="random_forest_threshold_030_signed",
        signature=signature,
        input_example=input_example
    )

    print("Signed model logged successfully.")
    print("Run ID:", run.info.run_id)


# COMMAND ----------


import mlflow
from mlflow.tracking import MlflowClient

# Unity Catalog model registry
mlflow.set_registry_uri("databricks-uc")

SIGNED_RUN_ID = "8b854c3122bc44788c2b19202e12d0d1"

UC_MODEL_NAME = (
    "workspace.metadata.random_forest_machine_failure"
)

# Reference the signed model artifact
model_uri = (
    f"runs:/{SIGNED_RUN_ID}/random_forest_threshold_030_signed"
)

# Register model in Unity Catalog
registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=UC_MODEL_NAME
)

print("Model registered successfully!")
print("Model name:", registered_model.name)
print("Model version:", registered_model.version)
print("Run ID:", registered_model.run_id)


# COMMAND ----------


import mlflow
from mlflow import MlflowClient

MODEL_NAME = "workspace.metadata.random_forest_machine_failure"
MODEL_VERSION = "1"
DECISION_THRESHOLD = 0.30

mlflow.set_registry_uri("databricks-uc")

# Load registered model
model_uri = f"models:/{MODEL_NAME}/{MODEL_VERSION}"
loaded_model = mlflow.sklearn.load_model(model_uri)

# Retrieve model metadata separately
model_info = mlflow.models.get_model_info(model_uri)

print("Model:", MODEL_NAME)
print("Version:", MODEL_VERSION)
print("Status:", MlflowClient().get_model_version(
    MODEL_NAME, MODEL_VERSION
).status)

print("\nModel signature:")
print(model_info.signature)

# Test predictions
sample_features = X_test.head(5)

sample_probabilities = loaded_model.predict_proba(
    sample_features
)[:, 1]

sample_predictions = (
    sample_probabilities >= DECISION_THRESHOLD
).astype(int)

print("\nSample predictions:")
for probability, prediction in zip(
    sample_probabilities, sample_predictions
):
    print(
        f"Probability: {probability:.4f} | "
        f"Prediction: {'FAILURE' if prediction else 'NORMAL'}"
    )

print("\nModel validation completed!")


# COMMAND ----------


from mlflow.tracking import MlflowClient

client = MlflowClient()

MODEL_NAME = "workspace.metadata.random_forest_machine_failure"
MODEL_VERSION = "1"

# Assign Champion alias
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="Champion",
    version=MODEL_VERSION
)

# Verify alias
champion = client.get_model_version_by_alias(
    name=MODEL_NAME,
    alias="Champion"
)

print("Champion alias assigned successfully!")
print("Model:", champion.name)
print("Version:", champion.version)
print("Alias: Champion")


# COMMAND ----------

