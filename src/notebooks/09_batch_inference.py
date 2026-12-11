# Databricks notebook source

import mlflow
import pandas as pd
import numpy as np

from datetime import datetime, timezone

# Model configuration
MODEL_NAME = "workspace.metadata.random_forest_machine_failure"
MODEL_ALIAS = "Champion"
DECISION_THRESHOLD = 0.30

# Source table
SOURCE_TABLE = "workspace.gold.machine_features"

# Destination table
PREDICTION_TABLE = "workspace.gold.machine_failure_predictions"

# Load Champion model
mlflow.set_registry_uri("databricks-uc")

model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

model = mlflow.sklearn.load_model(model_uri)

print("Champion model loaded successfully!")
print("Model URI:", model_uri)
print("Decision threshold:", DECISION_THRESHOLD)


# COMMAND ----------


df = spark.table(SOURCE_TABLE)

print("Total records:", df.count())

display(df.limit(5))


# COMMAND ----------


from datetime import datetime, timezone

# Exact features used during model training
FEATURE_COLUMNS = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temperature_delta_k",
    "mechanical_power_w",
    "thermal_load_ratio",
    "type"
]

# Verify required columns exist
missing_columns = [
    col for col in FEATURE_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required features: {missing_columns}"
    )

# Select model inputs only
# Never include actual failure labels or failure-mode flags
features_pdf = (
    df.select(*FEATURE_COLUMNS)
    .toPandas()
)

# Generate probabilities
failure_probabilities = model.predict_proba(
    features_pdf
)[:, 1]

# Apply the selected threshold
failure_predictions = (
    failure_probabilities >= DECISION_THRESHOLD
).astype(int)

# Keep identifiers for traceability
identifiers_pdf = (
    df.select("udi", "product_id", "type", "machine_failure")
    .toPandas()
)

# Build prediction output
prediction_pdf = pd.DataFrame({
    "udi": identifiers_pdf["udi"].astype("int64"),
    "product_id": identifiers_pdf["product_id"],
    "machine_type": identifiers_pdf["type"],
    "failure_probability": failure_probabilities,
    "predicted_failure": failure_predictions,
    "decision_threshold": DECISION_THRESHOLD,
    "model_name": MODEL_NAME,
    "model_version": "1",
    "prediction_run_at": datetime.now(
        timezone.utc
    ).isoformat(),
    # Evaluation only; never used as a model input
    "actual_machine_failure": (
        identifiers_pdf["machine_failure"].astype("int")
    )
})

print("Batch inference completed!")
print("Total predictions:", len(prediction_pdf))
print(
    "Predicted failures:",
    int(prediction_pdf["predicted_failure"].sum())
)
print(
    "Predicted normal:",
    int((prediction_pdf["predicted_failure"] == 0).sum())
)

display(prediction_pdf.head(10))


# COMMAND ----------


# Convert Pandas predictions to Spark DataFrame
predictions_spark = spark.createDataFrame(
    prediction_pdf
)

# Save predictions as a Delta table
(
    predictions_spark.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(PREDICTION_TABLE)
)

print("Predictions saved successfully!")
print("Table:", PREDICTION_TABLE)
print("Records:", spark.table(PREDICTION_TABLE).count())

display(
    spark.table(PREDICTION_TABLE).limit(10)
)


# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     CASE
# MAGIC         WHEN predicted_failure = 1 THEN 'Predicted Failure'
# MAGIC         ELSE 'Predicted Normal'
# MAGIC     END AS prediction_category,
# MAGIC     COUNT(*) AS machine_count
# MAGIC FROM workspace.gold.machine_failure_predictions
# MAGIC GROUP BY predicted_failure
# MAGIC ORDER BY predicted_failure;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     CASE
# MAGIC         WHEN failure_probability < 0.10 THEN 'Low Risk'
# MAGIC         WHEN failure_probability < 0.30 THEN 'Medium Risk'
# MAGIC         ELSE 'High Risk'
# MAGIC     END AS risk_category,
# MAGIC     COUNT(*) AS machine_count
# MAGIC FROM workspace.gold.machine_failure_predictions
# MAGIC GROUP BY
# MAGIC     CASE
# MAGIC         WHEN failure_probability < 0.10 THEN 'Low Risk'
# MAGIC         WHEN failure_probability < 0.30 THEN 'Medium Risk'
# MAGIC         ELSE 'High Risk'
# MAGIC     END
# MAGIC ORDER BY
# MAGIC     CASE
# MAGIC         WHEN risk_category = 'Low Risk' THEN 1
# MAGIC         WHEN risk_category = 'Medium Risk' THEN 2
# MAGIC         ELSE 3
# MAGIC     END;

# COMMAND ----------

