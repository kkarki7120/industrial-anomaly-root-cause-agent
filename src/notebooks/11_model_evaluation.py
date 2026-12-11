# Databricks notebook source

from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
from datetime import datetime, timezone

PREDICTION_TABLE = "workspace.gold.machine_failure_predictions"
EVALUATION_TABLE = "workspace.gold.machine_model_evaluation"

predictions_df = spark.table(PREDICTION_TABLE)

print("Total prediction records:", predictions_df.count())
display(predictions_df.limit(5))


# COMMAND ----------


# Calculate confusion matrix values
metrics = predictions_df.agg(
    F.count("*").alias("total_records"),
    F.sum(
        F.when(
            (F.col("actual_machine_failure") == 1) &
            (F.col("predicted_failure") == 1), 1
        ).otherwise(0)
    ).alias("true_positives"),
    F.sum(
        F.when(
            (F.col("actual_machine_failure") == 0) &
            (F.col("predicted_failure") == 1), 1
        ).otherwise(0)
    ).alias("false_positives"),
    F.sum(
        F.when(
            (F.col("actual_machine_failure") == 1) &
            (F.col("predicted_failure") == 0), 1
        ).otherwise(0)
    ).alias("false_negatives"),
    F.sum(
        F.when(
            (F.col("actual_machine_failure") == 0) &
            (F.col("predicted_failure") == 0), 1
        ).otherwise(0)
    ).alias("true_negatives"),
    F.sum("actual_machine_failure").alias("actual_failures"),
    F.sum("predicted_failure").alias("predicted_failures")
).first()

tp = metrics["true_positives"]
fp = metrics["false_positives"]
fn = metrics["false_negatives"]
tn = metrics["true_negatives"]
total = metrics["total_records"]

accuracy = (tp + tn) / total
precision = tp / (tp + fp) if (tp + fp) else 0.0
recall = tp / (tp + fn) if (tp + fn) else 0.0
f1_score = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0.0
)

print("Total records:", total)
print("Actual failures:", metrics["actual_failures"])
print("Predicted failures:", metrics["predicted_failures"])
print("True positives:", tp)
print("False positives:", fp)
print("False negatives:", fn)
print("True negatives:", tn)
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1_score, 4))


# COMMAND ----------


evaluation_df = spark.createDataFrame([(
    total,
    int(metrics["actual_failures"]),
    int(metrics["predicted_failures"]),
    int(tp),
    int(fp),
    int(fn),
    int(tn),
    float(accuracy),
    float(precision),
    float(recall),
    float(f1_score),
    "workspace.metadata.random_forest_machine_failure",
    "1",
    0.30,
    "full_labeled_dataset_including_training_records",
    datetime.now(timezone.utc)
)], [
    "total_records",
    "actual_failures",
    "predicted_failures",
    "true_positive",
    "false_positive",
    "false_negative",
    "true_negative",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "model_name",
    "model_version",
    "decision_threshold",
    "evaluation_scope",
    "evaluation_timestamp"
])

evaluation_df.write.format("delta") \
    .mode("append") \
    .saveAsTable(EVALUATION_TABLE)

display(evaluation_df)


# COMMAND ----------

