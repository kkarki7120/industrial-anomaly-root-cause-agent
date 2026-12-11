# Databricks notebook source

from pyspark.sql import functions as F
from datetime import datetime, timezone

PREDICTION_TABLE = "workspace.gold.machine_failure_predictions"
MONITORING_TABLE = "workspace.gold.machine_prediction_monitoring"
ERROR_TABLE = "workspace.gold.machine_prediction_errors"

# Load predictions
predictions_df = spark.table(PREDICTION_TABLE)

# Create monitoring summary for the latest prediction batch
monitoring_df = predictions_df.agg(
    F.count("*").alias("total_records"),
    F.sum("predicted_failure").alias("predicted_failures"),
    (F.count("*") - F.sum("predicted_failure")).alias("predicted_normal"),
    F.avg("failure_probability").alias("average_failure_probability"),
    F.max("failure_probability").alias("maximum_failure_probability"),
    F.min("failure_probability").alias("minimum_failure_probability")
).withColumn(
    "prediction_run_at",
    F.current_timestamp()
).withColumn(
    "model_name",
    F.first("model_name") if False else F.lit("workspace.metadata.random_forest_machine_failure")
).withColumn(
    "model_version",
    F.lit("1")
).withColumn(
    "decision_threshold",
    F.lit(0.30)
)

# Save monitoring snapshot
monitoring_df.write.format("delta").mode("append").saveAsTable(MONITORING_TABLE)

display(monitoring_df)


# COMMAND ----------


# Identify false positives and false negatives
errors_df = (
    predictions_df
    .filter(
        F.col("actual_machine_failure") != F.col("predicted_failure")
    )
    .withColumn(
        "error_type",
        F.when(
            (F.col("actual_machine_failure") == 0) &
            (F.col("predicted_failure") == 1),
            "FALSE_POSITIVE"
        ).otherwise("FALSE_NEGATIVE")
    )
    # Match the existing Delta table schema
    .withColumn("error_recorded_at", F.current_timestamp())
)

# Save the latest error analysis
errors_df.write.format("delta") \
    .mode("overwrite") \
    .saveAsTable(ERROR_TABLE)

display(
    errors_df.groupBy("error_type")
    .count()
    .orderBy("error_type")
)


# COMMAND ----------


display(
    spark.table("workspace.gold.machine_prediction_monitoring")
    .orderBy(F.col("prediction_run_at").desc())
    .limit(5)
)


# COMMAND ----------

