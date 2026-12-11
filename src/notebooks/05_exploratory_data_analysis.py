# Databricks notebook source

# ============================================================
# NOTEBOOK 05: EXPLORATORY DATA ANALYSIS
# ============================================================

from pyspark.sql import functions as F
import matplotlib.pyplot as plt
import pandas as pd

CATALOG = "workspace"

TABLE = f"{CATALOG}.gold.machine_features"

df = spark.table(TABLE)

print("Total records:", df.count())
print("Total columns:", len(df.columns))

display(df.limit(10))


# COMMAND ----------


class_distribution = (
    df.groupBy("machine_failure")
    .count()
    .orderBy("machine_failure")
)

display(class_distribution)

class_pd = class_distribution.toPandas()

plt.figure(figsize=(7, 4))
plt.bar(
    ["Normal", "Failure"],
    class_pd["count"]
)
plt.title("Machine Failure Distribution")
plt.ylabel("Number of Records")
plt.show()


# COMMAND ----------


sensor_columns = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temperature_delta_k",
    "mechanical_power_w"
]

display(
    df.select(*sensor_columns).describe()
)


# COMMAND ----------


comparison = (
    df.groupBy("machine_failure")
    .agg(
        F.count("*").alias("records"),
        F.round(F.avg("air_temperature_k"), 2).alias("avg_air_temp"),
        F.round(F.avg("process_temperature_k"), 2).alias("avg_process_temp"),
        F.round(F.avg("rotational_speed_rpm"), 2).alias("avg_rpm"),
        F.round(F.avg("torque_nm"), 2).alias("avg_torque"),
        F.round(F.avg("tool_wear_min"), 2).alias("avg_tool_wear"),
        F.round(F.avg("mechanical_power_w"), 2).alias("avg_power")
    )
)

display(comparison)


# COMMAND ----------


correlation_columns = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temperature_delta_k",
    "mechanical_power_w",
    "machine_failure"
]

correlation_pd = (
    df.select(*correlation_columns)
    .toPandas()
    .corr()
)

plt.figure(figsize=(10, 8))

plt.imshow(
    correlation_pd,
    aspect="auto",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation_columns)),
    correlation_columns,
    rotation=75
)

plt.yticks(
    range(len(correlation_columns)),
    correlation_columns
)

plt.title("Industrial Sensor Correlation Matrix")
plt.tight_layout()
plt.show()


# COMMAND ----------


# Generate a basic EDA summary

total = df.count()

failures = df.filter(
    F.col("machine_failure") == 1
).count()

normal = total - failures

failure_percentage = failures / total * 100

print("EDA SUMMARY")
print("==========================")
print("Total records:", total)
print("Normal:", normal)
print("Failures:", failures)
print("Failure percentage:", round(failure_percentage, 2))

print("\nEDA completed successfully.")


# COMMAND ----------

