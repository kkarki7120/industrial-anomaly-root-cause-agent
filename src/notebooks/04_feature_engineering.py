# Databricks notebook source

# ============================================================
# NOTEBOOK 04: SILVER TO GOLD
# FEATURE ENGINEERING
# ============================================================

from pyspark.sql import functions as F
import math

CATALOG = "workspace"

SOURCE_TABLE = (
    f"{CATALOG}.silver.machine_sensor_clean"
)

TARGET_TABLE = (
    f"{CATALOG}.gold.machine_features"
)

df = spark.table(SOURCE_TABLE)

print("Input records:", df.count())

display(df.limit(5))


# COMMAND ----------


# ============================================================
# FEATURE ENGINEERING
# ============================================================

# 1. Temperature difference
df = df.withColumn(
    "temperature_delta_k",
    F.col("process_temperature_k") -
    F.col("air_temperature_k")
)


# 2. Mechanical power proxy (Watts)
df = df.withColumn(
    "mechanical_power_w",
    F.col("torque_nm") *
    F.col("rotational_speed_rpm") *
    (2 * math.pi / 60)
)


# 3. Thermal load ratio
df = df.withColumn(
    "thermal_load_ratio",
    F.col("process_temperature_k") /
    F.col("air_temperature_k")
)


# 4. Dataset-scaled tool wear
df = df.withColumn(
    "tool_wear_fraction",
    F.col("tool_wear_min") / F.lit(253.0)
)


# 5. Number of active failure-mode indicators
failure_columns = [
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf"
]

df = df.withColumn(
    "failure_mode_count",
    sum(
        F.col(column)
        for column in failure_columns
    )
)


# 6. Add dataset identifier
df = df.withColumn(
    "dataset_name",
    F.lit("AI4I_2020")
)


# 7. Add feature engineering timestamp
df = df.withColumn(
    "features_created_at",
    F.current_timestamp()
)

print("Feature engineering completed.")

display(df.limit(10))


# COMMAND ----------


# ============================================================
# FEATURE VALIDATION
# ============================================================

feature_columns = [
    "temperature_delta_k",
    "mechanical_power_w",
    "thermal_load_ratio",
    "tool_wear_fraction",
    "failure_mode_count"
]

for column in feature_columns:

    null_count = df.filter(
        F.col(column).isNull()
    ).count()

    print(
        f"{column}: {null_count} null values"
    )


# Summary statistics
display(
    df.select(*feature_columns).summary()
)


# COMMAND ----------


# ============================================================
# SAVE GOLD FEATURE TABLE
# ============================================================

(
    df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TARGET_TABLE)
)

print("Gold feature table created:", TARGET_TABLE)

print(
    "Total Gold records:",
    spark.table(TARGET_TABLE).count()
)


# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN workspace.bronze;
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN workspace.silver;
# MAGIC
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN workspace.gold;
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN workspace.metadata;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT 'Bronze' AS layer,
# MAGIC        COUNT(*) AS total_records
# MAGIC FROM workspace.bronze.machine_sensor_raw
# MAGIC
# MAGIC UNION ALL
# MAGIC
# MAGIC SELECT 'Silver',
# MAGIC        COUNT(*)
# MAGIC FROM workspace.silver.machine_sensor_clean
# MAGIC
# MAGIC UNION ALL
# MAGIC
# MAGIC SELECT 'Quarantine',
# MAGIC        COUNT(*)
# MAGIC FROM workspace.silver.machine_sensor_quarantine
# MAGIC
# MAGIC UNION ALL
# MAGIC
# MAGIC SELECT 'Gold',
# MAGIC        COUNT(*)
# MAGIC FROM workspace.gold.machine_features;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     udi,
# MAGIC     type,
# MAGIC     air_temperature_k,
# MAGIC     process_temperature_k,
# MAGIC     rotational_speed_rpm,
# MAGIC     torque_nm,
# MAGIC     temperature_delta_k,
# MAGIC     mechanical_power_w,
# MAGIC     thermal_load_ratio,
# MAGIC     tool_wear_fraction,
# MAGIC     failure_mode_count,
# MAGIC     machine_failure
# MAGIC FROM workspace.gold.machine_features
# MAGIC LIMIT 20;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     udi,
# MAGIC     type,
# MAGIC     air_temperature_k,
# MAGIC     process_temperature_k,
# MAGIC     rotational_speed_rpm,
# MAGIC     torque_nm,
# MAGIC     temperature_delta_k,
# MAGIC     mechanical_power_w,
# MAGIC     thermal_load_ratio,
# MAGIC     tool_wear_fraction,
# MAGIC     failure_mode_count,
# MAGIC     machine_failure
# MAGIC FROM workspace.gold.machine_features
# MAGIC LIMIT 20;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     type,
# MAGIC     COUNT(*) AS machines,
# MAGIC     ROUND(AVG(temperature_delta_k), 3) AS avg_temp_delta,
# MAGIC     ROUND(AVG(mechanical_power_w), 2) AS avg_power,
# MAGIC     ROUND(AVG(tool_wear_fraction), 3) AS avg_tool_wear,
# MAGIC     SUM(machine_failure) AS failures
# MAGIC FROM workspace.gold.machine_features
# MAGIC GROUP BY type
# MAGIC ORDER BY type;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     machine_failure,
# MAGIC     COUNT(*) AS total_records
# MAGIC FROM workspace.gold.machine_features
# MAGIC GROUP BY machine_failure
# MAGIC ORDER BY machine_failure;

# COMMAND ----------

