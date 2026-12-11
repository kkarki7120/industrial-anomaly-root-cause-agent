# Databricks notebook source

# ============================================================
# NOTEBOOK 02: DATA PROFILING AND QUALITY
# ============================================================

from pyspark.sql import functions as F
from pyspark.sql import types as T
import re
from datetime import datetime

CATALOG = "workspace"

SOURCE_TABLE = (
    f"{CATALOG}.bronze.machine_sensor_raw"
)

# Read source
df = spark.table(SOURCE_TABLE)

print("Source table:", SOURCE_TABLE)
print("Total records:", df.count())
print("Original columns:", df.columns)

df.printSchema()

display(df.limit(10))


# COMMAND ----------


# Normalize column names into snake_case

def normalize_column_name(name):

    name = name.strip().lower()

    name = re.sub(
        r"[^a-z0-9]+",
        "_",
        name
    )

    return name.strip("_")


normalized_df = df

for old_name in df.columns:

    new_name = normalize_column_name(old_name)

    if old_name != new_name:
        normalized_df = normalized_df.withColumnRenamed(
            old_name,
            new_name
        )

print("Normalized columns:")
print(normalized_df.columns)

normalized_df.printSchema()


# COMMAND ----------


# Expected columns in AI4I 2020

required_columns = [
    "udi",
    "product_id",
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "machine_failure",
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf"
]

missing_columns = [
    c for c in required_columns
    if c not in normalized_df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("All required columns are available.")


# COMMAND ----------


# ============================================================
# DATA QUALITY RULES
# ============================================================

total_records = normalized_df.count()

# Required fields
required_fields = [
    "udi",
    "product_id",
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min"
]

quality_checks = []

def add_check(name, failed_count):

    quality_checks.append((
        name,
        int(failed_count),
        "PASS" if failed_count == 0 else "FAIL"
    ))


# 1. Missing values
for column in required_fields:

    failed = normalized_df.filter(
        F.col(column).isNull()
    ).count()

    add_check(
        f"missing_{column}",
        failed
    )


# 2. Duplicate UDI
duplicate_count = (
    total_records -
    normalized_df.select("udi").distinct().count()
)

add_check(
    "duplicate_udi",
    duplicate_count
)


# 3. Invalid machine type
invalid_type = normalized_df.filter(
    ~F.col("type").isin("L", "M", "H")
).count()

add_check(
    "invalid_machine_type",
    invalid_type
)


# 4. Failure labels must be binary
failure_columns = [
    "machine_failure",
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf"
]

for column in failure_columns:

    invalid = normalized_df.filter(
        ~F.col(column).isin(0, 1)
        | F.col(column).isNull()
    ).count()

    add_check(
        f"invalid_{column}",
        invalid
    )


# 5. Negative sensor values
numeric_columns = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min"
]

for column in numeric_columns:

    invalid = normalized_df.filter(
        F.col(column).cast("double") < 0
    ).count()

    add_check(
        f"negative_{column}",
        invalid
    )


# 6. Process temperature should exceed air temperature
invalid_temperature = normalized_df.filter(
    F.col("process_temperature_k") <=
    F.col("air_temperature_k")
).count()

add_check(
    "invalid_temperature_relationship",
    invalid_temperature
)


print("Total records:", total_records)
print("Quality checks completed:", len(quality_checks))


# COMMAND ----------


# Create quality results DataFrame

quality_schema = T.StructType([
    T.StructField("rule_name", T.StringType(), False),
    T.StructField("failed_records", T.LongType(), False),
    T.StructField("status", T.StringType(), False)
])

quality_df = spark.createDataFrame(
    quality_checks,
    schema=quality_schema
)

quality_df = quality_df.withColumn(
    "checked_at",
    F.current_timestamp()
).withColumn(
    "source_table",
    F.lit(SOURCE_TABLE)
)

TARGET_TABLE = (
    f"{CATALOG}.metadata.data_quality_results"
)

(
    quality_df.write
    .format("delta")
    .mode("append")
    .saveAsTable(TARGET_TABLE)
)

display(quality_df.orderBy("status", "rule_name"))

print("Quality results saved:", TARGET_TABLE)


# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     rule_name,
# MAGIC     failed_records,
# MAGIC     status,
# MAGIC     checked_at
# MAGIC FROM workspace.metadata.data_quality_results
# MAGIC ORDER BY checked_at DESC;
# MAGIC

# COMMAND ----------

