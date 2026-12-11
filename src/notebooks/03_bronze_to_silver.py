# Databricks notebook source

# ============================================================
# NOTEBOOK 03: BRONZE TO SILVER
# ============================================================

from pyspark.sql import functions as F
from pyspark.sql.window import Window
import re

CATALOG = "workspace"

SOURCE_TABLE = (
    f"{CATALOG}.bronze.machine_sensor_raw"
)

SILVER_TABLE = (
    f"{CATALOG}.silver.machine_sensor_clean"
)

QUARANTINE_TABLE = (
    f"{CATALOG}.silver.machine_sensor_quarantine"
)

df = spark.table(SOURCE_TABLE)


# Normalize column names
def normalize_column_name(name):

    name = name.strip().lower()

    name = re.sub(
        r"[^a-z0-9]+",
        "_",
        name
    )

    return name.strip("_")


for old_name in df.columns:

    new_name = normalize_column_name(old_name)

    if old_name != new_name:

        df = df.withColumnRenamed(
            old_name,
            new_name
        )


print("Loaded records:", df.count())
print("Columns:", df.columns)


# COMMAND ----------


# Define numerical columns

double_columns = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min"
]

integer_columns = [
    "udi",
    "machine_failure",
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf"
]

# Cast numeric fields
for column in double_columns:

    df = df.withColumn(
        column,
        F.col(column).cast("double")
    )


for column in integer_columns:

    df = df.withColumn(
        column,
        F.col(column).cast("integer")
    )


# Normalize text fields
df = (
    df
    .withColumn(
        "product_id",
        F.trim(F.col("product_id").cast("string"))
    )
    .withColumn(
        "type",
        F.upper(F.trim(F.col("type")))
    )
)

print("Data type conversion completed.")

df.printSchema()


# COMMAND ----------


# ============================================================
# RECORD VALIDATION
# ============================================================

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

failure_columns = [
    "machine_failure",
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf"
]

invalid_conditions = []

# Required values cannot be null
for column in required_fields:

    invalid_conditions.append(
        F.col(column).isNull()
    )


# Machine types must be L, M or H
invalid_conditions.append(
    ~F.coalesce(
        F.col("type").isin("L", "M", "H"),
        F.lit(False)
    )
)


# Numerical sensor values cannot be negative
for column in double_columns:

    invalid_conditions.append(
        F.col(column) < 0
    )


# Process temperature must exceed air temperature
invalid_conditions.append(
    F.col("process_temperature_k") <=
    F.col("air_temperature_k")
)


# Failure indicators must be binary
for column in failure_columns:

    invalid_conditions.append(
        ~F.coalesce(
            F.col(column).isin(0, 1),
            F.lit(False)
        )
    )


# Combine validation rules
invalid_record = invalid_conditions[0]

for condition in invalid_conditions[1:]:

    invalid_record = invalid_record | condition


# Track validation outcome
df = df.withColumn(
    "_is_invalid",
    F.coalesce(invalid_record, F.lit(True))
)

print("Validation rules applied.")


# COMMAND ----------


# Count records sharing the same UDI

window = Window.partitionBy("udi").orderBy("udi")

df = (
    df
    .withColumn(
        "_duplicate_rank",
        F.row_number().over(window)
    )
    .withColumn(
        "_duplicate_count",
        F.count("*").over(
            Window.partitionBy("udi")
        )
    )
)

# Create reasons for quarantine
df = df.withColumn(
    "_quality_reason",
    F.concat_ws(
        ", ",
        F.when(
            F.col("_is_invalid"),
            F.lit("Invalid record")
        ),
        F.when(
            F.col("_duplicate_rank") > 1,
            F.lit("Duplicate UDI")
        )
    )
)

# Separate valid and invalid records
valid_df = df.filter(
    (~F.col("_is_invalid")) &
    (F.col("_duplicate_rank") == 1)
)

quarantine_df = df.filter(
    F.col("_is_invalid") |
    (F.col("_duplicate_rank") > 1)
)

print("Valid records:", valid_df.count())
print("Quarantined records:", quarantine_df.count())


# COMMAND ----------


# Remove temporary processing columns
temporary_columns = [
    "_is_invalid",
    "_duplicate_rank",
    "_duplicate_count",
    "_quality_reason"
]

silver_df = valid_df.drop(*temporary_columns)

# Preserve original ingestion metadata
# and add processing timestamp
silver_df = silver_df.withColumn(
    "_silver_processed_at",
    F.current_timestamp()
)

# Save cleaned data
(
    silver_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER_TABLE)
)

# Save quarantined records with reasons
quarantine_output = quarantine_df.withColumn(
    "_silver_processed_at",
    F.current_timestamp()
)

(
    quarantine_output.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(QUARANTINE_TABLE)
)

print("Silver transformation completed.")
print("Clean table:", SILVER_TABLE)
print("Quarantine table:", QUARANTINE_TABLE)


# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC -- Check cleaned records
# MAGIC SELECT COUNT(*) AS silver_records
# MAGIC FROM workspace.silver.machine_sensor_clean;
# MAGIC
# MAGIC -- Check quarantined records
# MAGIC SELECT COUNT(*) AS quarantined_records
# MAGIC FROM workspace.silver.machine_sensor_quarantine;
# MAGIC
# MAGIC -- Check machine failure distribution
# MAGIC SELECT
# MAGIC     machine_failure,
# MAGIC     COUNT(*) AS total
# MAGIC FROM workspace.silver.machine_sensor_clean
# MAGIC GROUP BY machine_failure
# MAGIC ORDER BY machine_failure;
# MAGIC
# MAGIC -- Check machine types
# MAGIC SELECT
# MAGIC     type,
# MAGIC     COUNT(*) AS total
# MAGIC FROM workspace.silver.machine_sensor_clean
# MAGIC GROUP BY type;
# MAGIC

# COMMAND ----------

