# Databricks notebook source

# ============================================================
# 01 - DATA INGESTION
# Source: UCI AI4I 2020 Predictive Maintenance Dataset
# Destination: Unity Catalog Bronze Layer
# ============================================================

from pyspark.sql import functions as F

# Identify catalog
catalog = spark.sql(
    "SELECT current_catalog()"
).first()[0]

# Define paths
volume_path = (
    f"/Volumes/{catalog}/bronze/raw_files"
)

dataset_path = (
    f"{volume_path}/ai4i2020.csv"
)

# Read CSV
df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(dataset_path)
)

print("Dataset loaded successfully")

# Inspect dataset
print("Total columns:", len(df.columns))
print("Column names:", df.columns)

print("\nSchema:")
df.printSchema()

print("\nSample records:")
display(df.limit(10))


# COMMAND ----------


# Expected AI4I dataset columns

expected_columns = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

missing_columns = [
    column
    for column in expected_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )

print("Dataset schema validation passed.")


# COMMAND ----------


# Add metadata without modifying original columns

bronze_df = (
    df
    .withColumn(
        "_source_file",
        F.lit("ai4i2020.csv")
    )
    .withColumn(
        "_ingested_at",
        F.current_timestamp()
    )
)

display(bronze_df.limit(5))


# COMMAND ----------


# Bronze table
bronze_table = (
    f"`{catalog}`.bronze.machine_sensor_raw"
)

(
    bronze_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(bronze_table)
)

print("Bronze table created:", bronze_table)


# COMMAND ----------

## Cleaning dataset column names

import re


# Clean column names
def clean_column_name(name):
    name = name.strip().lower()
    name = re.sub(r'[\[\]]', '', name)
    name = re.sub(r'[^a-zA-Z0-9_]', '_', name)
    name = re.sub(r'_+', '_', name)
    return name.strip('_')

# Rename all columns
for old_name in df.columns:
    df = df.withColumnRenamed(
        old_name,
        clean_column_name(old_name)
    )

display(df)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT *
# MAGIC FROM default.machine_sensor_raw
# MAGIC LIMIT 10;

# COMMAND ----------

# DBTITLE 1,Write Bronze table

# Bronze table
bronze_table = (
    f"`{catalog}`.bronze.machine_sensor_raw"
)

# Rebuild bronze_df from the cleaned columns + metadata
bronze_df = (
    df
    .withColumn("_source_file", F.lit("ai4i2020.csv"))
    .withColumn("_ingested_at", F.current_timestamp())
)

(
    bronze_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(bronze_table)
)

print("Bronze table created:", bronze_table)


# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC -- Check total records
# MAGIC SELECT COUNT(*) AS total_records
# MAGIC FROM workspace.bronze.machine_sensor_raw;
# MAGIC
# MAGIC -- Preview records
# MAGIC SELECT *
# MAGIC FROM workspace.bronze.machine_sensor_raw
# MAGIC LIMIT 10;
# MAGIC
# MAGIC -- Check machine failure distribution
# MAGIC SELECT `Machine_failure`, COUNT(*) AS total
# MAGIC
# MAGIC FROM workspace.bronze.machine_sensor_raw
# MAGIC GROUP BY `Machine_failure`
# MAGIC ORDER BY `Machine_failure`;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT current_catalog()

# COMMAND ----------

