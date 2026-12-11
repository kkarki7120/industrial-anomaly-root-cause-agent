# Databricks notebook source
# MAGIC %sql
# MAGIC SELECT current_catalog()

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS `workspace`.bronze
# MAGIC COMMENT 'Raw industrial sensor and incident data';

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS `workspace`.silver
# MAGIC COMMENT 'Cleaned and validated industrial data';

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS `workspace`.gold
# MAGIC COMMENT 'Machine learning features and predictions';

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS `workspace`.metadata
# MAGIC COMMENT 'Project metadata, incident history and documentation';

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Create a volume for uploading source files.
# MAGIC CREATE VOLUME IF NOT EXISTS `workspace`.bronze.raw_files
# MAGIC COMMENT 'Raw datasets and project source files';

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Verify
# MAGIC SHOW SCHEMAS IN `workspace`;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE VOLUME `workspace`.bronze.raw_files;

# COMMAND ----------

display(
    dbutils.fs.ls(
        "/Volumes/workspace/bronze/raw_files/"
    )
)

# COMMAND ----------


# ============================================================
# 00 - ENVIRONMENT SETUP
# Project: Industrial Anomaly & Root Cause Investigation
# Platform: Databricks Free Edition
# ============================================================

from datetime import datetime

# 1. Identify the current Unity Catalog catalog
catalog = spark.sql(
    "SELECT current_catalog()"
).first()[0]

print("Active catalog:", catalog)

# Stop if Unity Catalog is not active
if catalog == "hive_metastore":
    raise Exception(
        "Unity Catalog is not active. Check the workspace configuration."
    )

# 2. Project schemas
schemas = [
    "bronze",
    "silver",
    "gold",
    "metadata"
]

for schema in schemas:
    spark.sql(
        f"CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema}`"
    )
    print(f"Schema ready: {schema}")

# 3. Create raw data volume
spark.sql(f"""
    CREATE VOLUME IF NOT EXISTS
    `{catalog}`.`bronze`.`raw_files`
""")

# 4. Define paths
volume_path = (
    f"/Volumes/{catalog}/bronze/raw_files"
)

dataset_path = (
    f"{volume_path}/ai4i2020.csv"
)

# 5. Project configuration
project_config = {
    "project_name": "industrial-anomaly-root-cause-agent",
    "catalog": catalog,
    "schemas": schemas,
    "volume_path": volume_path,
    "dataset_path": dataset_path
}

print("\nPROJECT CONFIGURATION")
for key, value in project_config.items():
    print(f"{key}: {value}")

# 6. Check uploaded files
print("\nUPLOADED FILES")

display(dbutils.fs.ls(volume_path))

print("\nEnvironment setup completed.")


# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW SCHEMAS IN workspace;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE VOLUME workspace.bronze.raw_files;

# COMMAND ----------

