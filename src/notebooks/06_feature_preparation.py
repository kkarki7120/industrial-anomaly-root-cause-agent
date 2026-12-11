# Databricks notebook source

# ============================================================
# NOTEBOOK 06: ML FEATURE PREPARATION
# Project: Industrial Anomaly Detection
# ============================================================

from pyspark.sql import functions as F
from pyspark.sql.window import Window

CATALOG = "workspace"

SOURCE_TABLE = (
    f"{CATALOG}.gold.machine_features"
)

TRAIN_TABLE = (
    f"{CATALOG}.gold.machine_ml_train"
)

TEST_TABLE = (
    f"{CATALOG}.gold.machine_ml_test"
)

RANDOM_SEED = 42
TRAIN_RATIO = 0.80

df = spark.table(SOURCE_TABLE)

print("Source:", SOURCE_TABLE)
print("Total records:", df.count())

display(df.limit(5))


# COMMAND ----------


# Features available to the models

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

CATEGORICAL_FEATURES = [
    "type"
]

TARGET_COLUMN = "machine_failure"

# Only retain model inputs and target
selected_columns = (
    NUMERIC_FEATURES +
    CATEGORICAL_FEATURES +
    [TARGET_COLUMN, "udi"]
)

ml_df = df.select(*selected_columns)

print("Selected features:")
print(NUMERIC_FEATURES + CATEGORICAL_FEATURES)

print("\nTarget:", TARGET_COLUMN)

print("\nExcluded:")
print([
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf",
    "failure_mode_count",
    "product_id"
])

display(ml_df.limit(10))


# COMMAND ----------


# Check required columns
required = (
    NUMERIC_FEATURES +
    CATEGORICAL_FEATURES +
    [TARGET_COLUMN, "udi"]
)

missing = [
    c for c in required
    if c not in ml_df.columns
]

if missing:
    raise ValueError(
        f"Missing ML columns: {missing}"
    )

# Check null values
for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]:

    null_count = ml_df.filter(
        F.col(column).isNull()
    ).count()

    if null_count > 0:
        raise ValueError(
            f"Null values found in {column}: {null_count}"
        )

# Check target labels
invalid_labels = ml_df.filter(
    ~F.col(TARGET_COLUMN).isin(0, 1)
).count()

if invalid_labels > 0:
    raise ValueError(
        "Invalid machine_failure labels found."
    )

# Check unique identifiers
total = ml_df.count()
unique_ids = ml_df.select("udi").distinct().count()

if total != unique_ids:
    raise ValueError("Duplicate UDI records found.")

print("ML dataset validation passed.")
print("Total records:", total)
print("Unique UDI:", unique_ids)


# COMMAND ----------


# ============================================================
# STRATIFIED TRAIN / TEST SPLIT
# ============================================================

# Count records per target class
class_window = Window.partitionBy(
    TARGET_COLUMN
)

# Random ordering within each class
random_window = (
    Window
    .partitionBy(TARGET_COLUMN)
    .orderBy(F.rand(RANDOM_SEED))
)

split_df = (
    ml_df
    .withColumn(
        "_class_count",
        F.count("*").over(class_window)
    )
    .withColumn(
        "_row_number",
        F.row_number().over(random_window)
    )
    .withColumn(
        "_train_limit",
        F.round(
            F.col("_class_count") * TRAIN_RATIO
        ).cast("integer")
    )
    .withColumn(
        "_dataset_split",
        F.when(
            F.col("_row_number") <= F.col("_train_limit"),
            "train"
        ).otherwise("test")
    )
)

train_df = (
    split_df
    .filter(F.col("_dataset_split") == "train")
    .drop(
        "_class_count",
        "_row_number",
        "_train_limit",
        "_dataset_split"
    )
)

test_df = (
    split_df
    .filter(F.col("_dataset_split") == "test")
    .drop(
        "_class_count",
        "_row_number",
        "_train_limit",
        "_dataset_split"
    )
)

print("Training records:", train_df.count())
print("Testing records:", test_df.count())


# COMMAND ----------


# ============================================================
# VERIFY STRATIFIED DISTRIBUTION
# ============================================================

def show_distribution(data, dataset_name):

    print(f"\n{dataset_name} DISTRIBUTION")

    distribution = (
        data.groupBy(TARGET_COLUMN)
        .agg(
            F.count("*").alias("records")
        )
        .withColumn(
            "percentage",
            F.round(
                F.col("records") * 100 /
                F.sum("records").over(
                    Window.partitionBy()
                ),
                2
            )
        )
        .orderBy(TARGET_COLUMN)
    )

    display(distribution)


show_distribution(train_df, "TRAINING")

show_distribution(test_df, "TESTING")


# COMMAND ----------


# ============================================================
# SAVE PREPARED DATASETS
# ============================================================

(
    train_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TRAIN_TABLE)
)

(
    test_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TEST_TABLE)
)

print("Training table:", TRAIN_TABLE)
print("Testing table:", TEST_TABLE)

print("Training count:", spark.table(TRAIN_TABLE).count())
print("Testing count:", spark.table(TEST_TABLE).count())

print("ML datasets saved successfully.")


# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT 'Training' AS dataset, COUNT(*) AS records
# MAGIC FROM workspace.gold.machine_ml_train
# MAGIC
# MAGIC UNION ALL
# MAGIC
# MAGIC SELECT 'Testing', COUNT(*)
# MAGIC FROM workspace.gold.machine_ml_test;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     machine_failure,
# MAGIC     COUNT(*) AS records,
# MAGIC     ROUND(
# MAGIC         COUNT(*) * 100.0 /
# MAGIC         SUM(COUNT(*)) OVER (),
# MAGIC         2
# MAGIC     ) AS percentage
# MAGIC FROM workspace.gold.machine_ml_train
# MAGIC GROUP BY machine_failure
# MAGIC ORDER BY machine_failure;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     machine_failure,
# MAGIC     COUNT(*) AS records,
# MAGIC     ROUND(
# MAGIC         COUNT(*) * 100.0 /
# MAGIC         SUM(COUNT(*)) OVER (),
# MAGIC         2
# MAGIC     ) AS percentage
# MAGIC FROM workspace.gold.machine_ml_test
# MAGIC GROUP BY machine_failure
# MAGIC ORDER BY machine_failure;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT COUNT(*) AS overlapping_records
# MAGIC FROM workspace.gold.machine_ml_train t
# MAGIC INNER JOIN workspace.gold.machine_ml_test s
# MAGIC ON t.udi = s.udi;
# MAGIC

# COMMAND ----------

