"""
spark_features.py

PySpark job: Bronze -> Silver feature engineering for hospital encounter
data. In production this runs on Databricks against a Unity Catalog volume;
locally it runs against a local Spark session reading/writing Parquet so the
transformation logic can be tested without a cluster.

Usage:
    python src/spark_features.py --input data/encounters.csv --output data/features.parquet
"""
import argparse
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def build_spark(app_name: str = "ReadmitRiskFeatureEngineering") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def engineer_features(df):
    """
    Adds clinically-relevant derived features:
      - high_utilizer: 2+ admissions in the prior 12 months
      - polypharmacy_flag: 10+ active medications, a known readmission risk
        factor in the clinical literature
      - extended_stay_flag: length of stay over 7 days
      - risk_diagnosis_flag: primary diagnosis is one of the conditions
        CMS tracks under the Hospital Readmissions Reduction Program
      - age_band: bucketed age for use in dimensional marts
      - discharged_against_medical_advice: disposition == AMA, a strong
        readmission predictor
    """
    hrrp_conditions = ["I50.9", "J44.1", "A41.9", "N18.3"]

    df = (
        df.withColumn("high_utilizer", (F.col("num_prior_admissions_12mo") >= 2).cast("int"))
        .withColumn("polypharmacy_flag", (F.col("num_medications") >= 10).cast("int"))
        .withColumn("extended_stay_flag", (F.col("length_of_stay_days") > 7).cast("int"))
        .withColumn(
            "risk_diagnosis_flag",
            F.col("primary_diagnosis_code").isin(hrrp_conditions).cast("int"),
        )
        .withColumn(
            "age_band",
            F.when(F.col("age") < 40, "18-39")
            .when(F.col("age") < 65, "40-64")
            .when(F.col("age") < 80, "65-79")
            .otherwise("80+"),
        )
        .withColumn(
            "discharged_against_medical_advice",
            (F.col("discharge_disposition") == "AMA").cast("int"),
        )
    )
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/encounters.csv")
    parser.add_argument("--output", type=str, default="data/features.parquet")
    args = parser.parse_args()

    spark = build_spark()
    raw = spark.read.option("header", True).option("inferSchema", True).csv(args.input)
    enriched = engineer_features(raw)
    enriched.write.mode("overwrite").parquet(args.output)

    total = enriched.count()
    readmitted = enriched.filter(F.col("readmitted_30d") == 1).count()
    print(f"Wrote {total:,} feature rows ({readmitted:,} readmitted within 30 days) to {args.output}")
    spark.stop()


if __name__ == "__main__":
    main()
