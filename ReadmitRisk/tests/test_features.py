"""
Unit tests for the data generator and Spark feature engineering logic.
Run with: pytest tests/
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from pyspark.sql import SparkSession

from src.generate_data import generate, DIAGNOSES
from src.spark_features import engineer_features


@pytest.fixture(scope="module")
def spark():
    spark = (
        SparkSession.builder.appName("ReadmitRiskTests")
        .master("local[2]")
        .getOrCreate()
    )
    yield spark
    spark.stop()


def test_generate_data_shape_and_columns():
    df = generate(rows=1000, seed=1)
    assert len(df) == 1000
    expected_cols = {
        "encounter_id", "patient_id", "age", "gender", "primary_diagnosis_code",
        "primary_diagnosis_desc", "num_prior_admissions_12mo", "num_chronic_conditions",
        "num_medications", "length_of_stay_days", "discharge_disposition",
        "insurance_type", "readmitted_30d",
    }
    assert expected_cols.issubset(set(df.columns))


def test_generate_data_diagnosis_codes_valid():
    df = generate(rows=2000, seed=2)
    assert set(df["primary_diagnosis_code"].unique()).issubset(set(DIAGNOSES.keys()))


def test_generate_data_age_bounds():
    df = generate(rows=2000, seed=3)
    assert df["age"].between(18, 98).all()


def test_generate_data_readmission_label_binary():
    df = generate(rows=2000, seed=4)
    assert set(df["readmitted_30d"].unique()).issubset({0, 1})


def test_generate_data_readmission_rate_plausible():
    # Real-world 30-day readmission rates for high-risk conditions like heart
    # failure typically run 15-25%; this synthetic set deliberately skews
    # higher since it oversamples high-risk diagnoses, but should stay well
    # under 100% and above 0% for a meaningful signal to exist.
    df = generate(rows=5000, seed=5)
    rate = df["readmitted_30d"].mean()
    assert 0.05 < rate < 0.75


def test_engineer_features_adds_expected_columns(spark):
    pdf = generate(rows=300, seed=6)
    sdf = spark.createDataFrame(pdf)
    result = engineer_features(sdf)

    expected_new_cols = {
        "high_utilizer", "polypharmacy_flag", "extended_stay_flag",
        "risk_diagnosis_flag", "age_band", "discharged_against_medical_advice",
    }
    assert expected_new_cols.issubset(set(result.columns))
    assert result.count() == 300


def test_engineer_features_polypharmacy_flag_correct(spark):
    pdf = generate(rows=500, seed=7)
    sdf = spark.createDataFrame(pdf)
    result = engineer_features(sdf).toPandas()

    high_med = result[result["num_medications"] >= 10]
    low_med = result[result["num_medications"] < 10]
    assert (high_med["polypharmacy_flag"] == 1).all()
    assert (low_med["polypharmacy_flag"] == 0).all()


def test_engineer_features_age_band_buckets_correct(spark):
    pdf = generate(rows=500, seed=8)
    sdf = spark.createDataFrame(pdf)
    result = engineer_features(sdf).toPandas()

    assert (result[result["age"] < 40]["age_band"] == "18-39").all()
    assert (result[result["age"] >= 80]["age_band"] == "80+").all()
