"""
train_model.py

Trains a 30-day readmission risk classifier on the dbt-modeled fact table
(fct_encounters). Uses a random forest for a reasonable balance of accuracy
and explainability (feature importances a care-coordination team can
actually discuss), rather than a black-box model, since this kind of model
needs to be defensible in a clinical setting.

Usage:
    python src/train_model.py --db warehouse/readmitrisk.duckdb --model-out models/readmit_model.joblib
"""
import argparse
import os
import duckdb
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

NUMERIC_COLS = [
    "age",
    "num_prior_admissions_12mo",
    "num_chronic_conditions",
    "num_medications",
    "length_of_stay_days",
    "composite_risk_points",
]
CATEGORICAL_COLS = ["gender", "primary_diagnosis_code", "discharge_disposition", "insurance_type"]


def load_training_data(db_path: str) -> pd.DataFrame:
    con = duckdb.connect(db_path, read_only=True)
    cols = ", ".join(NUMERIC_COLS + CATEGORICAL_COLS + ["readmitted_30d"])
    df = con.execute(f"SELECT {cols} FROM fct_encounters").fetchdf()
    con.close()
    return df


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=42, class_weight="balanced"
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])


def train(df: pd.DataFrame):
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df["readmitted_30d"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    report = classification_report(y_test, y_pred, digits=3)
    auc = roc_auc_score(y_test, y_prob)

    return pipeline, report, auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str, default="warehouse/readmitrisk.duckdb")
    parser.add_argument("--model-out", type=str, default="models/readmit_model.joblib")
    args = parser.parse_args()

    df = load_training_data(args.db)
    print(f"Loaded {len(df):,} encounters ({df['readmitted_30d'].mean():.1%} readmitted within 30 days).")

    pipeline, report, auc = train(df)
    print("\nClassification report (held-out test set):")
    print(report)
    print(f"ROC-AUC: {auc:.4f}")

    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    joblib.dump(pipeline, args.model_out)
    print(f"\nSaved model to {args.model_out}")


if __name__ == "__main__":
    main()
