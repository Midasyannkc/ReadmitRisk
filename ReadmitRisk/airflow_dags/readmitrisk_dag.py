"""
readmitrisk_dag.py

Airflow DAG orchestrating the ReadmitRisk pipeline:
  Spark feature engineering -> load warehouse -> dbt run -> dbt test
  -> train readmission risk model

Same fail-fast pattern as TxnGuard: a dbt test failure stops the pipeline
before a model trains on unvalidated data.
"""
from datetime import datetime, timedelta

from airflow import DAG
try:
    from airflow.providers.standard.operators.bash import BashOperator
except ImportError:
    from airflow.operators.bash import BashOperator

REPO_ROOT = "{{ var.value.get('readmitrisk_repo_root', '/opt/airflow/repo/ReadmitRisk') }}"

default_args = {
    "owner": "data-engineering",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}

with DAG(
    dag_id="readmitrisk_pipeline",
    description="30-day readmission risk pipeline: Spark -> warehouse -> dbt -> model",
    default_args=default_args,
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["readmitrisk", "healthcare"],
) as dag:

    spark_feature_engineering = BashOperator(
        task_id="spark_feature_engineering",
        bash_command=(
            f"cd {REPO_ROOT} && "
            "python3 src/spark_features.py "
            "--input data/encounters.csv "
            "--output data/features.parquet"
        ),
    )

    load_warehouse = BashOperator(
        task_id="load_warehouse",
        bash_command=(
            f"cd {REPO_ROOT} && "
            "python3 src/load_warehouse.py "
            "--input data/features.parquet "
            "--db warehouse/readmitrisk.duckdb"
        ),
    )

    dbt_run = BashOperator(
        task_id="dbt_run",
        bash_command=(
            f"cd {REPO_ROOT}/dbt_readmitrisk && "
            "DBT_PROFILES_DIR=. dbt run --target dev"
        ),
    )

    dbt_test = BashOperator(
        task_id="dbt_test",
        bash_command=(
            f"cd {REPO_ROOT}/dbt_readmitrisk && "
            "DBT_PROFILES_DIR=. dbt test --target dev"
        ),
    )

    train_model = BashOperator(
        task_id="train_readmission_model",
        bash_command=(
            f"cd {REPO_ROOT} && "
            "python3 src/train_model.py "
            "--db warehouse/readmitrisk.duckdb "
            "--model-out models/readmit_model.joblib"
        ),
    )

    spark_feature_engineering >> load_warehouse >> dbt_run >> dbt_test >> train_model
