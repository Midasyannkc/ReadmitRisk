"""
load_warehouse.py

Loads the Spark (Databricks Silver-layer) feature output into the warehouse
layer dbt models sit on top of. Locally this is a DuckDB file so the pipeline
runs without cloud credentials.

In production this represents the Databricks -> Snowflake handoff: the
Silver-layer Delta table (feature-engineered encounters) gets loaded into a
Snowflake Gold/serving layer for BI and reporting consumption, while
Databricks keeps ownership of the heavier Spark transformation and ML
training work. Only this loader changes for production; the dbt models,
Spark job, and Airflow DAG are unaffected.

Usage:
    python src/load_warehouse.py --input data/features.parquet --db warehouse/readmitrisk.duckdb
"""
import argparse
import os
import duckdb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/features.parquet")
    parser.add_argument("--db", type=str, default="warehouse/readmitrisk.duckdb")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.db), exist_ok=True)
    con = duckdb.connect(args.db)
    con.execute("CREATE SCHEMA IF NOT EXISTS raw")
    con.execute(f"""
        CREATE OR REPLACE TABLE raw.encounters AS
        SELECT * FROM read_parquet('{args.input}')
    """)
    count = con.execute("SELECT COUNT(*) FROM raw.encounters").fetchone()[0]
    print(f"Loaded {count:,} rows into raw.encounters in {args.db}")
    con.close()


if __name__ == "__main__":
    main()
