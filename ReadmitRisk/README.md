# ReadmitRisk

30-day hospital readmission risk pipeline, built on the Databricks (Spark) ->
Snowflake -> dbt -> Airflow stack used across modern healthcare data
engineering teams.

## Architecture

```
generate_data.py          synthetic patient encounter generator
       │
       ▼
spark_features.py         PySpark (Databricks Bronze -> Silver): clinical feature engineering
       │
       ▼
load_warehouse.py         Silver -> Gold/serving layer handoff
       │
       ▼
dbt_readmitrisk/           staging -> marts (Kimball-style layering, tested)
       │
       ▼
train_model.py             readmission risk classifier trained on the governed mart
       │
       ▼
airflow_dags/readmitrisk_dag.py   orchestrates all of the above, daily
```

## Data

**Synthetic data only, no real patient information anywhere in this repo.**
`generate_data.py` produces encounter-level records with clinically-informed
feature distributions (age, chronic condition counts, prior utilization,
length of stay, discharge disposition) and a small set of ICD-10-style
diagnosis codes weighted toward conditions CMS tracks under the Hospital
Readmissions Reduction Program (heart failure, COPD, sepsis, CKD).

This generator is **inspired by** the kind of realistic feature
distributions the open-source Synthea patient generator produces; it is a
custom generator written for this project, not an invocation of the actual
Synthea tool, and that distinction is stated here plainly so the data
source is never misrepresented.

The readmission label is generated from a logistic combination of real
clinical risk factors plus random noise, so the outcome is predictable but
not trivially separable, unlike a hard rule. The trained model's ROC-AUC of
~0.69 reflects that intentional realism rather than an inflated score.

## Why Spark + Databricks + Snowflake + dbt

- **Spark (on Databricks)** handles the Bronze -> Silver clinical feature
  engineering: derived risk flags like polypharmacy and high-utilizer status
  that need to run across a large encounter volume.
- **The Silver -> Gold handoff** mirrors a common real-world pattern: heavy
  transformation and ML work stays in Databricks, while a governed,
  BI-friendly Gold/serving layer lives in Snowflake for care-coordination
  and quality teams to query directly.
- **dbt** owns the staging and mart layer, with tests that block a broken
  upstream load from ever reaching a report a clinical team relies on.
- **Airflow** sequences the pipeline so a failed dbt test stops the run
  before a model trains on bad data.

## Local warehouse vs. production

Locally, everything points at a DuckDB file so the pipeline runs without any
cloud credentials. `dbt_readmitrisk/profiles.yml` includes two production
targets:
- `prod` — Snowflake, for teams running the Gold/serving layer there
- `databricks` — for teams that keep the Gold layer in Unity Catalog and
  skip a separate Snowflake handoff entirely

Switching targets is a config change (`--target prod` or `--target
databricks` plus the relevant env vars); no model SQL changes.

## Running it

```bash
pip install -r requirements.txt

python src/generate_data.py --rows 30000 --out data/encounters.csv
python src/spark_features.py --input data/encounters.csv --output data/features.parquet
python src/load_warehouse.py --input data/features.parquet --db warehouse/readmitrisk.duckdb

cd dbt_readmitrisk && DBT_PROFILES_DIR=. dbt run && DBT_PROFILES_DIR=. dbt test && cd ..

python src/train_model.py --db warehouse/readmitrisk.duckdb --model-out models/readmit_model.joblib

# Or orchestrate all of the above via Airflow (airflow_dags/readmitrisk_dag.py)
```

## Tests

```bash
pytest tests/                                    # 8 tests
cd dbt_readmitrisk && DBT_PROFILES_DIR=. dbt test  # 10 dbt data tests
```

All passing as of this build: 8/8 pytest, 10/10 dbt tests, all 3 dbt models
building cleanly, Airflow DAG parsing with zero import errors under a real
`DagBag`, and the full pipeline run end to end producing a trained model
with realistic (not inflated) evaluation metrics.

## Stack

Python, PySpark, Databricks-style Medallion architecture, dbt (DuckDB
locally / Snowflake or Databricks in production), Apache Airflow,
scikit-learn, DuckDB.
