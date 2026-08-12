"""
generate_data.py

Generates synthetic hospital encounter data for 30-day readmission risk
modeling. No real patient data is used anywhere in this project.

This generator is inspired by the kind of clinically-realistic feature
distributions the open-source Synthea patient generator produces (age,
chronic condition counts, prior utilization, length of stay), but it is a
custom generator written for this project, not an invocation of the actual
Synthea tool. That distinction is stated plainly here and in the README so
nobody mistakes this for real or Synthea-sourced data.

Usage:
    python src/generate_data.py --rows 30000 --out data/encounters.csv
"""
import argparse
import numpy as np
import pandas as pd

# A small, illustrative set of ICD-10-style primary diagnosis codes weighted
# toward conditions with well-documented high readmission risk (heart
# failure, COPD, sepsis) alongside lower-risk conditions.
DIAGNOSES = {
    "I50.9": ("Heart failure, unspecified", 0.28),
    "J44.1": ("COPD with acute exacerbation", 0.24),
    "A41.9": ("Sepsis, unspecified organism", 0.30),
    "E11.9": ("Type 2 diabetes without complications", 0.14),
    "N18.3": ("Chronic kidney disease, stage 3", 0.20),
    "K80.2": ("Gallstones without cholecystitis", 0.05),
    "S72.001A": ("Fracture of femur, initial encounter", 0.10),
    "M54.5": ("Low back pain", 0.03),
}

DISPOSITIONS = ["Home", "Home Health Care", "Skilled Nursing Facility", "Rehab Facility", "AMA"]
INSURANCE = ["Medicare", "Medicaid", "Private", "Uninsured"]


def generate(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    diag_codes = list(DIAGNOSES.keys())
    diag_base_risk = np.array([DIAGNOSES[c][1] for c in diag_codes])
    diag_weights = diag_base_risk / diag_base_risk.sum()

    records = []
    for i in range(rows):
        age = int(np.clip(rng.normal(64, 17), 18, 98))
        gender = str(rng.choice(["F", "M"]))
        diagnosis = str(rng.choice(diag_codes, p=diag_weights))
        base_risk = DIAGNOSES[diagnosis][1]

        num_prior_admissions_12mo = int(rng.poisson(0.6 + base_risk * 2))
        num_chronic_conditions = int(np.clip(rng.poisson(1.5 + age / 40), 0, 12))
        num_medications = int(np.clip(rng.poisson(4 + num_chronic_conditions * 1.3), 0, 30))
        length_of_stay = int(np.clip(rng.gamma(shape=2.0, scale=1.5 + base_risk * 3), 1, 45))
        insurance = str(rng.choice(INSURANCE, p=[0.45, 0.20, 0.30, 0.05]))
        discharge_disposition = str(rng.choice(
            DISPOSITIONS,
            p=[0.55, 0.15, 0.15, 0.10, 0.05] if base_risk < 0.2 else [0.35, 0.20, 0.25, 0.15, 0.05],
        ))

        # Logistic-style readmission risk built from real clinical risk
        # factors, plus noise, so the label is predictable but not trivially
        # separable (unlike a hard rule).
        logit = (
            -2.6
            + base_risk * 4.0
            + num_prior_admissions_12mo * 0.55
            + num_chronic_conditions * 0.18
            + (length_of_stay > 7) * 0.4
            + (discharge_disposition == "AMA") * 1.1
            + (insurance == "Uninsured") * 0.3
            + (age > 75) * 0.25
            + rng.normal(0, 0.9)
        )
        prob_readmit = 1 / (1 + np.exp(-logit))
        readmitted_30d = int(rng.random() < prob_readmit)

        records.append({
            "encounter_id": f"E{i:08d}",
            "patient_id": f"P{rng.integers(10**6, 10**7 - 1)}",
            "age": age,
            "gender": gender,
            "primary_diagnosis_code": diagnosis,
            "primary_diagnosis_desc": DIAGNOSES[diagnosis][0],
            "num_prior_admissions_12mo": num_prior_admissions_12mo,
            "num_chronic_conditions": num_chronic_conditions,
            "num_medications": num_medications,
            "length_of_stay_days": length_of_stay,
            "discharge_disposition": discharge_disposition,
            "insurance_type": insurance,
            "readmitted_30d": readmitted_30d,
        })

    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/encounters.csv")
    args = parser.parse_args()

    df = generate(args.rows, args.seed)
    df.to_csv(args.out, index=False)
    rate = df["readmitted_30d"].mean()
    print(f"Wrote {len(df):,} rows to {args.out} (30-day readmission rate: {rate:.1%})")
