-- Staging layer: light cleaning and renaming only, no business logic.

select
    encounter_id,
    patient_id,
    age,
    gender,
    primary_diagnosis_code,
    primary_diagnosis_desc,
    num_prior_admissions_12mo,
    num_chronic_conditions,
    num_medications,
    length_of_stay_days,
    discharge_disposition,
    insurance_type,
    high_utilizer,
    polypharmacy_flag,
    extended_stay_flag,
    risk_diagnosis_flag,
    age_band,
    discharged_against_medical_advice,
    readmitted_30d
from raw.encounters
