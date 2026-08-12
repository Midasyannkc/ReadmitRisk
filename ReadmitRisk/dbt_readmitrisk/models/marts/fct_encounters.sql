-- Fact table: one row per encounter, with a governed composite risk score
-- built from the CMS HRRP-aligned risk factors this pipeline tracks.

select
    encounter_id,
    patient_id,
    age,
    age_band,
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
    discharged_against_medical_advice,
    readmitted_30d,
    -- Governed composite risk score: a simple, documented, explainable
    -- point system (not the ML model) that a care-coordination team could
    -- use on its own without waiting on a model score.
    (
        high_utilizer * 2
        + polypharmacy_flag * 1
        + extended_stay_flag * 1
        + risk_diagnosis_flag * 2
        + discharged_against_medical_advice * 3
        + case when age_band = '80+' then 1 else 0 end
    ) as composite_risk_points
from {{ ref('stg_encounters') }}
