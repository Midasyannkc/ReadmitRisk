-- Diagnosis-level rollup: the table a care-coordination or quality team
-- actually queries to prioritize which patient population to intervene on.

select
    primary_diagnosis_code,
    primary_diagnosis_desc,
    count(*)                                          as total_encounters,
    sum(readmitted_30d)                                as readmitted_count,
    round(avg(readmitted_30d) * 100, 1)                as readmission_rate_pct,
    round(avg(composite_risk_points), 2)               as avg_composite_risk_points,
    round(avg(length_of_stay_days), 1)                 as avg_length_of_stay_days,
    round(avg(num_prior_admissions_12mo), 2)           as avg_prior_admissions_12mo
from {{ ref('fct_encounters') }}
group by primary_diagnosis_code, primary_diagnosis_desc
order by readmission_rate_pct desc
