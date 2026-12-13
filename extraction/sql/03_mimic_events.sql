WITH RECURSIVE
pa_rows AS (
    SELECT
        m.subject_id::text AS patient_id,
        m.hadm_id,
        m.micro_specimen_id,
        COALESCE(m.charttime,m.chartdate) AS t0,
        m.isolate_num,
        CASE UPPER(TRIM(m.ab_name))
            WHEN 'MEROPENEM' THEN 'meropenem'
            WHEN 'IMIPENEM' THEN 'imipenem'
            WHEN 'CEFTAZIDIME' THEN 'ceftazidime'
            WHEN 'CEFEPIME' THEN 'cefepime'
            WHEN 'PIPERACILLIN/TAZO' THEN 'piperacillin_tazobactam'
            WHEN 'CIPROFLOXACIN' THEN 'ciprofloxacin'
            WHEN 'TOBRAMYCIN' THEN 'tobramycin'
            WHEN 'AMIKACIN' THEN 'amikacin'
        END AS target_drug,
        CASE UPPER(TRIM(m.interpretation))
            WHEN 'S' THEN 'S' WHEN 'I' THEN 'I' WHEN 'R' THEN 'R'
        END AS ast_normalized,
        m.spec_type_desc
    FROM mimiciv_hosp.microbiologyevents m
    WHERE UPPER(TRIM(m.org_name))='PSEUDOMONAS AERUGINOSA'
      AND m.spec_type_desc IN (
          'SPUTUM','BRONCHOALVEOLAR LAVAGE','BRONCHIAL WASHINGS',
          'Mini-BAL','TRACHEAL ASPIRATE','BRONCHIAL BRUSH'
      )
),
event_base AS (
    SELECT
        patient_id,
        micro_specimen_id::text AS culture_id,
        'mimic:' || micro_specimen_id::text AS analysis_event_id,
        CASE WHEN COUNT(DISTINCT hadm_id)=1 THEN MAX(hadm_id)::text END AS encounter_id,
        COUNT(DISTINCT hadm_id) AS encounter_id_count,
        MIN(t0) AS t0,
        COUNT(*) AS source_row_count,
        COUNT(DISTINCT isolate_num) FILTER (WHERE isolate_num IS NOT NULL) AS pa_isolate_count,
        COUNT(DISTINCT target_drug) AS target_drug_tested_count,
        COUNT(DISTINCT target_drug) FILTER (WHERE ast_normalized IS NOT NULL) AS valid_target_drug_count,
        MIN(spec_type_desc) AS specimen_type_raw
    FROM pa_rows
    GROUP BY 1,2,3
),
eligible AS (
    SELECT
        e.*,
        p.anchor_age + EXTRACT(YEAR FROM e.t0)::int - p.anchor_year AS age_years,
        CASE
            WHEN p.anchor_age + EXTRACT(YEAR FROM e.t0)::int - p.anchor_year BETWEEN 18 AND 24 THEN '18-24'
            WHEN p.anchor_age + EXTRACT(YEAR FROM e.t0)::int - p.anchor_year BETWEEN 25 AND 34 THEN '25-34'
            WHEN p.anchor_age + EXTRACT(YEAR FROM e.t0)::int - p.anchor_year BETWEEN 35 AND 44 THEN '35-44'
            WHEN p.anchor_age + EXTRACT(YEAR FROM e.t0)::int - p.anchor_year BETWEEN 45 AND 54 THEN '45-54'
            WHEN p.anchor_age + EXTRACT(YEAR FROM e.t0)::int - p.anchor_year BETWEEN 55 AND 64 THEN '55-64'
            WHEN p.anchor_age + EXTRACT(YEAR FROM e.t0)::int - p.anchor_year BETWEEN 65 AND 74 THEN '65-74'
            WHEN p.anchor_age + EXTRACT(YEAR FROM e.t0)::int - p.anchor_year BETWEEN 75 AND 84 THEN '75-84'
            WHEN p.anchor_age + EXTRACT(YEAR FROM e.t0)::int - p.anchor_year BETWEEN 85 AND 89 THEN '85-89'
            WHEN p.anchor_age + EXTRACT(YEAR FROM e.t0)::int - p.anchor_year >=90 THEN '90+'
        END AS age_group,
        CASE p.gender WHEN 'F' THEN 'female' WHEN 'M' THEN 'male' ELSE 'unknown' END AS sex,
        CASE e.specimen_type_raw
            WHEN 'SPUTUM' THEN 'sputum'
            WHEN 'TRACHEAL ASPIRATE' THEN 'tracheal_aspirate'
            WHEN 'BRONCHOALVEOLAR LAVAGE' THEN 'bal'
            WHEN 'Mini-BAL' THEN 'mini_bal'
            WHEN 'BRONCHIAL WASHINGS' THEN 'bronchial_wash'
            WHEN 'BRONCHIAL BRUSH' THEN 'bronchial_brush'
            ELSE 'other_respiratory'
        END AS specimen_subtype,
        CASE WHEN e.encounter_id IS NOT NULL THEN 'inpatient_linked' ELSE 'unlinked_or_outpatient' END AS setting_group,
        a.admission_type AS current_department_raw
    FROM event_base e
    JOIN mimiciv_hosp.patients p ON p.subject_id=e.patient_id::int
    LEFT JOIN mimiciv_hosp.admissions a ON a.hadm_id=e.encounter_id::int
    WHERE e.t0 IS NOT NULL
      AND e.valid_target_drug_count>=1
      AND p.anchor_age + EXTRACT(YEAR FROM e.t0)::int - p.anchor_year >=18
),
ordered AS (
    SELECT
        e.*,
        ROW_NUMBER() OVER (PARTITION BY patient_id ORDER BY t0,culture_id) AS event_sequence_all,
        LAG(t0) OVER (PARTITION BY patient_id ORDER BY t0,culture_id) AS previous_pa_t0
    FROM eligible e
),
episode_walk AS (
    SELECT o.*,o.t0 AS anchor_14d,o.t0 AS anchor_30d,true AS index_14d_flag,true AS index_30d_flag
    FROM ordered o WHERE event_sequence_all=1
    UNION ALL
    SELECT
        o.*,
        CASE WHEN o.t0>=w.anchor_14d+INTERVAL '14 days' THEN o.t0 ELSE w.anchor_14d END,
        CASE WHEN o.t0>=w.anchor_30d+INTERVAL '30 days' THEN o.t0 ELSE w.anchor_30d END,
        o.t0>=w.anchor_14d+INTERVAL '14 days',
        o.t0>=w.anchor_30d+INTERVAL '30 days'
    FROM episode_walk w
    JOIN ordered o ON o.patient_id=w.patient_id AND o.event_sequence_all=w.event_sequence_all+1
)
SELECT
    'mimiciv' AS source_database,
    patient_id,encounter_id,culture_id,analysis_event_id,
    t0 AS culture_time_t0,t0::date AS culture_date,
    EXTRACT(YEAR FROM t0)::int AS shifted_culture_year,
    true AS date_shifted_flag,
    age_years,age_group,sex,
    'respiratory' AS specimen_group,specimen_subtype,setting_group,current_department_raw,
    source_row_count,pa_isolate_count AS organism_variant_count,encounter_id_count,
    target_drug_tested_count,valid_target_drug_count,event_sequence_all,
    EXTRACT(EPOCH FROM (t0-previous_pa_t0))/86400.0 AS days_since_previous_pa,
    index_14d_flag,index_30d_flag
FROM episode_walk
ORDER BY patient_id,t0,culture_id;
