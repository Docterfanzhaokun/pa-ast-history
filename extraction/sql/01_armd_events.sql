WITH RECURSIVE
pa_rows AS (
    SELECT
        m.anon_id::text AS patient_id,
        m.pat_enc_csn_id_coded,
        m.order_proc_id_coded,
        CASE
            WHEN m.order_time_jittered_utc_shifted ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}'
            THEN m.order_time_jittered_utc_shifted::timestamp
        END AS t0,
        m.organism,
        CASE WHEN m.antibiotic IN (
            'meropenem','imipenem','ceftazidime','cefepime',
            'piperacillin_tazobactam','ciprofloxacin','tobramycin','amikacin'
        ) THEN m.antibiotic END AS target_drug,
        CASE UPPER(COALESCE(m.clsi_2022_pheno,m.ast_pheno))
            WHEN 'SUSCEPTIBLE' THEN 'S'
            WHEN 'INTERMEDIATE' THEN 'I'
            WHEN 'RESISTANT' THEN 'R'
        END AS ast_normalized
    FROM public.microbiology_cohort m
    WHERE m.culture_description = 'RESPIRATORY_TRACT'
      AND UPPER(TRIM(m.organism)) IN (
          'PSEUDOMONAS AERUGINOSA',
          'PSEUDOMONAS AERUGINOSA (MUCOID)'
      )
),
demographics AS (
    SELECT
        anon_id::text AS patient_id,
        order_proc_id_coded,
        MAX(age) AS age_group_raw,
        MAX(gender) AS sex_raw
    FROM public.demographics_deid
    GROUP BY 1,2
),
ward AS (
    SELECT
        anon_id::text AS patient_id,
        order_proc_id_coded,
        BOOL_OR(COALESCE(hosp_ward_ip,false)) AS inpatient,
        BOOL_OR(COALESCE(hosp_ward_op,false)) AS outpatient,
        BOOL_OR(COALESCE(hosp_ward_er,false)) AS emergency,
        BOOL_OR(COALESCE(hosp_ward_uc,false)) AS urgent_care
    FROM public.ward_type_deid
    GROUP BY 1,2
),
event_base AS (
    SELECT
        p.patient_id,
        p.order_proc_id_coded::text AS culture_id,
        'armd:' || p.order_proc_id_coded::text AS analysis_event_id,
        CASE WHEN COUNT(DISTINCT p.pat_enc_csn_id_coded) = 1
             THEN MAX(p.pat_enc_csn_id_coded)::text END AS encounter_id,
        COUNT(DISTINCT p.pat_enc_csn_id_coded) AS encounter_id_count,
        MIN(p.t0) AS t0,
        COUNT(*) AS source_row_count,
        COUNT(DISTINCT p.organism) AS organism_variant_count,
        COUNT(DISTINCT p.target_drug) AS target_drug_tested_count,
        COUNT(DISTINCT p.target_drug) FILTER (WHERE p.ast_normalized IS NOT NULL)
            AS valid_target_drug_count
    FROM pa_rows p
    GROUP BY 1,2,3
),
eligible AS (
    SELECT
        e.*,
        NULL::numeric AS age_years,
        CASE d.age_group_raw
            WHEN '18-24 years' THEN '18-24'
            WHEN '25-34 years' THEN '25-34'
            WHEN '35-44 years' THEN '35-44'
            WHEN '45-54 years' THEN '45-54'
            WHEN '55-64 years' THEN '55-64'
            WHEN '65-74 years' THEN '65-74'
            WHEN '75-84 years' THEN '75-84'
            WHEN '85-89 years' THEN '85-89'
            WHEN 'above 90' THEN '90+'
        END AS age_group,
        CASE d.sex_raw
            WHEN 'Female' THEN 'female'
            WHEN 'Male' THEN 'male'
            ELSE 'unknown'
        END AS sex,
        'respiratory'::text AS specimen_group,
        'respiratory_unspecified'::text AS specimen_subtype,
        CASE
            WHEN w.inpatient THEN 'inpatient'
            WHEN w.emergency THEN 'emergency'
            WHEN w.urgent_care THEN 'urgent_care'
            WHEN w.outpatient THEN 'outpatient'
            ELSE 'unknown'
        END AS setting_group
    FROM event_base e
    LEFT JOIN demographics d
      ON d.patient_id=e.patient_id AND d.order_proc_id_coded=e.culture_id::bigint
    LEFT JOIN ward w
      ON w.patient_id=e.patient_id AND w.order_proc_id_coded=e.culture_id::bigint
    WHERE e.t0 IS NOT NULL
      AND e.valid_target_drug_count >= 1
      AND d.age_group_raw IN (
          '18-24 years','25-34 years','35-44 years','45-54 years',
          '55-64 years','65-74 years','75-84 years','85-89 years','above 90'
      )
),
ordered AS (
    SELECT
        e.*,
        ROW_NUMBER() OVER (PARTITION BY patient_id ORDER BY t0,culture_id) AS event_sequence_all,
        LAG(t0) OVER (PARTITION BY patient_id ORDER BY t0,culture_id) AS previous_pa_t0
    FROM eligible e
),
episode_walk AS (
    SELECT
        o.*,
        o.t0 AS anchor_14d,
        o.t0 AS anchor_30d,
        true AS index_14d_flag,
        true AS index_30d_flag
    FROM ordered o
    WHERE o.event_sequence_all=1

    UNION ALL

    SELECT
        o.*,
        CASE WHEN o.t0 >= w.anchor_14d + INTERVAL '14 days' THEN o.t0 ELSE w.anchor_14d END,
        CASE WHEN o.t0 >= w.anchor_30d + INTERVAL '30 days' THEN o.t0 ELSE w.anchor_30d END,
        o.t0 >= w.anchor_14d + INTERVAL '14 days',
        o.t0 >= w.anchor_30d + INTERVAL '30 days'
    FROM episode_walk w
    JOIN ordered o
      ON o.patient_id=w.patient_id
     AND o.event_sequence_all=w.event_sequence_all+1
)
SELECT
    'armd_mgb' AS source_database,
    patient_id,
    encounter_id,
    culture_id,
    analysis_event_id,
    t0 AS culture_time_t0,
    t0::date AS culture_date,
    EXTRACT(YEAR FROM t0)::int AS shifted_culture_year,
    true AS date_shifted_flag,
    age_years,
    age_group,
    sex,
    specimen_group,
    specimen_subtype,
    setting_group,
    NULL::text AS current_department_raw,
    source_row_count,
    organism_variant_count,
    encounter_id_count,
    target_drug_tested_count,
    valid_target_drug_count,
    event_sequence_all,
    EXTRACT(EPOCH FROM (t0-previous_pa_t0))/86400.0 AS days_since_previous_pa,
    index_14d_flag,
    index_30d_flag
FROM episode_walk
ORDER BY patient_id,t0,culture_id;
