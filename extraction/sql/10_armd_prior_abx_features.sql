WITH
exposure_groups(exposure_group) AS (
    VALUES
        ('any_recorded_antimicrobial'),('antipseudomonal_beta_lactam'),
        ('carbapenem'),('fluoroquinolone'),('aminoglycoside'),('anti_mrsa'),
        ('meropenem'),('imipenem'),('ceftazidime'),('cefepime'),
        ('piperacillin_tazobactam'),('ciprofloxacin'),('tobramycin'),('amikacin')
),
windows(window_label,window_days) AS (
    VALUES ('7d',7),('30d',30),('90d',90),('180d',180),
           ('365d',365),('730d',730),('all_prior',NULL::int)
),
current_rows AS (
    SELECT
        m.anon_id::text AS patient_id,m.order_proc_id_coded,
        CASE WHEN m.order_time_jittered_utc_shifted ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}'
             THEN m.order_time_jittered_utc_shifted::timestamp END AS t0,
        CASE WHEN m.antibiotic IN (
            'meropenem','imipenem','ceftazidime','cefepime',
            'piperacillin_tazobactam','ciprofloxacin','tobramycin','amikacin'
        ) THEN m.antibiotic END AS target_drug,
        CASE UPPER(COALESCE(m.clsi_2022_pheno,m.ast_pheno))
            WHEN 'SUSCEPTIBLE' THEN 'S' WHEN 'INTERMEDIATE' THEN 'I' WHEN 'RESISTANT' THEN 'R'
        END AS ast
    FROM public.microbiology_cohort m
    WHERE m.culture_description='RESPIRATORY_TRACT'
      AND UPPER(TRIM(m.organism)) IN (
          'PSEUDOMONAS AERUGINOSA','PSEUDOMONAS AERUGINOSA (MUCOID)'
      )
),
eligible_events AS (
    SELECT
        c.patient_id,c.order_proc_id_coded,
        'armd:' || c.order_proc_id_coded::text AS analysis_event_id,
        MIN(c.t0) AS t0
    FROM current_rows c
    JOIN public.demographics_deid d
      ON d.anon_id=c.patient_id AND d.order_proc_id_coded=c.order_proc_id_coded
    WHERE c.t0 IS NOT NULL AND c.target_drug IS NOT NULL AND c.ast IS NOT NULL
      AND d.age IN (
          '18-24 years','25-34 years','35-44 years','45-54 years',
          '55-64 years','65-74 years','75-84 years','85-89 years','above 90'
      )
    GROUP BY 1,2,3
),
abx_rows AS (
    SELECT
        e.patient_id,e.analysis_event_id,
        a.medication_name,a.drug_class,
        a.last_dose_dt_shifted,
        a.last_dose_to_culture::numeric AS days_before_t0
    FROM eligible_events e
    JOIN public.prior_abx_deid a
      ON a.anon_id=e.patient_id AND a.order_proc_id_coded=e.order_proc_id_coded
    WHERE a.last_dose_to_culture ~ '^[0-9]+([.][0-9]+)?$'
      AND a.last_dose_to_culture::numeric>0
      AND a.last_dose_dt_shifted ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}'
      AND a.last_dose_dt_shifted::date<e.t0::date
),
mapped AS (
    SELECT a.*,g.exposure_group
    FROM abx_rows a
    CROSS JOIN LATERAL (
        SELECT 'any_recorded_antimicrobial'::text AS exposure_group
        UNION ALL SELECT 'meropenem' WHERE a.medication_name LIKE 'MEROPENEM%'
        UNION ALL SELECT 'imipenem' WHERE a.medication_name LIKE 'IMIPENEM%'
        UNION ALL SELECT 'ceftazidime' WHERE a.medication_name LIKE 'CEFTAZIDIME%'
        UNION ALL SELECT 'cefepime' WHERE a.medication_name='CEFEPIME'
        UNION ALL SELECT 'piperacillin_tazobactam' WHERE a.medication_name='PIPERACILLIN-TAZOBACTAM'
        UNION ALL SELECT 'ciprofloxacin' WHERE a.medication_name='CIPROFLOXACIN'
        UNION ALL SELECT 'tobramycin' WHERE a.medication_name='TOBRAMYCIN'
        UNION ALL SELECT 'amikacin' WHERE a.medication_name='AMIKACIN'
        UNION ALL SELECT 'antipseudomonal_beta_lactam' WHERE a.medication_name IN (
            'PIPERACILLIN-TAZOBACTAM','CEFEPIME','CEFTAZIDIME','MEROPENEM','IMIPENEM','AZTREONAM',
            'CEFTAZIDIME-AVIBACTAM','CEFTOLOZANE-TAZOBACTAM','IMIPENEM-RELEBACTAM',
            'MEROPENEM-VABORBACTAM','CEFIDEROCOL'
        )
        UNION ALL SELECT 'carbapenem' WHERE a.drug_class='carbapenem'
            OR a.medication_name LIKE 'MEROPENEM%' OR a.medication_name LIKE 'IMIPENEM%'
        UNION ALL SELECT 'fluoroquinolone' WHERE a.drug_class='fluoroquinolone'
        UNION ALL SELECT 'aminoglycoside' WHERE a.drug_class='aminoglycoside'
        UNION ALL SELECT 'anti_mrsa' WHERE a.medication_name IN (
            'VANCOMYCIN','LINEZOLID','DAPTOMYCIN','CEFTAROLINE','TEDIZOLID','DALBAVANCIN'
        )
    ) g
),
history_events AS (
    SELECT
        patient_id,analysis_event_id,exposure_group,medication_name,
        last_dose_dt_shifted || '|' || medication_name || '|' || days_before_t0::text AS exposure_event_key,
        days_before_t0
    FROM mapped
    GROUP BY 1,2,3,4,5,6
),
last_exposure AS (
    SELECT analysis_event_id,exposure_group,MIN(days_before_t0) AS days_since_last_exposure
    FROM history_events GROUP BY 1,2
),
event_groups AS (
    SELECT e.patient_id,e.analysis_event_id,g.exposure_group
    FROM eligible_events e CROSS JOIN exposure_groups g
)
SELECT
    'armd_mgb' AS source_database,
    eg.patient_id,eg.analysis_event_id,eg.exposure_group,
    w.window_label,w.window_days,
    COUNT(h.exposure_event_key) AS prior_abx_event_count,
    COUNT(DISTINCT h.medication_name) AS prior_abx_distinct_drug_count,
    COUNT(h.exposure_event_key)>0 AS prior_abx_any,
    l.days_since_last_exposure,
    NULL::numeric AS summed_course_exposure_days,
    0 AS invalid_interval_count,
    'last_dose_date_strictly_before_t0;same_day_excluded' AS exposure_availability_rule,
    'medication_last_dose_date_level' AS exposure_event_resolution_rule
FROM event_groups eg
CROSS JOIN windows w
LEFT JOIN history_events h
  ON h.analysis_event_id=eg.analysis_event_id AND h.exposure_group=eg.exposure_group
 AND (w.window_days IS NULL OR h.days_before_t0<=w.window_days)
LEFT JOIN last_exposure l
  ON l.analysis_event_id=eg.analysis_event_id AND l.exposure_group=eg.exposure_group
GROUP BY eg.patient_id,eg.analysis_event_id,eg.exposure_group,w.window_label,w.window_days,l.days_since_last_exposure
ORDER BY eg.patient_id,eg.analysis_event_id,eg.exposure_group,w.window_days NULLS LAST;
