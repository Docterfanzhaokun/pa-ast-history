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
current_events AS (
    SELECT
        m.subject_id::text AS patient_id,m.micro_specimen_id,
        'mimic:' || m.micro_specimen_id::text AS analysis_event_id,
        MIN(COALESCE(m.charttime,m.chartdate)) AS t0
    FROM mimiciv_hosp.microbiologyevents m
    JOIN mimiciv_hosp.patients p ON p.subject_id=m.subject_id
    WHERE UPPER(TRIM(m.org_name))='PSEUDOMONAS AERUGINOSA'
      AND m.spec_type_desc IN (
          'SPUTUM','BRONCHOALVEOLAR LAVAGE','BRONCHIAL WASHINGS',
          'Mini-BAL','TRACHEAL ASPIRATE','BRONCHIAL BRUSH'
      )
      AND UPPER(TRIM(m.ab_name)) IN (
          'MEROPENEM','IMIPENEM','CEFTAZIDIME','CEFEPIME',
          'PIPERACILLIN/TAZO','CIPROFLOXACIN','TOBRAMYCIN','AMIKACIN'
      )
      AND UPPER(TRIM(m.interpretation)) IN ('S','I','R')
    GROUP BY m.subject_id,m.micro_specimen_id,p.anchor_age,p.anchor_year
    HAVING p.anchor_age + EXTRACT(YEAR FROM MIN(COALESCE(m.charttime,m.chartdate)))::int-p.anchor_year>=18
),
abx_source AS (
    SELECT DISTINCT
        a.subject_id::text AS patient_id,a.antibiotic,a.route,a.starttime,
        CASE WHEN a.stoptime IS NULL THEN a.starttime
             WHEN a.stoptime<a.starttime THEN a.starttime
             ELSE a.stoptime END AS effective_stoptime,
        a.stoptime IS NOT NULL AND a.stoptime<a.starttime AS invalid_interval,
        MD5(CONCAT_WS('|',a.subject_id::text,a.hadm_id::text,a.antibiotic,a.route,a.starttime::text,a.stoptime::text)) AS course_key
    FROM mimiciv_derived.antibiotic a
    WHERE a.starttime IS NOT NULL
),
mapped_source AS (
    SELECT a.*,g.exposure_group
    FROM abx_source a
    CROSS JOIN LATERAL (
        SELECT 'any_recorded_antimicrobial'::text AS exposure_group
        UNION ALL SELECT 'meropenem' WHERE LOWER(a.antibiotic) LIKE '%meropenem%'
        UNION ALL SELECT 'imipenem' WHERE LOWER(a.antibiotic) LIKE '%imipenem%'
        UNION ALL SELECT 'ceftazidime' WHERE LOWER(a.antibiotic) LIKE '%ceftazidime%'
        UNION ALL SELECT 'cefepime' WHERE LOWER(a.antibiotic) LIKE '%cefepime%'
        UNION ALL SELECT 'piperacillin_tazobactam' WHERE LOWER(a.antibiotic) LIKE '%piperacillin%tazo%'
        UNION ALL SELECT 'ciprofloxacin' WHERE LOWER(a.antibiotic) LIKE '%ciprofloxacin%'
        UNION ALL SELECT 'tobramycin' WHERE LOWER(a.antibiotic) LIKE '%tobramycin%'
        UNION ALL SELECT 'amikacin' WHERE LOWER(a.antibiotic) LIKE '%amikacin%'
        UNION ALL SELECT 'antipseudomonal_beta_lactam' WHERE
            LOWER(a.antibiotic) LIKE ANY (ARRAY[
                '%piperacillin%tazo%','%cefepime%','%ceftazidime%','%meropenem%',
                '%imipenem%','%aztreonam%','%ceftolozane%','%cefiderocol%'
            ])
        UNION ALL SELECT 'carbapenem' WHERE
            LOWER(a.antibiotic) LIKE ANY (ARRAY['%meropenem%','%imipenem%','%ertapenem%','%doripenem%'])
        UNION ALL SELECT 'fluoroquinolone' WHERE
            LOWER(a.antibiotic) LIKE ANY (ARRAY['%ciprofloxacin%','%levofloxacin%','%moxifloxacin%','%delafloxacin%'])
        UNION ALL SELECT 'aminoglycoside' WHERE
            LOWER(a.antibiotic) LIKE ANY (ARRAY['%tobramycin%','%amikacin%','%gentamicin%'])
        UNION ALL SELECT 'anti_mrsa' WHERE
            LOWER(a.antibiotic) LIKE ANY (ARRAY[
                '%vancomycin%','%linezolid%','%daptomycin%','%ceftaroline%','%tedizolid%','%dalbavancin%'
            ])
    ) g
),
history_events AS (
    SELECT
        e.patient_id,e.analysis_event_id,e.t0,
        a.exposure_group,a.antibiotic,a.course_key,a.starttime,a.effective_stoptime,a.invalid_interval,
        EXTRACT(EPOCH FROM (e.t0-a.starttime))/86400.0 AS days_since_start
    FROM current_events e
    JOIN mapped_source a ON a.patient_id=e.patient_id AND a.starttime<e.t0
),
last_exposure AS (
    SELECT analysis_event_id,exposure_group,MIN(days_since_start) AS days_since_last_exposure
    FROM history_events GROUP BY 1,2
),
event_groups AS (
    SELECT e.patient_id,e.analysis_event_id,e.t0,g.exposure_group
    FROM current_events e CROSS JOIN exposure_groups g
)
SELECT
    'mimiciv' AS source_database,
    eg.patient_id,eg.analysis_event_id,eg.exposure_group,
    w.window_label,w.window_days,
    COUNT(DISTINCT h.course_key) AS prior_abx_event_count,
    COUNT(DISTINCT h.antibiotic) AS prior_abx_distinct_drug_count,
    COUNT(DISTINCT h.course_key)>0 AS prior_abx_any,
    l.days_since_last_exposure,
    SUM(
        GREATEST(
            0,
            EXTRACT(EPOCH FROM (
                LEAST(h.effective_stoptime,eg.t0) -
                GREATEST(h.starttime,CASE WHEN w.window_days IS NULL THEN h.starttime ELSE eg.t0-w.window_days*INTERVAL '1 day' END)
            ))/86400.0
        )
    ) AS summed_course_exposure_days,
    COUNT(DISTINCT h.course_key) FILTER (WHERE h.invalid_interval) AS invalid_interval_count,
    'starttime_before_t0;interval_clipped_at_t0' AS exposure_availability_rule,
    'distinct_subject_admission_drug_route_start_stop' AS exposure_event_resolution_rule
FROM event_groups eg
CROSS JOIN windows w
LEFT JOIN history_events h
  ON h.analysis_event_id=eg.analysis_event_id AND h.exposure_group=eg.exposure_group
 AND (w.window_days IS NULL OR h.effective_stoptime>=eg.t0-w.window_days*INTERVAL '1 day')
LEFT JOIN last_exposure l
  ON l.analysis_event_id=eg.analysis_event_id AND l.exposure_group=eg.exposure_group
GROUP BY eg.patient_id,eg.analysis_event_id,eg.t0,eg.exposure_group,w.window_label,w.window_days,l.days_since_last_exposure
ORDER BY eg.patient_id,eg.analysis_event_id,eg.exposure_group,w.window_days NULLS LAST;
