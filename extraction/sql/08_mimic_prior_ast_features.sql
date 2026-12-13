WITH
drugs(target_drug) AS (
    VALUES ('meropenem'),('imipenem'),('ceftazidime'),('cefepime'),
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
history_source AS (
    SELECT
        m.subject_id::text AS patient_id,m.micro_specimen_id,
        CASE UPPER(TRIM(m.ab_name))
            WHEN 'MEROPENEM' THEN 'meropenem' WHEN 'IMIPENEM' THEN 'imipenem'
            WHEN 'CEFTAZIDIME' THEN 'ceftazidime' WHEN 'CEFEPIME' THEN 'cefepime'
            WHEN 'PIPERACILLIN/TAZO' THEN 'piperacillin_tazobactam'
            WHEN 'CIPROFLOXACIN' THEN 'ciprofloxacin' WHEN 'TOBRAMYCIN' THEN 'tobramycin'
            WHEN 'AMIKACIN' THEN 'amikacin'
        END AS target_drug,
        MAX(m.storetime) AS available_time,
        MAX(CASE UPPER(TRIM(m.interpretation)) WHEN 'S' THEN 1 WHEN 'I' THEN 2 WHEN 'R' THEN 3 END) AS ast_score,
        MAX(CASE WHEN UPPER(TRIM(m.org_name))='PSEUDOMONAS AERUGINOSA'
                 THEN CASE UPPER(TRIM(m.interpretation)) WHEN 'S' THEN 1 WHEN 'I' THEN 2 WHEN 'R' THEN 3 END END)
            AS pa_ast_score
    FROM mimiciv_hosp.microbiologyevents m
    WHERE m.storetime IS NOT NULL
      AND UPPER(TRIM(m.ab_name)) IN (
          'MEROPENEM','IMIPENEM','CEFTAZIDIME','CEFEPIME',
          'PIPERACILLIN/TAZO','CIPROFLOXACIN','TOBRAMYCIN','AMIKACIN'
      )
      AND UPPER(TRIM(m.interpretation)) IN ('S','I','R')
    GROUP BY 1,2,3
),
history_events AS (
    SELECT
        e.patient_id,e.analysis_event_id,h.target_drug,
        h.micro_specimen_id::text AS history_event_key,
        EXTRACT(EPOCH FROM (e.t0-h.available_time))/86400.0 AS days_before_t0,
        h.ast_score,h.pa_ast_score
    FROM current_events e
    JOIN history_source h ON h.patient_id=e.patient_id AND h.available_time<e.t0
),
last_history AS (
    SELECT DISTINCT ON (analysis_event_id,target_drug)
        analysis_event_id,target_drug,days_before_t0 AS days_since_last_ast,
        ast_score AS last_ast_score,pa_ast_score AS last_pa_ast_score
    FROM history_events
    ORDER BY analysis_event_id,target_drug,days_before_t0,ast_score DESC
),
event_drugs AS (
    SELECT e.patient_id,e.analysis_event_id,d.target_drug
    FROM current_events e CROSS JOIN drugs d
)
SELECT
    'mimiciv' AS source_database,
    ed.patient_id,ed.analysis_event_id,ed.target_drug,
    w.window_label,w.window_days,
    COUNT(h.history_event_key) AS prior_ast_event_count,
    COUNT(h.history_event_key) FILTER (WHERE h.ast_score=1) AS prior_ast_s_count,
    COUNT(h.history_event_key) FILTER (WHERE h.ast_score=2) AS prior_ast_i_count,
    COUNT(h.history_event_key) FILTER (WHERE h.ast_score=3) AS prior_ast_r_count,
    AVG((h.ast_score=3)::int) FILTER (WHERE h.ast_score IS NOT NULL) AS prior_ast_r_rate,
    COUNT(h.history_event_key) FILTER (WHERE h.pa_ast_score IS NOT NULL) AS prior_pa_ast_event_count,
    COUNT(h.history_event_key) FILTER (WHERE h.pa_ast_score=1) AS prior_pa_ast_s_count,
    COUNT(h.history_event_key) FILTER (WHERE h.pa_ast_score=2) AS prior_pa_ast_i_count,
    COUNT(h.history_event_key) FILTER (WHERE h.pa_ast_score=3) AS prior_pa_ast_r_count,
    AVG((h.pa_ast_score=3)::int) FILTER (WHERE h.pa_ast_score IS NOT NULL) AS prior_pa_ast_r_rate,
    l.days_since_last_ast,
    CASE l.last_ast_score WHEN 1 THEN 'S' WHEN 2 THEN 'I' WHEN 3 THEN 'R' END AS last_ast,
    CASE l.last_pa_ast_score WHEN 1 THEN 'S' WHEN 2 THEN 'I' WHEN 3 THEN 'R' END AS last_same_event_pa_ast,
    'storetime_before_t0' AS history_availability_rule,
    'micro_specimen_drug_worst_R_I_S' AS history_event_resolution_rule
FROM event_drugs ed
CROSS JOIN windows w
LEFT JOIN history_events h
  ON h.analysis_event_id=ed.analysis_event_id AND h.target_drug=ed.target_drug
 AND (w.window_days IS NULL OR h.days_before_t0<=w.window_days)
LEFT JOIN last_history l
  ON l.analysis_event_id=ed.analysis_event_id AND l.target_drug=ed.target_drug
GROUP BY ed.patient_id,ed.analysis_event_id,ed.target_drug,w.window_label,w.window_days,
         l.days_since_last_ast,l.last_ast_score,l.last_pa_ast_score
ORDER BY ed.patient_id,ed.analysis_event_id,ed.target_drug,w.window_days NULLS LAST;
