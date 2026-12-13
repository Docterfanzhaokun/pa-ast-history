WITH
drugs(target_drug) AS (
    VALUES ('meropenem'),('imipenem'),('ceftazidime'),('cefepime'),
           ('piperacillin_tazobactam'),('ciprofloxacin'),('tobramycin'),('amikacin')
),
windows(window_label,window_days) AS (
    VALUES ('7d',7),('30d',30),('90d',90),('180d',180),
           ('365d',365),('730d',730),('all_prior',NULL::int)
),
current_rows AS (
    SELECT
        m.anon_id::text AS patient_id,
        m.order_proc_id_coded,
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
history_rows AS (
    SELECT
        e.patient_id,e.analysis_event_id,p.antibiotic AS target_drug,
        p.prior_ast_dts_shifted AS history_date_raw,
        p.prior_ast_time_to_culture::numeric AS days_before_t0,
        CASE UPPER(COALESCE(p.clsi_2022_pheno,p.ast_pheno))
            WHEN 'SUSCEPTIBLE' THEN 1 WHEN 'INTERMEDIATE' THEN 2 WHEN 'RESISTANT' THEN 3
        END AS ast_score,
        UPPER(TRIM(p.organism)) IN (
            'PSEUDOMONAS AERUGINOSA','PSEUDOMONAS AERUGINOSA (MUCOID)'
        ) AS prior_pa
    FROM eligible_events e
    JOIN public.prior_micro_deid p
      ON p.anon_id=e.patient_id AND p.order_proc_id_coded=e.order_proc_id_coded
    WHERE p.antibiotic IN (
        'meropenem','imipenem','ceftazidime','cefepime',
        'piperacillin_tazobactam','ciprofloxacin','tobramycin','amikacin'
    )
      AND p.prior_ast_time_to_culture ~ '^[0-9]+([.][0-9]+)?$'
      AND p.prior_ast_time_to_culture::numeric>0
      AND p.prior_ast_dts_shifted ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}'
      AND p.prior_ast_dts_shifted::date<e.t0::date
      AND CASE UPPER(COALESCE(p.clsi_2022_pheno,p.ast_pheno))
            WHEN 'SUSCEPTIBLE' THEN 1 WHEN 'INTERMEDIATE' THEN 2 WHEN 'RESISTANT' THEN 3
          END IS NOT NULL
),
history_events AS (
    SELECT
        patient_id,analysis_event_id,target_drug,
        history_date_raw || '|' || days_before_t0::text AS history_event_key,
        days_before_t0,
        MAX(ast_score) AS ast_score,
        MAX(ast_score) FILTER (WHERE prior_pa) AS pa_ast_score
    FROM history_rows
    GROUP BY 1,2,3,4,5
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
    FROM eligible_events e CROSS JOIN drugs d
)
SELECT
    'armd_mgb' AS source_database,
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
    'prior_ast_time_to_culture_and_prior_ast_date_before_t0' AS history_availability_rule,
    'date_level_worst_R_I_S' AS history_event_resolution_rule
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
