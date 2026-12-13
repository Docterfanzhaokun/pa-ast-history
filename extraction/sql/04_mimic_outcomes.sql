WITH
drugs(target_drug) AS (
    VALUES ('meropenem'),('imipenem'),('ceftazidime'),('cefepime'),
           ('piperacillin_tazobactam'),('ciprofloxacin'),('tobramycin'),('amikacin')
),
pa_rows AS (
    SELECT
        m.subject_id::text AS patient_id,
        m.micro_specimen_id::text AS culture_id,
        'mimic:' || m.micro_specimen_id::text AS analysis_event_id,
        COALESCE(m.charttime,m.chartdate) AS t0,
        m.isolate_num,
        CASE UPPER(TRIM(m.ab_name))
            WHEN 'MEROPENEM' THEN 'meropenem' WHEN 'IMIPENEM' THEN 'imipenem'
            WHEN 'CEFTAZIDIME' THEN 'ceftazidime' WHEN 'CEFEPIME' THEN 'cefepime'
            WHEN 'PIPERACILLIN/TAZO' THEN 'piperacillin_tazobactam'
            WHEN 'CIPROFLOXACIN' THEN 'ciprofloxacin' WHEN 'TOBRAMYCIN' THEN 'tobramycin'
            WHEN 'AMIKACIN' THEN 'amikacin'
        END AS target_drug,
        CASE UPPER(TRIM(m.interpretation)) WHEN 'S' THEN 'S' WHEN 'I' THEN 'I' WHEN 'R' THEN 'R' END AS ast_chosen,
        m.dilution_value,m.dilution_text,m.storetime
    FROM mimiciv_hosp.microbiologyevents m
    WHERE UPPER(TRIM(m.org_name))='PSEUDOMONAS AERUGINOSA'
      AND m.spec_type_desc IN (
          'SPUTUM','BRONCHOALVEOLAR LAVAGE','BRONCHIAL WASHINGS',
          'Mini-BAL','TRACHEAL ASPIRATE','BRONCHIAL BRUSH'
      )
),
eligible_events AS (
    SELECT patient_id,culture_id,analysis_event_id,MIN(t0) AS t0
    FROM pa_rows
    WHERE ast_chosen IS NOT NULL AND target_drug IS NOT NULL
    GROUP BY 1,2,3
),
adult_events AS (
    SELECT e.*
    FROM eligible_events e
    JOIN mimiciv_hosp.patients p ON p.subject_id=e.patient_id::int
    WHERE p.anchor_age + EXTRACT(YEAR FROM e.t0)::int-p.anchor_year>=18
),
agg AS (
    SELECT
        patient_id,culture_id,analysis_event_id,target_drug,
        COUNT(*) AS raw_row_count,
        COUNT(*) FILTER (WHERE ast_chosen IS NOT NULL) AS valid_ast_row_count,
        COUNT(*) FILTER (WHERE ast_chosen='S') AS ast_s_row_count,
        COUNT(*) FILTER (WHERE ast_chosen='I') AS ast_i_row_count,
        COUNT(*) FILTER (WHERE ast_chosen='R') AS ast_r_row_count,
        COUNT(DISTINCT ast_chosen) FILTER (WHERE ast_chosen IS NOT NULL) AS distinct_ast_count,
        COUNT(DISTINCT isolate_num) FILTER (WHERE isolate_num IS NOT NULL) AS isolate_count,
        BOOL_OR(dilution_value IS NOT NULL OR dilution_text IS NOT NULL) AS quantitative_result_available,
        MAX(storetime) AS ast_report_time,
        MAX(CASE ast_chosen WHEN 'S' THEN 1 WHEN 'I' THEN 2 WHEN 'R' THEN 3 END) AS worst_score
    FROM pa_rows
    WHERE target_drug IS NOT NULL
    GROUP BY 1,2,3,4
)
SELECT
    'mimiciv' AS source_database,
    e.patient_id,e.culture_id,e.analysis_event_id,d.target_drug,
    COALESCE(a.raw_row_count,0)>0 AS target_drug_tested_flag,
    COALESCE(a.valid_ast_row_count,0)>0 AS target_ast_valid_flag,
    COALESCE(a.raw_row_count,0) AS target_ast_multiple_rows_count,
    COALESCE(a.valid_ast_row_count,0) AS valid_ast_row_count,
    COALESCE(a.ast_s_row_count,0) AS ast_s_row_count,
    COALESCE(a.ast_i_row_count,0) AS ast_i_row_count,
    COALESCE(a.ast_r_row_count,0) AS ast_r_row_count,
    COALESCE(a.distinct_ast_count,0) AS target_ast_distinct_phenotype_count,
    1 AS organism_variant_count,
    a.isolate_count AS target_isolate_count,
    NULL::int AS ast_method_count,
    COALESCE(a.distinct_ast_count,0)>1 AS target_multi_phenotype_flag,
    0 AS reported_vs_clsi_disagreement_count,
    COALESCE(a.quantitative_result_available,false) AS quantitative_result_available,
    a.ast_report_time,
    CASE a.worst_score WHEN 1 THEN 'S' WHEN 2 THEN 'I' WHEN 3 THEN 'R' END AS target_ast_worst_observed,
    CASE WHEN a.worst_score=3 THEN 1 WHEN a.worst_score IS NOT NULL THEN 0 END AS outcome_r,
    CASE WHEN a.worst_score>=2 THEN 1 WHEN a.worst_score=1 THEN 0 END AS outcome_nonsusceptible,
    CASE WHEN a.worst_score=3 THEN 1 WHEN a.worst_score=1 THEN 0 END AS outcome_rs_complete,
    'reported_interpretation;event_worst_R_I_S' AS target_ast_resolution_rule
FROM adult_events e
CROSS JOIN drugs d
LEFT JOIN agg a
  ON a.patient_id=e.patient_id AND a.culture_id=e.culture_id
 AND a.analysis_event_id=e.analysis_event_id AND a.target_drug=d.target_drug
ORDER BY e.patient_id,e.culture_id,d.target_drug;
