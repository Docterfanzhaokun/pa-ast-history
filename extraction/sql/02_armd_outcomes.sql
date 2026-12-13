WITH
drugs(target_drug) AS (
    VALUES ('meropenem'),('imipenem'),('ceftazidime'),('cefepime'),
           ('piperacillin_tazobactam'),('ciprofloxacin'),('tobramycin'),('amikacin')
),
ast_rows AS (
    SELECT
        m.anon_id::text AS patient_id,
        m.order_proc_id_coded::text AS culture_id,
        'armd:' || m.order_proc_id_coded::text AS analysis_event_id,
        m.organism,
        m.antibiotic AS target_drug,
        m.ast_panel,
        CASE UPPER(m.ast_pheno)
            WHEN 'SUSCEPTIBLE' THEN 'S' WHEN 'INTERMEDIATE' THEN 'I' WHEN 'RESISTANT' THEN 'R'
        END AS ast_reported,
        CASE UPPER(m.clsi_2022_pheno)
            WHEN 'SUSCEPTIBLE' THEN 'S' WHEN 'INTERMEDIATE' THEN 'I' WHEN 'RESISTANT' THEN 'R'
        END AS ast_clsi_2022,
        CASE UPPER(COALESCE(m.clsi_2022_pheno,m.ast_pheno))
            WHEN 'SUSCEPTIBLE' THEN 'S' WHEN 'INTERMEDIATE' THEN 'I' WHEN 'RESISTANT' THEN 'R'
        END AS ast_chosen,
        m.ast_val1,
        m.ast_val2,
        m.ast_inequality
    FROM public.microbiology_cohort m
    WHERE m.culture_description='RESPIRATORY_TRACT'
      AND UPPER(TRIM(m.organism)) IN (
          'PSEUDOMONAS AERUGINOSA','PSEUDOMONAS AERUGINOSA (MUCOID)'
      )
      AND m.antibiotic IN (
          'meropenem','imipenem','ceftazidime','cefepime',
          'piperacillin_tazobactam','ciprofloxacin','tobramycin','amikacin'
      )
),
eligible_events AS (
    SELECT DISTINCT
        a.patient_id,a.culture_id,a.analysis_event_id
    FROM ast_rows a
    JOIN public.demographics_deid d
      ON d.anon_id=a.patient_id AND d.order_proc_id_coded=a.culture_id::bigint
    WHERE a.ast_chosen IS NOT NULL
      AND d.age IN (
          '18-24 years','25-34 years','35-44 years','45-54 years',
          '55-64 years','65-74 years','75-84 years','85-89 years','above 90'
      )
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
        COUNT(DISTINCT organism) AS organism_variant_count,
        COUNT(DISTINCT ast_panel) FILTER (WHERE ast_panel IS NOT NULL) AS ast_method_count,
        COUNT(*) FILTER (
            WHERE ast_reported IS NOT NULL AND ast_clsi_2022 IS NOT NULL
              AND ast_reported<>ast_clsi_2022
        ) AS reported_vs_clsi_disagreement_count,
        BOOL_OR(ast_val1 IS NOT NULL OR ast_val2 IS NOT NULL) AS quantitative_result_available,
        MAX(CASE ast_chosen WHEN 'S' THEN 1 WHEN 'I' THEN 2 WHEN 'R' THEN 3 END) AS worst_score
    FROM ast_rows
    GROUP BY 1,2,3,4
)
SELECT
    'armd_mgb' AS source_database,
    e.patient_id,
    e.culture_id,
    e.analysis_event_id,
    d.target_drug,
    COALESCE(a.raw_row_count,0)>0 AS target_drug_tested_flag,
    COALESCE(a.valid_ast_row_count,0)>0 AS target_ast_valid_flag,
    COALESCE(a.raw_row_count,0) AS target_ast_multiple_rows_count,
    COALESCE(a.valid_ast_row_count,0) AS valid_ast_row_count,
    COALESCE(a.ast_s_row_count,0) AS ast_s_row_count,
    COALESCE(a.ast_i_row_count,0) AS ast_i_row_count,
    COALESCE(a.ast_r_row_count,0) AS ast_r_row_count,
    COALESCE(a.distinct_ast_count,0) AS target_ast_distinct_phenotype_count,
    a.organism_variant_count,
    NULL::int AS target_isolate_count,
    a.ast_method_count,
    COALESCE(a.distinct_ast_count,0)>1 AS target_multi_phenotype_flag,
    COALESCE(a.reported_vs_clsi_disagreement_count,0) AS reported_vs_clsi_disagreement_count,
    COALESCE(a.quantitative_result_available,false) AS quantitative_result_available,
    CASE a.worst_score WHEN 1 THEN 'S' WHEN 2 THEN 'I' WHEN 3 THEN 'R' END AS target_ast_worst_observed,
    CASE WHEN a.worst_score=3 THEN 1 WHEN a.worst_score IS NOT NULL THEN 0 END AS outcome_r,
    CASE WHEN a.worst_score>=2 THEN 1 WHEN a.worst_score=1 THEN 0 END AS outcome_nonsusceptible,
    CASE WHEN a.worst_score=3 THEN 1 WHEN a.worst_score=1 THEN 0 END AS outcome_rs_complete,
    'clsi_2022_else_reported;event_worst_R_I_S' AS target_ast_resolution_rule
FROM eligible_events e
CROSS JOIN drugs d
LEFT JOIN agg a
  ON a.patient_id=e.patient_id AND a.culture_id=e.culture_id
 AND a.analysis_event_id=e.analysis_event_id AND a.target_drug=d.target_drug
ORDER BY e.patient_id,e.culture_id,d.target_drug;
