# Manuscript crosswalk

The separate aggregate archive indexes seven main figures, three main tables,
four supplementary figures, nineteen supplementary tables and a graphical
abstract. Scripts in this repository use the original analytical filenames.
Final typesetting, panel styling and typography were handled separately.

| Display | Analysis |
|---|---|
| Figure 1 | `create_study_flowchart.py` produces the cohort-count source originally numbered Figure 5. |
| Figure 2 | `create_resistance_distribution_figure.py`, originally Figure 1. |
| Figures 3–5 and Table 2 | `create_primary_model_results_artifacts.py`, original Figures 2–4 and Table 2. Figure 5 case-level contribution records require source-data access. |
| Figure 6 and Table 1 | `create_table1_pr_calibration.py`, using the locked model E. |
| Figure 7 and Table 3 | `build_clinical_utility.py`; the operating table was numbered Table 2 within this analysis stage. |
| Figures S1–S2 and Table S1 | `build_sensitivity_results.py` and the local temporal analysis. |
| Figure S3 and Tables S2 and S11 | `build_comparability_subgroups.py`. Table S11 includes all three prior-result strata. |
| Figure S4 | `create_predicted_risk_histograms.py`, using the supplied aggregate risk bins or locally authorised predictions. |
| Tables S3–S7 | Frozen predictor specification, extraction rules, analysis methods and matrix QA. The 69-predictor dictionary carries the latest culture-timing wording. |
| Tables S8–S10 and S16 | `synthesize_six_drug_ablation.py` and locked ablation results, including paired AUC differences and scaled Brier scores. |
| Tables S12–S13 | `build_sensitivity_results.py` and cohort denominators. |
| Table S14 | `create_table1_pr_calibration.py`. |
| Table S15 | `run_local_temporal_calibration.py`. |
| Tables S17–S18 | `build_clinical_utility.py`. |
| Table S19 | Development-prevalence baseline scored in both external cohorts by the original model pipeline. The separate archive’s `verify_added_tables.py` recomputes its Brier score from the published counts. |
| Graphical abstract | Study aggregate cohort counts, AUC increments and locked-model discrimination ranges, meropenem calibration deciles, and Table 3 operating characteristics. |
