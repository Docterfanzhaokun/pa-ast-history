# Run order for authorised data

This pathway requires investigator access to the source data and the original
schema preparation. The commands below are the intended sequence for a governed
analysis workspace. The independent verification for this release used frozen
aggregates and synthetic post-extraction tables.

## Source inputs

- ARMD–MGB 1.0.0, as used in the manuscript. The SQL expects the original PostgreSQL
  import views/tables under `public`: `microbiology_cohort`, `demographics_deid`,
  `ward_type_deid`, `prior_micro_deid`, and `prior_abx_deid`. Adapt import view
  names to the released files while preserving their field definitions.
- MIMIC-IV 3.1, with the `mimiciv_hosp.patients`, `admissions` and
  `microbiologyevents` tables and a compatible
  `mimiciv_derived.antibiotic` medication layer. The derived view must be
  populated before extraction.
- Local Hospital historical export, in the original workbook/CSV column order.
  Place authorised exports in a secure working directory as
  `microbiology.xlsx`, `antibiotic_orders.csv` and `baseline.xlsx`. The adapter
  uses the original positional column mapping and Excel sheet names. Medication
  classification uses the original PostgreSQL view
  `local_hospital.antibiotic_orders_classified` by default.
  Alternatively, pass the corresponding approved CSV to `--drug-map` with these
  columns: `drug_name`, `drug_class`, `drug_subclass`, `spectrum_group`,
  `mechanism_group`, `carbapenem`, `anti_mrsa_vre`, `antifungal`,
  `anaerobe_coverage`, and `anti_pseudomonal`.
- The feature builder writes a unified matrix for validation. The archived feature
  dictionary is in `metadata`. Historical AST uses the recorded availability
  proxies. The four prior-culture sequence/recency fields use specimen/order
  order, with clinician-visible organism identification at the cutoff unverified.

## Read-only extraction and harmonisation

Set the connection settings from `config.example.env` and supply PostgreSQL
credentials through the configured local credential mechanism. Use a separate
analysis workspace and leave `JGAR_EXTRACT_DIR` unset when following these default
path commands.

```sh
bash extraction/run_base_extraction.sh
python extraction/build_local_core2.py --source-root /path/to/authorised-local-input
python extraction/build_common_core2_matrix.py
python extraction/build_common_core2_matrix.py --index-window 30d \
  --output-dir extraction/model_matrix/core2_common_30d_v1 \
  --qa-dir extraction/qa/core2_common_30d_v1
```

Check the common-matrix QA in `extraction/qa/core2_common_v1/`. Compare
the resulting cohort flow and denominators with
the separate submission archive’s `aggregate_source_data/Figure_1_source_data.csv`,
`Figure_2_source_data.csv` and `Table_2_source_data.csv`.

## Development, validation and sensitivity

```sh
python extraction/run_meropenem_pilot.py
python extraction/run_meropenem_ablation.py
python extraction/audit_multidrug_ablation_feasibility.py
python extraction/run_multidrug_ablation.py
python extraction/synthesize_six_drug_ablation.py
python extraction/validate_meropenem_pilot.py
python extraction/validate_meropenem_ablation.py
python extraction/validate_multidrug_ablation.py

python extraction/run_meropenem_sensitivity.py
for drug in cefepime ceftazidime piperacillin_tazobactam ciprofloxacin tobramycin; do
  python extraction/run_multidrug_sensitivity_extension.py --drug "$drug" || exit
done
python extraction/run_local_temporal_feasibility.py
python extraction/run_local_temporal_calibration.py
python extraction/validate_meropenem_sensitivity.py
python extraction/validate_local_temporal_feasibility.py
python extraction/validate_local_temporal_calibration.py
```

The analysis scripts specify minimum event and patient counts. The publication
uses ARMD–MGB for fitting and threshold choice, with locked application to both
external sources. The local time-split adaptation is a separate secondary analysis.

## Generate analysis outputs

```sh
python extraction/create_resistance_distribution_figure.py
python extraction/create_primary_model_results_artifacts.py
python extraction/create_table1_pr_calibration.py
python extraction/build_clinical_utility.py
python extraction/build_sensitivity_results.py
python extraction/build_comparability_subgroups.py
python extraction/create_study_flowchart.py

python extraction/validate_resistance_distribution_figure.py
python extraction/validate_primary_model_results_artifacts.py
python extraction/validate_table1_pr_calibration.py
python extraction/validate_clinical_utility.py
python extraction/validate_sensitivity_results.py
python extraction/validate_comparability_subgroups.py
python extraction/validate_study_flowchart.py
```

Older filenames from the original analysis stage may differ from the final
publication labels. Use the [manuscript mapping](manuscript_mapping.md).
The final graph, presentation and manuscript layout are tracked by the submission
package.

The aggregate verifier in the accompanying submission archive checks Tables S11
and S19. For the histogram figure, use the aggregate CSV from the supplement.

~~~sh
python extraction/create_predicted_risk_histograms.py --source-data /path/to/Supplementary_Figure_S4_source_data.csv --output-dir checks_local/s4
~~~

For a new authorised run, the script also accepts a predictions directory and
a matching calibration summary. See its command-line help. Keep all generated
predictions and outputs in the approved workspace.

## Release notes

Internal planning documents are excluded. Provenance fields and file hashes
for those documents are recorded only if the original files are available
locally. The checks on input matrices still apply. Two figure validators
read cohort counts from local results. These packaging changes leave the
model fitting, feature definitions and statistical calculations unchanged.
