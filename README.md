# Longitudinal history and drug-specific resistance prediction

Research code for *Longitudinal clinical and microbiological history for
drug-specific resistance prediction in respiratory Pseudomonas aeruginosa*.
Version **1.0.0** contains the retrospective analysis scripts, predictor
definitions and a self-contained synthetic example. The code compares five
cumulative sets of predictors and evaluates fixed models in external cohorts.

## Run the synthetic example

Use Python 3.12 from the repository root. No database connection is needed.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
python examples/smoke_test.py
~~~

The example generates artificial post-extraction files in a temporary directory.
It checks the 69-feature specification, fits one illustrative drug with
patient-grouped nested cross-validation and evaluates the five models and two
comparators in mock cohorts. It uses fewer bootstrap samples for speed.
The expected software checks appear in [the example report](metadata/synthetic_verification.json).
Run Python without optimisation so all assertions are active.

## Find a study component

| Location | Purpose |
| --- | --- |
| [Run order](docs/authorised_run_order.md) | Source prerequisites, cohort construction, fitting, evaluation and validation commands |
| [Display crosswalk](docs/manuscript_mapping.md) | Analysis scripts corresponding to manuscript figures and tables |
| [Data access](docs/data_and_reuse.md) | Governance and limits on reuse |
| [Feature dictionary](metadata/Core2_Feature_Dictionary.csv) | Input definitions, time rules and coding |
| [Configuration template](config.example.env) | Example local settings for authorised PostgreSQL users |
| [Environment](metadata/archived_software_versions.json) | Original software versions and random seed |

## Scope of reproduction

The synthetic example tests software behaviour. Clinical reproduction requires
authorised data access, matching database views and local medication mappings.
The analysis scripts produce intermediate files for the study displays. The
manuscript is accompanied separately by aggregate figure and table data with
their own verifier. Individual observations, clinical predictions, fitted
models and study result files are excluded from this repository. The original
fitted models cannot be applied to a new observation from the code alone.

Use the tagged version v1.0.0 to identify the revision. See [citation metadata](CITATION.cff).
