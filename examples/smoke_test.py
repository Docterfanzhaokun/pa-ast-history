#!/usr/bin/env python3
"""Run the published analysis functions on invented post-extraction inputs."""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extraction"))

import build_common_core2_matrix as core
import run_meropenem_ablation as reference
import run_multidrug_ablation as model

SEED = 71821
PATIENTS = 45
EXAMPLE_DRUG = "ciprofloxacin"


def write_inputs(work: Path) -> None:
    rng = np.random.default_rng(SEED)
    for source_index, (source, paths) in enumerate(core.SOURCE_CONFIG.items()):
        events, outcomes, ast, abx = [], [], [], []
        for patient in range(PATIENTS):
            patient_id = f"synthetic-{source_index}-{patient}"
            for event in range(2):
                event_id = f"{patient_id}-event-{event}"
                index_date = date(2000, 1, 1) + timedelta(days=patient + 21 * event)
                events.append({
                    "analysis_event_id": event_id, "patient_id": patient_id,
                    "culture_time_t0": index_date.isoformat(), "shifted_culture_year": 2000,
                    "date_shifted_flag": source_index != 2, "age_group": ("45-54", "65-74")[patient % 2],
                    "sex": ("female", "male", "unknown")[patient % 3], "specimen_subtype": "sputum",
                    "setting_group": "inpatient" if source_index == 2 or patient % 3 else "outpatient",
                    "event_sequence_all": event + 1, "days_since_previous_pa": 21 if event else None,
                    "index_14d_flag": True, "index_30d_flag": event == 0,
                })
                for drug_index, drug in enumerate(core.TARGET_DRUGS):
                    resistant = (patient + event + drug_index + source_index) % 2
                    category = "R" if resistant else ("I" if patient % 7 == 0 else "S")
                    outcomes.append({
                        "analysis_event_id": event_id, "target_drug": drug,
                        "target_ast_worst_observed": category, "outcome_r": resistant,
                        "outcome_nonsusceptible": int(category != "S"),
                        "outcome_rs_complete": None if category == "I" else resistant,
                        "target_multi_phenotype_flag": False, "target_ast_valid_flag": True,
                    })
                    prior = rng.choice(["R", "S", "I", "none"])
                    for window in core.WINDOWS:
                        count = int(prior != "none")
                        n_r = int(prior == "R")
                        ast.append({
                            "analysis_event_id": event_id, "target_drug": drug, "window_label": window,
                            "prior_ast_event_count": count, "prior_ast_r_count": n_r,
                            "prior_ast_r_rate": n_r if count else None,
                            "prior_pa_ast_event_count": count, "prior_pa_ast_r_count": n_r,
                            "prior_pa_ast_r_rate": n_r if count else None,
                            "days_since_last_ast": 6 if count else None, "last_ast": prior, "last_pa_ast": prior,
                        })
                for group in core.EXPOSURE_GROUPS:
                    recorded = bool(rng.integers(0, 2))
                    for window in core.WINDOWS:
                        abx.append({
                            "analysis_event_id": event_id, "exposure_group": group, "window_label": window,
                            "prior_abx_any": int(recorded), "prior_abx_event_count": int(recorded),
                            "prior_abx_distinct_drug_count": int(recorded), "days_since_last_exposure": 5 if recorded else None,
                        })
        for key, rows in zip(("events", "outcomes", "prior_ast", "prior_abx"),
                             (events, outcomes, ast, abx), strict=True):
            path = work / "data" / paths[key]
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(path, index=False)


def run(work: Path) -> dict:
    write_inputs(work)
    subprocess.run(
        [sys.executable, str(ROOT / "extraction" / "build_common_core2_matrix.py"),
         "--data-dir", str(work / "data"), "--output-dir", str(work / "matrices"),
         "--qa-dir", str(work / "qa")], check=True,
    )
    generated_spec = json.loads((work / "matrices" / "feature_set.json").read_text())
    frozen_spec = json.loads((ROOT / "metadata" / "core2_14d_feature_set.json").read_text())
    assert len(generated_spec["feature_columns"]) == 69
    assert set(generated_spec["feature_columns"]) == set(frozen_spec["feature_columns"])
    _, cumulative = reference.build_feature_groups(frozen_spec)
    assert [len(cumulative[key]) for key in model.ABLATION_MODELS] == [7, 42, 56, 68, 69]

    matrices = {}
    for label, source in model.COHORT_SOURCE.items():
        local = pd.read_csv(work / "matrices" / f"matrix_{source}_index_14d.csv", low_memory=False)
        local = local.loc[local["target_drug"].eq(EXAMPLE_DRUG)].reset_index(drop=True)
        assert local["patient_id"].nunique() == PATIENTS
        assert local.groupby("patient_id")["patient_fold_5"].nunique().eq(1).all()
        matrices[label] = local
    development = matrices["armd_mgb_oof"]
    assert set(development["patient_fold_5"]) == set(range(5))
    with threadpool_limits(limits=1):
        oof, _, tuning = model.nested_oof_predictions(development, frozen_spec, cumulative)
        locked, _, regularisation = model.fit_locked_models(development, frozen_spec, cumulative)
        predictions = {"armd_mgb_oof": oof}
        for key in model.COHORTS[1:]:
            predictions[key] = model.predict_locked(matrices[key], frozen_spec, cumulative, locked)
        metrics, thresholds = model.evaluate_predictions(EXAMPLE_DRUG, "all_events", predictions)
        # A short exercise of the production patient-cluster implementation.
        model.BOOTSTRAP_REPLICATES = 20
        intervals, contrasts = model.bootstrap_intervals_and_differences(
            0, EXAMPLE_DRUG, "all_events", predictions, metrics
        )
    assert len(tuning) == 5 and len(regularisation) == 5
    assert len(metrics) == 21 and set(metrics["cohort"]) == set(model.COHORTS)
    assert thresholds["selection_cohort"].eq("armd_mgb_oof").all()
    assert metrics.loc[metrics["cohort"].eq("armd_mgb_oof"), "sensitivity"].ge(.90 - 1e-12).all()
    assert all(frame.filter(like="pred__").apply(lambda s: s.between(0, 1).all()).all()
               for frame in predictions.values())
    assert len(intervals) > 0 and len(contrasts) > 0
    return {
        "status": "passed",
        "input_type": "synthetic post-extraction tables",
        "patient_count_per_cohort": PATIENTS,
        "index_events_per_cohort": 2 * PATIENTS,
        "candidate_drugs_in_matrix": len(core.TARGET_DRUGS),
        "features_per_model": [len(cumulative[key]) for key in model.ABLATION_MODELS],
        "example_model_drug": EXAMPLE_DRUG,
        "development_folds": 5,
        "evaluation_cohorts": len(predictions),
        "model_and_comparator_rows": len(metrics),
        "synthetic_bootstrap_resamples": model.BOOTSTRAP_REPLICATES,
        "bootstrap_interval_rows": len(intervals),
        "bootstrap_contrast_rows": len(contrasts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Optional path for the synthetic check JSON.")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="jgar-synthetic-") as work:
        report = run(Path(work))
    text = json.dumps(report, indent=2) + "\n"
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
