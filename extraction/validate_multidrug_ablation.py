#!/usr/bin/env python3
"""Independent reproducibility checks for the five-drug frozen replication."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.umask(0o077)

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parents[1]
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
MODEL_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
QA_DIR = ROOT / "extraction" / "qa" / "multidrug_ablation_v1"
PLAN = ROOT / "output" / "study_design" / "multidrug_ablation_replication_plan.md"

SOURCE_FILES = {
    "armd_mgb_oof": MATRIX_DIR / "matrix_armd_mgb_index_14d.csv",
    "mimiciv_external": MATRIX_DIR / "matrix_mimiciv_index_14d.csv",
    "local_hospital_external": MATRIX_DIR / "matrix_local_hospital_index_14d.csv",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def filter_population(frame: pd.DataFrame, population: str) -> pd.DataFrame:
    if population == "all_events":
        selected = frame
    elif population == "first_event":
        selected = frame.loc[frame["event_sequence_all"].eq(1)]
    elif population == "recurrent_event":
        selected = frame.loc[frame["event_sequence_all"].gt(1)]
    else:
        raise ValueError(population)
    return selected.copy().reset_index(drop=True)


def threshold_for_sensitivity(
    y_true: np.ndarray, probability: np.ndarray, target: float
) -> float:
    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        y_true, probability
    )
    eligible = np.where((true_positive_rate >= target) & np.isfinite(thresholds))[0]
    if len(eligible) == 0:
        return float(np.min(probability))
    best = eligible[np.argmin(false_positive_rate[eligible])]
    return float(thresholds[best])


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    QA_DIR.chmod(0o700)
    spec = json.loads((MODEL_DIR / "analysis_spec.json").read_text())
    feature_spec = json.loads((MATRIX_DIR / "feature_set.json").read_text())
    performance = pd.read_csv(MODEL_DIR / "cross_drug_ablation_performance.csv")
    intervals = pd.read_csv(
        MODEL_DIR / "cross_drug_patient_cluster_bootstrap_intervals.csv"
    )
    differences = pd.read_csv(
        MODEL_DIR / "cross_drug_paired_incremental_differences.csv"
    )
    thresholds = pd.read_csv(MODEL_DIR / "cross_drug_armd_oof_thresholds.csv")
    hyperparameters = pd.read_csv(
        MODEL_DIR / "cross_drug_hyperparameter_selection.csv"
    )
    feasibility = pd.read_csv(MODEL_DIR / "multidrug_feasibility_profile.csv")
    drugs = spec["target_drugs"]
    populations = spec["populations"]
    cohorts = list(SOURCE_FILES)
    models = spec["models"]
    ablation_models = spec["ablation_models"]
    cumulative = spec["cumulative_features"]

    checks = []

    def add(check: str, passed: bool, detail: str) -> None:
        checks.append({"check": check, "passed": bool(passed), "detail": detail})

    required = [
        MODEL_DIR / "analysis_spec.json",
        MODEL_DIR / "multidrug_feasibility_profile.csv",
        MODEL_DIR / "multidrug_modeling_decisions.csv",
        MODEL_DIR / "cross_drug_ablation_performance.csv",
        MODEL_DIR / "cross_drug_patient_cluster_bootstrap_intervals.csv",
        MODEL_DIR / "cross_drug_paired_incremental_differences.csv",
        MODEL_DIR / "cross_drug_armd_oof_thresholds.csv",
        MODEL_DIR / "cross_drug_hyperparameter_selection.csv",
        MODEL_DIR / "cross_drug_locked_model_coefficients.csv",
        MODEL_DIR / "figures" / "multidrug_feasibility_matrix.png",
        MODEL_DIR / "figures" / "cross_drug_full_model_auc.png",
        MODEL_DIR / "figures" / "cross_drug_adjacent_auc_differences.png",
        MODEL_DIR / "figures" / "six_drug_full_model_auc.png",
        MODEL_DIR / "figures" / "six_drug_adjacent_auc_differences.png",
    ]
    add("required_artifacts_present", all(path.exists() for path in required), f"files={len(required)}")
    flat = sum(spec["feature_groups"].values(), [])
    add(
        "feature_groups_partition_frozen_core2",
        len(flat) == 69
        and len(set(flat)) == 69
        and set(flat) == set(feature_spec["feature_columns"]),
        str({key: len(value) for key, value in spec["feature_groups"].items()}),
    )
    add(
        "cumulative_feature_counts_exact",
        [len(cumulative[model]) for model in ablation_models] == [7, 42, 56, 68, 69],
        str({model: len(cumulative[model]) for model in ablation_models}),
    )
    add(
        "nested_cumulative_feature_sets",
        all(
            set(cumulative[ablation_models[index]]).issubset(
                set(cumulative[ablation_models[index + 1]])
            )
            for index in range(len(ablation_models) - 1)
        ),
        "A subset B subset C subset D subset E",
    )
    add(
        "all_frozen_feasibility_cells_passed",
        len(feasibility) == 45 and feasibility["meets_frozen_threshold"].all(),
        f"passed={int(feasibility['meets_frozen_threshold'].sum())}/{len(feasibility)}",
    )

    predictions = {}
    maximum_metric_difference = 0.0
    maximum_threshold_metric_difference = 0.0
    for drug in drugs:
        for population in populations:
            for cohort in cohorts:
                path = (
                    MODEL_DIR
                    / "drugs"
                    / drug
                    / "predictions"
                    / population
                    / f"{cohort}.csv"
                )
                prediction = pd.read_csv(path)
                predictions[(drug, population, cohort)] = prediction
                expected = performance.loc[
                    performance["target_drug"].eq(drug)
                    & performance["population"].eq(population)
                    & performance["cohort"].eq(cohort)
                ]
                add(
                    f"{drug}_{population}_{cohort}_row_key_unique",
                    prediction["model_row_id"].is_unique,
                    f"rows={len(prediction)}",
                )
                add(
                    f"{drug}_{population}_{cohort}_binary_complete_label",
                    prediction["outcome_r"].isin([0, 1]).all(),
                    str(prediction["outcome_r"].value_counts().to_dict()),
                )
                add(
                    f"{drug}_{population}_{cohort}_rows_patients_match",
                    expected["rows"].eq(len(prediction)).all()
                    and expected["patients"].eq(
                        prediction["patient_id"].nunique()
                    ).all(),
                    f"rows={len(prediction)}, patients={prediction['patient_id'].nunique()}",
                )
                add(
                    f"{drug}_{population}_{cohort}_population_rule",
                    population == "all_events"
                    or (
                        population == "first_event"
                        and prediction["event_sequence_all"].eq(1).all()
                        and len(prediction) == prediction["patient_id"].nunique()
                    )
                    or (
                        population == "recurrent_event"
                        and prediction["event_sequence_all"].gt(1).all()
                    ),
                    f"sequence_min={prediction['event_sequence_all'].min()}, sequence_max={prediction['event_sequence_all'].max()}",
                )
                add(
                    f"{drug}_{population}_{cohort}_no_direct_identifiers",
                    not any(
                        token in column.lower()
                        for column in prediction.columns
                        for token in [
                            "name",
                            "masked_id",
                            "admission_id",
                            "barcode",
                            "specimen_no",
                        ]
                    ),
                    ",".join(prediction.columns),
                )
                y_true = prediction["outcome_r"].to_numpy(int)
                for model in models:
                    probability = prediction[f"pred__{model}"].to_numpy(float)
                    expected_row = expected.loc[expected["model"].eq(model)].iloc[0]
                    recalculated = {
                        "prevalence": float(y_true.mean()),
                        "roc_auc": roc_auc_score(y_true, probability),
                        "pr_auc": average_precision_score(y_true, probability),
                        "brier_score": brier_score_loss(y_true, probability),
                    }
                    classified = probability >= float(expected_row["armd_oof_threshold"])
                    tn, fp, fn, tp = confusion_matrix(
                        y_true, classified, labels=[0, 1]
                    ).ravel()
                    recalculated.update(
                        {
                            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                            "specificity": tn / (tn + fp) if tn + fp else np.nan,
                            "ppv": tp / (tp + fp) if tp + fp else np.nan,
                            "npv": tn / (tn + fn) if tn + fn else np.nan,
                        }
                    )
                    differences_metric = [
                        abs(float(expected_row[key]) - float(value))
                        for key, value in recalculated.items()
                        if not (pd.isna(expected_row[key]) and pd.isna(value))
                    ]
                    maximum = max(differences_metric, default=0.0)
                    maximum_metric_difference = max(maximum_metric_difference, maximum)
                    add(
                        f"{drug}_{population}_{cohort}_{model}_metrics_reproduced",
                        maximum < 1e-12
                        and np.isfinite(probability).all()
                        and ((probability >= 0) & (probability <= 1)).all(),
                        f"max_abs_difference={maximum:.3e}",
                    )

            development = predictions[(drug, population, "armd_mgb_oof")]
            y_true = development["outcome_r"].to_numpy(int)
            threshold_rows = thresholds.loc[
                thresholds["target_drug"].eq(drug)
                & thresholds["population"].eq(population)
            ]
            for row in threshold_rows.itertuples():
                probability = development[f"pred__{row.model}"].to_numpy(float)
                recalculated = threshold_for_sensitivity(
                    y_true, probability, float(row.sensitivity_target)
                )
                maximum_threshold_metric_difference = max(
                    maximum_threshold_metric_difference,
                    abs(recalculated - float(row.threshold)),
                )
            add(
                f"{drug}_{population}_thresholds_exactly_reproduced",
                len(threshold_rows) == len(models)
                and all(
                    threshold_for_sensitivity(
                        y_true,
                        development[f"pred__{row.model}"].to_numpy(float),
                        float(row.sensitivity_target),
                    )
                    == float(row.threshold)
                    for row in threshold_rows.itertuples()
                ),
                f"models={len(threshold_rows)}",
            )

    add(
        "maximum_metric_difference_below_tolerance",
        maximum_metric_difference < 1e-12,
        f"max_abs_difference={maximum_metric_difference:.3e}",
    )
    add(
        "maximum_threshold_difference_below_tolerance",
        maximum_threshold_metric_difference < 1e-12,
        f"max_abs_difference={maximum_threshold_metric_difference:.3e}",
    )

    merged_intervals = intervals.merge(
        performance,
        on=["target_drug", "population", "cohort", "model"],
        validate="many_to_one",
        suffixes=("_interval", "_metric"),
    )
    add(
        "interval_estimates_match_metrics",
        merged_intervals.apply(
            lambda row: abs(float(row["estimate"]) - float(row[row["metric"]]))
            < 1e-12,
            axis=1,
        ).all(),
        "ROC-AUC, PR-AUC, Brier, sensitivity, specificity",
    )
    add(
        "intervals_complete_and_ordered",
        intervals["valid_replicates"].eq(500).all()
        and (intervals["ci_lower"] <= intervals["ci_upper"]).all(),
        f"rows={len(intervals)}",
    )
    maximum_pair_difference = 0.0
    for row in differences.itertuples():
        point = performance.loc[
            performance["target_drug"].eq(row.target_drug)
            & performance["population"].eq(row.population)
            & performance["cohort"].eq(row.cohort)
        ].set_index("model")
        if row.metric in ["roc_auc", "pr_auc"]:
            expected = float(
                point.loc[row.added_model, row.metric]
                - point.loc[row.comparator_model, row.metric]
            )
        else:
            expected = float(
                point.loc[row.comparator_model, "brier_score"]
                - point.loc[row.added_model, "brier_score"]
            )
        maximum_pair_difference = max(
            maximum_pair_difference,
            abs(expected - row.difference_positive_favors_added_model),
        )
    add(
        "paired_point_differences_reproduced",
        maximum_pair_difference < 1e-12,
        f"max_abs_difference={maximum_pair_difference:.3e}",
    )
    add(
        "paired_intervals_complete_and_ordered",
        differences["valid_replicates"].eq(500).all()
        and (differences["ci_lower"] <= differences["ci_upper"]).all(),
        f"rows={len(differences)}",
    )

    for drug in drugs:
        for population in populations:
            for model in ablation_models:
                final_trace = hyperparameters.loc[
                    hyperparameters["target_drug"].eq(drug)
                    & hyperparameters["population"].eq(population)
                    & hyperparameters["model"].eq(model)
                    & hyperparameters["outer_fold"].eq("final_full_armd")
                ]
                expected_c = float(
                    final_trace.sort_values(
                        ["inner_log_loss", "regularization_c"]
                    ).iloc[0]["regularization_c"]
                )
                stored_c = float(
                    spec["selected_regularization_c_final"][drug][population][model]
                )
                add(
                    f"{drug}_{population}_{model}_final_c_minimizes_log_loss",
                    expected_c == stored_c,
                    f"selected={stored_c}, expected={expected_c}",
                )

    numeric = set(feature_spec["numeric_feature_columns"])
    needed = set(feature_spec["feature_columns"]) | {
        "model_row_id",
        "target_drug",
        "event_sequence_all",
        "outcome_r",
    }
    source_matrices = {}
    for cohort, path in SOURCE_FILES.items():
        frame = pd.read_csv(
            path,
            usecols=lambda column: column in needed,
            low_memory=False,
        )
        frame["event_sequence_all"] = pd.to_numeric(
            frame["event_sequence_all"], errors="raise"
        ).astype(int)
        for column in numeric.intersection(frame.columns):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        source_matrices[cohort] = frame

    maximum_external_difference = 0.0
    for drug in drugs:
        for population in populations:
            model_dir = MODEL_DIR / "drugs" / drug / "models" / population
            locked = {
                model: joblib.load(model_dir / f"locked_{model}.joblib")
                for model in ablation_models
            }
            mapping = json.loads(
                (model_dir / "locked_last_target_ast.json").read_text()
            )
            development = filter_population(
                source_matrices["armd_mgb_oof"].loc[
                    source_matrices["armd_mgb_oof"]["target_drug"].eq(drug)
                ],
                population,
            )
            development_prevalence = float(development["outcome_r"].mean())
            for cohort in ["mimiciv_external", "local_hospital_external"]:
                matrix = filter_population(
                    source_matrices[cohort].loc[
                        source_matrices[cohort]["target_drug"].eq(drug)
                    ],
                    population,
                )
                stored = predictions[(drug, population, cohort)].set_index(
                    "model_row_id"
                )
                matrix = matrix.set_index("model_row_id").loc[stored.index]
                maximum = 0.0
                for model in ablation_models:
                    recalculated = locked[model].predict_proba(
                        matrix[cumulative[model]]
                    )[:, 1]
                    maximum = max(
                        maximum,
                        float(
                            np.max(
                                np.abs(
                                    recalculated
                                    - stored[f"pred__{model}"].to_numpy(float)
                                )
                            )
                        ),
                    )
                categories = matrix["ast__last_result"].fillna("none").astype(str)
                recalculated_last = (
                    categories.map(mapping["category_probabilities"])
                    .fillna(mapping["fallback_probability"])
                    .to_numpy(float)
                )
                maximum = max(
                    maximum,
                    float(
                        np.max(
                            np.abs(
                                recalculated_last
                                - stored["pred__last_target_ast"].to_numpy(float)
                            )
                        )
                    ),
                    float(
                        np.max(
                            np.abs(
                                stored["pred__development_prevalence"].to_numpy(float)
                                - development_prevalence
                            )
                        )
                    ),
                )
                maximum_external_difference = max(
                    maximum_external_difference, maximum
                )
                add(
                    f"{drug}_{population}_{cohort}_locked_predictions_reproduced",
                    maximum < 1e-12,
                    f"max_abs_difference={maximum:.3e}",
                )
    add(
        "maximum_external_prediction_difference_below_tolerance",
        maximum_external_difference < 1e-12,
        f"max_abs_difference={maximum_external_difference:.3e}",
    )

    input_paths = {
        "feature_set.json": MATRIX_DIR / "feature_set.json",
        "matrix_armd_mgb_index_14d.csv": MATRIX_DIR
        / "matrix_armd_mgb_index_14d.csv",
        "matrix_mimiciv_index_14d.csv": MATRIX_DIR
        / "matrix_mimiciv_index_14d.csv",
        "matrix_local_hospital_index_14d.csv": MATRIX_DIR
        / "matrix_local_hospital_index_14d.csv",
        "multidrug_feasibility_profile.csv": MODEL_DIR
        / "multidrug_feasibility_profile.csv",
        "frozen_plan": PLAN,
    }
    for name, expected_hash in spec["input_sha256"].items():
        path = input_paths[name]
        add(
            f"input_hash_{name}",
            path.exists() and file_sha256(path) == expected_hash,
            expected_hash,
        )
    add(
        "analysis_script_hash_current",
        file_sha256(ROOT / "extraction" / "run_multidrug_ablation.py")
        == spec["analysis_script_sha256"],
        spec["analysis_script_sha256"],
    )

    checks_frame = pd.DataFrame(checks)
    output = QA_DIR / "multidrug_independent_validation_checks.csv"
    checks_frame.to_csv(output, index=False)
    output.chmod(0o600)
    failed = checks_frame.loc[~checks_frame["passed"]]
    summary = {
        "checks_passed": int(checks_frame["passed"].sum()),
        "checks_total": int(len(checks_frame)),
        "failed_checks": failed["check"].tolist(),
        "confidence_assessment": "share_with_caveats"
        if len(failed) == 0
        else "needs_revision",
        "maximum_recomputed_metric_abs_difference": maximum_metric_difference,
        "maximum_recomputed_external_probability_abs_difference": maximum_external_difference,
        "material_caveats": [
            "Feature-group increments are predictive associations, not causal effects of antibiotic exposure or prior resistance.",
            "Drug-specific testing, resistance prevalence, and case mix differ, so raw AUCs should not be interpreted as a drug difficulty ranking.",
            "First-event P. aeruginosa-specific target-drug AST history is sparse by design.",
            "Local probabilities remain unrecalibrated and resistance prevalence differs by drug and source.",
            "Bootstrap intervals condition on saved predictions and do not repeat full nested model development.",
        ],
    }
    summary_path = QA_DIR / "multidrug_independent_validation_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    summary_path.chmod(0o600)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if len(failed):
        raise RuntimeError(
            f"Independent multidrug validation failed: {failed.to_dict('records')}"
        )


if __name__ == "__main__":
    main()
