#!/usr/bin/env python3
"""Independent reproducibility checks for meropenem_ablation_v1."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.umask(0o077)

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
MODEL_DIR = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1"
PRIMARY_DIR = ROOT / "extraction" / "modeling" / "meropenem_v1"
QA_DIR = ROOT / "extraction" / "qa" / "meropenem_ablation_v1"

SOURCE_FILES = {
    "armd_mgb_oof": MATRIX_DIR / "matrix_armd_mgb_index_14d.csv",
    "mimiciv_external": MATRIX_DIR / "matrix_mimiciv_index_14d.csv",
    "local_hospital_external": MATRIX_DIR / "matrix_local_hospital_index_14d.csv",
}
PRIMARY_PREDICTIONS = {
    "armd_mgb_oof": PRIMARY_DIR / "predictions_armd_mgb_oof.csv",
    "mimiciv_external": PRIMARY_DIR / "predictions_mimiciv_external.csv",
    "local_hospital_external": PRIMARY_DIR / "predictions_local_hospital_external.csv",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def filter_population(frame: pd.DataFrame, population: str) -> pd.DataFrame:
    if population == "all_events":
        return frame.copy()
    sequence = pd.to_numeric(frame["event_sequence_all"], errors="raise")
    if population == "first_event":
        return frame.loc[sequence.eq(1)].copy()
    if population == "recurrent_event":
        return frame.loc[sequence.gt(1)].copy()
    raise ValueError(population)


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    QA_DIR.chmod(0o700)
    spec = json.loads((MODEL_DIR / "analysis_spec.json").read_text())
    feature_spec = json.loads((MATRIX_DIR / "feature_set.json").read_text())
    metrics = pd.read_csv(MODEL_DIR / "ablation_performance.csv")
    intervals = pd.read_csv(MODEL_DIR / "patient_cluster_bootstrap_intervals.csv")
    differences = pd.read_csv(MODEL_DIR / "paired_incremental_differences.csv")
    thresholds = pd.read_csv(MODEL_DIR / "armd_oof_thresholds.csv")
    hyperparameters = pd.read_csv(MODEL_DIR / "hyperparameter_selection.csv")

    populations = spec["populations"]
    cohorts = ["armd_mgb_oof", "mimiciv_external", "local_hospital_external"]
    ablation_models = spec["ablation_models"]
    all_models = spec["models"]
    cumulative = spec["cumulative_features"]

    checks: list[dict] = []

    def add(check: str, passed: bool, detail: str) -> None:
        checks.append({"check": check, "passed": bool(passed), "detail": detail})

    required = [
        MODEL_DIR / "analysis_spec.json",
        MODEL_DIR / "feature_groups.json",
        MODEL_DIR / "ablation_performance.csv",
        MODEL_DIR / "patient_cluster_bootstrap_intervals.csv",
        MODEL_DIR / "paired_incremental_differences.csv",
        MODEL_DIR / "armd_oof_thresholds.csv",
        MODEL_DIR / "hyperparameter_selection.csv",
        MODEL_DIR / "locked_model_coefficients.csv",
        MODEL_DIR / "figures" / "ablation_auc_path.png",
        MODEL_DIR / "figures" / "adjacent_auc_differences.png",
    ]
    add("required_artifacts_present", all(path.exists() for path in required), f"files={len(required)}")

    groups = spec["feature_groups"]
    flat = sum(groups.values(), [])
    add(
        "feature_groups_partition_frozen_core2",
        len(flat) == 69
        and len(set(flat)) == 69
        and set(flat) == set(feature_spec["feature_columns"]),
        str({name: len(features) for name, features in groups.items()}),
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

    predictions = {}
    for population in populations:
        for cohort in cohorts:
            path = MODEL_DIR / "predictions" / population / f"{cohort}.csv"
            prediction = pd.read_csv(path)
            predictions[(population, cohort)] = prediction
            expected = metrics.loc[
                metrics["population"].eq(population) & metrics["cohort"].eq(cohort)
            ]
            add(
                f"{population}_{cohort}_row_key_unique",
                prediction["model_row_id"].is_unique,
                f"rows={len(prediction)}",
            )
            add(
                f"{population}_{cohort}_binary_complete_label",
                prediction["outcome_r"].isin([0, 1]).all(),
                prediction["outcome_r"].value_counts().to_dict().__str__(),
            )
            add(
                f"{population}_{cohort}_rows_patients_match",
                expected["rows"].eq(len(prediction)).all()
                and expected["patients"].eq(prediction["patient_id"].nunique()).all(),
                f"rows={len(prediction)}, patients={prediction['patient_id'].nunique()}",
            )
            add(
                f"{population}_{cohort}_population_rule",
                (
                    population == "all_events"
                    or (
                        population == "first_event"
                        and prediction["event_sequence_all"].eq(1).all()
                        and len(prediction) == prediction["patient_id"].nunique()
                    )
                    or (
                        population == "recurrent_event"
                        and prediction["event_sequence_all"].gt(1).all()
                    )
                ),
                f"sequence_min={prediction['event_sequence_all'].min()}, sequence_max={prediction['event_sequence_all'].max()}",
            )
            add(
                f"{population}_{cohort}_no_direct_identifiers",
                not any(
                    token in column.lower()
                    for column in prediction.columns
                    for token in ["name", "masked_id", "admission_id", "barcode", "specimen_no"]
                ),
                ",".join(prediction.columns),
            )
            y = prediction["outcome_r"].to_numpy(int)
            for model_name in all_models:
                probability = prediction[f"pred__{model_name}"].to_numpy(float)
                expected_row = expected.loc[expected["model"].eq(model_name)].iloc[0]
                recalculated = {
                    "roc_auc": roc_auc_score(y, probability),
                    "pr_auc": average_precision_score(y, probability),
                    "brier_score": brier_score_loss(y, probability),
                }
                maximum_difference = max(
                    abs(float(expected_row[metric]) - float(value))
                    for metric, value in recalculated.items()
                )
                add(
                    f"{population}_{cohort}_{model_name}_metrics_reproduced",
                    maximum_difference < 1e-12
                    and np.isfinite(probability).all()
                    and ((probability >= 0) & (probability <= 1)).all(),
                    f"max_abs_difference={maximum_difference:.3e}",
                )

    # Thresholds must be selected from the matching ARMD OOF population only.
    for population in populations:
        development = predictions[(population, "armd_mgb_oof")]
        y = development["outcome_r"].to_numpy(int)
        threshold_rows = thresholds.loc[thresholds["population"].eq(population)]
        sensitivities = {}
        for row in threshold_rows.itertuples():
            probability = development[f"pred__{row.model}"].to_numpy(float)
            sensitivities[row.model] = float(
                np.sum((probability >= row.threshold) & (y == 1)) / np.sum(y == 1)
            )
        add(
            f"{population}_thresholds_meet_90pct_sensitivity",
            set(sensitivities) == set(all_models)
            and all(value >= 0.90 - 1e-12 for value in sensitivities.values()),
            str(sensitivities),
        )

    # Point estimates in interval and paired-difference files must reconcile.
    merged_intervals = intervals.merge(
        metrics,
        on=["population", "cohort", "model"],
        validate="many_to_one",
        suffixes=("_interval", "_metric"),
    )
    add(
        "interval_estimates_match_metrics",
        merged_intervals.apply(
            lambda row: abs(float(row["estimate"]) - float(row[row["metric"]])) < 1e-12,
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
        point = metrics.loc[
            metrics["population"].eq(row.population)
            & metrics["cohort"].eq(row.cohort)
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

    # Verify selected C minimizes the saved final-full-ARMD inner log loss.
    for population in populations:
        for model_name in ablation_models:
            final_trace = hyperparameters.loc[
                hyperparameters["population"].eq(population)
                & hyperparameters["model"].eq(model_name)
                & hyperparameters["outer_fold"].eq("final_full_armd")
            ]
            expected_c = float(
                final_trace.sort_values(["inner_log_loss", "regularization_c"]).iloc[0][
                    "regularization_c"
                ]
            )
            stored_c = float(
                spec["selected_regularization_c_final"][population][model_name]
            )
            add(
                f"{population}_{model_name}_final_c_minimizes_log_loss",
                expected_c == stored_c,
                f"selected={stored_c}, expected={expected_c}",
            )

    # Independently reload locked models and reproduce both external cohorts.
    numeric = set(feature_spec["numeric_feature_columns"])
    needed = set(feature_spec["feature_columns"]) | {
        "model_row_id",
        "target_drug",
        "event_sequence_all",
    }
    for population in populations:
        population_model_dir = MODEL_DIR / "models" / population
        locked_models = {
            model_name: joblib.load(population_model_dir / f"locked_{model_name}.joblib")
            for model_name in ablation_models
        }
        last_mapping = json.loads(
            (population_model_dir / "locked_last_meropenem_ast.json").read_text()
        )
        development_probability = float(
            metrics.loc[
                metrics["population"].eq(population)
                & metrics["cohort"].eq("armd_mgb_oof")
                & metrics["model"].eq("development_prevalence"),
                "prevalence",
            ].iloc[0]
        )
        for cohort in ["mimiciv_external", "local_hospital_external"]:
            matrix = pd.read_csv(
                SOURCE_FILES[cohort],
                usecols=lambda column: column in needed,
                low_memory=False,
            )
            matrix = matrix.loc[matrix["target_drug"].eq("meropenem")].copy()
            matrix = filter_population(matrix, population)
            for column in numeric.intersection(matrix.columns):
                matrix[column] = pd.to_numeric(matrix[column], errors="coerce")
            stored = predictions[(population, cohort)].set_index("model_row_id")
            matrix = matrix.set_index("model_row_id").loc[stored.index]
            maximum_difference = 0.0
            for model_name in ablation_models:
                recomputed = locked_models[model_name].predict_proba(
                    matrix[cumulative[model_name]]
                )[:, 1]
                maximum_difference = max(
                    maximum_difference,
                    float(
                        np.max(
                            np.abs(recomputed - stored[f"pred__{model_name}"].to_numpy(float))
                        )
                    ),
                )
            categories = matrix["ast__last_result"].fillna("none").astype(str)
            recomputed_last = (
                categories.map(last_mapping["category_probabilities"])
                .fillna(last_mapping["fallback_probability"])
                .to_numpy(float)
            )
            maximum_difference = max(
                maximum_difference,
                float(
                    np.max(
                        np.abs(
                            recomputed_last
                            - stored["pred__last_meropenem_ast"].to_numpy(float)
                        )
                    )
                ),
                float(
                    np.max(
                        np.abs(
                            stored["pred__development_prevalence"].to_numpy(float)
                            - development_probability
                        )
                    )
                ),
            )
            add(
                f"{population}_{cohort}_locked_predictions_reproduced",
                maximum_difference < 1e-12,
                f"max_abs_difference={maximum_difference:.3e}",
            )

    # All-event A and E must exactly reproduce the prior Core-1/Core-2 run.
    for cohort in cohorts:
        current = predictions[("all_events", cohort)].set_index("model_row_id")
        previous = pd.read_csv(PRIMARY_PREDICTIONS[cohort]).set_index("model_row_id")
        previous = previous.loc[current.index]
        maximum_difference = max(
            float(
                np.max(
                    np.abs(
                        current["pred__A_context"]
                        - previous["pred__core1_logistic"]
                    )
                )
            ),
            float(
                np.max(
                    np.abs(
                        current["pred__E_full_core2"]
                        - previous["pred__core2_logistic"]
                    )
                )
            ),
        )
        add(
            f"{cohort}_prior_primary_predictions_reproduced",
            maximum_difference < 1e-9,
            f"max_abs_difference={maximum_difference:.3e}",
        )

    input_paths = {
        "feature_set.json": MATRIX_DIR / "feature_set.json",
        "matrix_armd_mgb_index_14d.csv": MATRIX_DIR / "matrix_armd_mgb_index_14d.csv",
        "matrix_mimiciv_index_14d.csv": MATRIX_DIR / "matrix_mimiciv_index_14d.csv",
        "matrix_local_hospital_index_14d.csv": MATRIX_DIR / "matrix_local_hospital_index_14d.csv",
        "primary_performance_metrics.csv": PRIMARY_DIR / "performance_metrics.csv",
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
        file_sha256(ROOT / "extraction" / "run_meropenem_ablation.py")
        == spec["analysis_script_sha256"],
        spec["analysis_script_sha256"],
    )

    checks_frame = pd.DataFrame(checks)
    path = QA_DIR / "independent_validation_checks.csv"
    checks_frame.to_csv(path, index=False)
    path.chmod(0o600)
    failed = checks_frame.loc[~checks_frame["passed"]]
    summary = {
        "checks_passed": int(checks_frame["passed"].sum()),
        "checks_total": int(len(checks_frame)),
        "failed_checks": failed["check"].tolist(),
        "confidence_assessment": "share_with_caveats" if len(failed) == 0 else "needs_revision",
        "material_caveats": [
            "Feature-group increments are predictive associations, not causal effects of antibiotic exposure or prior resistance.",
            "First-event P. aeruginosa-specific AST history is sparse, so PA-specific increments are estimated with limited information.",
            "Local probabilities remain unrecalibrated and its resistance prevalence differs markedly from ARMD-MGB.",
            "Bootstrap intervals condition on saved predictions and do not repeat full nested model development.",
        ],
    }
    summary_path = QA_DIR / "independent_validation_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    summary_path.chmod(0o600)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if len(failed):
        raise RuntimeError(f"Independent validation failed: {failed.to_dict('records')}")


if __name__ == "__main__":
    main()
