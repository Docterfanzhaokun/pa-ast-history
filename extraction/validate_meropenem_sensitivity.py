#!/usr/bin/env python3
"""Independent checks for meropenem_sensitivity_v1 outputs."""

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
OUT_DIR = ROOT / "extraction" / "modeling" / "meropenem_sensitivity_v1"
PRIMARY_DIR = ROOT / "extraction" / "modeling" / "meropenem_v1"
MATRIX_14D = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
MATRIX_30D = ROOT / "extraction" / "model_matrix" / "core2_common_30d_v1"
MATRIX_QA_30D = ROOT / "extraction" / "qa" / "core2_common_30d_v1"
QA_DIR = ROOT / "extraction" / "qa" / "meropenem_sensitivity_v1"

MODEL_NAMES = [
    "development_prevalence",
    "last_meropenem_ast",
    "core1_logistic",
    "core2_logistic",
]
COHORTS = ["armd_mgb_oof", "mimiciv_external", "local_hospital_external"]
COHORT_SOURCE = {
    "armd_mgb_oof": "armd_mgb",
    "mimiciv_external": "mimiciv",
    "local_hospital_external": "local_hospital",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply_filter(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule == "all_valid_meropenem":
        return frame
    if rule == "exclude_current_I":
        return frame.loc[frame["outcome_rs_complete"].notna()].copy()
    if rule == "exclude_multi_phenotype":
        return frame.loc[
            pd.to_numeric(frame["target_multi_phenotype_flag"], errors="coerce").eq(0)
        ].copy()
    if rule == "event_sequence_all_equals_1":
        return frame.loc[
            pd.to_numeric(frame["event_sequence_all"], errors="coerce").eq(1)
        ].copy()
    if rule == "history_identity_reliable_equals_1":
        return frame.loc[
            pd.to_numeric(frame["history_identity_reliable_flag"], errors="coerce").eq(1)
        ].copy()
    raise ValueError(rule)


def decision_net_benefit(y: np.ndarray, probability: np.ndarray, threshold: float) -> float:
    positive = probability >= threshold
    tp = np.sum(positive & (y == 1))
    fp = np.sum(positive & (y == 0))
    return float(tp / len(y) - fp / len(y) * threshold / (1 - threshold))


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    QA_DIR.chmod(0o700)
    spec = json.loads((OUT_DIR / "analysis_spec.json").read_text())
    metrics = pd.read_csv(OUT_DIR / "scenario_performance.csv")
    intervals = pd.read_csv(OUT_DIR / "scenario_core2_patient_bootstrap_intervals.csv")
    thresholds = pd.read_csv(OUT_DIR / "scenario_armd_oof_thresholds.csv")
    dca_curve = pd.read_csv(OUT_DIR / "dca_curve_points.csv")
    dca_summary = pd.read_csv(OUT_DIR / "dca_prespecified_thresholds.csv")
    scenarios = spec["scenario_order"]

    checks: list[dict] = []

    def add(check: str, passed: bool, detail: str) -> None:
        checks.append({"check": check, "passed": bool(passed), "detail": detail})

    required = [
        OUT_DIR / "analysis_spec.json",
        OUT_DIR / "scenario_performance.csv",
        OUT_DIR / "scenario_core2_patient_bootstrap_intervals.csv",
        OUT_DIR / "scenario_cohort_counts.csv",
        OUT_DIR / "scenario_armd_oof_thresholds.csv",
        OUT_DIR / "dca_curve_points.csv",
        OUT_DIR / "dca_prespecified_thresholds.csv",
        OUT_DIR / "figures" / "sensitivity_core2_auc.png",
        OUT_DIR / "figures" / "decision_curves_primary_14d.png",
    ]
    add("required_artifacts_present", all(path.exists() for path in required), f"files={len(required)}")
    add("seven_scenarios_frozen", len(scenarios) == 7 and len(set(scenarios)) == 7, str(scenarios))

    predictions: dict[tuple[str, str], pd.DataFrame] = {}
    for scenario in scenarios:
        scenario_spec = spec["scenarios"][scenario]
        for cohort in COHORTS:
            path = ROOT / scenario_spec["prediction_files"][cohort]
            prediction = pd.read_csv(path)
            predictions[(scenario, cohort)] = prediction
            expected = metrics.loc[
                metrics["scenario"].eq(scenario) & metrics["cohort"].eq(cohort)
            ]
            add(
                f"{scenario}_{cohort}_row_key_unique",
                prediction["model_row_id"].is_unique,
                f"rows={len(prediction)}",
            )
            add(
                f"{scenario}_{cohort}_binary_complete_outcome",
                prediction["observed_outcome"].isin([0, 1]).all(),
                prediction["observed_outcome"].value_counts().to_dict().__str__(),
            )
            add(
                f"{scenario}_{cohort}_rows_patients_match",
                expected["rows"].eq(len(prediction)).all()
                and expected["patients"].eq(prediction["patient_id"].nunique()).all(),
                f"rows={len(prediction)}, patients={prediction['patient_id'].nunique()}",
            )
            add(
                f"{scenario}_{cohort}_no_direct_identifiers",
                not any(
                    token in column.lower()
                    for column in prediction.columns
                    for token in ["name", "masked_id", "admission_id", "barcode", "specimen_no"]
                ),
                ",".join(prediction.columns),
            )
            y = prediction["observed_outcome"].to_numpy(int)
            for model_name in MODEL_NAMES:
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
                    f"{scenario}_{cohort}_{model_name}_metrics_reproduced",
                    maximum_difference < 1e-12
                    and np.isfinite(probability).all()
                    and ((probability >= 0) & (probability <= 1)).all(),
                    f"max_abs_difference={maximum_difference:.3e}",
                )

    # Verify scenario-specific ARMD thresholds achieve the prespecified target.
    for scenario in [item for item in scenarios if item != "reliable_identity_14d"]:
        scenario_thresholds = thresholds.loc[thresholds["scenario"].eq(scenario)]
        development = predictions[(scenario, "armd_mgb_oof")]
        sensitivity_values = {}
        for row in scenario_thresholds.itertuples():
            y = development["observed_outcome"].to_numpy(int)
            probability = development[f"pred__{row.model}"].to_numpy(float)
            classified = probability >= float(row.threshold)
            sensitivity_values[row.model] = float(np.sum(classified & (y == 1)) / np.sum(y == 1))
        add(
            f"{scenario}_armd_threshold_sensitivity_target",
            all(value >= 0.90 - 1e-12 for value in sensitivity_values.values()),
            str(sensitivity_values),
        )

    # Independently reload locked models and reproduce both external predictions.
    retrained = [
        scenario
        for scenario in scenarios
        if spec["scenarios"][scenario]["fit_policy"].startswith("retrain")
    ]
    for scenario in retrained:
        scenario_spec = spec["scenarios"][scenario]
        matrix_dir = Path(scenario_spec["matrix_dir"])
        feature_spec = json.loads((matrix_dir / "feature_set.json").read_text())
        model_dir = ROOT / scenario_spec["model_dir"]
        core1 = joblib.load(model_dir / "locked_core1_logistic.joblib")
        core2 = joblib.load(model_dir / "locked_core2_logistic.joblib")
        numeric = set(feature_spec["numeric_feature_columns"])
        needed = set(feature_spec["feature_columns"]) | {
            "model_row_id",
            "target_drug",
            "outcome_r",
            "outcome_nonsusceptible",
            "outcome_rs_complete",
            "target_multi_phenotype_flag",
            "event_sequence_all",
            "history_identity_reliable_flag",
        }
        for cohort in ["mimiciv_external", "local_hospital_external"]:
            source = COHORT_SOURCE[cohort]
            matrix_path = matrix_dir / f"matrix_{source}_index_{scenario_spec['index_window']}.csv"
            matrix = pd.read_csv(
                matrix_path,
                usecols=lambda column: column in needed,
                low_memory=False,
            )
            matrix = matrix.loc[matrix["target_drug"].eq("meropenem")].copy()
            matrix = apply_filter(matrix, scenario_spec["filter_rule"])
            for column in numeric.intersection(matrix.columns):
                matrix[column] = pd.to_numeric(matrix[column], errors="coerce")
            stored = predictions[(scenario, cohort)].set_index("model_row_id")
            matrix = matrix.set_index("model_row_id").loc[stored.index]
            recomputed_core1 = core1.predict_proba(matrix[spec["scenarios"][scenario].get("core1_features", [
                "age_group", "sex", "setting_harmonized", "event_sequence_all",
                "prior_pa_culture_any", "days_since_previous_pa", "days_since_previous_pa_missing"
            ])])[:, 1]
            recomputed_core2 = core2.predict_proba(matrix[feature_spec["feature_columns"]])[:, 1]
            maximum_difference = max(
                float(np.max(np.abs(recomputed_core1 - stored["pred__core1_logistic"]))),
                float(np.max(np.abs(recomputed_core2 - stored["pred__core2_logistic"]))),
            )
            add(
                f"{scenario}_{cohort}_locked_models_reproduced",
                maximum_difference < 1e-12,
                f"max_abs_difference={maximum_difference:.3e}",
            )

    # The first-event-only scenario must contain no repeated patient events.
    for cohort in COHORTS:
        prediction = predictions[("first_event_only_14d", cohort)]
        add(
            f"first_event_only_{cohort}_one_row_per_patient",
            len(prediction) == prediction["patient_id"].nunique(),
            f"rows={len(prediction)}, patients={prediction['patient_id'].nunique()}",
        )

    primary_local = predictions[("primary_14d", "local_hospital_external")]
    reliable_local = predictions[("reliable_identity_14d", "local_hospital_external")]
    add(
        "reliable_identity_local_is_strict_subset",
        set(reliable_local["model_row_id"]).issubset(set(primary_local["model_row_id"]))
        and len(reliable_local) < len(primary_local),
        f"primary={len(primary_local)}, reliable={len(reliable_local)}",
    )
    for cohort in ["armd_mgb_oof", "mimiciv_external"]:
        add(
            f"reliable_identity_{cohort}_unchanged",
            set(predictions[("primary_14d", cohort)]["model_row_id"])
            == set(predictions[("reliable_identity_14d", cohort)]["model_row_id"]),
            "all identities reliable",
        )

    # Recalculate decision-curve points and prespecified summaries from primary predictions.
    for cohort in COHORTS:
        prediction = predictions[("primary_14d", cohort)]
        y = prediction["observed_outcome"].to_numpy(int)
        for threshold in [0.1, 0.2, 0.3]:
            for strategy, probability in {
                "core2_logistic": prediction["pred__core2_logistic"].to_numpy(float),
                "last_meropenem_ast": prediction["pred__last_meropenem_ast"].to_numpy(float),
                "treat_all": np.ones(len(prediction)),
                "treat_none": np.zeros(len(prediction)),
            }.items():
                stored = dca_curve.loc[
                    dca_curve["cohort"].eq(cohort)
                    & dca_curve["strategy"].eq(strategy)
                    & np.isclose(dca_curve["threshold_probability"], threshold),
                    "net_benefit",
                ].iloc[0]
                recalculated = decision_net_benefit(y, probability, threshold)
                add(
                    f"dca_{cohort}_{threshold}_{strategy}_reproduced",
                    abs(float(stored) - recalculated) < 1e-12,
                    f"difference={abs(float(stored)-recalculated):.3e}",
                )

    add(
        "bootstrap_estimates_match_point_metrics",
        intervals.merge(
            metrics.loc[metrics["model"].eq("core2_logistic")],
            on=["scenario", "cohort", "model"],
            suffixes=("_interval", "_metric"),
        ).apply(
            lambda row: abs(float(row["estimate"]) - float(row[row["metric"]])) < 1e-12,
            axis=1,
        ).all(),
        "ROC-AUC, PR-AUC, and Brier point estimates",
    )
    add(
        "bootstrap_intervals_ordered_complete",
        intervals["valid_replicates"].eq(500).all()
        and (intervals["ci_lower"] <= intervals["ci_upper"]).all()
        and dca_summary["valid_replicates"].eq(500).all()
        and (dca_summary["ci_lower"] <= dca_summary["ci_upper"]).all(),
        "all 500 patient-cluster replicates",
    )

    thirty_day_qa = pd.read_csv(MATRIX_QA_30D / "checks.csv")
    add(
        "thirty_day_matrix_qa_passed",
        thirty_day_qa["passed"].astype(bool).all(),
        f"{thirty_day_qa['passed'].astype(bool).sum()}/{len(thirty_day_qa)}",
    )

    input_paths = {
        "primary_model_spec.json": PRIMARY_DIR / "model_spec.json",
        "primary_performance_metrics.csv": PRIMARY_DIR / "performance_metrics.csv",
        **{
            f"14d/{path.name}": path
            for path in MATRIX_14D.glob("matrix_*_index_14d.csv")
        },
        **{
            f"30d/{path.name}": path
            for path in MATRIX_30D.glob("matrix_*_index_30d.csv")
        },
    }
    for name, expected_hash in spec["input_sha256"].items():
        path = input_paths[name]
        add(
            f"input_hash_{name.replace('/', '_')}",
            path.exists() and file_sha256(path) == expected_hash,
            expected_hash,
        )
    add(
        "analysis_script_hash_current",
        file_sha256(ROOT / "extraction" / "run_meropenem_sensitivity.py")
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
            "First-event performance is lower because prior P. aeruginosa and prior AST histories are much sparser; this is clinically important heterogeneity, not evidence that the primary all-event model is invalid.",
            "Decision-curve thresholds encode hypothetical relative harms and do not establish improved patient outcomes.",
            "Local probabilities remain unrecalibrated and its resistance prevalence is markedly higher than ARMD-MGB.",
            "Bootstrap intervals condition on saved predictions and do not repeat full nested development.",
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
