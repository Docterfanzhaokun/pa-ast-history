#!/usr/bin/env python3
"""Independent reproducibility and calculation checks for meropenem_v1."""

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
MODEL_DIR = ROOT / "extraction" / "modeling" / "meropenem_v1"
QA_DIR = ROOT / "extraction" / "qa" / "meropenem_v1"

PREDICTION_FILES = {
    "armd_mgb_oof": MODEL_DIR / "predictions_armd_mgb_oof.csv",
    "mimiciv_external": MODEL_DIR / "predictions_mimiciv_external.csv",
    "local_hospital_external": MODEL_DIR / "predictions_local_hospital_external.csv",
}
SOURCE_FILES = {
    "armd_mgb_oof": MATRIX_DIR / "matrix_armd_mgb_index_14d.csv",
    "mimiciv_external": MATRIX_DIR / "matrix_mimiciv_index_14d.csv",
    "local_hospital_external": MATRIX_DIR / "matrix_local_hospital_index_14d.csv",
}
MODEL_NAMES = [
    "development_prevalence",
    "last_meropenem_ast",
    "core1_logistic",
    "core2_logistic",
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    QA_DIR.chmod(0o700)
    spec = json.loads((MODEL_DIR / "model_spec.json").read_text())
    metrics = pd.read_csv(MODEL_DIR / "performance_metrics.csv")
    intervals = pd.read_csv(MODEL_DIR / "patient_cluster_bootstrap_intervals.csv")
    paired = pd.read_csv(MODEL_DIR / "paired_model_differences.csv")
    thresholds = pd.read_csv(MODEL_DIR / "armd_oof_thresholds.csv").set_index("model")["threshold"].to_dict()
    hyperparameters = pd.read_csv(MODEL_DIR / "hyperparameter_selection.csv")
    feature_spec = json.loads((MATRIX_DIR / "feature_set.json").read_text())
    predictions = {cohort: pd.read_csv(path) for cohort, path in PREDICTION_FILES.items()}

    checks: list[dict] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    required = [
        MODEL_DIR / "locked_core1_logistic.joblib",
        MODEL_DIR / "locked_core2_logistic.joblib",
        MODEL_DIR / "model_spec.json",
        MODEL_DIR / "performance_metrics.csv",
        MODEL_DIR / "patient_cluster_bootstrap_intervals.csv",
        MODEL_DIR / "paired_model_differences.csv",
        *PREDICTION_FILES.values(),
    ]
    add("required_artifacts_present", all(path.exists() for path in required), f"files={len(required)}")

    for cohort, prediction in predictions.items():
        add(f"{cohort}_model_row_unique", prediction["model_row_id"].is_unique, f"rows={len(prediction)}")
        add(f"{cohort}_binary_complete_label", prediction["outcome_r"].isin([0, 1]).all(), "R vs S+I")
        add(
            f"{cohort}_no_direct_identifier_columns",
            not any(
                token in column.lower()
                for column in prediction.columns
                for token in ["name", "masked_id", "admission_id", "barcode", "specimen_no"]
            ),
            ",".join(prediction.columns),
        )
        for model_name in MODEL_NAMES:
            probability = prediction[f"pred__{model_name}"]
            add(
                f"{cohort}_{model_name}_probability_range",
                probability.notna().all() and probability.between(0, 1).all(),
                f"min={probability.min():.6f}, max={probability.max():.6f}",
            )

            expected = metrics.loc[
                metrics["cohort"].eq(cohort) & metrics["model"].eq(model_name)
            ].iloc[0]
            recomputed = {
                "roc_auc": roc_auc_score(prediction["outcome_r"], probability),
                "pr_auc": average_precision_score(prediction["outcome_r"], probability),
                "brier_score": brier_score_loss(prediction["outcome_r"], probability),
            }
            maximum_difference = max(
                abs(float(expected[metric]) - float(value))
                for metric, value in recomputed.items()
            )
            add(
                f"{cohort}_{model_name}_metric_recalculation",
                maximum_difference < 1e-12,
                f"max_abs_difference={maximum_difference:.3e}",
            )

    development_metrics = metrics.loc[metrics["cohort"].eq("armd_mgb_oof")].set_index("model")
    add(
        "armd_thresholds_meet_sensitivity_target",
        (development_metrics.loc[MODEL_NAMES, "sensitivity"] >= 0.90).all(),
        development_metrics.loc[MODEL_NAMES, "sensitivity"].to_dict().__str__(),
    )
    add(
        "thresholds_selected_only_once",
        set(thresholds) == set(MODEL_NAMES),
        str(thresholds),
    )

    for model_name in ["core1_logistic", "core2_logistic"]:
        final_trace = hyperparameters.loc[
            hyperparameters["model"].eq(model_name)
            & hyperparameters["outer_fold"].eq("final_full_armd")
        ]
        selected = float(spec["selected_regularization_c_final"][model_name])
        expected_selected = float(
            final_trace.sort_values(["inner_log_loss", "regularization_c"]).iloc[0]["regularization_c"]
        )
        add(
            f"{model_name}_final_c_minimizes_inner_log_loss",
            selected == expected_selected,
            f"selected={selected}, expected={expected_selected}",
        )

    add(
        "bootstrap_replicates_complete",
        intervals["valid_replicates"].eq(500).all(),
        f"min={intervals['valid_replicates'].min()}, max={intervals['valid_replicates'].max()}",
    )
    add(
        "bootstrap_intervals_ordered",
        (intervals["ci_lower"] <= intervals["ci_upper"]).all(),
        "2.5th <= 97.5th percentile",
    )
    add(
        "paired_bootstrap_replicates_complete",
        paired["valid_replicates"].eq(500).all(),
        f"min={paired['valid_replicates'].min()}, max={paired['valid_replicates'].max()}",
    )
    add(
        "paired_bootstrap_intervals_ordered",
        (paired["ci_lower"] <= paired["ci_upper"]).all(),
        "positive differences favor Core-2",
    )

    for name, expected_hash in spec["input_sha256"].items():
        path = MATRIX_DIR / name
        add(
            f"input_hash_{name}",
            path.exists() and file_sha256(path) == expected_hash,
            expected_hash,
        )

    # Independently reload the locked sklearn objects and reproduce external
    # probabilities from the frozen matrices.
    core1 = joblib.load(MODEL_DIR / "locked_core1_logistic.joblib")
    core2 = joblib.load(MODEL_DIR / "locked_core2_logistic.joblib")
    numeric = set(feature_spec["numeric_feature_columns"])
    for cohort in ["mimiciv_external", "local_hospital_external"]:
        needed = set(spec["core2_features"]) | {
            "model_row_id", "target_drug", "outcome_r"
        }
        matrix = pd.read_csv(
            SOURCE_FILES[cohort],
            usecols=lambda column: column in needed,
            low_memory=False,
        )
        matrix = matrix.loc[matrix["target_drug"].eq("meropenem")].copy()
        for column in numeric.intersection(matrix.columns):
            matrix[column] = pd.to_numeric(matrix[column], errors="coerce")
        stored = predictions[cohort].set_index("model_row_id")
        matrix = matrix.set_index("model_row_id").loc[stored.index]
        core1_recomputed = core1.predict_proba(matrix[spec["core1_features"]])[:, 1]
        core2_recomputed = core2.predict_proba(matrix[spec["core2_features"]])[:, 1]
        add(
            f"{cohort}_locked_core1_reproduced",
            np.allclose(core1_recomputed, stored["pred__core1_logistic"], atol=1e-12, rtol=0),
            f"max_abs_difference={np.max(np.abs(core1_recomputed - stored['pred__core1_logistic'])):.3e}",
        )
        add(
            f"{cohort}_locked_core2_reproduced",
            np.allclose(core2_recomputed, stored["pred__core2_logistic"], atol=1e-12, rtol=0),
            f"max_abs_difference={np.max(np.abs(core2_recomputed - stored['pred__core2_logistic'])):.3e}",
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
            "Local resistance prevalence differs markedly from ARMD-MGB; external probabilities are not locally recalibrated.",
            "Bootstrap intervals condition on the saved predictions and do not repeat the entire nested model-development process.",
            "The ARMD operating threshold is optimized on ARMD out-of-fold predictions and is evaluated unchanged externally.",
            "This is a conditional AST prediction among cultures eventually positive for P. aeruginosa, not a treatment recommendation.",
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
