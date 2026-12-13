#!/usr/bin/env python3
"""Independent validation of the primary model table and Figures 2–4."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parents[1]
MULTI_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
MERO_DIR = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1"
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
OUTPUT_DIR = ROOT / "output" / "results" / "primary_model_results_v1"
PRIMARY_MODEL = "E_full_core2"

DRUGS = [
    "ciprofloxacin",
    "meropenem",
    "ceftazidime",
    "piperacillin_tazobactam",
    "cefepime",
    "tobramycin",
]
COHORTS = ["armd_mgb_oof", "mimiciv_external", "local_hospital_external"]
MODELS = [
    "A_context",
    "B_plus_antibiotics",
    "C_plus_any_ast",
    "D_plus_pa_ast_aggregates",
    "E_full_core2",
]
MATRIX_BY_COHORT = {
    "armd_mgb_oof": MATRIX_DIR / "matrix_armd_mgb_index_14d.csv",
    "mimiciv_external": MATRIX_DIR / "matrix_mimiciv_index_14d.csv",
    "local_hospital_external": MATRIX_DIR / "matrix_local_hospital_index_14d.csv",
}


def prediction_root(drug: str) -> Path:
    if drug == "meropenem":
        return MERO_DIR
    return MULTI_DIR / "drugs" / drug


def prediction_path(drug: str, cohort: str) -> Path:
    return prediction_root(drug) / "predictions" / "all_events" / f"{cohort}.csv"


def model_path(drug: str) -> Path:
    return prediction_root(drug) / "models" / "all_events" / "locked_E_full_core2.joblib"


def add_check(checks: list[dict], name: str, passed: bool, evidence: str) -> None:
    checks.append({"check": name, "passed": bool(passed), "evidence": evidence})


def validate_prediction_grain(checks: list[dict]) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    performance = pd.read_csv(MULTI_DIR / "six_drug_ablation_performance.csv")
    intervals = pd.read_csv(MULTI_DIR / "six_drug_patient_cluster_bootstrap_intervals.csv")
    matrices = {
        cohort: pd.read_csv(path, usecols=["target_drug", "model_row_id", "outcome_r"])
        for cohort, path in MATRIX_BY_COHORT.items()
    }
    predictions: dict[tuple[str, str], pd.DataFrame] = {}

    for drug in DRUGS:
        for cohort in COHORTS:
            frame = pd.read_csv(prediction_path(drug, cohort))
            predictions[(drug, cohort)] = frame
            matrix = matrices[cohort].loc[matrices[cohort]["target_drug"].eq(drug)]
            joined = frame[["model_row_id", "outcome_r"]].merge(
                matrix,
                on="model_row_id",
                how="outer",
                suffixes=("_prediction", "_matrix"),
                indicator=True,
                validate="one_to_one",
            )
            add_check(
                checks,
                f"{drug}_{cohort}_prediction_key_unique",
                frame["model_row_id"].is_unique,
                f"rows={len(frame)}; duplicate_keys={frame['model_row_id'].duplicated().sum()}",
            )
            add_check(
                checks,
                f"{drug}_{cohort}_matrix_join_complete",
                joined["_merge"].eq("both").all(),
                joined["_merge"].value_counts().to_dict().__str__(),
            )
            outcomes_equal = (
                joined.loc[joined["_merge"].eq("both"), "outcome_r_prediction"].astype(int).to_numpy()
                == joined.loc[joined["_merge"].eq("both"), "outcome_r_matrix"].astype(int).to_numpy()
            ).all()
            add_check(checks, f"{drug}_{cohort}_outcomes_match_matrix", outcomes_equal,
                      f"matched_rows={int(joined['_merge'].eq('both').sum())}")
            add_check(
                checks,
                f"{drug}_{cohort}_probabilities_complete_and_valid",
                all(
                    frame[f"pred__{model}"].notna().all()
                    and frame[f"pred__{model}"].between(0, 1).all()
                    for model in MODELS
                ),
                f"models={len(MODELS)}",
            )
    return predictions, performance, intervals


def validate_table(
    checks: list[dict], predictions: dict, performance: pd.DataFrame, intervals: pd.DataFrame
) -> None:
    table = pd.read_csv(OUTPUT_DIR / "table_2_primary_model_performance.csv")
    add_check(checks, "table_has_18_drug_cohort_rows", len(table) == 18, f"rows={len(table)}")

    for drug in DRUGS:
        primary = performance.loc[
            performance["target_drug"].eq(drug)
            & performance["population"].eq("all_events")
            & performance["model"].eq(PRIMARY_MODEL)
        ]
        threshold_values = primary["armd_oof_threshold"].unique()
        add_check(checks, f"{drug}_threshold_frozen_across_cohorts", len(threshold_values) == 1,
                  f"thresholds={threshold_values.tolist()}")
        threshold = float(threshold_values[0])

        for cohort in COHORTS:
            frame = predictions[(drug, cohort)]
            y = frame["outcome_r"].astype(int).to_numpy()
            probability = frame[f"pred__{PRIMARY_MODEL}"].to_numpy()
            predicted = (probability >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
            expected = table.loc[
                table["target_drug"].eq(drug) & table["cohort"].eq(cohort)
            ].iloc[0]
            actual = np.array(
                [
                    threshold,
                    tn,
                    fp,
                    fn,
                    tp,
                    precision_score(y, predicted, zero_division=0),
                    recall_score(y, predicted, zero_division=0),
                    accuracy_score(y, predicted),
                    f1_score(y, predicted, zero_division=0),
                    roc_auc_score(y, probability),
                ],
                dtype=float,
            )
            reported = expected[
                [
                    "threshold",
                    "true_negative",
                    "false_positive",
                    "false_negative",
                    "true_positive",
                    "precision_ppv",
                    "recall_sensitivity",
                    "accuracy",
                    "f1_score",
                    "roc_auc",
                ]
            ].to_numpy(dtype=float)
            difference = float(np.max(np.abs(actual - reported)))
            add_check(checks, f"{drug}_{cohort}_table_exact_recalculation", difference < 1e-8,
                      f"max_abs_difference={difference:.3e}; TN/FP/FN/TP={tn}/{fp}/{fn}/{tp}")

            ci = intervals.loc[
                intervals["target_drug"].eq(drug)
                & intervals["population"].eq("all_events")
                & intervals["cohort"].eq(cohort)
                & intervals["model"].eq(PRIMARY_MODEL)
                & intervals["metric"].eq("roc_auc")
            ].iloc[0]
            ci_difference = max(
                abs(float(expected["roc_auc_ci_lower"]) - float(ci["ci_lower"])),
                abs(float(expected["roc_auc_ci_upper"]) - float(ci["ci_upper"])),
            )
            add_check(checks, f"{drug}_{cohort}_auc_interval_reconciliation", ci_difference < 1e-8,
                      f"max_abs_difference={ci_difference:.3e}; replicates={int(ci['valid_replicates'])}")

            identity = (
                int(expected["true_negative"])
                + int(expected["false_positive"])
                + int(expected["false_negative"])
                + int(expected["true_positive"])
                == int(expected["n_events"])
            )
            add_check(checks, f"{drug}_{cohort}_confusion_matrix_count_identity", identity,
                      f"n={int(expected['n_events'])}")


def validate_roc_source(
    checks: list[dict], predictions: dict, filename: str, cross_cohort: bool
) -> None:
    source = pd.read_csv(OUTPUT_DIR / filename)
    cohorts = COHORTS if cross_cohort else ["armd_mgb_oof"]
    models = [PRIMARY_MODEL] if cross_cohort else MODELS
    expected_curves = len(DRUGS) * len(cohorts) * len(models)
    actual_curves = source.groupby(["target_drug", "cohort", "model"]).ngroups
    add_check(checks, f"{filename}_curve_count", actual_curves == expected_curves,
              f"expected={expected_curves}; actual={actual_curves}")

    for drug in DRUGS:
        for cohort in cohorts:
            frame = predictions[(drug, cohort)]
            y = frame["outcome_r"].astype(int).to_numpy()
            for model in models:
                probability = frame[f"pred__{model}"].to_numpy()
                fpr, tpr, thresholds = roc_curve(y, probability, drop_intermediate=True)
                reported = source.loc[
                    source["target_drug"].eq(drug)
                    & source["cohort"].eq(cohort)
                    & source["model"].eq(model)
                ].sort_values("point_index")
                same_length = len(reported) == len(fpr)
                coordinate_difference = np.inf
                if same_length:
                    coordinate_difference = float(
                        max(
                            np.max(np.abs(reported["false_positive_rate"].to_numpy() - fpr)),
                            np.max(np.abs(reported["true_positive_rate"].to_numpy() - tpr)),
                        )
                    )
                add_check(
                    checks,
                    f"{drug}_{cohort}_{model}_{filename}_coordinates",
                    same_length and coordinate_difference < 1e-8,
                    f"points={len(fpr)}; max_abs_difference={coordinate_difference:.3e}",
                )


def validate_contributions(checks: list[dict]) -> None:
    summary = pd.read_csv(OUTPUT_DIR / "figure_4_linear_contribution_summary.csv")
    points = pd.read_csv(OUTPUT_DIR / "figure_4_linear_contribution_points.csv.gz")
    feature_union = set()
    models = {}
    for drug in DRUGS:
        model = joblib.load(model_path(drug))
        models[drug] = model
        feature_union.update(model.feature_names_in_)
    matrix = pd.read_csv(
        MATRIX_BY_COHORT["armd_mgb_oof"],
        usecols=["target_drug", "model_row_id"] + sorted(feature_union),
    )

    for drug in DRUGS:
        pipeline = models[drug]
        features = list(pipeline.feature_names_in_)
        data = matrix.loc[matrix["target_drug"].eq(drug)]
        transformed = pipeline.named_steps["preprocess"].transform(data[features])
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        transformed = np.asarray(transformed, dtype=float)
        coefficients = np.asarray(pipeline.named_steps["model"].coef_[0], dtype=float)
        feature_names = np.asarray(pipeline.named_steps["preprocess"].get_feature_names_out())
        contributions = transformed * coefficients
        reconstructed = contributions.sum(axis=1) + float(pipeline.named_steps["model"].intercept_[0])
        decision = pipeline.decision_function(data[features])
        reconstruction_error = float(np.max(np.abs(reconstructed - decision)))
        add_check(checks, f"{drug}_decision_function_reconstruction", reconstruction_error < 1e-12,
                  f"max_abs_difference={reconstruction_error:.3e}")

        mean_absolute = np.mean(np.abs(contributions), axis=0)
        top_indices = np.argsort(mean_absolute)[::-1][:9]
        reported_summary = summary.loc[summary["target_drug"].eq(drug)].sort_values("rank")
        reported_features = reported_summary.loc[~reported_summary["is_other"].astype(bool), "transformed_feature"].tolist()
        expected_features = feature_names[top_indices].tolist()
        add_check(checks, f"{drug}_top_feature_order", reported_features == expected_features,
                  f"features={len(reported_features)}")

        max_point_difference = 0.0
        for rank, feature_index in enumerate(top_indices, start=1):
            reported_points = points.loc[
                points["target_drug"].eq(drug) & points["rank"].eq(rank)
            ].sort_values("point_index")
            difference = float(
                np.max(np.abs(reported_points["contribution_log_odds"].to_numpy() - contributions[:, feature_index]))
            )
            max_point_difference = max(max_point_difference, difference)
        other_indices = np.setdiff1d(np.arange(contributions.shape[1]), top_indices)
        other = contributions[:, other_indices].sum(axis=1)
        reported_other = points.loc[
            points["target_drug"].eq(drug) & points["rank"].eq(10)
        ].sort_values("point_index")
        other_difference = float(
            np.max(np.abs(reported_other["contribution_log_odds"].to_numpy() - other))
        )
        max_point_difference = max(max_point_difference, other_difference)
        add_check(checks, f"{drug}_contribution_source_points", max_point_difference < 1e-8,
                  f"max_abs_difference={max_point_difference:.3e}; event_rows={len(data)}")


def validate_exports(checks: list[dict]) -> None:
    stems = [
        "table_2_primary_model_performance",
        "figure_2_development_ablation_roc",
        "figure_3_cross_cohort_roc",
        "figure_4_linear_contribution_summary",
    ]
    for stem in stems:
        for extension in ["svg", "pdf", "png", "tiff"]:
            path = OUTPUT_DIR / f"{stem}.{extension}"
            add_check(checks, f"{stem}_{extension}_exists", path.exists() and path.stat().st_size > 0,
                      f"bytes={path.stat().st_size if path.exists() else 0}")
        svg_root = ET.parse(OUTPUT_DIR / f"{stem}.svg").getroot()
        text_nodes = sum(1 for node in svg_root.iter() if node.tag.endswith("text"))
        add_check(checks, f"{stem}_svg_editable_text", text_nodes > 0, f"text_nodes={text_nodes}")
        for extension in ["png", "tiff"]:
            with Image.open(OUTPUT_DIR / f"{stem}.{extension}") as image:
                dpi = image.info.get("dpi", (0, 0))
                resolution_ok = image.size[0] >= 4300 and all(abs(float(value) - 600) < 0.2 for value in dpi)
                add_check(checks, f"{stem}_{extension}_600dpi", resolution_ok,
                          f"pixels={image.size}; dpi={dpi}")


def main() -> None:
    checks: list[dict] = []
    predictions, performance, intervals = validate_prediction_grain(checks)
    validate_table(checks, predictions, performance, intervals)
    validate_roc_source(
        checks,
        predictions,
        "figure_2_development_ablation_roc_source_data.csv.gz",
        cross_cohort=False,
    )
    validate_roc_source(
        checks,
        predictions,
        "figure_3_cross_cohort_roc_source_data.csv.gz",
        cross_cohort=True,
    )
    validate_contributions(checks)
    validate_exports(checks)

    failures = [check for check in checks if not check["passed"]]
    report = {
        "overall_assessment": "Share with caveats" if not failures else "Needs revision",
        "artifact_readiness": "Ready for manuscript drafting" if not failures else "Not ready",
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failures),
        "checks_failed": len(failures),
        "data_grain": "One 14-day index respiratory P. aeruginosa culture event and one drug with valid S/I/R AST per prediction row",
        "validated_claims": [
            "Table confusion matrices and operating metrics are exact at frozen ARMD-MGB thresholds.",
            "Development ROC curves use nested out-of-fold probabilities.",
            "External ROC curves use locked probabilities without external refitting or threshold selection.",
            "Feature contributions exactly decompose each locked logistic model decision function.",
        ],
        "required_caveats": [
            "High-sensitivity thresholds intentionally trade specificity and precision for sensitivity.",
            "AUC intervals resample saved patient-clustered predictions; nested model fitting is not repeated within each bootstrap replicate.",
            "Cross-cohort ROC differences are descriptive; no pairwise AUC hypothesis tests were prespecified.",
            "Linear contributions describe model prediction, not causal effects.",
            "The artifacts support research reporting and do not establish clinical deployment readiness.",
        ],
        "failed_checks": failures,
    }

    with (OUTPUT_DIR / "primary_model_results_validation_checks.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["check", "passed", "evidence"])
        writer.writeheader()
        writer.writerows(checks)
    with (OUTPUT_DIR / "primary_model_results_validation_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    summary_lines = [
        "# Primary model results validation",
        "",
        f'**Assessment:** {report["overall_assessment"]}; {report["artifact_readiness"]}.',
        "",
        f'- Checks passed: {report["checks_passed"]}/{report["checks_total"]}',
        f'- Checks failed: {report["checks_failed"]}',
        f'- Analysis grain: {report["data_grain"]}',
        "",
        "## Required caveats",
        "",
    ]
    summary_lines.extend(f"- {item}" for item in report["required_caveats"])
    (OUTPUT_DIR / "primary_model_results_validation_summary.md").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )

    if failures:
        raise SystemExit(f"Validation failed: {len(failures)} checks")


if __name__ == "__main__":
    main()
