#!/usr/bin/env python3
"""Independent QA for Supplementary Table S2 and Figure S4 source data."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.umask(0o077)

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
MODEL_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
MEROPENEM_DIR = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1"
OUT_DIR = ROOT / "output" / "results" / "comparability_subgroups_v1"

DRUGS = [
    "meropenem", "cefepime", "ceftazidime", "piperacillin_tazobactam",
    "ciprofloxacin", "tobramycin",
]
SOURCES = ["armd_mgb", "mimiciv", "local_hospital"]
COHORTS = {
    "armd_mgb": "armd_mgb_oof",
    "mimiciv": "mimiciv_external",
    "local_hospital": "local_hospital_external",
}
LEVELS = [
    ("Overall", "All"),
    ("Age", "18–44"), ("Age", "45–64"), ("Age", "65–74"), ("Age", "≥75"),
    ("Sex", "female"), ("Sex", "male"),
    ("Setting", "Inpatient"), ("Setting", "Other/unknown"),
    ("Prior PA target-drug AST", "0"),
    ("Prior PA target-drug AST", "1"),
    ("Prior PA target-drug AST", "≥2"),
]
MIN_ROWS = 100
MIN_R = 20
MIN_NON_R = 20
METRICS = [
    "roc_auc", "pr_auc", "brier_score", "false_negative_rate",
    "calibration_intercept", "calibration_slope",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matrix_path(source: str) -> Path:
    return MATRIX_DIR / f"matrix_{source}_index_14d.csv"


def prediction_path(drug: str, source: str) -> Path:
    cohort = COHORTS[source]
    base = MEROPENEM_DIR if drug == "meropenem" else MODEL_DIR / "drugs" / drug
    return base / "predictions" / "all_events" / f"{cohort}.csv"


def calibrate(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def loss(parameters: np.ndarray) -> float:
        linear = parameters[0] + parameters[1] * z
        return float(np.sum(np.logaddexp(0.0, linear) - y * linear))

    result = minimize(loss, np.array([0.0, 1.0]), method="BFGS")
    if not np.isfinite(result.fun):
        return np.nan, np.nan
    return float(result.x[0]), float(result.x[1])


def add_subgroups(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    age_map = {
        "18-24": "18–44", "25-34": "18–44", "35-44": "18–44",
        "45-54": "45–64", "55-64": "45–64", "65-74": "65–74",
        "75-84": "≥75", "85-89": "≥75", "90+": "≥75",
    }
    out["Age"] = out["age_group"].map(age_map)
    out["Sex"] = out["sex"]
    out["Setting"] = np.where(
        out["setting_harmonized"].eq("inpatient"), "Inpatient", "Other/unknown"
    )
    history = pd.to_numeric(out["ast__prior_pa_ast_event_count__all_prior"], errors="coerce")
    out["Prior PA target-drug AST"] = np.select(
        [history.eq(0), history.eq(1), history.ge(2)], ["0", "1", "≥2"], default=None
    )
    return out


def point_metrics(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
    y = frame["outcome_r"].to_numpy(int)
    p = frame["pred__E_full_core2"].to_numpy(float)
    predicted = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    intercept, slope = calibrate(y, p)
    return {
        "rows": len(frame),
        "patients": frame["patient_id"].nunique(),
        "resistant": int(y.sum()),
        "nonresistant": int(len(y) - y.sum()),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier_score": brier_score_loss(y, p),
        "false_negative_rate": fn / (tp + fn),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def main() -> None:
    checks: list[dict] = []

    def check(name: str, passed: bool, expected: object = "", observed: object = "", detail: str = "") -> None:
        checks.append({
            "check": name, "passed": bool(passed), "expected": expected,
            "observed": observed, "detail": detail,
        })

    feature_spec = json.loads((MATRIX_DIR / "feature_set.json").read_text())
    feature_columns = feature_spec["feature_columns"]
    required = [
        "analysis_event_id", "model_row_id", "patient_id", "target_drug", "culture_time_t0",
        "age_group", "sex", "setting_harmonized", "event_sequence_all",
        "prior_pa_culture_any", "history_identity_reliable_flag", "target_multi_phenotype_flag",
        "ast__prior_ast_event_count__all_prior", "ast__prior_pa_ast_event_count__all_prior",
        "abx_any__any_recorded_antimicrobial__all_prior", "abx_same_drug_any__all_prior",
        "outcome_r", "outcome_rs_complete",
    ]
    matrices: dict[str, pd.DataFrame] = {}
    events: dict[str, pd.DataFrame] = {}
    for source in SOURCES:
        header = pd.read_csv(matrix_path(source), nrows=0).columns
        check(
            f"{source}: all frozen Core-2 predictors present",
            all(column in header for column in feature_columns),
            f"{len(feature_columns)}/{len(feature_columns)}",
            f"{sum(column in header for column in feature_columns)}/{len(feature_columns)}",
        )
        frame = pd.read_csv(matrix_path(source), usecols=required, low_memory=False)
        frame = frame.loc[frame["target_drug"].isin(DRUGS)].reset_index(drop=True)
        matrices[source] = frame
        events[source] = (
            frame.sort_values(["analysis_event_id", "target_drug"])
            .drop_duplicates("analysis_event_id").reset_index(drop=True)
        )

    # Table S2: shape, uniqueness, and every numeric numerator/denominator.
    table = pd.read_csv(OUT_DIR / "supplementary_table_s2_source_data.csv")
    check("Table S2 has 28 characteristics × 3 sources", len(table) == 84, 84, len(table))
    check(
        "Table S2 order-source keys are unique",
        not table.duplicated(["order", "source"]).any(), 0,
        int(table.duplicated(["order", "source"], keep=False).sum()),
    )

    def numeric_expectations(source: str) -> dict[int, tuple[int, int]]:
        matrix = matrices[source]
        event = events[source]
        tob = matrix.loc[matrix["target_drug"].eq("tobramycin")]
        return {
            3: (event["patient_id"].nunique(), 1),
            4: (len(event), 1),
            5: (len(matrix), 1),
            7: (event["event_sequence_all"].eq(1).sum(), len(event)),
            8: (event["event_sequence_all"].gt(1).sum(), len(event)),
            9: (event["age_group"].notna().sum(), len(event)),
            10: (event["sex"].isin(["female", "male"]).sum(), len(event)),
            11: (event["setting_harmonized"].ne("unknown").sum(), len(event)),
            12: (event["setting_harmonized"].eq("inpatient").sum(), len(event)),
            13: (event["history_identity_reliable_flag"].eq(1).sum(), len(event)),
            14: (event["prior_pa_culture_any"].eq(1).sum(), len(event)),
            15: (event["abx_any__any_recorded_antimicrobial__all_prior"].eq(1).sum(), len(event)),
            16: (matrix["ast__prior_ast_event_count__all_prior"].gt(0).sum(), len(matrix)),
            17: (matrix["ast__prior_pa_ast_event_count__all_prior"].gt(0).sum(), len(matrix)),
            18: (matrix["abx_same_drug_any__all_prior"].eq(1).sum(), len(matrix)),
            19: (tob["abx_same_drug_any__all_prior"].eq(1).sum(), len(tob)),
            20: (matrix["outcome_rs_complete"].isna().sum(), len(matrix)),
            21: (matrix["target_multi_phenotype_flag"].eq(1).sum(), len(matrix)),
            22: (matrix["outcome_r"].isin([0, 1]).sum(), len(matrix)),
            23: (matrix["patient_id"].isna().sum(), len(matrix)),
            24: (matrix["model_row_id"].duplicated(keep=False).sum(), len(matrix)),
            25: (matrix.duplicated(["analysis_event_id", "target_drug"], keep=False).sum(), len(matrix)),
        }

    table_deltas = []
    for source in SOURCES:
        for order, (expected_n, expected_d) in numeric_expectations(source).items():
            row = table.loc[table["order"].eq(order) & table["source"].eq(source)].iloc[0]
            reported_percent = row["percent"]
            expected_percent = 100 * expected_n / expected_d if expected_d else np.nan
            table_deltas.append(
                max(
                    abs(float(row["numerator"]) - expected_n),
                    abs(float(row["denominator"]) - expected_d),
                    0 if np.isnan(expected_percent) else abs(float(reported_percent) - expected_percent),
                )
            )
        counts = events[source].groupby("patient_id")["analysis_event_id"].nunique()
        expected_iqr = f"{counts.median():.0f} ({counts.quantile(.25):.0f}–{counts.quantile(.75):.0f})"
        observed_iqr = table.loc[
            table["order"].eq(6) & table["source"].eq(source), "value_text"
        ].iloc[0]
        check(f"{source}: events/patient summary", observed_iqr == expected_iqr, expected_iqr, observed_iqr)
    check(
        "Table S2 numeric source data independently reproduce",
        max(table_deltas, default=np.inf) < 1e-10, "max absolute delta <1e-10",
        max(table_deltas, default=np.inf),
    )
    local_dates = pd.to_datetime(events["local_hospital"]["culture_time_t0"], errors="raise")
    expected_dates = f"Actual calendar: {local_dates.min().date()} to {local_dates.max().date()}"
    observed_dates = table.loc[
        table["order"].eq(2) & table["source"].eq("local_hospital"), "value_text"
    ].iloc[0]
    check("Local calendar range reproduces", observed_dates == expected_dates, expected_dates, observed_dates)

    # Prediction joins and subgroup point estimates.
    results = pd.read_csv(OUT_DIR / "subgroup_performance_source_data.csv")
    intervals = pd.read_csv(OUT_DIR / "subgroup_patient_bootstrap_intervals.csv")
    manifest = pd.read_csv(OUT_DIR / "prediction_audit_manifest.csv")
    check("Subgroup grid is complete", len(results) == len(DRUGS) * len(SOURCES) * len(LEVELS), 216, len(results))
    check(
        "Subgroup keys are unique",
        not results.duplicated(["target_drug", "source", "dimension", "level"]).any(), 0,
        int(results.duplicated(["target_drug", "source", "dimension", "level"], keep=False).sum()),
    )
    check("Prediction manifest has 18 drug-source joins", len(manifest) == 18, 18, len(manifest))

    performance = pd.read_csv(MODEL_DIR / "six_drug_ablation_performance.csv")
    thresholds = (
        performance.loc[
            performance["population"].eq("all_events")
            & performance["cohort"].eq("armd_mgb_oof")
            & performance["model"].eq("E_full_core2")
        ].set_index("target_drug")["armd_oof_threshold"].to_dict()
    )
    recalculations = []
    all_counts_match = True
    all_eligibility_match = True
    all_suppressed_blank = True
    partitions_match = True
    manifest_hashes_match = True
    manifest_joins_match = True

    for drug in DRUGS:
        for source in SOURCES:
            prediction = pd.read_csv(
                prediction_path(drug, source),
                usecols=["model_row_id", "patient_id", "outcome_r", "pred__E_full_core2"],
            )
            matrix = matrices[source].loc[
                matrices[source]["target_drug"].eq(drug),
                [
                    "model_row_id", "age_group", "sex", "setting_harmonized",
                    "ast__prior_pa_ast_event_count__all_prior",
                ],
            ]
            joined = prediction.merge(matrix, on="model_row_id", how="inner", validate="one_to_one")
            joined = add_subgroups(joined)
            manifest_row = manifest.loc[
                manifest["target_drug"].eq(drug) & manifest["source"].eq(source)
            ].iloc[0]
            manifest_hashes_match &= manifest_row["prediction_sha256"] == sha256(prediction_path(drug, source))
            manifest_hashes_match &= manifest_row["matrix_sha256"] == sha256(matrix_path(source))
            manifest_joins_match &= len(joined) == len(prediction) == int(manifest_row["joined_rows"])

            group_rows = results.loc[
                results["target_drug"].eq(drug) & results["source"].eq(source)
            ]
            overall_rows = int(group_rows.loc[group_rows["dimension"].eq("Overall"), "rows"].iloc[0])
            for dimension in ["Age", "Sex", "Setting", "Prior PA target-drug AST"]:
                partitions_match &= int(group_rows.loc[group_rows["dimension"].eq(dimension), "rows"].sum()) == overall_rows

            for dimension, level in LEVELS:
                subset = joined if dimension == "Overall" else joined.loc[joined[dimension].eq(level)]
                reported = group_rows.loc[
                    group_rows["dimension"].eq(dimension) & group_rows["level"].eq(level)
                ].iloc[0]
                resistant = int(subset["outcome_r"].sum())
                nonresistant = len(subset) - resistant
                eligible = len(subset) >= MIN_ROWS and resistant >= MIN_R and nonresistant >= MIN_NON_R
                counts = {
                    "rows": len(subset), "patients": subset["patient_id"].nunique(),
                    "resistant": resistant, "nonresistant": nonresistant,
                }
                all_counts_match &= all(int(reported[name]) == int(value) for name, value in counts.items())
                all_eligibility_match &= bool(reported["eligible_for_estimation"]) == eligible
                if not eligible:
                    all_suppressed_blank &= reported[METRICS + ["tp", "fp", "tn", "fn"]].isna().all()
                    continue
                calculated = point_metrics(subset, thresholds[drug])
                record = {
                    "target_drug": drug, "source": source, "dimension": dimension, "level": level,
                }
                for name in [*METRICS, "tp", "fp", "tn", "fn"]:
                    record[f"reported_{name}"] = reported[name]
                    record[f"recalculated_{name}"] = calculated[name]
                    record[f"absolute_delta_{name}"] = abs(float(reported[name]) - float(calculated[name]))
                recalculations.append(record)

    recalculated = pd.DataFrame(recalculations)
    recalculated.to_csv(OUT_DIR / "qa_metric_recalculation.csv", index=False)
    (OUT_DIR / "qa_metric_recalculation.csv").chmod(0o600)
    check("Prediction and matrix hashes match audit manifest", manifest_hashes_match, True, manifest_hashes_match)
    check("All prediction-to-matrix joins are complete", manifest_joins_match, True, manifest_joins_match)
    check("Subgroup counts independently reproduce", all_counts_match, True, all_counts_match)
    check("Subgroup partitions sum to overall rows", partitions_match, True, partitions_match)
    check("Eligibility rule independently reproduces", all_eligibility_match, True, all_eligibility_match)
    check("Suppressed subgroup metrics are blank", all_suppressed_blank, True, all_suppressed_blank)
    for metric in [*METRICS, "tp", "fp", "tn", "fn"]:
        maximum = recalculated[f"absolute_delta_{metric}"].max()
        tolerance = 1e-7 if metric.startswith("calibration_") else 1e-12
        check(
            f"Independent {metric} recalculation",
            maximum < tolerance, f"max absolute delta <{tolerance:g}", maximum,
        )

    eligible_count = int(results["eligible_for_estimation"].sum())
    check("Bootstrap interval rows complete", len(intervals) == eligible_count * 4, eligible_count * 4, len(intervals))
    check(
        "All bootstrap intervals use 500 patient replicates",
        intervals["valid_replicates"].eq(500).all(), "all 500", intervals["valid_replicates"].value_counts().to_dict(),
    )
    check(
        "Bootstrap interval bounds are ordered",
        intervals["ci_lower"].le(intervals["ci_upper"]).all(), True,
        bool(intervals["ci_lower"].le(intervals["ci_upper"]).all()),
    )

    # Overall subgroup rows must reproduce the already locked six-drug performance table.
    overall = results.loc[results["dimension"].eq("Overall")]
    locked = performance.loc[
        performance["population"].eq("all_events")
        & performance["model"].eq("E_full_core2")
    ]
    merged = overall.merge(
        locked,
        left_on=["target_drug", "cohort"], right_on=["target_drug", "cohort"],
        suffixes=("_s4", "_locked"), validate="one_to_one",
    )
    for metric in ["rows", "patients", "resistant", "roc_auc", "pr_auc", "brier_score"]:
        delta = np.abs(merged[f"{metric}_s4"] - merged[f"{metric}_locked"]).max()
        check(f"Overall {metric} reconciles to locked model results", delta < 1e-12, "max delta <1e-12", delta)

    local_tob = overall.loc[
        overall["target_drug"].eq("tobramycin") & overall["source"].eq("local_hospital")
    ].iloc[0]
    exact_fnr = float(local_tob["fn"] / (local_tob["tp"] + local_tob["fn"]))
    check(
        "Local TOB overall FNR equals confusion-matrix ratio",
        abs(exact_fnr - local_tob["false_negative_rate"]) < 1e-12,
        exact_fnr, local_tob["false_negative_rate"],
    )

    # Export and resolution checks.
    expected_exports = [
        OUT_DIR / "supplementary_table_s2_comparability.pdf",
        OUT_DIR / "supplementary_table_s2_comparability.png",
        OUT_DIR / "supplementary_figure_s4_subgroups_failure.pdf",
        OUT_DIR / "supplementary_figure_s4_subgroups_failure.svg",
        OUT_DIR / "supplementary_figure_s4_subgroups_failure.png",
        OUT_DIR / "supplementary_figure_s4_subgroups_failure.tiff",
    ]
    for path in expected_exports:
        check(f"Export exists and is non-empty: {path.name}", path.exists() and path.stat().st_size > 1000, ">1,000 bytes", path.stat().st_size if path.exists() else 0)
    for name in ["supplementary_table_s2_comparability.png", "supplementary_figure_s4_subgroups_failure.png"]:
        path = OUT_DIR / name
        with Image.open(path) as image:
            width, height = image.size
        check(f"High-resolution PNG: {name}", width >= 3000 and height >= 2000, "≥3000×2000", f"{width}×{height}")

    check_frame = pd.DataFrame(checks)
    check_frame.to_csv(OUT_DIR / "qa_validation_checks.csv", index=False)
    (OUT_DIR / "qa_validation_checks.csv").chmod(0o600)
    failures = check_frame.loc[~check_frame["passed"]]
    summary = {
        "status": "PASS" if failures.empty else "FAIL",
        "checks": len(check_frame),
        "passed": int(check_frame["passed"].sum()),
        "failed": len(failures),
        "eligible_subgroup_cells": eligible_count,
        "independently_recalculated_cells": len(recalculated),
        "failed_checks": failures["check"].tolist(),
    }
    path = OUT_DIR / "qa_summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    path.chmod(0o600)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not failures.empty:
        print(failures.to_string(index=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
