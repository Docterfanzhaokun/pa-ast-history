#!/usr/bin/env python3
"""Independent validation of compiled sensitivity tables and figures."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.umask(0o077)

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "results" / "sensitivity_analysis_v1"
SOURCE = OUT_DIR / "supplementary_table_s1_source_data.csv"
MANIFEST = OUT_DIR / "prediction_audit_manifest.csv"


def independent_calibration(y: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    z = np.log(probability / (1 - probability))

    def objective(parameters: np.ndarray) -> float:
        linear = parameters[0] + parameters[1] * z
        return float(np.sum(np.logaddexp(0.0, linear) - y * linear))

    result = minimize(objective, np.array([0.0, 1.0]), method="BFGS")
    if not result.success and not np.isfinite(result.fun):
        raise RuntimeError("Independent calibration fit failed")
    return float(result.x[0]), float(result.x[1])


def add_check(checks: list[dict], check: str, passed: bool, detail: str) -> None:
    checks.append({"check": check, "passed": bool(passed), "detail": detail})


def main() -> None:
    compiled = pd.read_csv(SOURCE)
    manifest = pd.read_csv(MANIFEST)
    key = ["target_drug", "scenario", "cohort"]
    joined = compiled.merge(manifest, on=key, validate="one_to_one")
    checks: list[dict] = []
    recalculated: list[dict] = []

    add_check(checks, "expected_90_table_rows", len(compiled) == 90, f"rows={len(compiled)}")
    add_check(
        checks,
        "unique_drug_scenario_cohort_rows",
        not compiled.duplicated(key).any(),
        f"duplicates={int(compiled.duplicated(key).sum())}",
    )
    add_check(
        checks,
        "complete_six_by_five_by_three_grid",
        compiled["target_drug"].nunique() == 6
        and compiled["scenario"].nunique() == 5
        and compiled["cohort"].nunique() == 3,
        f"drugs={compiled['target_drug'].nunique()}, scenarios={compiled['scenario'].nunique()}, cohorts={compiled['cohort'].nunique()}",
    )

    for row in joined.itertuples(index=False):
        path = ROOT / row.prediction_file
        frame = pd.read_csv(path)
        y = pd.to_numeric(frame[row.outcome_column], errors="raise").to_numpy(int)
        p = pd.to_numeric(frame[row.prediction_column], errors="raise").to_numpy(float)
        intercept, slope = independent_calibration(y, p)
        independent = {
            "rows": int(len(frame)),
            "patients": int(frame["patient_id"].nunique()),
            "resistant": int(y.sum()),
            "prevalence": float(y.mean()),
            "roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "brier_score": float(brier_score_loss(y, p)),
            "calibration_intercept": intercept,
            "calibration_slope": slope,
        }
        reference = {name: getattr(row, name) for name in independent}
        differences = {
            name: abs(float(independent[name]) - float(reference[name]))
            for name in independent
        }
        recalculated.append(
            {
                **{name: getattr(row, name) for name in key},
                **{f"independent_{name}": value for name, value in independent.items()},
                **{f"absolute_difference_{name}": value for name, value in differences.items()},
            }
        )
        exact_counts = all(differences[name] == 0 for name in ["rows", "patients", "resistant"])
        max_probability_metric_difference = max(
            differences[name] for name in ["prevalence", "roc_auc", "pr_auc", "brier_score"]
        )
        max_calibration_difference = max(
            differences["calibration_intercept"], differences["calibration_slope"]
        )
        add_check(
            checks,
            f"metric_recalculation::{row.target_drug}::{row.scenario}::{row.cohort}",
            exact_counts and max_probability_metric_difference < 1e-12 and max_calibration_difference < 1e-5,
            f"count_exact={exact_counts}; metric_max={max_probability_metric_difference:.3e}; calibration_max={max_calibration_difference:.3e}",
        )
        add_check(
            checks,
            f"prediction_domain::{row.target_drug}::{row.scenario}::{row.cohort}",
            np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() and set(np.unique(y)).issubset({0, 1}),
            f"finite={np.isfinite(p).all()}; min={p.min():.6f}; max={p.max():.6f}; classes={np.unique(y).tolist()}",
        )

    metric_columns = ["roc_auc", "pr_auc", "brier_score"]
    for metric in metric_columns:
        valid = pd.to_numeric(compiled[f"{metric}_valid_replicates"], errors="coerce")
        lower = pd.to_numeric(compiled[f"{metric}_ci_lower"], errors="coerce")
        estimate = pd.to_numeric(compiled[metric], errors="coerce")
        upper = pd.to_numeric(compiled[f"{metric}_ci_upper"], errors="coerce")
        add_check(
            checks,
            f"{metric}_500_valid_bootstraps",
            valid.eq(500).all(),
            f"min={valid.min()}, max={valid.max()}",
        )
        add_check(
            checks,
            f"{metric}_interval_ordering",
            ((lower <= estimate) & (estimate <= upper)).all(),
            f"violations={int((~((lower <= estimate) & (estimate <= upper))).sum())}",
        )

    first = compiled.loc[compiled["scenario"].eq("first_event_only_14d")]
    add_check(
        checks,
        "first_event_rows_equal_patients",
        first["rows"].eq(first["patients"]).all(),
        f"violations={int((~first['rows'].eq(first['patients'])).sum())}",
    )
    add_check(
        checks,
        "all_cells_have_intermediate_count",
        compiled["intermediate_rows"].notna().all() and compiled["intermediate_rows"].ge(0).all(),
        f"missing={compiled['intermediate_rows'].isna().sum()}, negative={compiled['intermediate_rows'].lt(0).sum()}",
    )

    delta_source = pd.read_csv(OUT_DIR / "supplementary_figure_s1_source_data.csv")
    primary = compiled.loc[
        compiled["scenario"].eq("primary_14d"), key[:1] + ["cohort", *metric_columns]
    ].rename(columns={metric: f"primary_{metric}_independent" for metric in metric_columns})
    delta_check = delta_source.merge(primary, on=["target_drug", "cohort"], validate="many_to_one")
    for metric in metric_columns:
        expected = delta_check[metric] - delta_check[f"primary_{metric}_independent"]
        difference = np.max(np.abs(expected - delta_check[f"delta_{metric}"]))
        add_check(
            checks,
            f"figure_s1_{metric}_delta_recalculation",
            difference < 1e-12,
            f"max_absolute_difference={difference:.3e}",
        )

    original_bins = pd.read_csv(
        ROOT / "extraction" / "modeling" / "local_temporal_calibration_v1" / "calibration_bins_late.csv"
    )
    original_bins = original_bins.loc[
        original_bins["population"].eq("all_events")
        & original_bins["model_family"].eq("E_full_core2")
        & original_bins["period"].eq("late_temporal_test")
        & original_bins["method"].isin(["raw_locked", "intercept_only"])
    ].reset_index(drop=True)
    plotted_bins = pd.read_csv(OUT_DIR / "supplementary_figure_s2_calibration_source_data.csv").reset_index(drop=True)
    add_check(
        checks,
        "figure_s2_calibration_source_exact",
        original_bins.equals(plotted_bins),
        f"original_rows={len(original_bins)}, plotted_rows={len(plotted_bins)}",
    )
    original_decisions = pd.read_csv(
        ROOT / "extraction" / "modeling" / "local_temporal_calibration_v1" / "primary_calibration_decisions.csv"
    )
    plotted_decisions = pd.read_csv(OUT_DIR / "supplementary_figure_s2_brier_source_data.csv")
    add_check(
        checks,
        "figure_s2_brier_source_exact",
        original_decisions.equals(plotted_decisions),
        f"original_rows={len(original_decisions)}, plotted_rows={len(plotted_decisions)}",
    )

    expected_outputs = [
        "supplementary_table_s1.pdf",
        "supplementary_figure_s1_sensitivity_deltas.pdf",
        "supplementary_figure_s1_sensitivity_deltas.svg",
        "supplementary_figure_s1_sensitivity_deltas.tiff",
        "supplementary_figure_s2_local_temporal_recalibration.pdf",
        "supplementary_figure_s2_local_temporal_recalibration.svg",
        "supplementary_figure_s2_local_temporal_recalibration.tiff",
    ]
    for filename in expected_outputs:
        path = OUT_DIR / filename
        add_check(
            checks,
            f"output_exists::{filename}",
            path.exists() and path.stat().st_size > 1000,
            f"bytes={path.stat().st_size if path.exists() else 0}",
        )
    for filename in [
        "supplementary_figure_s1_sensitivity_deltas.png",
        "supplementary_figure_s2_local_temporal_recalibration.png",
    ]:
        path = OUT_DIR / filename
        with Image.open(path) as image:
            width, height = image.size
        add_check(
            checks,
            f"raster_resolution::{filename}",
            width >= 3000 and height >= 2000,
            f"width={width}, height={height}",
        )

    spec = json.loads((OUT_DIR / "analysis_spec.json").read_text())
    add_check(
        checks,
        "external_validation_status_explicit",
        spec["temporal_recalibration"]["external_validation_status"].startswith("secondary analysis"),
        spec["temporal_recalibration"]["external_validation_status"],
    )

    recalculated_frame = pd.DataFrame(recalculated)
    checks_frame = pd.DataFrame(checks)
    recalculated_frame.to_csv(OUT_DIR / "qa_metric_recalculation.csv", index=False)
    checks_frame.to_csv(OUT_DIR / "qa_validation_checks.csv", index=False)
    failed = checks_frame.loc[~checks_frame["passed"]]
    report = {
        "checks": int(len(checks_frame)),
        "passed": int(checks_frame["passed"].sum()),
        "failed": int(len(failed)),
        "maximum_metric_absolute_difference": float(
            recalculated_frame[
                [column for column in recalculated_frame if column.startswith("absolute_difference_")]
            ].max().max()
        ),
        "failed_checks": failed["check"].tolist(),
    }
    (OUT_DIR / "qa_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if len(failed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
