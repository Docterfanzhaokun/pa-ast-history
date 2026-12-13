#!/usr/bin/env python3
"""Independent checks for locked-threshold clinical utility outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.umask(0o077)

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_curve


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "results" / "clinical_utility_v1"
ABLATION = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
DRUGS = [
    "meropenem", "cefepime", "ceftazidime",
    "piperacillin_tazobactam", "ciprofloxacin", "tobramycin",
]
COHORTS = ["armd_mgb_oof", "mimiciv_external", "local_hospital_external"]


def add(checks: list[dict], name: str, passed: bool, detail: str) -> None:
    checks.append({"check": name, "passed": bool(passed), "detail": detail})


def threshold_for_90_sensitivity(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y, p)
    eligible = np.where((tpr >= 0.90) & np.isfinite(thresholds))[0]
    if not len(eligible):
        return float(np.min(p))
    selected = eligible[np.argmin(fpr[eligible])]
    return float(thresholds[selected])


def divide(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def operating_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    predicted = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "rows": len(y),
        "resistant": int(y.sum()),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "prevalence": float(y.mean()),
        "sensitivity": divide(tp, tp + fn),
        "specificity": divide(tn, tn + fp),
        "ppv": divide(tp, tp + fp),
        "npv": divide(tn, tn + fn),
        "false_negative_rate": divide(fn, tp + fn),
        "flagged_resistant_rate": float(predicted.mean()),
    }


def net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    predicted = p >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    return float(tp / len(y) - fp / len(y) * threshold / (1 - threshold))


def main() -> None:
    manifest = pd.read_csv(OUT_DIR / "prediction_audit_manifest.csv")
    operating = pd.read_csv(OUT_DIR / "table2_operating_point_source_data.csv")
    intervals = pd.read_csv(OUT_DIR / "table2_patient_bootstrap_intervals.csv")
    curves = pd.read_csv(OUT_DIR / "figure7_decision_curve_source_data.csv")
    deltas = pd.read_csv(OUT_DIR / "figure7_delta_net_benefit_source_data.csv")
    checks: list[dict] = []
    recalculated = []

    add(checks, "prediction_manifest_18_cells", len(manifest) == 18, f"rows={len(manifest)}")
    add(checks, "operating_table_18_cells", len(operating) == 18, f"rows={len(operating)}")
    add(
        checks, "unique_drug_cohort_cells",
        not operating.duplicated(["target_drug", "cohort"]).any(),
        f"duplicates={operating.duplicated(['target_drug', 'cohort']).sum()}",
    )

    manifest_index = manifest.set_index(["target_drug", "cohort"])
    operating_index = operating.set_index(["target_drug", "cohort"])
    for drug in DRUGS:
        armd_manifest = manifest_index.loc[(drug, "armd_mgb_oof")]
        armd_frame = pd.read_csv(ROOT / armd_manifest.prediction_file)
        y_armd = armd_frame[armd_manifest.outcome_column].to_numpy(int)
        p_armd = armd_frame[armd_manifest.core2_column].to_numpy(float)
        threshold = threshold_for_90_sensitivity(y_armd, p_armd)
        reported_threshold = float(
            operating_index.loc[(drug, "armd_mgb_oof"), "armd_oof_locked_threshold"]
        )
        add(
            checks, f"independent_threshold::{drug}",
            abs(threshold - reported_threshold) < 1e-12,
            f"independent={threshold:.15f}; reported={reported_threshold:.15f}",
        )
        for cohort in COHORTS:
            manifest_row = manifest_index.loc[(drug, cohort)]
            reported = operating_index.loc[(drug, cohort)]
            frame = pd.read_csv(ROOT / manifest_row.prediction_file)
            y = frame[manifest_row.outcome_column].to_numpy(int)
            p = frame[manifest_row.core2_column].to_numpy(float)
            independent = operating_metrics(y, p, threshold)
            independent["patients"] = int(frame["patient_id"].nunique())
            names = [
                "rows", "patients", "resistant", "tp", "fp", "tn", "fn",
                "prevalence", "sensitivity", "specificity", "ppv", "npv",
                "false_negative_rate", "flagged_resistant_rate",
            ]
            differences = {
                name: abs(float(independent[name]) - float(reported[name]))
                for name in names
            }
            recalculated.append(
                {
                    "target_drug": drug,
                    "cohort": cohort,
                    **{f"independent_{name}": independent[name] for name in names},
                    **{f"absolute_difference_{name}": differences[name] for name in names},
                }
            )
            exact = all(differences[name] == 0 for name in ["rows", "patients", "resistant", "tp", "fp", "tn", "fn"])
            maximum = max(differences[name] for name in names[7:])
            add(
                checks, f"operating_recalculation::{drug}::{cohort}",
                exact and maximum < 1e-12,
                f"exact_counts={exact}; max_metric_difference={maximum:.3e}",
            )
            add(
                checks, f"confusion_total::{drug}::{cohort}",
                int(reported.tp + reported.fp + reported.tn + reported.fn) == int(reported.rows),
                f"confusion={int(reported.tp + reported.fp + reported.tn + reported.fn)}; rows={int(reported.rows)}",
            )

    add(
        checks, "all_bootstrap_intervals_have_500_replicates",
        intervals["valid_replicates"].eq(500).all(),
        f"min={intervals['valid_replicates'].min()}, max={intervals['valid_replicates'].max()}",
    )
    add(
        checks, "all_bootstrap_interval_ordering",
        ((intervals["ci_lower"] <= intervals["estimate"]) & (intervals["estimate"] <= intervals["ci_upper"])).all(),
        f"violations={(~((intervals['ci_lower'] <= intervals['estimate']) & (intervals['estimate'] <= intervals['ci_upper']))).sum()}",
    )
    add(
        checks, "all_dca_delta_intervals_have_500_replicates",
        deltas["valid_replicates"].eq(500).all(),
        f"min={deltas['valid_replicates'].min()}, max={deltas['valid_replicates'].max()}",
    )
    add(
        checks, "all_dca_delta_interval_ordering",
        ((deltas["ci_lower"] <= deltas["core2_minus_last_ast_net_benefit"])
         & (deltas["core2_minus_last_ast_net_benefit"] <= deltas["ci_upper"])).all(),
        f"violations={(~((deltas['ci_lower'] <= deltas['core2_minus_last_ast_net_benefit']) & (deltas['core2_minus_last_ast_net_benefit'] <= deltas['ci_upper']))).sum()}",
    )

    curve_index = curves.set_index(
        ["target_drug", "cohort", "strategy", "threshold_probability"]
    )
    max_curve_difference = 0.0
    for row in manifest.itertuples(index=False):
        frame = pd.read_csv(ROOT / row.prediction_file)
        y = frame[row.outcome_column].to_numpy(int)
        strategies = {
            "Core-2": frame[row.core2_column].to_numpy(float),
            "Last AST": frame[row.last_ast_column].to_numpy(float),
            "Flag all resistant": np.ones(len(frame)),
            "Flag none resistant": np.zeros(len(frame)),
        }
        for strategy, probabilities in strategies.items():
            for threshold in np.round(np.arange(0.05, 0.4001, 0.005), 3):
                independent = net_benefit(y, probabilities, float(threshold))
                reported = float(curve_index.loc[(row.target_drug, row.cohort, strategy, threshold), "net_benefit"])
                max_curve_difference = max(max_curve_difference, abs(independent - reported))
    add(
        checks, "decision_curve_point_recalculation",
        max_curve_difference < 1e-12,
        f"max_absolute_difference={max_curve_difference:.3e}",
    )

    max_delta_difference = 0.0
    for row in deltas.itertuples(index=False):
        core2 = float(
            curve_index.loc[(row.target_drug, row.cohort, "Core-2", row.threshold_probability), "net_benefit"]
        )
        last = float(
            curve_index.loc[(row.target_drug, row.cohort, "Last AST", row.threshold_probability), "net_benefit"]
        )
        max_delta_difference = max(
            max_delta_difference,
            abs((core2 - last) - row.core2_minus_last_ast_net_benefit),
        )
    add(
        checks, "delta_net_benefit_recalculation",
        max_delta_difference < 1e-12,
        f"max_absolute_difference={max_delta_difference:.3e}",
    )

    existing_meropenem = pd.read_csv(
        ROOT / "extraction" / "modeling" / "meropenem_sensitivity_v1" / "dca_curve_points.csv"
    )
    mapping = {"core2_logistic": "Core-2", "last_meropenem_ast": "Last AST", "treat_all": "Flag all resistant", "treat_none": "Flag none resistant"}
    existing_meropenem = existing_meropenem.loc[existing_meropenem["strategy"].isin(mapping)].copy()
    existing_meropenem["strategy"] = existing_meropenem["strategy"].map(mapping)
    current_meropenem = curves.loc[curves["target_drug"].eq("meropenem")]
    comparison = current_meropenem.merge(
        existing_meropenem[["cohort", "strategy", "threshold_probability", "net_benefit"]],
        on=["cohort", "strategy", "threshold_probability"], suffixes=("_current", "_existing"), validate="one_to_one",
    )
    existing_difference = float(
        np.max(np.abs(comparison["net_benefit_current"] - comparison["net_benefit_existing"]))
    )
    add(
        checks, "meropenem_dca_reconciles_with_prior_analysis",
        existing_difference < 1e-12,
        f"max_absolute_difference={existing_difference:.3e}",
    )

    expected = [
        "table2_clinical_operating_characteristics.pdf",
        "figure7_clinical_utility.pdf",
        "figure7_clinical_utility.svg",
        "figure7_clinical_utility.tiff",
    ]
    for filename in expected:
        path = OUT_DIR / filename
        add(
            checks, f"output_exists::{filename}",
            path.exists() and path.stat().st_size > 1000,
            f"bytes={path.stat().st_size if path.exists() else 0}",
        )
    with Image.open(OUT_DIR / "figure7_clinical_utility.png") as image:
        width, height = image.size
    add(
        checks, "figure7_raster_resolution",
        width >= 3000 and height >= 2000,
        f"width={width}, height={height}",
    )

    spec = json.loads((OUT_DIR / "analysis_spec.json").read_text())
    add(
        checks, "external_threshold_policy_locked",
        spec["external_threshold_policy"].startswith("locked"),
        spec["external_threshold_policy"],
    )
    add(
        checks, "exploratory_threshold_caveat_present",
        "exploratory" in spec["reviewer_risk"],
        spec["reviewer_risk"],
    )

    recalculated_frame = pd.DataFrame(recalculated)
    checks_frame = pd.DataFrame(checks)
    recalculated_frame.to_csv(OUT_DIR / "qa_metric_recalculation.csv", index=False)
    checks_frame.to_csv(OUT_DIR / "qa_validation_checks.csv", index=False)
    failed = checks_frame.loc[~checks_frame["passed"]]
    difference_columns = [column for column in recalculated_frame if column.startswith("absolute_difference_")]
    report = {
        "checks": int(len(checks_frame)),
        "passed": int(checks_frame["passed"].sum()),
        "failed": int(len(failed)),
        "maximum_operating_metric_absolute_difference": float(recalculated_frame[difference_columns].max().max()),
        "maximum_decision_curve_absolute_difference": max_curve_difference,
        "failed_checks": failed["check"].tolist(),
    }
    (OUT_DIR / "qa_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if len(failed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
