#!/usr/bin/env python3
"""Local Hospital temporal recalibration with a locked late test period.

The ARMD-MGB-trained prediction models remain unchanged. Calibration models are
estimated on Local Hospital events before 2022-07-01 and applied without
refitting to events on or after that date. Published outputs are aggregate-only.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import brentq, minimize
from sklearn import __version__ as sklearn_version
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "extraction" / "model_matrix" / "core2_common_v1" / "matrix_local_hospital_index_14d.csv"
FEASIBILITY_DIR = ROOT / "extraction" / "modeling" / "local_temporal_feasibility_v1"
MEROPENEM_DIR = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1"
MULTIDRUG_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
PLAN_PATH = ROOT / "output" / "study_design" / "local_temporal_calibration_analysis_plan.md"
OUT_DIR = ROOT / "extraction" / "modeling" / "local_temporal_calibration_v1"
QA_DIR = ROOT / "extraction" / "qa" / "local_temporal_calibration_v1"
FIG_DIR = OUT_DIR / "figures"

CUTOFF = pd.Timestamp("2022-07-01 00:00:00")
BOOTSTRAP_REPLICATES = 500
MAX_BOOTSTRAP_ATTEMPTS = 5000
SEED = 20260831
EPSILON = 1e-6

DRUGS = [
    "meropenem",
    "cefepime",
    "ceftazidime",
    "piperacillin_tazobactam",
    "ciprofloxacin",
]

FULL_PATH_DRUGS = {
    "meropenem",
    "ceftazidime",
    "piperacillin_tazobactam",
    "ciprofloxacin",
}

POPULATIONS = ["all_events", "first_event", "recurrent_event"]
MODELS = {
    "D_parsimonious": "pred__D_plus_pa_ast_aggregates",
    "E_full_core2": "pred__E_full_core2",
}
METHODS = ["raw_locked", "intercept_only", "intercept_and_slope"]

DRUG_LABELS = {
    "meropenem": "Meropenem",
    "cefepime": "Cefepime",
    "ceftazidime": "Ceftazidime",
    "piperacillin_tazobactam": "Piperacillin/\ntazobactam",
    "ciprofloxacin": "Ciprofloxacin",
}

METHOD_LABELS = {
    "raw_locked": "Raw locked",
    "intercept_only": "Intercept only",
    "intercept_and_slope": "Intercept + slope",
}

METHOD_COLORS = {
    "raw_locked": "#6F757C",
    "intercept_only": "#2F6FA3",
    "intercept_and_slope": "#D97732",
}


@dataclass(frozen=True)
class Calibrator:
    method: str
    intercept: float
    slope: float
    converged: bool


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def truth(value: object) -> bool:
    return str(value).strip().lower() == "true"


def clip_probability(probability: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(probability, dtype=float), EPSILON, 1.0 - EPSILON)


def logit(probability: np.ndarray) -> np.ndarray:
    probability = clip_probability(probability)
    return np.log(probability / (1.0 - probability))


def expit(value: np.ndarray | float) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    output = np.empty_like(value, dtype=float)
    nonnegative = value >= 0
    output[nonnegative] = 1.0 / (1.0 + np.exp(-value[nonnegative]))
    exponent = np.exp(value[~nonnegative])
    output[~nonnegative] = exponent / (1.0 + exponent)
    return output


def normalize_weights(weights: np.ndarray | None, rows: int) -> np.ndarray:
    if weights is None:
        return np.ones(rows, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if len(weights) != rows or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid sample weights")
    return weights


def weighted_prevalence(y_true: np.ndarray, weights: np.ndarray) -> float:
    return float(np.average(y_true, weights=weights))


def fit_intercept_only(
    y_true: np.ndarray,
    probability: np.ndarray,
    weights: np.ndarray | None = None,
) -> Calibrator:
    y_true = np.asarray(y_true, dtype=float)
    weights = normalize_weights(weights, len(y_true))
    linear_predictor = logit(probability)
    target = weighted_prevalence(y_true, weights)
    if not 0 < target < 1:
        return Calibrator("intercept_only", math.nan, 1.0, False)

    def score(intercept: float) -> float:
        return float(np.average(expit(linear_predictor + intercept), weights=weights) - target)

    try:
        intercept = float(brentq(score, -50.0, 50.0, xtol=1e-12, rtol=1e-12, maxiter=500))
    except (ValueError, RuntimeError):
        return Calibrator("intercept_only", math.nan, 1.0, False)
    return Calibrator("intercept_only", intercept, 1.0, True)


def fit_intercept_and_slope(
    y_true: np.ndarray,
    probability: np.ndarray,
    weights: np.ndarray | None = None,
) -> Calibrator:
    y_true = np.asarray(y_true, dtype=float)
    weights = normalize_weights(weights, len(y_true))
    predictor = logit(probability)
    if np.unique(y_true[weights > 0]).size < 2 or np.nanstd(predictor[weights > 0]) == 0:
        return Calibrator("intercept_and_slope", math.nan, math.nan, False)
    initial_intercept = fit_intercept_only(y_true, probability, weights).intercept
    if not np.isfinite(initial_intercept):
        initial_intercept = 0.0

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        intercept, slope = parameters
        eta = intercept + slope * predictor
        loss = np.sum(weights * (np.logaddexp(0.0, eta) - y_true * eta))
        residual = weights * (expit(eta) - y_true)
        gradient = np.array([residual.sum(), np.sum(residual * predictor)], dtype=float)
        return float(loss), gradient

    result = minimize(
        lambda parameters: objective(parameters)[0],
        x0=np.array([initial_intercept, 1.0], dtype=float),
        jac=lambda parameters: objective(parameters)[1],
        method="BFGS",
        options={"gtol": 1e-9, "maxiter": 1000},
    )
    intercept, slope = (float(result.x[0]), float(result.x[1]))
    converged = bool(np.isfinite(intercept) and np.isfinite(slope) and slope > 0)
    return Calibrator("intercept_and_slope", intercept, slope, converged)


def apply_calibrator(probability: np.ndarray, calibrator: Calibrator) -> np.ndarray:
    if calibrator.method == "raw_locked":
        return clip_probability(probability)
    if not calibrator.converged:
        return np.full(len(probability), np.nan, dtype=float)
    return clip_probability(expit(calibrator.intercept + calibrator.slope * logit(probability)))


def raw_calibration_parameters(
    y_true: np.ndarray,
    probability: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[float, float, bool]:
    fit = fit_intercept_and_slope(y_true, probability, weights)
    return fit.intercept, fit.slope, fit.converged


def transformed_calibration_parameters(
    raw_intercept: float,
    raw_slope: float,
    calibrator: Calibrator,
) -> tuple[float, float]:
    if not calibrator.converged or not np.isfinite(raw_intercept) or not np.isfinite(raw_slope):
        return math.nan, math.nan
    return (
        float(raw_intercept - raw_slope * calibrator.intercept / calibrator.slope),
        float(raw_slope / calibrator.slope),
    )


def probability_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    probability = clip_probability(probability)
    weights = normalize_weights(weights, len(y_true))
    positive = weights > 0
    y_observed = y_true[positive]
    probability_observed = probability[positive]
    weight_observed = weights[positive]
    prevalence = weighted_prevalence(y_observed, weight_observed)
    mean_probability = float(np.average(probability_observed, weights=weight_observed))
    brier = float(np.average((probability_observed - y_observed) ** 2, weights=weight_observed))
    log_loss_value = float(
        np.average(
            -(y_observed * np.log(probability_observed) + (1 - y_observed) * np.log(1 - probability_observed)),
            weights=weight_observed,
        )
    )
    if np.unique(y_observed).size < 2:
        roc_auc = math.nan
        pr_auc = math.nan
    else:
        roc_auc = float(roc_auc_score(y_observed, probability_observed, sample_weight=weight_observed))
        pr_auc = float(average_precision_score(y_observed, probability_observed, sample_weight=weight_observed))
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "log_loss": log_loss_value,
        "prevalence": prevalence,
        "mean_predicted_probability": mean_probability,
    }


def prediction_path(target_drug: str, population: str) -> Path:
    if target_drug == "meropenem":
        return MEROPENEM_DIR / "predictions" / population / "local_hospital_external.csv"
    return (
        MULTIDRUG_DIR
        / "drugs"
        / target_drug
        / "predictions"
        / population
        / "local_hospital_external.csv"
    )


def formal_cells() -> list[tuple[str, str]]:
    cells = [(drug, "all_events") for drug in DRUGS]
    for drug in DRUGS:
        if drug in FULL_PATH_DRUGS:
            cells.extend([(drug, "first_event"), (drug, "recurrent_event")])
    return cells


def load_matrix_time_map() -> pd.DataFrame:
    columns = [
        "model_row_id",
        "target_drug",
        "culture_time_t0",
        "patient_id",
        "analysis_event_id",
        "event_sequence_all",
        "outcome_r",
    ]
    matrix = pd.read_csv(MATRIX_PATH, usecols=columns, low_memory=False)
    matrix["culture_time_t0"] = pd.to_datetime(matrix["culture_time_t0"], errors="coerce")
    return matrix


def load_cell(
    target_drug: str,
    population: str,
    matrix: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    checks: list[dict[str, object]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    path = prediction_path(target_drug, population)
    prediction = pd.read_csv(path, low_memory=False)
    matrix_drug = matrix.loc[matrix["target_drug"].eq(target_drug)].copy()
    joined = prediction.merge(
        matrix_drug,
        on="model_row_id",
        how="left",
        suffixes=("", "_matrix"),
        validate="one_to_one",
    )
    prefix = f"{target_drug}_{population}"
    add(f"{prefix}_prediction_key_unique", prediction["model_row_id"].is_unique, f"rows={len(prediction)}")
    add(f"{prefix}_matrix_join_complete", joined["culture_time_t0"].notna().all(), f"matched={joined['culture_time_t0'].notna().sum()}")
    add(f"{prefix}_patient_reconciled", joined["patient_id"].eq(joined["patient_id_matrix"]).all(), "prediction vs matrix")
    add(f"{prefix}_event_reconciled", joined["analysis_event_id"].eq(joined["analysis_event_id_matrix"]).all(), "prediction vs matrix")
    add(f"{prefix}_outcome_reconciled", joined["outcome_r"].eq(joined["outcome_r_matrix"]).all(), "prediction vs matrix")
    add(f"{prefix}_sequence_reconciled", joined["event_sequence_all"].eq(joined["event_sequence_all_matrix"]).all(), "prediction vs matrix")
    add(f"{prefix}_binary_complete_outcome", joined["outcome_r"].isin([0, 1]).all(), str(joined["outcome_r"].value_counts().to_dict()))
    for model_name, column in MODELS.items():
        valid = joined[column].notna().all() and joined[column].between(0, 1).all()
        add(f"{prefix}_{model_name}_probability_valid", valid, f"range={joined[column].min():.6f}-{joined[column].max():.6f}")
    if population == "first_event":
        add(f"{prefix}_population_rule", joined["event_sequence_all"].eq(1).all(), "event_sequence_all==1")
    elif population == "recurrent_event":
        add(f"{prefix}_population_rule", joined["event_sequence_all"].gt(1).all(), "event_sequence_all>1")
    else:
        add(f"{prefix}_population_rule", True, "all eligible events")
    joined["period"] = np.where(
        joined["culture_time_t0"] < CUTOFF,
        "early_calibration",
        "late_temporal_test",
    )
    early_ids = set(joined.loc[joined["period"].eq("early_calibration"), "model_row_id"])
    late_ids = set(joined.loc[joined["period"].eq("late_temporal_test"), "model_row_id"])
    add(f"{prefix}_periods_disjoint", not (early_ids & late_ids), f"early={len(early_ids)}, late={len(late_ids)}")
    keep = [
        "model_row_id",
        "patient_id",
        "analysis_event_id",
        "event_sequence_all",
        "outcome_r",
        "culture_time_t0",
        "period",
        *MODELS.values(),
    ]
    return joined[keep].copy(), checks


def cell_point_estimates(
    frame: pd.DataFrame,
    target_drug: str,
    population: str,
    model_family: str,
    probability_column: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, Calibrator]]:
    early = frame.loc[frame["period"].eq("early_calibration")].copy()
    late = frame.loc[frame["period"].eq("late_temporal_test")].copy()
    y_early = early["outcome_r"].to_numpy(int)
    p_early = early[probability_column].to_numpy(float)
    y_late = late["outcome_r"].to_numpy(int)
    p_late = late[probability_column].to_numpy(float)

    raw = Calibrator("raw_locked", 0.0, 1.0, True)
    intercept_only = fit_intercept_only(y_early, p_early)
    intercept_slope = fit_intercept_and_slope(y_early, p_early)
    calibrators = {
        "raw_locked": raw,
        "intercept_only": intercept_only,
        "intercept_and_slope": intercept_slope,
    }
    parameter_rows = [
        {
            "target_drug": target_drug,
            "population": population,
            "model_family": model_family,
            "method": method,
            "fit_period": "early_calibration",
            "intercept": calibrator.intercept,
            "slope": calibrator.slope,
            "converged": calibrator.converged,
            "early_rows": len(early),
            "early_patients": early["patient_id"].nunique(),
            "early_resistant": int(early["outcome_r"].sum()),
        }
        for method, calibrator in calibrators.items()
    ]

    metric_rows: list[dict[str, object]] = []
    for period, subset, y_true, probability in [
        ("early_calibration", early, y_early, p_early),
        ("late_temporal_test", late, y_late, p_late),
    ]:
        for method, calibrator in calibrators.items():
            calibrated = apply_calibrator(probability, calibrator)
            metrics = probability_metrics(y_true, calibrated)
            calibration_intercept, calibration_slope, calibration_converged = raw_calibration_parameters(
                y_true, calibrated
            )
            if not calibration_converged:
                calibration_intercept, calibration_slope = math.nan, math.nan
            metric_rows.append(
                {
                    "target_drug": target_drug,
                    "population": population,
                    "model_family": model_family,
                    "period": period,
                    "evaluation_role": "apparent_calibration_fit" if period == "early_calibration" else "locked_temporal_test",
                    "method": method,
                    "rows": len(subset),
                    "patients": subset["patient_id"].nunique(),
                    "resistant": int(subset["outcome_r"].sum()),
                    "nonresistant": int(len(subset) - subset["outcome_r"].sum()),
                    **metrics,
                    "calibration_intercept": calibration_intercept,
                    "calibration_slope": calibration_slope,
                }
            )
    return metric_rows, parameter_rows, calibrators


def weighted_metric_bundle(
    y_true: np.ndarray,
    raw_probability: np.ndarray,
    calibrators: dict[str, Calibrator],
    weights: np.ndarray,
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for method, calibrator in calibrators.items():
        calibrated = apply_calibrator(raw_probability, calibrator)
        metrics = probability_metrics(y_true, calibrated, weights)
        calibration_intercept, calibration_slope, calibration_converged = raw_calibration_parameters(
            y_true, calibrated, weights
        )
        if not calibration_converged:
            calibration_intercept, calibration_slope = math.nan, math.nan
        metrics["calibration_intercept"] = calibration_intercept
        metrics["calibration_slope"] = calibration_slope
        output[method] = metrics
    return output


def bootstrap_cell(
    frame: pd.DataFrame,
    target_drug: str,
    population: str,
    model_family: str,
    probability_column: str,
    rng: np.random.Generator,
    late_new_only: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    early = frame.loc[frame["period"].eq("early_calibration")].reset_index(drop=True)
    late = frame.loc[frame["period"].eq("late_temporal_test")].reset_index(drop=True)
    if late_new_only:
        early_patients = set(early["patient_id"])
        late = late.loc[~late["patient_id"].isin(early_patients)].reset_index(drop=True)
        analysis_set = "late_new_patients"
    else:
        analysis_set = "late_all_patients"

    all_patients = np.array(sorted(set(early["patient_id"]) | set(late["patient_id"])), dtype=object)
    patient_index = {patient: index for index, patient in enumerate(all_patients)}
    early_patient_index = early["patient_id"].map(patient_index).to_numpy(int)
    late_patient_index = late["patient_id"].map(patient_index).to_numpy(int)
    y_early = early["outcome_r"].to_numpy(int)
    p_early = early[probability_column].to_numpy(float)
    y_late = late["outcome_r"].to_numpy(int)
    p_late = late[probability_column].to_numpy(float)

    metric_names = [
        "roc_auc",
        "pr_auc",
        "brier_score",
        "log_loss",
        "prevalence",
        "mean_predicted_probability",
        "calibration_intercept",
        "calibration_slope",
    ]
    replicate_metrics: dict[tuple[str, str], list[float]] = {
        (method, metric): [] for method in METHODS for metric in metric_names
    }
    parameter_values: dict[tuple[str, str], list[float]] = {
        (method, parameter): []
        for method in ["intercept_only", "intercept_and_slope"]
        for parameter in ["intercept", "slope"]
    }
    difference_values: dict[tuple[str, str], list[float]] = {
        (comparison, metric): []
        for comparison in ["raw_minus_intercept_only", "intercept_only_minus_intercept_and_slope"]
        for metric in ["brier_score", "log_loss"]
    }

    valid_replicates = 0
    attempted_replicates = 0
    while valid_replicates < BOOTSTRAP_REPLICATES:
        attempted_replicates += 1
        if attempted_replicates > MAX_BOOTSTRAP_ATTEMPTS:
            raise RuntimeError(
                f"Unable to obtain {BOOTSTRAP_REPLICATES} valid bootstrap replicates "
                f"for {target_drug}/{population}/{model_family}/{analysis_set} after "
                f"{MAX_BOOTSTRAP_ATTEMPTS} attempts"
            )
        counts = rng.multinomial(len(all_patients), np.repeat(1.0 / len(all_patients), len(all_patients)))
        early_weights = counts[early_patient_index].astype(float)
        late_weights = counts[late_patient_index].astype(float)
        early_present = early_weights > 0
        late_present = late_weights > 0
        if (
            early_weights.sum() == 0
            or late_weights.sum() == 0
            or np.unique(y_early[early_present]).size < 2
            or np.unique(y_late[late_present]).size < 2
        ):
            continue
        intercept_only = fit_intercept_only(y_early, p_early, early_weights)
        intercept_slope = fit_intercept_and_slope(y_early, p_early, early_weights)
        if not (intercept_only.converged and intercept_slope.converged):
            continue
        calibrators = {
            "raw_locked": Calibrator("raw_locked", 0.0, 1.0, True),
            "intercept_only": intercept_only,
            "intercept_and_slope": intercept_slope,
        }
        metrics = weighted_metric_bundle(y_late, p_late, calibrators, late_weights)
        if not all(
            np.isfinite(metrics[method][metric])
            for method in METHODS
            for metric in metric_names
        ):
            continue
        for method in METHODS:
            for metric in metric_names:
                replicate_metrics[(method, metric)].append(metrics[method][metric])
        for method, calibrator in [
            ("intercept_only", intercept_only),
            ("intercept_and_slope", intercept_slope),
        ]:
            parameter_values[(method, "intercept")].append(calibrator.intercept)
            parameter_values[(method, "slope")].append(calibrator.slope)
        for metric in ["brier_score", "log_loss"]:
            difference_values[("raw_minus_intercept_only", metric)].append(
                metrics["raw_locked"][metric] - metrics["intercept_only"][metric]
            )
            difference_values[("intercept_only_minus_intercept_and_slope", metric)].append(
                metrics["intercept_only"][metric] - metrics["intercept_and_slope"][metric]
            )
        valid_replicates += 1

    interval_rows: list[dict[str, object]] = []
    for (method, metric), values in replicate_metrics.items():
        interval_rows.append(
            {
                "target_drug": target_drug,
                "population": population,
                "model_family": model_family,
                "analysis_set": analysis_set,
                "method": method,
                "metric": metric,
                "ci_lower": float(np.quantile(values, 0.025)) if values else math.nan,
                "ci_upper": float(np.quantile(values, 0.975)) if values else math.nan,
                "valid_replicates": len(values),
                "attempted_replicates": attempted_replicates,
            }
        )

    parameter_rows: list[dict[str, object]] = []
    for (method, parameter), values in parameter_values.items():
        parameter_rows.append(
            {
                "target_drug": target_drug,
                "population": population,
                "model_family": model_family,
                "analysis_set": analysis_set,
                "method": method,
                "parameter": parameter,
                "ci_lower": float(np.quantile(values, 0.025)) if values else math.nan,
                "ci_upper": float(np.quantile(values, 0.975)) if values else math.nan,
                "valid_replicates": len(values),
                "attempted_replicates": attempted_replicates,
            }
        )

    difference_rows: list[dict[str, object]] = []
    for (comparison, metric), values in difference_values.items():
        difference_rows.append(
            {
                "target_drug": target_drug,
                "population": population,
                "model_family": model_family,
                "analysis_set": analysis_set,
                "comparison": comparison,
                "metric": metric,
                "ci_lower": float(np.quantile(values, 0.025)) if values else math.nan,
                "ci_upper": float(np.quantile(values, 0.975)) if values else math.nan,
                "valid_replicates": len(values),
                "attempted_replicates": attempted_replicates,
            }
        )
    return interval_rows, parameter_rows, difference_rows


def calibration_bins(
    frame: pd.DataFrame,
    target_drug: str,
    population: str,
    model_family: str,
    probability_column: str,
    calibrators: dict[str, Calibrator],
) -> list[dict[str, object]]:
    late = frame.loc[frame["period"].eq("late_temporal_test")].copy()
    rows: list[dict[str, object]] = []
    for method, calibrator in calibrators.items():
        probability = apply_calibrator(late[probability_column].to_numpy(float), calibrator)
        bin_count = min(10, max(2, len(late) // 20))
        ranked = pd.Series(probability).rank(method="first")
        groups = pd.qcut(ranked, q=bin_count, labels=False, duplicates="drop")
        temporary = pd.DataFrame(
            {
                "probability": probability,
                "outcome": late["outcome_r"].to_numpy(int),
                "patient_id": late["patient_id"].to_numpy(),
                "bin": groups.to_numpy(int),
            }
        )
        for bin_number, subset in temporary.groupby("bin", sort=True):
            rows.append(
                {
                    "target_drug": target_drug,
                    "population": population,
                    "model_family": model_family,
                    "method": method,
                    "period": "late_temporal_test",
                    "bin": int(bin_number) + 1,
                    "rows": len(subset),
                    "patients": subset["patient_id"].nunique(),
                    "resistant": int(subset["outcome"].sum()),
                    "mean_predicted_probability": float(subset["probability"].mean()),
                    "observed_resistance_rate": float(subset["outcome"].mean()),
                    "minimum_predicted_probability": float(subset["probability"].min()),
                    "maximum_predicted_probability": float(subset["probability"].max()),
                }
            )
    return rows


def late_new_patient_metrics(
    frame: pd.DataFrame,
    target_drug: str,
    model_family: str,
    probability_column: str,
    calibrators: dict[str, Calibrator],
) -> list[dict[str, object]]:
    early = frame.loc[frame["period"].eq("early_calibration")]
    late = frame.loc[frame["period"].eq("late_temporal_test")].copy()
    late = late.loc[~late["patient_id"].isin(set(early["patient_id"]))].copy()
    y_true = late["outcome_r"].to_numpy(int)
    raw_probability = late[probability_column].to_numpy(float)
    raw_intercept, raw_slope, raw_converged = raw_calibration_parameters(y_true, raw_probability)
    rows: list[dict[str, object]] = []
    for method, calibrator in calibrators.items():
        probability = apply_calibrator(raw_probability, calibrator)
        metrics = probability_metrics(y_true, probability)
        calibration_intercept, calibration_slope = (
            transformed_calibration_parameters(raw_intercept, raw_slope, calibrator)
            if raw_converged
            else (math.nan, math.nan)
        )
        rows.append(
            {
                "target_drug": target_drug,
                "population": "all_events",
                "model_family": model_family,
                "analysis_set": "late_new_patients",
                "method": method,
                "rows": len(late),
                "patients": late["patient_id"].nunique(),
                "resistant": int(late["outcome_r"].sum()),
                "nonresistant": int(len(late) - late["outcome_r"].sum()),
                **metrics,
                "calibration_intercept": calibration_intercept,
                "calibration_slope": calibration_slope,
            }
        )
    return rows


def attach_points_to_intervals(
    intervals: pd.DataFrame,
    point_metrics: pd.DataFrame,
    late_new: pd.DataFrame,
) -> pd.DataFrame:
    late_points = point_metrics.loc[point_metrics["period"].eq("late_temporal_test")].copy()
    late_points["analysis_set"] = "late_all_patients"
    combined = pd.concat([late_points, late_new], ignore_index=True, sort=False)
    key = ["target_drug", "population", "model_family", "analysis_set", "method"]
    long_points = combined.melt(
        id_vars=key,
        value_vars=[
            "roc_auc",
            "pr_auc",
            "brier_score",
            "log_loss",
            "prevalence",
            "mean_predicted_probability",
            "calibration_intercept",
            "calibration_slope",
        ],
        var_name="metric",
        value_name="point_estimate",
    )
    return intervals.merge(long_points, on=key + ["metric"], how="left", validate="one_to_one")


def attach_parameter_points(intervals: pd.DataFrame, parameters: pd.DataFrame) -> pd.DataFrame:
    point = parameters.loc[parameters["method"].isin(["intercept_only", "intercept_and_slope"])].copy()
    point = point.melt(
        id_vars=["target_drug", "population", "model_family", "method"],
        value_vars=["intercept", "slope"],
        var_name="parameter",
        value_name="point_estimate",
    )
    point["analysis_set"] = "late_all_patients"
    key = ["target_drug", "population", "model_family", "analysis_set", "method", "parameter"]
    return intervals.merge(point[key + ["point_estimate"]], on=key, how="left", validate="one_to_one")


def attach_difference_points(
    differences: pd.DataFrame,
    point_metrics: pd.DataFrame,
    late_new: pd.DataFrame,
) -> pd.DataFrame:
    late_points = point_metrics.loc[point_metrics["period"].eq("late_temporal_test")].copy()
    late_points["analysis_set"] = "late_all_patients"
    combined = pd.concat([late_points, late_new], ignore_index=True, sort=False)
    records: list[dict[str, object]] = []
    group_keys = ["target_drug", "population", "model_family", "analysis_set"]
    for key_values, group in combined.groupby(group_keys, sort=False):
        indexed = group.set_index("method")
        if not set(METHODS).issubset(indexed.index):
            continue
        key_dict = dict(zip(group_keys, key_values))
        for metric in ["brier_score", "log_loss"]:
            records.append(
                {
                    **key_dict,
                    "comparison": "raw_minus_intercept_only",
                    "metric": metric,
                    "point_estimate": float(indexed.loc["raw_locked", metric] - indexed.loc["intercept_only", metric]),
                }
            )
            records.append(
                {
                    **key_dict,
                    "comparison": "intercept_only_minus_intercept_and_slope",
                    "metric": metric,
                    "point_estimate": float(indexed.loc["intercept_only", metric] - indexed.loc["intercept_and_slope", metric]),
                }
            )
    points = pd.DataFrame(records)
    key = group_keys + ["comparison", "metric"]
    output = differences.merge(points, on=key, how="left", validate="one_to_one")
    output["evidence_classification"] = np.select(
        [
            output["ci_lower"].gt(0),
            output["point_estimate"].gt(0),
        ],
        ["robust_improvement", "numeric_improvement_uncertain"],
        default="no_improvement",
    )
    return output


def primary_decisions(differences: pd.DataFrame) -> pd.DataFrame:
    primary = differences.loc[
        differences["population"].eq("all_events")
        & differences["model_family"].eq("E_full_core2")
        & differences["analysis_set"].eq("late_all_patients")
        & differences["comparison"].eq("raw_minus_intercept_only")
        & differences["metric"].eq("brier_score")
    ].copy()
    return primary[
        [
            "target_drug",
            "point_estimate",
            "ci_lower",
            "ci_upper",
            "valid_replicates",
            "evidence_classification",
        ]
    ].rename(columns={"point_estimate": "raw_minus_intercept_only_brier"})


def plot_late_brier(point_metrics: pd.DataFrame) -> None:
    data = point_metrics.loc[
        point_metrics["population"].eq("all_events")
        & point_metrics["model_family"].eq("E_full_core2")
        & point_metrics["period"].eq("late_temporal_test")
    ].copy()
    fig, axis = plt.subplots(figsize=(12.5, 6.8))
    positions = np.arange(len(DRUGS), dtype=float)
    width = 0.23
    for method_index, method in enumerate(METHODS):
        subset = data.set_index(["target_drug", "method"])
        values = [subset.loc[(drug, method), "brier_score"] for drug in DRUGS]
        offset = (method_index - 1) * width
        bars = axis.bar(
            positions + offset,
            values,
            width=width,
            color=METHOD_COLORS[method],
            edgecolor="#25313C",
            linewidth=0.6,
            label=METHOD_LABELS[method],
        )
        axis.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=3, fontsize=8)
    axis.set_xticks(positions, [DRUG_LABELS[drug] for drug in DRUGS])
    axis.set_ylabel("Brier score (lower is better)")
    fig.suptitle(
        "Late-period probability accuracy after early-period recalibration",
        x=0.07,
        y=0.985,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.07,
        0.94,
        "Full E model; calibration parameters fitted before 2022-07-01 and locked thereafter",
        color="#4B5563",
    )
    axis.grid(axis="y", color="#D7DCE1", linewidth=0.7, alpha=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(FIG_DIR / "all_events_late_brier.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_late_calibration(bins: pd.DataFrame) -> None:
    data = bins.loc[
        bins["population"].eq("all_events")
        & bins["model_family"].eq("E_full_core2")
        & bins["method"].isin(["raw_locked", "intercept_only"])
    ].copy()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.6), sharex=True, sharey=True)
    axes = axes.ravel()
    for axis, drug in zip(axes, DRUGS):
        axis.plot([0, 1], [0, 1], color="#4B5563", linestyle="--", linewidth=1.2, label="Ideal")
        subset = data.loc[data["target_drug"].eq(drug)]
        for method in ["raw_locked", "intercept_only"]:
            method_data = subset.loc[subset["method"].eq(method)].sort_values("bin")
            axis.plot(
                method_data["mean_predicted_probability"],
                method_data["observed_resistance_rate"],
                color=METHOD_COLORS[method],
                marker="o" if method == "raw_locked" else "s",
                markerfacecolor=METHOD_COLORS[method] if method == "raw_locked" else "white",
                linewidth=1.8,
                label=METHOD_LABELS[method],
            )
        axis.set_title(DRUG_LABELS[drug].replace("\n", " "), fontweight="bold")
        axis.grid(color="#D7DCE1", linewidth=0.6, alpha=0.65)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].axis("off")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    for axis in axes[[0, 3]]:
        axis.set_ylabel("Observed resistance rate")
    for axis in axes[3:5]:
        axis.set_xlabel("Mean predicted probability")
    fig.suptitle("Late-period calibration: raw versus intercept-only adaptation", x=0.06, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.06, 0.94, "Full E model; quantile bins; dashed line is perfect calibration", color="#4B5563")
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    fig.savefig(FIG_DIR / "all_events_late_calibration_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_intercepts(point_metrics: pd.DataFrame) -> None:
    data = point_metrics.loc[
        point_metrics["population"].eq("all_events")
        & point_metrics["model_family"].eq("E_full_core2")
        & point_metrics["period"].eq("late_temporal_test")
    ].copy()
    fig, axis = plt.subplots(figsize=(12.5, 6.8))
    positions = np.arange(len(DRUGS), dtype=float)
    width = 0.23
    for method_index, method in enumerate(METHODS):
        subset = data.set_index(["target_drug", "method"])
        values = [subset.loc[(drug, method), "calibration_intercept"] for drug in DRUGS]
        offset = (method_index - 1) * width
        bars = axis.bar(
            positions + offset,
            values,
            width=width,
            color=METHOD_COLORS[method],
            edgecolor="#25313C",
            linewidth=0.6,
            label=METHOD_LABELS[method],
        )
        labels = [f"{value:+.2f}" for value in values]
        axis.bar_label(bars, labels=labels, padding=3, fontsize=8)
    axis.axhline(0, color="#25313C", linewidth=1.0)
    axis.set_xticks(positions, [DRUG_LABELS[drug] for drug in DRUGS])
    axis.set_ylabel("Calibration intercept (ideal = 0)")
    fig.suptitle(
        "Late-period calibration intercept after early-period adaptation",
        x=0.07,
        y=0.985,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.07,
        0.94,
        "Positive values indicate systematic underprediction; negative values indicate overprediction",
        color="#4B5563",
    )
    axis.grid(axis="y", color="#D7DCE1", linewidth=0.7, alpha=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(FIG_DIR / "all_events_late_calibration_intercepts.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def qa_output_privacy(paths: list[Path]) -> list[dict[str, object]]:
    prohibited = {"patient_id", "model_row_id", "analysis_event_id", "culture_time_t0"}
    checks: list[dict[str, object]] = []
    for path in paths:
        frame = pd.read_csv(path, nrows=1)
        exposed = prohibited & set(frame.columns)
        checks.append(
            {
                "check": f"aggregate_output_{path.name}_identifier_free",
                "passed": not exposed,
                "detail": ",".join(sorted(exposed)) if exposed else "no event/patient identifiers",
            }
        )
    return checks


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    matrix = load_matrix_time_map()
    feasibility = pd.read_csv(FEASIBILITY_DIR / "drug_period_feasibility.csv")
    rng = np.random.default_rng(SEED)

    point_rows: list[dict[str, object]] = []
    parameter_rows: list[dict[str, object]] = []
    bin_rows: list[dict[str, object]] = []
    late_new_rows: list[dict[str, object]] = []
    bootstrap_rows: list[dict[str, object]] = []
    bootstrap_parameter_rows: list[dict[str, object]] = []
    bootstrap_difference_rows: list[dict[str, object]] = []
    checks: list[dict[str, object]] = []
    loaded_cells: dict[tuple[str, str], pd.DataFrame] = {}
    prediction_hashes: dict[str, str] = {}

    for target_drug, population in formal_cells():
        frame, cell_checks = load_cell(target_drug, population, matrix)
        loaded_cells[(target_drug, population)] = frame
        checks.extend(cell_checks)
        prediction_hashes[str(prediction_path(target_drug, population).relative_to(ROOT))] = digest(
            prediction_path(target_drug, population)
        )
        for period in ["early_calibration", "late_temporal_test"]:
            observed = frame.loc[frame["period"].eq(period)]
            expected = feasibility.loc[
                feasibility["target_drug"].eq(target_drug)
                & feasibility["population"].eq(population)
                & feasibility["period"].eq(period)
            ]
            passed = (
                len(expected) == 1
                and len(observed) == int(expected.iloc[0]["label_rows"])
                and int(observed["outcome_r"].sum()) == int(expected.iloc[0]["resistant"])
            )
            checks.append(
                {
                    "check": f"{target_drug}_{population}_{period}_feasibility_reconciled",
                    "passed": bool(passed),
                    "detail": f"observed n/R={len(observed)}/{int(observed['outcome_r'].sum())}",
                }
            )

        for model_family, probability_column in MODELS.items():
            metrics, parameters, calibrators = cell_point_estimates(
                frame, target_drug, population, model_family, probability_column
            )
            point_rows.extend(metrics)
            parameter_rows.extend(parameters)
            bin_rows.extend(
                calibration_bins(
                    frame,
                    target_drug,
                    population,
                    model_family,
                    probability_column,
                    calibrators,
                )
            )
            intervals, parameter_intervals, difference_intervals = bootstrap_cell(
                frame,
                target_drug,
                population,
                model_family,
                probability_column,
                rng,
                late_new_only=False,
            )
            bootstrap_rows.extend(intervals)
            bootstrap_parameter_rows.extend(parameter_intervals)
            bootstrap_difference_rows.extend(difference_intervals)

            if population == "all_events" and model_family == "E_full_core2":
                late_new_rows.extend(
                    late_new_patient_metrics(
                        frame,
                        target_drug,
                        model_family,
                        probability_column,
                        calibrators,
                    )
                )
                new_intervals, new_parameter_intervals, new_difference_intervals = bootstrap_cell(
                    frame,
                    target_drug,
                    population,
                    model_family,
                    probability_column,
                    rng,
                    late_new_only=True,
                )
                bootstrap_rows.extend(new_intervals)
                # Calibration parameters are unchanged for the new-patient evaluation,
                # so only retain their intervals from the primary late-all bootstrap.
                bootstrap_difference_rows.extend(new_difference_intervals)

    point_metrics = pd.DataFrame(point_rows)
    parameters = pd.DataFrame(parameter_rows)
    bins = pd.DataFrame(bin_rows)
    late_new = pd.DataFrame(late_new_rows)
    bootstrap_intervals = attach_points_to_intervals(
        pd.DataFrame(bootstrap_rows), point_metrics, late_new
    )
    parameter_intervals = attach_parameter_points(
        pd.DataFrame(bootstrap_parameter_rows), parameters
    )
    paired_differences = attach_difference_points(
        pd.DataFrame(bootstrap_difference_rows), point_metrics, late_new
    )
    decisions = primary_decisions(paired_differences)

    primary_summary = point_metrics.loc[
        point_metrics["population"].eq("all_events")
        & point_metrics["model_family"].eq("E_full_core2")
        & point_metrics["period"].eq("late_temporal_test")
    ].copy()
    temporal_discrimination = point_metrics.loc[
        point_metrics["method"].eq("raw_locked")
        & point_metrics["model_family"].eq("E_full_core2")
    ].copy()

    output_paths = [
        OUT_DIR / "calibration_parameters.csv",
        OUT_DIR / "performance_metrics.csv",
        OUT_DIR / "patient_cluster_bootstrap_intervals.csv",
        OUT_DIR / "calibration_parameter_intervals.csv",
        OUT_DIR / "paired_calibration_differences.csv",
        OUT_DIR / "calibration_bins_late.csv",
        OUT_DIR / "late_new_patient_sensitivity.csv",
        OUT_DIR / "primary_all_event_summary.csv",
        OUT_DIR / "temporal_discrimination.csv",
        OUT_DIR / "primary_calibration_decisions.csv",
    ]
    for frame, path in [
        (parameters, output_paths[0]),
        (point_metrics, output_paths[1]),
        (bootstrap_intervals, output_paths[2]),
        (parameter_intervals, output_paths[3]),
        (paired_differences, output_paths[4]),
        (bins, output_paths[5]),
        (late_new, output_paths[6]),
        (primary_summary, output_paths[7]),
        (temporal_discrimination, output_paths[8]),
        (decisions, output_paths[9]),
    ]:
        save_csv(frame, path)

    for row in parameters.itertuples(index=False):
        if row.method in ["intercept_only", "intercept_and_slope"]:
            checks.append(
                {
                    "check": f"{row.target_drug}_{row.population}_{row.model_family}_{row.method}_converged",
                    "passed": bool(row.converged and np.isfinite(row.intercept) and np.isfinite(row.slope) and row.slope > 0),
                    "detail": f"a={row.intercept:.6f}, b={row.slope:.6f}",
                }
            )
    for key, group in point_metrics.groupby(
        ["target_drug", "population", "model_family", "period"], sort=False
    ):
        auc_range = group["roc_auc"].max() - group["roc_auc"].min()
        pr_range = group["pr_auc"].max() - group["pr_auc"].min()
        checks.append(
            {
                "check": "_".join(key) + "_monotonic_auc_invariant",
                "passed": bool(auc_range < 1e-12 and pr_range < 1e-12),
                "detail": f"ROC range={auc_range:.3e}, PR range={pr_range:.3e}",
            }
        )
    full_early = point_metrics.loc[
        point_metrics["period"].eq("early_calibration")
        & point_metrics["method"].eq("intercept_and_slope")
    ]
    for row in full_early.itertuples(index=False):
        checks.append(
            {
                "check": f"{row.target_drug}_{row.population}_{row.model_family}_early_full_calibration_identity",
                "passed": bool(abs(row.calibration_intercept) < 1e-6 and abs(row.calibration_slope - 1) < 1e-6),
                "detail": f"intercept={row.calibration_intercept:.3e}, slope={row.calibration_slope:.9f}",
            }
        )
    checks.append(
        {
            "check": "formal_cell_count",
            "passed": len(loaded_cells) == 13,
            "detail": str(sorted(loaded_cells)),
        }
    )
    checks.append(
        {
            "check": "tobramycin_excluded",
            "passed": "tobramycin" not in set(point_metrics["target_drug"]),
            "detail": "descriptive-only per frozen feasibility audit",
        }
    )
    checks.append(
        {
            "check": "cefepime_strata_excluded",
            "passed": not (
                point_metrics["target_drug"].eq("cefepime")
                & ~point_metrics["population"].eq("all_events")
            ).any(),
            "detail": "all-events-only path",
        }
    )
    checks.append(
        {
            "check": "all_bootstrap_intervals_have_500_replicates",
            "passed": bootstrap_intervals["valid_replicates"].eq(BOOTSTRAP_REPLICATES).all(),
            "detail": str(bootstrap_intervals["valid_replicates"].value_counts().to_dict()),
        }
    )
    checks.append(
        {
            "check": "all_difference_intervals_have_500_replicates",
            "passed": paired_differences["valid_replicates"].eq(BOOTSTRAP_REPLICATES).all(),
            "detail": str(paired_differences["valid_replicates"].value_counts().to_dict()),
        }
    )
    checks.append(
        {
            "check": "bootstrap_attempts_within_safety_limit",
            "passed": bootstrap_intervals["attempted_replicates"].le(MAX_BOOTSTRAP_ATTEMPTS).all(),
            "detail": (
                f"maximum attempts={int(bootstrap_intervals['attempted_replicates'].max())}; "
                f"limit={MAX_BOOTSTRAP_ATTEMPTS}"
            ),
        }
    )
    checks.extend(qa_output_privacy(output_paths))

    plot_late_brier(point_metrics)
    plot_late_calibration(bins)
    plot_calibration_intercepts(point_metrics)
    for filename in [
        "all_events_late_brier.png",
        "all_events_late_calibration_curves.png",
        "all_events_late_calibration_intercepts.png",
    ]:
        path = FIG_DIR / filename
        checks.append(
            {
                "check": f"figure_{filename}_exists",
                "passed": path.exists() and path.stat().st_size > 0,
                "detail": f"bytes={path.stat().st_size if path.exists() else 0}",
            }
        )

    checks_frame = pd.DataFrame(checks)
    save_csv(checks_frame, QA_DIR / "validation_checks.csv")
    failed = checks_frame.loc[~checks_frame["passed"]]

    chart_map = {
        "charts": [
            {
                "section": "late probability accuracy",
                "question": "Does early recalibration improve late Brier score?",
                "family": "comparison",
                "type": "grouped bar",
                "fields": ["target_drug", "method", "brier_score"],
                "claim": "compare raw, intercept-only, and intercept+slope on the locked late set",
                "palette": "three restrained roots plus neutral outlines",
                "output": "figures/all_events_late_brier.png",
            },
            {
                "section": "late calibration shape",
                "question": "Do observed rates track predicted probabilities after minimal adaptation?",
                "family": "uncertainty and benchmark",
                "type": "faceted calibration curves",
                "fields": ["mean_predicted_probability", "observed_resistance_rate", "method"],
                "claim": "raw versus intercept-only probability alignment by drug",
                "palette": "blue focal, grey raw, dashed neutral ideal",
                "output": "figures/all_events_late_calibration_curves.png",
            },
            {
                "section": "systematic probability bias",
                "question": "How much systematic under- or overprediction remains in the late period?",
                "family": "comparison and benchmark",
                "type": "grouped bar with zero reference",
                "fields": ["target_drug", "method", "calibration_intercept"],
                "claim": "late calibration-in-the-large after early adaptation",
                "palette": "three restrained roots plus neutral zero line",
                "output": "figures/all_events_late_calibration_intercepts.png",
            },
        ]
    }
    with (OUT_DIR / "chart_map.json").open("w", encoding="utf-8") as handle:
        json.dump(chart_map, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    source_hashes = {
        str(MATRIX_PATH.relative_to(ROOT)): digest(MATRIX_PATH),
        str((FEASIBILITY_DIR / "drug_period_feasibility.csv").relative_to(ROOT)): digest(
            FEASIBILITY_DIR / "drug_period_feasibility.csv"
        ),
        **({str(PLAN_PATH.relative_to(ROOT)): digest(PLAN_PATH)} if PLAN_PATH.is_file() else {}),
        **prediction_hashes,
    }
    analysis_spec = {
        "analysis": "Local Hospital temporal recalibration and locked late evaluation",
        "cutoff": CUTOFF.isoformat(),
        "target_drugs": DRUGS,
        "formal_cells": [list(cell) for cell in formal_cells()],
        "primary_model": "E_full_core2",
        "sensitivity_model": "D_parsimonious",
        "methods": METHODS,
        "primary_adaptation": "intercept_only",
        "late_data_role": "locked evaluation only; no parameter or threshold selection",
        "metrics": [
            "roc_auc",
            "pr_auc",
            "brier_score",
            "log_loss",
            "calibration_intercept",
            "calibration_slope",
            "mean_predicted_probability",
            "prevalence",
        ],
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "valid_replicates_required": BOOTSTRAP_REPLICATES,
            "invalid_single-class_or_nonfinite_draws": "discarded and redrawn",
            "maximum_attempts_per_cell": MAX_BOOTSTRAP_ATTEMPTS,
            "unit": "patient",
            "paired_early_late_cluster": True,
            "refit_calibrator_each_replicate": True,
            "interval": "percentile 95%",
            "seed": SEED,
        },
        "privacy": "aggregate outputs only; no patient or event identifiers exported",
        "source_hashes": source_hashes,
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn_version,
            "matplotlib": plt.matplotlib.__version__,
        },
    }
    with (OUT_DIR / "analysis_spec.json").open("w", encoding="utf-8") as handle:
        json.dump(analysis_spec, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    summary = {
        "formal_cells": len(loaded_cells),
        "point_metric_rows": len(point_metrics),
        "bootstrap_interval_rows": len(bootstrap_intervals),
        "qa_checks_passed": int(checks_frame["passed"].sum()),
        "qa_checks_total": len(checks_frame),
        "failed_checks": failed["check"].tolist(),
        "primary_decisions": decisions.set_index("target_drug")["evidence_classification"].to_dict(),
    }
    with (QA_DIR / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not failed.empty:
        raise SystemExit(f"QA failed: {failed['check'].tolist()}")


if __name__ == "__main__":
    main()
