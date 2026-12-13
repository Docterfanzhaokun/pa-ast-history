#!/usr/bin/env python3
"""Independent audit of Local Hospital temporal recalibration outputs.

This validator deliberately reimplements the joins, calibration equations,
metrics, and a second-seed bootstrap rather than importing the analysis script.
Only aggregate QA outputs are written.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "extraction/model_matrix/core2_common_v1/matrix_local_hospital_index_14d.csv"
MEROPENEM = ROOT / "extraction/modeling/meropenem_ablation_v1"
MULTIDRUG = ROOT / "extraction/modeling/multidrug_ablation_v1"
RESULTS = ROOT / "extraction/modeling/local_temporal_calibration_v1"
QA = ROOT / "extraction/qa/local_temporal_calibration_v1"
CUTOFF = pd.Timestamp("2022-07-01")
EPS = 1e-6
SECOND_SEED = 20260901
SECOND_BOOTSTRAP_REPLICATES = 500

DRUGS = [
    "meropenem",
    "cefepime",
    "ceftazidime",
    "piperacillin_tazobactam",
    "ciprofloxacin",
]
FULL_PATH = {"meropenem", "ceftazidime", "piperacillin_tazobactam", "ciprofloxacin"}
MODELS = {
    "D_parsimonious": "pred__D_plus_pa_ast_aggregates",
    "E_full_core2": "pred__E_full_core2",
}
METHODS = ["raw_locked", "intercept_only", "intercept_and_slope"]
METRICS = [
    "roc_auc",
    "pr_auc",
    "brier_score",
    "log_loss",
    "prevalence",
    "mean_predicted_probability",
    "calibration_intercept",
    "calibration_slope",
]


def prediction_path(drug: str, population: str) -> Path:
    if drug == "meropenem":
        return MEROPENEM / "predictions" / population / "local_hospital_external.csv"
    return MULTIDRUG / "drugs" / drug / "predictions" / population / "local_hospital_external.csv"


def cells() -> list[tuple[str, str]]:
    output = [(drug, "all_events") for drug in DRUGS]
    for drug in DRUGS:
        if drug in FULL_PATH:
            output += [(drug, "first_event"), (drug, "recurrent_event")]
    return output


def logit(probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def fit_offset(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    weights = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    target = np.average(y, weights=weights)
    x = logit(p)
    root = brentq(lambda a: np.average(expit(a + x), weights=weights) - target, -50, 50)
    return float(root), 1.0


def fit_logistic(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    weights = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    x = logit(p)
    a0, _ = fit_offset(y, p, weights)

    def loss(beta: np.ndarray) -> float:
        eta = beta[0] + beta[1] * x
        return float(np.sum(weights * (np.logaddexp(0, eta) - y * eta)))

    def jac(beta: np.ndarray) -> np.ndarray:
        eta = beta[0] + beta[1] * x
        residual = weights * (expit(eta) - y)
        return np.array([residual.sum(), np.sum(residual * x)])

    fit = minimize(loss, np.array([a0, 1.0]), jac=jac, method="BFGS", options={"gtol": 1e-10})
    if not np.all(np.isfinite(fit.x)) or fit.x[1] <= 0:
        raise RuntimeError("Independent logistic recalibration failed")
    return float(fit.x[0]), float(fit.x[1])


def transform(p: np.ndarray, parameters: tuple[float, float]) -> np.ndarray:
    a, b = parameters
    return np.clip(expit(a + b * logit(p)), EPS, 1 - EPS)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, EPS, 1 - EPS)
    calibration_a, calibration_b = fit_logistic(y, p)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier_score": float(np.mean((p - y) ** 2)),
        "log_loss": float(np.mean(-(y * np.log(p) + (1 - y) * np.log1p(-p)))),
        "prevalence": float(np.mean(y)),
        "mean_predicted_probability": float(np.mean(p)),
        "calibration_intercept": calibration_a,
        "calibration_slope": calibration_b,
    }


def load_cell(drug: str, population: str, matrix: pd.DataFrame) -> pd.DataFrame:
    prediction = pd.read_csv(prediction_path(drug, population), low_memory=False)
    reference = matrix.loc[matrix["target_drug"].eq(drug)]
    joined = prediction.merge(
        reference,
        on="model_row_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_reference"),
    )
    assert joined["culture_time_t0"].notna().all()
    assert joined["patient_id"].eq(joined["patient_id_reference"]).all()
    assert joined["outcome_r"].eq(joined["outcome_r_reference"]).all()
    joined["period"] = np.where(
        joined["culture_time_t0"] < CUTOFF, "early_calibration", "late_temporal_test"
    )
    return joined


def independent_point_estimates() -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    matrix = pd.read_csv(
        MATRIX,
        usecols=["model_row_id", "target_drug", "patient_id", "outcome_r", "culture_time_t0"],
        parse_dates=["culture_time_t0"],
        low_memory=False,
    )
    parameter_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    loaded: dict[tuple[str, str], pd.DataFrame] = {}
    for drug, population in cells():
        frame = load_cell(drug, population, matrix)
        loaded[(drug, population)] = frame
        early = frame.loc[frame["period"].eq("early_calibration")]
        late = frame.loc[frame["period"].eq("late_temporal_test")]
        for model, column in MODELS.items():
            y_early = early["outcome_r"].to_numpy(int)
            p_early = early[column].to_numpy(float)
            calibrators = {
                "raw_locked": (0.0, 1.0),
                "intercept_only": fit_offset(y_early, p_early),
                "intercept_and_slope": fit_logistic(y_early, p_early),
            }
            for method, (a, b) in calibrators.items():
                parameter_rows.append(
                    {"target_drug": drug, "population": population, "model_family": model,
                     "method": method, "intercept": a, "slope": b}
                )
            for period, subset in [("early_calibration", early), ("late_temporal_test", late)]:
                y = subset["outcome_r"].to_numpy(int)
                raw = subset[column].to_numpy(float)
                for method, parameters in calibrators.items():
                    result = metrics(y, transform(raw, parameters))
                    metric_rows.append(
                        {"target_drug": drug, "population": population, "model_family": model,
                         "period": period, "method": method, "rows": len(subset),
                         "patients": subset["patient_id"].nunique(),
                         "resistant": int(y.sum()), **result}
                    )
    return pd.DataFrame(parameter_rows), pd.DataFrame(metric_rows), loaded


def second_seed_primary_bootstrap(loaded: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    rng = np.random.default_rng(SECOND_SEED)
    rows: list[dict[str, object]] = []
    for drug in DRUGS:
        frame = loaded[(drug, "all_events")]
        early = frame.loc[frame["period"].eq("early_calibration")].reset_index(drop=True)
        late = frame.loc[frame["period"].eq("late_temporal_test")].reset_index(drop=True)
        patients = np.array(sorted(set(early["patient_id"]) | set(late["patient_id"])), dtype=object)
        lookup = {patient: index for index, patient in enumerate(patients)}
        ie = early["patient_id"].map(lookup).to_numpy(int)
        il = late["patient_id"].map(lookup).to_numpy(int)
        ye = early["outcome_r"].to_numpy(int)
        yl = late["outcome_r"].to_numpy(int)
        pe = early[MODELS["E_full_core2"]].to_numpy(float)
        pl = late[MODELS["E_full_core2"]].to_numpy(float)
        values: list[float] = []
        attempts = 0
        while len(values) < SECOND_BOOTSTRAP_REPLICATES:
            attempts += 1
            counts = rng.multinomial(len(patients), np.repeat(1 / len(patients), len(patients)))
            we, wl = counts[ie].astype(float), counts[il].astype(float)
            if np.unique(ye[we > 0]).size < 2 or np.unique(yl[wl > 0]).size < 2:
                continue
            a, _ = fit_offset(ye, pe, we)
            adjusted = transform(pl, (a, 1.0))
            raw_brier = np.average((pl - yl) ** 2, weights=wl)
            adjusted_brier = np.average((adjusted - yl) ** 2, weights=wl)
            values.append(float(raw_brier - adjusted_brier))
        point_a, _ = fit_offset(ye, pe)
        point = float(np.mean((pl - yl) ** 2) - np.mean((transform(pl, (point_a, 1)) - yl) ** 2))
        lower, upper = np.quantile(values, [0.025, 0.975])
        classification = (
            "robust_improvement" if lower > 0 else
            "numeric_improvement_uncertain" if point > 0 else
            "no_improvement"
        )
        rows.append({
            "target_drug": drug,
            "point_estimate": point,
            "second_seed_ci_lower": float(lower),
            "second_seed_ci_upper": float(upper),
            "valid_replicates": len(values),
            "attempted_replicates": attempts,
            "evidence_classification": classification,
        })
    return pd.DataFrame(rows)


def main() -> None:
    QA.mkdir(parents=True, exist_ok=True)
    stored_parameters = pd.read_csv(RESULTS / "calibration_parameters.csv")
    stored_metrics = pd.read_csv(RESULTS / "performance_metrics.csv")
    stored_intervals = pd.read_csv(RESULTS / "patient_cluster_bootstrap_intervals.csv")
    stored_differences = pd.read_csv(RESULTS / "paired_calibration_differences.csv")
    stored_decisions = pd.read_csv(RESULTS / "primary_calibration_decisions.csv")
    stored_bins = pd.read_csv(RESULTS / "calibration_bins_late.csv")

    independent_parameters, independent_metrics, loaded = independent_point_estimates()
    keys_p = ["target_drug", "population", "model_family", "method"]
    parameter_check = stored_parameters.merge(independent_parameters, on=keys_p, suffixes=("_stored", "_audit"))
    parameter_check["intercept_absolute_difference"] = abs(parameter_check.intercept_stored - parameter_check.intercept_audit)
    parameter_check["slope_absolute_difference"] = abs(parameter_check.slope_stored - parameter_check.slope_audit)

    keys_m = ["target_drug", "population", "model_family", "period", "method"]
    metric_check = stored_metrics.merge(independent_metrics, on=keys_m, suffixes=("_stored", "_audit"))
    for metric in METRICS:
        metric_check[f"{metric}_absolute_difference"] = abs(
            metric_check[f"{metric}_stored"] - metric_check[f"{metric}_audit"]
        )

    second_seed = second_seed_primary_bootstrap(loaded)
    decision_check = stored_decisions[["target_drug", "evidence_classification"]].merge(
        second_seed, on="target_drug", suffixes=("_stored", "_second_seed")
    )

    identifier_columns = {"patient_id", "model_row_id", "analysis_event_id", "culture_time_t0"}
    output_files = list(RESULTS.glob("*.csv"))
    exposed = {
        path.name: sorted(identifier_columns & set(pd.read_csv(path, nrows=0).columns))
        for path in output_files
        if identifier_columns & set(pd.read_csv(path, nrows=0).columns)
    }
    bin_totals = stored_bins.groupby(
        ["target_drug", "population", "model_family", "method"], as_index=False
    ).agg(bin_rows=("rows", "sum"), bin_resistant=("resistant", "sum"))
    late_totals = stored_metrics.loc[stored_metrics.period.eq("late_temporal_test"),
        ["target_drug", "population", "model_family", "method", "rows", "resistant"]]
    bin_check = bin_totals.merge(late_totals, on=["target_drug", "population", "model_family", "method"])

    checks = [
        ("formal_parameter_row_count", len(parameter_check) == 78, str(len(parameter_check))),
        ("formal_metric_row_count", len(metric_check) == 156, str(len(metric_check))),
        ("parameters_match_independent_recalculation",
         max(parameter_check.intercept_absolute_difference.max(), parameter_check.slope_absolute_difference.max()) < 1e-7,
         f"max_abs_diff={max(parameter_check.intercept_absolute_difference.max(), parameter_check.slope_absolute_difference.max()):.3e}"),
        ("metrics_match_independent_recalculation",
         max(metric_check[f"{m}_absolute_difference"].max() for m in METRICS) < 1e-7,
         f"max_abs_diff={max(metric_check[f'{m}_absolute_difference'].max() for m in METRICS):.3e}"),
        ("bootstrap_intervals_have_500_valid_replicates", stored_intervals.valid_replicates.eq(500).all(),
         str(stored_intervals.valid_replicates.value_counts().to_dict())),
        ("paired_intervals_have_500_valid_replicates", stored_differences.valid_replicates.eq(500).all(),
         str(stored_differences.valid_replicates.value_counts().to_dict())),
        ("bootstrap_interval_order_valid", (stored_intervals.ci_lower <= stored_intervals.ci_upper).all(), "lower <= upper"),
        ("paired_interval_order_valid", (stored_differences.ci_lower <= stored_differences.ci_upper).all(), "lower <= upper"),
        ("calibration_bin_counts_reconcile",
         bin_check.bin_rows.eq(bin_check.rows).all() and bin_check.bin_resistant.eq(bin_check.resistant).all(),
         f"cells={len(bin_check)}"),
        ("second_seed_primary_classification_matches",
         decision_check.evidence_classification_stored.eq(decision_check.evidence_classification_second_seed).all(),
         decision_check[["target_drug", "evidence_classification_stored", "evidence_classification_second_seed"]].to_dict("records")),
        ("published_csvs_identifier_free", not exposed, json.dumps(exposed, ensure_ascii=False)),
        ("figures_present", len(list((RESULTS / "figures").glob("*.png"))) == 3,
         str(sorted(path.name for path in (RESULTS / "figures").glob("*.png")))),
    ]
    checks_frame = pd.DataFrame(checks, columns=["check", "passed", "detail"])
    parameter_check.to_csv(QA / "independent_parameter_recalculation.csv", index=False)
    metric_check.to_csv(QA / "independent_metric_recalculation.csv", index=False)
    second_seed.to_csv(QA / "independent_second_seed_primary_bootstrap.csv", index=False)
    checks_frame.to_csv(QA / "independent_validation_checks.csv", index=False)
    summary = {
        "checks_passed": int(checks_frame.passed.sum()),
        "checks_total": len(checks_frame),
        "failed_checks": checks_frame.loc[~checks_frame.passed, "check"].tolist(),
        "maximum_parameter_absolute_difference": float(max(
            parameter_check.intercept_absolute_difference.max(), parameter_check.slope_absolute_difference.max()
        )),
        "maximum_metric_absolute_difference": float(max(
            metric_check[f"{m}_absolute_difference"].max() for m in METRICS
        )),
        "second_seed": SECOND_SEED,
        "second_seed_primary_decisions": dict(zip(second_seed.target_drug, second_seed.evidence_classification)),
    }
    with (QA / "independent_validation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["failed_checks"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
