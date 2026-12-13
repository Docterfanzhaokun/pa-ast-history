#!/usr/bin/env python3
"""Run the preregistered meropenem pilot on the three common Core-2 matrices.

The script treats ARMD-MGB as the only development source. Hyperparameter
selection, preprocessing, and the 90% sensitivity operating threshold use
ARMD-MGB only. MIMIC-IV and Local Hospital are evaluated once as locked,
unmodified external validation cohorts.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import platform
from pathlib import Path
from typing import Iterable

os.umask(0o077)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
OUT_DIR = ROOT / "extraction" / "modeling" / "meropenem_v1"
FIG_DIR = OUT_DIR / "figures"
QA_DIR = ROOT / "extraction" / "qa" / "meropenem_v1"
TARGET_DRUG = "meropenem"
LABEL = "outcome_r"
SEED = 20260831
C_GRID = [0.01, 0.1, 1.0, 10.0]
BOOTSTRAP_REPLICATES = 500
SENSITIVITY_TARGET = 0.90

SOURCE_FILES = {
    "armd_mgb": MATRIX_DIR / "matrix_armd_mgb_index_14d.csv",
    "mimiciv": MATRIX_DIR / "matrix_mimiciv_index_14d.csv",
    "local_hospital": MATRIX_DIR / "matrix_local_hospital_index_14d.csv",
}

MODEL_ORDER = [
    "development_prevalence",
    "last_meropenem_ast",
    "core1_logistic",
    "core2_logistic",
]
MODEL_LABELS = {
    "development_prevalence": "ARMD prevalence",
    "last_meropenem_ast": "Last meropenem AST",
    "core1_logistic": "Core-1 logistic",
    "core2_logistic": "Core-2 logistic",
}
COHORT_LABELS = {
    "armd_mgb_oof": "ARMD-MGB OOF",
    "mimiciv_external": "MIMIC-IV external",
    "local_hospital_external": "Local external",
}

CORE1_FEATURES = [
    "age_group",
    "sex",
    "setting_harmonized",
    "event_sequence_all",
    "prior_pa_culture_any",
    "days_since_previous_pa",
    "days_since_previous_pa_missing",
]


def ensure_dirs() -> None:
    for directory in [OUT_DIR, FIG_DIR, QA_DIR]:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory.chmod(0o700)


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)
    path.chmod(0o600)


def save_json(payload: dict, path: Path) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    path.chmod(0o600)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_feature_spec() -> dict:
    return json.loads((MATRIX_DIR / "feature_set.json").read_text())


def load_meropenem_matrices(feature_spec: dict) -> dict[str, pd.DataFrame]:
    needed = {
        "source_database",
        "analysis_event_id",
        "model_row_id",
        "patient_id",
        "patient_fold_5",
        "target_drug",
        LABEL,
        *feature_spec["feature_columns"],
    }
    matrices: dict[str, pd.DataFrame] = {}
    numeric = set(feature_spec["numeric_feature_columns"])
    for source, path in SOURCE_FILES.items():
        header = pd.read_csv(path, nrows=0).columns
        usecols = [column for column in header if column in needed]
        frame = pd.read_csv(path, usecols=usecols, low_memory=False)
        frame = frame.loc[frame["target_drug"].eq(TARGET_DRUG)].copy()
        frame[LABEL] = pd.to_numeric(frame[LABEL], errors="raise").astype(int)
        for column in numeric.intersection(frame.columns):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["patient_fold_5"] = pd.to_numeric(
            frame["patient_fold_5"], errors="raise"
        ).astype(int)
        matrices[source] = frame.reset_index(drop=True)
    return matrices


def feature_types(feature_spec: dict, features: list[str]) -> tuple[list[str], list[str]]:
    categorical = [
        column for column in features if column in feature_spec["categorical_feature_columns"]
    ]
    numeric = [column for column in features if column not in categorical]
    return categorical, numeric


def make_logistic_pipeline(
    feature_spec: dict, features: list[str], regularization_c: float
) -> Pipeline:
    categorical, numeric = feature_types(feature_spec, features)
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )
    numeric_pipe = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median", add_indicator=True, keep_empty_features=True
                ),
            ),
            ("scale", StandardScaler()),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipe, categorical),
            ("numeric", numeric_pipe, numeric),
        ],
        remainder="drop",
        sparse_threshold=0.3,
        verbose_feature_names_out=True,
    )
    model = LogisticRegression(
        l1_ratio=0.0,
        C=regularization_c,
        solver="lbfgs",
        max_iter=5000,
        tol=1e-7,
        random_state=SEED,
    )
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def tune_regularization(
    frame: pd.DataFrame,
    feature_spec: dict,
    features: list[str],
    validation_folds: Iterable[int],
    model_name: str,
    outer_fold: str,
) -> tuple[float, list[dict]]:
    trace: list[dict] = []
    folds = sorted(int(fold) for fold in validation_folds)
    for regularization_c in C_GRID:
        inner_predictions = np.full(len(frame), np.nan, dtype=float)
        for validation_fold in folds:
            train_mask = frame["patient_fold_5"].ne(validation_fold).to_numpy()
            valid_mask = ~train_mask
            if not valid_mask.any():
                continue
            pipeline = make_logistic_pipeline(
                feature_spec, features, regularization_c
            )
            pipeline.fit(frame.loc[train_mask, features], frame.loc[train_mask, LABEL])
            inner_predictions[valid_mask] = pipeline.predict_proba(
                frame.loc[valid_mask, features]
            )[:, 1]
        evaluated = np.isfinite(inner_predictions)
        score = log_loss(frame.loc[evaluated, LABEL], inner_predictions[evaluated])
        trace.append(
            {
                "model": model_name,
                "outer_fold": outer_fold,
                "regularization_c": regularization_c,
                "inner_rows": int(evaluated.sum()),
                "inner_log_loss": float(score),
            }
        )
    best = min(trace, key=lambda row: (row["inner_log_loss"], row["regularization_c"]))
    return float(best["regularization_c"]), trace


def fit_last_ast_rates(frame: pd.DataFrame) -> dict:
    categories = frame["ast__last_result"].fillna("none").astype(str)
    table = frame.assign(_category=categories).groupby("_category")[LABEL].agg(["sum", "count"])
    rates = {
        str(category): float((row["sum"] + 1.0) / (row["count"] + 2.0))
        for category, row in table.iterrows()
    }
    fallback = float((frame[LABEL].sum() + 1.0) / (len(frame) + 2.0))
    return {"category_probabilities": rates, "fallback_probability": fallback}


def predict_last_ast(frame: pd.DataFrame, mapping: dict) -> np.ndarray:
    categories = frame["ast__last_result"].fillna("none").astype(str)
    fallback = mapping["fallback_probability"]
    return categories.map(mapping["category_probabilities"]).fillna(fallback).to_numpy(float)


def nested_oof_predictions(
    development: pd.DataFrame, feature_spec: dict
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    output = development[
        [
            "source_database",
            "analysis_event_id",
            "model_row_id",
            "patient_id",
            "patient_fold_5",
            LABEL,
        ]
    ].copy()
    for model_name in MODEL_ORDER:
        output[f"pred__{model_name}"] = np.nan

    traces: list[dict] = []
    selected_by_outer: dict[str, dict[str, float]] = {}
    all_folds = sorted(development["patient_fold_5"].unique().tolist())

    for outer_fold in all_folds:
        train_mask = development["patient_fold_5"].ne(outer_fold).to_numpy()
        valid_mask = ~train_mask
        train = development.loc[train_mask].copy()
        valid = development.loc[valid_mask].copy()

        prevalence = float(train[LABEL].mean())
        output.loc[valid_mask, "pred__development_prevalence"] = prevalence

        last_ast_mapping = fit_last_ast_rates(train)
        output.loc[valid_mask, "pred__last_meropenem_ast"] = predict_last_ast(
            valid, last_ast_mapping
        )

        inner_folds = sorted(train["patient_fold_5"].unique().tolist())
        selected_by_outer[str(outer_fold)] = {}
        for model_name, features in [
            ("core1_logistic", CORE1_FEATURES),
            ("core2_logistic", feature_spec["feature_columns"]),
        ]:
            selected_c, model_trace = tune_regularization(
                train,
                feature_spec,
                features,
                inner_folds,
                model_name,
                str(outer_fold),
            )
            traces.extend(model_trace)
            selected_by_outer[str(outer_fold)][model_name] = selected_c
            pipeline = make_logistic_pipeline(feature_spec, features, selected_c)
            pipeline.fit(train[features], train[LABEL])
            output.loc[valid_mask, f"pred__{model_name}"] = pipeline.predict_proba(
                valid[features]
            )[:, 1]

    return output, pd.DataFrame(traces), selected_by_outer


def fit_locked_models(
    development: pd.DataFrame, feature_spec: dict
) -> tuple[dict, pd.DataFrame, dict]:
    traces: list[dict] = []
    locked: dict[str, object] = {}
    selected: dict[str, float] = {}
    all_folds = sorted(development["patient_fold_5"].unique().tolist())

    locked["development_prevalence"] = float(development[LABEL].mean())
    locked["last_meropenem_ast"] = fit_last_ast_rates(development)

    for model_name, features in [
        ("core1_logistic", CORE1_FEATURES),
        ("core2_logistic", feature_spec["feature_columns"]),
    ]:
        selected_c, model_trace = tune_regularization(
            development,
            feature_spec,
            features,
            all_folds,
            model_name,
            "final_full_armd",
        )
        traces.extend(model_trace)
        selected[model_name] = selected_c
        pipeline = make_logistic_pipeline(feature_spec, features, selected_c)
        pipeline.fit(development[features], development[LABEL])
        locked[model_name] = pipeline

    return locked, pd.DataFrame(traces), selected


def predict_locked(
    frame: pd.DataFrame, locked: dict, feature_spec: dict
) -> pd.DataFrame:
    output = frame[
        [
            "source_database",
            "analysis_event_id",
            "model_row_id",
            "patient_id",
            "patient_fold_5",
            LABEL,
        ]
    ].copy()
    output["pred__development_prevalence"] = locked["development_prevalence"]
    output["pred__last_meropenem_ast"] = predict_last_ast(
        frame, locked["last_meropenem_ast"]
    )
    output["pred__core1_logistic"] = locked["core1_logistic"].predict_proba(
        frame[CORE1_FEATURES]
    )[:, 1]
    output["pred__core2_logistic"] = locked["core2_logistic"].predict_proba(
        frame[feature_spec["feature_columns"]]
    )[:, 1]
    return output


def safe_logit(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(probabilities / (1 - probabilities))


def calibration_parameters(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    z = safe_logit(probabilities)
    if np.std(z) < 1e-10:
        return float("nan"), float("nan")

    def objective(parameters: np.ndarray) -> float:
        linear = parameters[0] + parameters[1] * z
        return float(np.sum(np.logaddexp(0.0, linear) - y_true * linear))

    result = minimize(objective, x0=np.array([0.0, 1.0]), method="BFGS")
    if not result.success and not np.isfinite(result.fun):
        return float("nan"), float("nan")
    return float(result.x[0]), float(result.x[1])


def threshold_for_sensitivity(
    y_true: np.ndarray, probabilities: np.ndarray, target: float
) -> float:
    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        y_true, probabilities
    )
    eligible = np.where((true_positive_rate >= target) & np.isfinite(thresholds))[0]
    if len(eligible) == 0:
        return float(np.min(probabilities))
    best = eligible[np.argmin(false_positive_rate[eligible])]
    return float(thresholds[best])


def performance_row(
    cohort: str,
    model_name: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    patient_count: int,
    threshold: float,
) -> dict:
    calibration_intercept, calibration_slope = calibration_parameters(
        y_true, probabilities
    )
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    prevalence = float(np.mean(y_true))
    brier = float(brier_score_loss(y_true, probabilities))
    null_brier = prevalence * (1 - prevalence)
    return {
        "cohort": cohort,
        "model": model_name,
        "rows": int(len(y_true)),
        "patients": int(patient_count),
        "resistant": int(np.sum(y_true)),
        "prevalence": prevalence,
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier_score": brier,
        "scaled_brier": float(1 - brier / null_brier) if null_brier > 0 else float("nan"),
        "calibration_intercept": calibration_intercept,
        "calibration_slope": calibration_slope,
        "armd_oof_threshold": float(threshold),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "ppv": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "npv": float(tn / (tn + fn)) if tn + fn else float("nan"),
    }


def evaluate_predictions(
    prediction_sets: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    development = prediction_sets["armd_mgb_oof"]
    thresholds = []
    for model_name in MODEL_ORDER:
        threshold = threshold_for_sensitivity(
            development[LABEL].to_numpy(int),
            development[f"pred__{model_name}"].to_numpy(float),
            SENSITIVITY_TARGET,
        )
        thresholds.append(
            {
                "model": model_name,
                "selection_cohort": "armd_mgb_oof",
                "sensitivity_target": SENSITIVITY_TARGET,
                "threshold": threshold,
            }
        )
    threshold_frame = pd.DataFrame(thresholds)
    threshold_map = threshold_frame.set_index("model")["threshold"].to_dict()

    metrics = []
    for cohort, frame in prediction_sets.items():
        y_true = frame[LABEL].to_numpy(int)
        patients = frame["patient_id"].nunique()
        for model_name in MODEL_ORDER:
            metrics.append(
                performance_row(
                    cohort,
                    model_name,
                    y_true,
                    frame[f"pred__{model_name}"].to_numpy(float),
                    patients,
                    threshold_map[model_name],
                )
            )
    return pd.DataFrame(metrics), threshold_frame


def bootstrap_intervals(
    prediction_sets: dict[str, pd.DataFrame], point_metrics: pd.DataFrame
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    bootstrap_rows: list[dict] = []
    metrics_to_bootstrap = ["roc_auc", "pr_auc", "brier_score", "sensitivity", "specificity"]
    threshold_map = (
        point_metrics.loc[point_metrics["cohort"].eq("armd_mgb_oof")]
        .set_index("model")["armd_oof_threshold"]
        .to_dict()
    )

    for cohort, frame in prediction_sets.items():
        patient_groups = {
            patient: indices.to_numpy()
            for patient, indices in frame.groupby("patient_id", sort=False).groups.items()
        }
        patients = np.array(list(patient_groups), dtype=object)
        draws: dict[tuple[str, str], list[float]] = {
            (model, metric): [] for model in MODEL_ORDER for metric in metrics_to_bootstrap
        }
        for _ in range(BOOTSTRAP_REPLICATES):
            sampled_patients = rng.choice(patients, size=len(patients), replace=True)
            sampled_indices = np.concatenate(
                [patient_groups[patient] for patient in sampled_patients]
            )
            sample = frame.iloc[sampled_indices]
            y_true = sample[LABEL].to_numpy(int)
            if len(np.unique(y_true)) < 2:
                continue
            for model_name in MODEL_ORDER:
                probabilities = sample[f"pred__{model_name}"].to_numpy(float)
                threshold = threshold_map[model_name]
                classifications = probabilities >= threshold
                tn, fp, fn, tp = confusion_matrix(
                    y_true, classifications, labels=[0, 1]
                ).ravel()
                values = {
                    "roc_auc": roc_auc_score(y_true, probabilities),
                    "pr_auc": average_precision_score(y_true, probabilities),
                    "brier_score": brier_score_loss(y_true, probabilities),
                    "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                    "specificity": tn / (tn + fp) if tn + fp else np.nan,
                }
                for metric, value in values.items():
                    if np.isfinite(value):
                        draws[(model_name, metric)].append(float(value))

        for model_name in MODEL_ORDER:
            point = point_metrics.loc[
                point_metrics["cohort"].eq(cohort)
                & point_metrics["model"].eq(model_name)
            ].iloc[0]
            for metric in metrics_to_bootstrap:
                values = np.asarray(draws[(model_name, metric)], dtype=float)
                bootstrap_rows.append(
                    {
                        "cohort": cohort,
                        "model": model_name,
                        "metric": metric,
                        "estimate": float(point[metric]),
                        "ci_lower": float(np.quantile(values, 0.025)),
                        "ci_upper": float(np.quantile(values, 0.975)),
                        "valid_replicates": int(len(values)),
                        "resampling_unit": "patient",
                    }
                )
    return pd.DataFrame(bootstrap_rows)


def paired_model_differences(
    prediction_sets: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Patient-cluster bootstrap differences versus the locked Core-2 model.

    Positive differences always favor Core-2: Core-2 minus comparator for
    ROC/PR AUC, and comparator minus Core-2 for Brier score.
    """
    rng = np.random.default_rng(SEED + 1)
    rows: list[dict] = []
    comparators = [name for name in MODEL_ORDER if name != "core2_logistic"]
    for cohort, frame in prediction_sets.items():
        patient_groups = {
            patient: indices.to_numpy()
            for patient, indices in frame.groupby("patient_id", sort=False).groups.items()
        }
        patients = np.array(list(patient_groups), dtype=object)
        draws = {
            (comparator, metric): []
            for comparator in comparators
            for metric in ["roc_auc", "pr_auc", "brier_score"]
        }
        for _ in range(BOOTSTRAP_REPLICATES):
            sampled_patients = rng.choice(patients, size=len(patients), replace=True)
            sampled_indices = np.concatenate(
                [patient_groups[patient] for patient in sampled_patients]
            )
            sample = frame.iloc[sampled_indices]
            y_true = sample[LABEL].to_numpy(int)
            if len(np.unique(y_true)) < 2:
                continue
            core2 = sample["pred__core2_logistic"].to_numpy(float)
            core2_values = {
                "roc_auc": roc_auc_score(y_true, core2),
                "pr_auc": average_precision_score(y_true, core2),
                "brier_score": brier_score_loss(y_true, core2),
            }
            for comparator in comparators:
                comparator_probability = sample[f"pred__{comparator}"].to_numpy(float)
                comparator_values = {
                    "roc_auc": roc_auc_score(y_true, comparator_probability),
                    "pr_auc": average_precision_score(y_true, comparator_probability),
                    "brier_score": brier_score_loss(y_true, comparator_probability),
                }
                draws[(comparator, "roc_auc")].append(
                    core2_values["roc_auc"] - comparator_values["roc_auc"]
                )
                draws[(comparator, "pr_auc")].append(
                    core2_values["pr_auc"] - comparator_values["pr_auc"]
                )
                draws[(comparator, "brier_score")].append(
                    comparator_values["brier_score"] - core2_values["brier_score"]
                )

        point_metrics = {}
        y_true = frame[LABEL].to_numpy(int)
        core2 = frame["pred__core2_logistic"].to_numpy(float)
        core2_values = {
            "roc_auc": roc_auc_score(y_true, core2),
            "pr_auc": average_precision_score(y_true, core2),
            "brier_score": brier_score_loss(y_true, core2),
        }
        for comparator in comparators:
            comparator_probability = frame[f"pred__{comparator}"].to_numpy(float)
            comparator_values = {
                "roc_auc": roc_auc_score(y_true, comparator_probability),
                "pr_auc": average_precision_score(y_true, comparator_probability),
                "brier_score": brier_score_loss(y_true, comparator_probability),
            }
            point_metrics[(comparator, "roc_auc")] = core2_values["roc_auc"] - comparator_values["roc_auc"]
            point_metrics[(comparator, "pr_auc")] = core2_values["pr_auc"] - comparator_values["pr_auc"]
            point_metrics[(comparator, "brier_score")] = comparator_values["brier_score"] - core2_values["brier_score"]

        for comparator in comparators:
            for metric in ["roc_auc", "pr_auc", "brier_score"]:
                values = np.asarray(draws[(comparator, metric)], dtype=float)
                rows.append(
                    {
                        "cohort": cohort,
                        "reference_model": "core2_logistic",
                        "comparator_model": comparator,
                        "metric": metric,
                        "difference_positive_favors_core2": float(point_metrics[(comparator, metric)]),
                        "ci_lower": float(np.quantile(values, 0.025)),
                        "ci_upper": float(np.quantile(values, 0.975)),
                        "valid_replicates": int(len(values)),
                        "resampling_unit": "patient",
                    }
                )
    return pd.DataFrame(rows)


def calibration_bins(prediction_sets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict] = []
    for cohort, frame in prediction_sets.items():
        for model_name in MODEL_ORDER:
            probabilities = frame[f"pred__{model_name}"].to_numpy(float)
            y_true = frame[LABEL].to_numpy(int)
            try:
                bins = pd.qcut(probabilities, q=10, labels=False, duplicates="drop")
            except ValueError:
                bins = pd.Series(np.zeros(len(frame), dtype=int))
            temp = pd.DataFrame(
                {"bin": np.asarray(bins), "predicted": probabilities, "observed": y_true}
            )
            for bin_number, group in temp.groupby("bin", dropna=False):
                rows.append(
                    {
                        "cohort": cohort,
                        "model": model_name,
                        "bin": int(bin_number) if pd.notna(bin_number) else 0,
                        "rows": int(len(group)),
                        "mean_predicted": float(group["predicted"].mean()),
                        "observed_resistance": float(group["observed"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def curve_data(prediction_sets: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    roc_rows: list[dict] = []
    pr_rows: list[dict] = []
    for cohort, frame in prediction_sets.items():
        y_true = frame[LABEL].to_numpy(int)
        for model_name in MODEL_ORDER:
            probabilities = frame[f"pred__{model_name}"].to_numpy(float)
            fpr, tpr, thresholds = roc_curve(y_true, probabilities)
            for i, (x_value, y_value) in enumerate(zip(fpr, tpr)):
                roc_rows.append(
                    {
                        "cohort": cohort,
                        "model": model_name,
                        "point": i,
                        "false_positive_rate": float(x_value),
                        "true_positive_rate": float(y_value),
                        "threshold": float(thresholds[i]) if np.isfinite(thresholds[i]) else np.nan,
                    }
                )
            precision, recall, thresholds_pr = precision_recall_curve(y_true, probabilities)
            for i, (x_value, y_value) in enumerate(zip(recall, precision)):
                pr_rows.append(
                    {
                        "cohort": cohort,
                        "model": model_name,
                        "point": i,
                        "recall": float(x_value),
                        "precision": float(y_value),
                        "threshold": (
                            float(thresholds_pr[i]) if i < len(thresholds_pr) else np.nan
                        ),
                    }
                )
    return pd.DataFrame(roc_rows), pd.DataFrame(pr_rows)


def extract_coefficients(locked: dict) -> pd.DataFrame:
    rows: list[dict] = []
    for model_name in ["core1_logistic", "core2_logistic"]:
        pipeline: Pipeline = locked[model_name]
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
        coefficients = pipeline.named_steps["model"].coef_[0]
        for feature, coefficient in zip(names, coefficients):
            rows.append(
                {
                    "model": model_name,
                    "transformed_feature": str(feature),
                    "coefficient": float(coefficient),
                    "absolute_coefficient": float(abs(coefficient)),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["model", "absolute_coefficient"], ascending=[True, False]
    )


def plot_performance(metrics: pd.DataFrame, intervals: pd.DataFrame) -> None:
    merged = metrics.merge(
        intervals,
        on=["cohort", "model"],
        suffixes=("", "_bootstrap"),
    )
    palette = {
        "armd_mgb_oof": "#174A7E",
        "mimiciv_external": "#4C78A8",
        "local_hospital_external": "#9ECAE1",
    }
    markers = {"armd_mgb_oof": "o", "mimiciv_external": "s", "local_hospital_external": "^"}
    offsets = {"armd_mgb_oof": -0.18, "mimiciv_external": 0.0, "local_hospital_external": 0.18}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for axis, metric, title in zip(
        axes, ["roc_auc", "pr_auc"], ["ROC-AUC", "PR-AUC"]
    ):
        subset = merged.loc[merged["metric"].eq(metric)]
        for cohort in COHORT_LABELS:
            cohort_rows = subset.loc[subset["cohort"].eq(cohort)].set_index("model").loc[MODEL_ORDER]
            y = np.arange(len(MODEL_ORDER)) + offsets[cohort]
            values = cohort_rows["estimate"].to_numpy()
            lower = values - cohort_rows["ci_lower"].to_numpy()
            upper = cohort_rows["ci_upper"].to_numpy() - values
            axis.errorbar(
                values,
                y,
                xerr=np.vstack([lower, upper]),
                fmt=markers[cohort],
                color=palette[cohort],
                ecolor=palette[cohort],
                capsize=2.5,
                linewidth=1.4,
                markersize=5.5,
                label=COHORT_LABELS[cohort],
            )
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Estimate (patient-cluster 95% CI)")
        axis.grid(axis="x", color="#D9DEE5", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(0.15 if metric == "pr_auc" else 0.45, 1.0)
    axes[0].set_yticks(np.arange(len(MODEL_ORDER)))
    axes[0].set_yticklabels([MODEL_LABELS[name] for name in MODEL_ORDER])
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("Meropenem resistance model discrimination", x=0.08, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.08, 0.925, "14-day respiratory P. aeruginosa index cultures; R vs S+I", color="#4B5563")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    path = FIG_DIR / "discrimination_with_patient_cluster_ci.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def plot_calibration(bins: pd.DataFrame) -> None:
    colors = {
        "development_prevalence": "#A7B5C4",
        "last_meropenem_ast": "#75A6D1",
        "core1_logistic": "#326C9B",
        "core2_logistic": "#174A7E",
    }
    styles = {
        "development_prevalence": ":",
        "last_meropenem_ast": "--",
        "core1_logistic": "-.",
        "core2_logistic": "-",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharex=True, sharey=True)
    for axis, cohort in zip(axes, COHORT_LABELS):
        axis.plot([0, 1], [0, 1], color="#30343B", linewidth=1.0, linestyle="--", label="Ideal")
        cohort_bins = bins.loc[bins["cohort"].eq(cohort)]
        for model_name in MODEL_ORDER:
            model_bins = cohort_bins.loc[cohort_bins["model"].eq(model_name)].sort_values("mean_predicted")
            axis.plot(
                model_bins["mean_predicted"],
                model_bins["observed_resistance"],
                marker="o",
                markersize=3.5,
                linewidth=1.5,
                linestyle=styles[model_name],
                color=colors[model_name],
                label=MODEL_LABELS[model_name],
            )
        axis.set_title(COHORT_LABELS[cohort], loc="left", fontweight="bold")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("Mean predicted probability")
        axis.grid(color="#E2E6EA", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Observed resistance proportion")
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Meropenem resistance calibration", x=0.06, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.06, 0.915, "Quantile bins; external cohorts shown without recalibration", color="#4B5563")
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    path = FIG_DIR / "calibration_curves.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def plot_roc_pr(roc_data: pd.DataFrame, pr_data: pd.DataFrame, metrics: pd.DataFrame) -> None:
    colors = {
        "development_prevalence": "#A7B5C4",
        "last_meropenem_ast": "#75A6D1",
        "core1_logistic": "#326C9B",
        "core2_logistic": "#174A7E",
    }
    styles = {"development_prevalence": ":", "last_meropenem_ast": "--", "core1_logistic": "-.", "core2_logistic": "-"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), sharex="row", sharey="row")
    for column, cohort in enumerate(COHORT_LABELS):
        roc_axis = axes[0, column]
        pr_axis = axes[1, column]
        roc_axis.plot([0, 1], [0, 1], color="#30343B", linestyle="--", linewidth=1)
        prevalence = metrics.loc[metrics["cohort"].eq(cohort), "prevalence"].iloc[0]
        pr_axis.axhline(prevalence, color="#30343B", linestyle="--", linewidth=1)
        for model_name in MODEL_ORDER:
            roc_subset = roc_data.loc[
                roc_data["cohort"].eq(cohort) & roc_data["model"].eq(model_name)
            ]
            pr_subset = pr_data.loc[
                pr_data["cohort"].eq(cohort) & pr_data["model"].eq(model_name)
            ]
            roc_value = metrics.loc[
                metrics["cohort"].eq(cohort) & metrics["model"].eq(model_name), "roc_auc"
            ].iloc[0]
            pr_value = metrics.loc[
                metrics["cohort"].eq(cohort) & metrics["model"].eq(model_name), "pr_auc"
            ].iloc[0]
            roc_axis.plot(
                roc_subset["false_positive_rate"], roc_subset["true_positive_rate"],
                color=colors[model_name], linestyle=styles[model_name], linewidth=1.5,
                label=f"{MODEL_LABELS[model_name]} ({roc_value:.3f})",
            )
            pr_axis.plot(
                pr_subset["recall"], pr_subset["precision"],
                color=colors[model_name], linestyle=styles[model_name], linewidth=1.5,
                label=f"{MODEL_LABELS[model_name]} ({pr_value:.3f})",
            )
        roc_axis.set_title(COHORT_LABELS[cohort], loc="left", fontweight="bold")
        roc_axis.set_xlabel("False-positive rate")
        roc_axis.set_ylabel("True-positive rate" if column == 0 else "")
        pr_axis.set_xlabel("Recall")
        pr_axis.set_ylabel("Precision" if column == 0 else "")
        for axis in [roc_axis, pr_axis]:
            axis.set_xlim(0, 1)
            axis.set_ylim(0, 1)
            axis.grid(color="#E2E6EA", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
        if column == 2:
            roc_axis.legend(frameon=False, fontsize=7, loc="lower right")
            pr_axis.legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Meropenem resistance ROC and precision-recall curves", x=0.06, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.06, 0.945, "Numbers in legends are area under the corresponding curve", color="#4B5563")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    path = FIG_DIR / "roc_pr_curves.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def qa_checks(
    matrices: dict[str, pd.DataFrame],
    predictions: dict[str, pd.DataFrame],
    feature_spec: dict,
    selected_final: dict,
) -> pd.DataFrame:
    checks: list[dict] = []

    def add(check: str, passed: bool, detail: str) -> None:
        checks.append({"check": check, "passed": bool(passed), "detail": detail})

    expected_roles = {
        "armd_mgb": "armd_mgb_oof",
        "mimiciv": "mimiciv_external",
        "local_hospital": "local_hospital_external",
    }
    for source, cohort in expected_roles.items():
        frame = matrices[source]
        pred = predictions[cohort]
        add(f"{source}_meropenem_only", frame["target_drug"].eq(TARGET_DRUG).all(), f"rows={len(frame)}")
        add(f"{source}_key_unique", not frame.duplicated(["analysis_event_id", "target_drug"]).any(), "event-drug key")
        add(f"{source}_binary_complete_label", frame[LABEL].isin([0, 1]).all(), f"missing={frame[LABEL].isna().sum()}")
        add(f"{source}_prediction_rows_match", len(frame) == len(pred), f"matrix={len(frame)}, predictions={len(pred)}")
        add(f"{source}_patients_one_fold", frame.groupby("patient_id")["patient_fold_5"].nunique().max() == 1, "patient-level fold")
        for model_name in MODEL_ORDER:
            probabilities = pred[f"pred__{model_name}"]
            add(
                f"{source}_{model_name}_probabilities_valid",
                probabilities.notna().all() and probabilities.between(0, 1).all(),
                f"min={probabilities.min():.6f}, max={probabilities.max():.6f}",
            )

    forbidden = {
        "source_database", "patient_id", "analysis_event_id", "model_row_id",
        "target_drug", "target_ast_worst_observed", LABEL, "culture_time_t0",
        "specimen_subtype", "setting_group", "patient_fold_5",
    }
    primary_features = feature_spec["feature_columns"]
    add("core2_feature_count_frozen", len(primary_features) == 69, f"features={len(primary_features)}")
    add("no_forbidden_core2_features", not (set(primary_features) & forbidden), str(sorted(set(primary_features) & forbidden)))
    add("core1_is_subset_of_core2", set(CORE1_FEATURES).issubset(primary_features), str(CORE1_FEATURES))
    add("final_c_from_prespecified_grid", all(value in C_GRID for value in selected_final.values()), str(selected_final))
    add("external_sources_not_pooled", len(predictions) == 3, str(sorted(predictions)))
    return pd.DataFrame(checks)


def write_readme() -> None:
    content = """# Meropenem pilot model v1

This directory contains a model-development pilot for meropenem resistance (R vs S+I) in 14-day adult respiratory Pseudomonas aeruginosa index cultures.

- Development: ARMD-MGB only, using nested patient-grouped cross-validation.
- External validation: locked evaluation in MIMIC-IV and Local Hospital without refitting, feature reselection, recalibration, or threshold reselection.
- Comparators: ARMD prevalence, last meropenem AST category, Core-1 L2 logistic regression, and the frozen 69-feature Core-2 L2 logistic regression.
- Tuning: C in {0.01, 0.1, 1, 10}, selected by patient-grouped inner-fold log loss.
- Preprocessing: training-fold-only categorical imputation/one-hot encoding and numeric median imputation/scaling.
- Probability policy: no class weights or over/undersampling, to preserve probability calibration.
- Operating point: threshold chosen from ARMD out-of-fold predictions for at least 90% sensitivity, then applied unchanged externally.
- Uncertainty: 500-replicate patient-cluster bootstrap percentile intervals.

This is a methodological pilot, not a deployable prescribing system. It conditions on the culture eventually identifying P. aeruginosa and does not replace AST.
"""
    path = OUT_DIR / "README.md"
    path.write_text(content)
    path.chmod(0o600)


def main() -> None:
    ensure_dirs()
    feature_spec = load_feature_spec()
    matrices = load_meropenem_matrices(feature_spec)
    development = matrices["armd_mgb"]

    oof, outer_trace, selected_outer = nested_oof_predictions(development, feature_spec)
    locked, final_trace, selected_final = fit_locked_models(development, feature_spec)
    hyperparameter_trace = pd.concat([outer_trace, final_trace], ignore_index=True)

    predictions = {
        "armd_mgb_oof": oof,
        "mimiciv_external": predict_locked(matrices["mimiciv"], locked, feature_spec),
        "local_hospital_external": predict_locked(matrices["local_hospital"], locked, feature_spec),
    }
    metrics, thresholds = evaluate_predictions(predictions)
    intervals = bootstrap_intervals(predictions, metrics)
    paired_differences = paired_model_differences(predictions)
    calibration = calibration_bins(predictions)
    roc_data, pr_data = curve_data(predictions)
    coefficients = extract_coefficients(locked)

    interval_wide = intervals.pivot_table(
        index=["cohort", "model"],
        columns="metric",
        values=["ci_lower", "ci_upper"],
        aggfunc="first",
    )
    interval_wide.columns = [
        f"{metric}__{bound}" for bound, metric in interval_wide.columns
    ]
    interval_wide = interval_wide.reset_index()
    merged_metrics = metrics.merge(
        interval_wide,
        on=["cohort", "model"],
        how="left",
    )

    output_files = {
        "armd_mgb_oof": "predictions_armd_mgb_oof.csv",
        "mimiciv_external": "predictions_mimiciv_external.csv",
        "local_hospital_external": "predictions_local_hospital_external.csv",
    }
    for cohort, frame in predictions.items():
        save_csv(frame, OUT_DIR / output_files[cohort])
    save_csv(metrics, OUT_DIR / "performance_metrics.csv")
    save_csv(merged_metrics, OUT_DIR / "performance_metrics_with_ci.csv")
    save_csv(intervals, OUT_DIR / "patient_cluster_bootstrap_intervals.csv")
    save_csv(paired_differences, OUT_DIR / "paired_model_differences.csv")
    save_csv(thresholds, OUT_DIR / "armd_oof_thresholds.csv")
    save_csv(calibration, OUT_DIR / "calibration_bins.csv")
    save_csv(roc_data, OUT_DIR / "roc_curve_points.csv")
    save_csv(pr_data, OUT_DIR / "pr_curve_points.csv")
    save_csv(hyperparameter_trace, OUT_DIR / "hyperparameter_selection.csv")
    save_csv(coefficients, OUT_DIR / "locked_model_coefficients.csv")

    for model_name in ["core1_logistic", "core2_logistic"]:
        path = OUT_DIR / f"locked_{model_name}.joblib"
        joblib.dump(locked[model_name], path)
        path.chmod(0o600)
    save_json(locked["last_meropenem_ast"], OUT_DIR / "locked_last_meropenem_ast.json")

    plot_performance(metrics, intervals)
    plot_calibration(calibration)
    plot_roc_pr(roc_data, pr_data, metrics)

    checks = qa_checks(matrices, predictions, feature_spec, selected_final)
    save_csv(checks, QA_DIR / "validation_checks.csv")
    failed = checks.loc[~checks["passed"]]

    complexity = {}
    for model_name in ["core1_logistic", "core2_logistic"]:
        pipeline: Pipeline = locked[model_name]
        transformed_terms = len(pipeline.named_steps["preprocess"].get_feature_names_out())
        complexity[model_name] = {
            "input_features": len(CORE1_FEATURES if model_name == "core1_logistic" else feature_spec["feature_columns"]),
            "transformed_terms": transformed_terms,
            "development_resistant_events": int(development[LABEL].sum()),
            "resistant_events_per_transformed_term_descriptive": float(development[LABEL].sum() / transformed_terms),
        }

    model_spec = {
        "version": "meropenem_v1",
        "target_drug": TARGET_DRUG,
        "population": "adult respiratory P. aeruginosa 14-day index cultures",
        "outcome": "R vs S+I",
        "development_source": "armd_mgb",
        "external_validation_sources": ["mimiciv", "local_hospital"],
        "models": MODEL_ORDER,
        "core1_features": CORE1_FEATURES,
        "core2_features": feature_spec["feature_columns"],
        "regularization_grid": C_GRID,
        "selected_regularization_c_final": selected_final,
        "selected_regularization_c_by_outer_fold": selected_outer,
        "tuning_metric": "log_loss",
        "outer_validation": "five patient-grouped folds supplied by common Core-2 matrix",
        "inner_validation": "remaining patient folds within each outer training set",
        "class_weight": None,
        "resampling": None,
        "operating_threshold": f"ARMD OOF threshold with sensitivity >= {SENSITIVITY_TARGET:.2f}",
        "external_validation_rule": "no refitting, feature selection, recalibration, or threshold selection",
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "unit": "patient",
            "interval": "percentile 95%",
            "seed": SEED,
        },
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
        "input_sha256": {
            "feature_set.json": file_sha256(MATRIX_DIR / "feature_set.json"),
            **{path.name: file_sha256(path) for path in SOURCE_FILES.values()},
        },
        "modeling_script_sha256": file_sha256(Path(__file__).resolve()),
        "model_complexity": complexity,
        "chart_contracts": [
            {
                "question": "How do discrimination estimates compare by model and cohort?",
                "family": "uncertainty and benchmark",
                "variant": "faceted dot and interval",
                "palette": "single blue root with marker shapes by cohort",
                "output": "figures/discrimination_with_patient_cluster_ci.png",
            },
            {
                "question": "Do predicted probabilities agree with observed resistance externally?",
                "family": "uncertainty and benchmark",
                "variant": "faceted calibration curves",
                "palette": "single blue root with line-style distinctions",
                "output": "figures/calibration_curves.png",
            },
        ],
    }
    save_json(model_spec, OUT_DIR / "model_spec.json")

    summary = {
        "target_drug": TARGET_DRUG,
        "source_rows": {source: int(len(frame)) for source, frame in matrices.items()},
        "source_patients": {source: int(frame["patient_id"].nunique()) for source, frame in matrices.items()},
        "source_resistant": {source: int(frame[LABEL].sum()) for source, frame in matrices.items()},
        "selected_regularization_c_final": selected_final,
        "qa_checks_passed": int(checks["passed"].sum()),
        "qa_checks_total": int(len(checks)),
        "failed_checks": failed["check"].tolist(),
    }
    save_json(summary, QA_DIR / "run_summary.json")
    write_readme()

    if len(failed):
        raise RuntimeError(f"Meropenem pilot failed QA: {failed.to_dict('records')}")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
