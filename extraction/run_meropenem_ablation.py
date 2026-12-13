#!/usr/bin/env python3
"""Run preregistered meropenem feature-group ablation analyses.

Five cumulative logistic models are developed separately in all, first, and
recurrent ARMD-MGB event populations. MIMIC-IV and Local Hospital remain locked
external validations for the matching population definition.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

os.umask(0o077)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

import run_meropenem_pilot as pilot


ROOT = Path(__file__).resolve().parents[1]
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
PRIMARY_DIR = ROOT / "extraction" / "modeling" / "meropenem_v1"
OUT_DIR = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1"
PRED_DIR = OUT_DIR / "predictions"
MODEL_DIR = OUT_DIR / "models"
FIG_DIR = OUT_DIR / "figures"
QA_DIR = ROOT / "extraction" / "qa" / "meropenem_ablation_v1"

TARGET_DRUG = "meropenem"
LABEL = "outcome_r"
SEED = 20260831
BOOTSTRAP_REPLICATES = 500
SENSITIVITY_TARGET = 0.90

SOURCE_FILES = {
    "armd_mgb": MATRIX_DIR / "matrix_armd_mgb_index_14d.csv",
    "mimiciv": MATRIX_DIR / "matrix_mimiciv_index_14d.csv",
    "local_hospital": MATRIX_DIR / "matrix_local_hospital_index_14d.csv",
}
COHORTS = ["armd_mgb_oof", "mimiciv_external", "local_hospital_external"]
COHORT_SOURCE = {
    "armd_mgb_oof": "armd_mgb",
    "mimiciv_external": "mimiciv",
    "local_hospital_external": "local_hospital",
}
COHORT_LABELS = {
    "armd_mgb_oof": "ARMD-MGB OOF",
    "mimiciv_external": "MIMIC-IV external",
    "local_hospital_external": "Local external",
}
POPULATIONS = ["all_events", "first_event", "recurrent_event"]
POPULATION_LABELS = {
    "all_events": "All eligible events",
    "first_event": "First event per patient",
    "recurrent_event": "Recurrent/later events",
}

CONTEXT_FEATURES = [
    "age_group",
    "sex",
    "setting_harmonized",
    "event_sequence_all",
    "prior_pa_culture_any",
    "days_since_previous_pa",
    "days_since_previous_pa_missing",
]

ABLATION_MODELS = [
    "A_context",
    "B_plus_antibiotics",
    "C_plus_any_ast",
    "D_plus_pa_ast_aggregates",
    "E_full_core2",
]
ALL_MODELS = ["development_prevalence", "last_meropenem_ast", *ABLATION_MODELS]
MODEL_LABELS = {
    "development_prevalence": "ARMD prevalence",
    "last_meropenem_ast": "Last meropenem AST",
    "A_context": "A: context",
    "B_plus_antibiotics": "B: + antibiotics",
    "C_plus_any_ast": "C: + any-organism AST",
    "D_plus_pa_ast_aggregates": "D: + PA AST aggregates",
    "E_full_core2": "E: full Core-2",
}
PAIR_DEFINITIONS = [
    ("B_minus_A", "B_plus_antibiotics", "A_context"),
    ("C_minus_B", "C_plus_any_ast", "B_plus_antibiotics"),
    ("D_minus_C", "D_plus_pa_ast_aggregates", "C_plus_any_ast"),
    ("E_minus_D", "E_full_core2", "D_plus_pa_ast_aggregates"),
    ("E_minus_A", "E_full_core2", "A_context"),
    ("E_minus_last_ast", "E_full_core2", "last_meropenem_ast"),
]


def ensure_dirs() -> None:
    for directory in [OUT_DIR, PRED_DIR, MODEL_DIR, FIG_DIR, QA_DIR]:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory.chmod(0o700)


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    frame.to_csv(path, index=False)
    path.chmod(0o600)


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    path.chmod(0o600)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_feature_groups(feature_spec: dict) -> tuple[dict, dict]:
    frozen = feature_spec["feature_columns"]
    antibiotic = [column for column in frozen if column.startswith("abx_")]
    any_ast = [
        column
        for column in frozen
        if column.startswith("ast__prior_ast_")
        or column in {"ast__days_since_last", "ast__last_result"}
    ]
    pa_ast_aggregates = [
        column for column in frozen if column.startswith("ast__prior_pa_ast_")
    ]
    last_pa = ["ast__last_pa_result"]
    groups = {
        "context": CONTEXT_FEATURES,
        "antibiotics": antibiotic,
        "any_organism_ast": any_ast,
        "pa_ast_aggregates": pa_ast_aggregates,
        "last_pa_result": last_pa,
    }
    flat = sum(groups.values(), [])
    if len(flat) != 69 or len(set(flat)) != 69 or set(flat) != set(frozen):
        raise AssertionError(
            f"Feature partition invalid: total={len(flat)}, unique={len(set(flat))}, "
            f"missing={sorted(set(frozen)-set(flat))}, extra={sorted(set(flat)-set(frozen))}"
        )
    cumulative = {
        "A_context": list(CONTEXT_FEATURES),
        "B_plus_antibiotics": list(CONTEXT_FEATURES + antibiotic),
        "C_plus_any_ast": list(CONTEXT_FEATURES + antibiotic + any_ast),
        "D_plus_pa_ast_aggregates": list(
            CONTEXT_FEATURES + antibiotic + any_ast + pa_ast_aggregates
        ),
        "E_full_core2": list(
            CONTEXT_FEATURES + antibiotic + any_ast + pa_ast_aggregates + last_pa
        ),
    }
    expected_counts = [7, 42, 56, 68, 69]
    if [len(cumulative[name]) for name in ABLATION_MODELS] != expected_counts:
        raise AssertionError("Unexpected cumulative feature counts")
    return groups, cumulative


def load_matrices(feature_spec: dict) -> dict[str, pd.DataFrame]:
    needed = {
        "source_database",
        "analysis_event_id",
        "model_row_id",
        "patient_id",
        "patient_fold_5",
        "target_drug",
        "event_sequence_all",
        LABEL,
        *feature_spec["feature_columns"],
    }
    numeric = set(feature_spec["numeric_feature_columns"])
    matrices = {}
    for source, path in SOURCE_FILES.items():
        header = pd.read_csv(path, nrows=0).columns
        frame = pd.read_csv(
            path,
            usecols=[column for column in header if column in needed],
            low_memory=False,
        )
        frame = frame.loc[frame["target_drug"].eq(TARGET_DRUG)].copy()
        frame[LABEL] = pd.to_numeric(frame[LABEL], errors="raise").astype(int)
        frame["event_sequence_all"] = pd.to_numeric(
            frame["event_sequence_all"], errors="raise"
        ).astype(int)
        frame["patient_fold_5"] = pd.to_numeric(
            frame["patient_fold_5"], errors="raise"
        ).astype(int)
        for column in numeric.intersection(frame.columns):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        matrices[source] = frame.reset_index(drop=True)
    return matrices


def filter_population(frame: pd.DataFrame, population: str) -> pd.DataFrame:
    if population == "all_events":
        return frame.copy().reset_index(drop=True)
    if population == "first_event":
        return frame.loc[frame["event_sequence_all"].eq(1)].copy().reset_index(drop=True)
    if population == "recurrent_event":
        return frame.loc[frame["event_sequence_all"].gt(1)].copy().reset_index(drop=True)
    raise ValueError(population)


def nested_oof_predictions(
    development: pd.DataFrame, feature_spec: dict, cumulative: dict
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    output = development[
        [
            "source_database",
            "analysis_event_id",
            "model_row_id",
            "patient_id",
            "patient_fold_5",
            "event_sequence_all",
            LABEL,
        ]
    ].copy()
    for model_name in ALL_MODELS:
        output[f"pred__{model_name}"] = np.nan

    traces = []
    selected_by_outer = {}
    folds = sorted(development["patient_fold_5"].unique().tolist())
    for outer_fold in folds:
        train_mask = development["patient_fold_5"].ne(outer_fold).to_numpy()
        valid_mask = ~train_mask
        train = development.loc[train_mask]
        valid = development.loc[valid_mask]
        output.loc[valid_mask, "pred__development_prevalence"] = float(train[LABEL].mean())
        mapping = pilot.fit_last_ast_rates(train)
        output.loc[valid_mask, "pred__last_meropenem_ast"] = pilot.predict_last_ast(
            valid, mapping
        )
        inner_folds = sorted(train["patient_fold_5"].unique().tolist())
        selected_by_outer[str(outer_fold)] = {}
        for model_name in ABLATION_MODELS:
            features = cumulative[model_name]
            selected_c, trace = pilot.tune_regularization(
                train,
                feature_spec,
                features,
                inner_folds,
                model_name,
                str(outer_fold),
            )
            traces.extend(trace)
            selected_by_outer[str(outer_fold)][model_name] = selected_c
            pipeline = pilot.make_logistic_pipeline(feature_spec, features, selected_c)
            pipeline.fit(train[features], train[LABEL])
            output.loc[valid_mask, f"pred__{model_name}"] = pipeline.predict_proba(
                valid[features]
            )[:, 1]
    return output, pd.DataFrame(traces), selected_by_outer


def fit_locked_models(
    development: pd.DataFrame, feature_spec: dict, cumulative: dict
) -> tuple[dict, pd.DataFrame, dict]:
    locked = {
        "development_prevalence": float(development[LABEL].mean()),
        "last_meropenem_ast": pilot.fit_last_ast_rates(development),
    }
    traces = []
    selected = {}
    folds = sorted(development["patient_fold_5"].unique().tolist())
    for model_name in ABLATION_MODELS:
        features = cumulative[model_name]
        selected_c, trace = pilot.tune_regularization(
            development,
            feature_spec,
            features,
            folds,
            model_name,
            "final_full_armd",
        )
        traces.extend(trace)
        selected[model_name] = selected_c
        pipeline = pilot.make_logistic_pipeline(feature_spec, features, selected_c)
        pipeline.fit(development[features], development[LABEL])
        locked[model_name] = pipeline
    return locked, pd.DataFrame(traces), selected


def predict_locked(
    frame: pd.DataFrame, feature_spec: dict, cumulative: dict, locked: dict
) -> pd.DataFrame:
    output = frame[
        [
            "source_database",
            "analysis_event_id",
            "model_row_id",
            "patient_id",
            "patient_fold_5",
            "event_sequence_all",
            LABEL,
        ]
    ].copy()
    output["pred__development_prevalence"] = locked["development_prevalence"]
    output["pred__last_meropenem_ast"] = pilot.predict_last_ast(
        frame, locked["last_meropenem_ast"]
    )
    for model_name in ABLATION_MODELS:
        output[f"pred__{model_name}"] = locked[model_name].predict_proba(
            frame[cumulative[model_name]]
        )[:, 1]
    return output


def evaluate_predictions(
    population: str, prediction_sets: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    development = prediction_sets["armd_mgb_oof"]
    threshold_rows = []
    for model_name in ALL_MODELS:
        threshold = pilot.threshold_for_sensitivity(
            development[LABEL].to_numpy(int),
            development[f"pred__{model_name}"].to_numpy(float),
            SENSITIVITY_TARGET,
        )
        threshold_rows.append(
            {
                "population": population,
                "model": model_name,
                "selection_cohort": "armd_mgb_oof",
                "sensitivity_target": SENSITIVITY_TARGET,
                "threshold": threshold,
            }
        )
    thresholds = pd.DataFrame(threshold_rows)
    threshold_map = thresholds.set_index("model")["threshold"].to_dict()
    rows = []
    for cohort, frame in prediction_sets.items():
        y_true = frame[LABEL].to_numpy(int)
        for model_name in ALL_MODELS:
            row = pilot.performance_row(
                cohort,
                model_name,
                y_true,
                frame[f"pred__{model_name}"].to_numpy(float),
                frame["patient_id"].nunique(),
                threshold_map[model_name],
            )
            row["population"] = population
            rows.append(row)
    return pd.DataFrame(rows), thresholds


def bootstrap_intervals_and_differences(
    population: str,
    prediction_sets: dict[str, pd.DataFrame],
    point_metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    interval_rows = []
    difference_rows = []
    threshold_map = (
        point_metrics.loc[point_metrics["cohort"].eq("armd_mgb_oof")]
        .set_index("model")["armd_oof_threshold"]
        .to_dict()
    )
    value_models = list(dict.fromkeys([*ABLATION_MODELS, "last_meropenem_ast"]))
    metrics_for_ci = ["roc_auc", "pr_auc", "brier_score", "sensitivity", "specificity"]

    for cohort_index, cohort in enumerate(COHORTS):
        frame = prediction_sets[cohort]
        groups = {
            patient: indices.to_numpy()
            for patient, indices in frame.groupby("patient_id", sort=False).groups.items()
        }
        patients = np.asarray(list(groups), dtype=object)
        population_index = POPULATIONS.index(population)
        rng = np.random.default_rng(SEED + 1000 * population_index + 100 * cohort_index)
        interval_draws = {
            (model, metric): []
            for model in ABLATION_MODELS
            for metric in metrics_for_ci
        }
        difference_draws = {
            (pair_name, metric): []
            for pair_name, _, _ in PAIR_DEFINITIONS
            for metric in ["roc_auc", "pr_auc", "brier_score"]
        }
        for _ in range(BOOTSTRAP_REPLICATES):
            sampled_patients = rng.choice(patients, size=len(patients), replace=True)
            indices = np.concatenate([groups[patient] for patient in sampled_patients])
            sample = frame.iloc[indices]
            y_true = sample[LABEL].to_numpy(int)
            if len(np.unique(y_true)) < 2:
                continue
            values = {}
            for model_name in value_models:
                probabilities = sample[f"pred__{model_name}"].to_numpy(float)
                classified = probabilities >= threshold_map[model_name]
                tn, fp, fn, tp = confusion_matrix(
                    y_true, classified, labels=[0, 1]
                ).ravel()
                values[model_name] = {
                    "roc_auc": roc_auc_score(y_true, probabilities),
                    "pr_auc": average_precision_score(y_true, probabilities),
                    "brier_score": brier_score_loss(y_true, probabilities),
                    "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                    "specificity": tn / (tn + fp) if tn + fp else np.nan,
                }
            for model_name in ABLATION_MODELS:
                for metric in metrics_for_ci:
                    value = values[model_name][metric]
                    if np.isfinite(value):
                        interval_draws[(model_name, metric)].append(float(value))
            for pair_name, added_model, comparator in PAIR_DEFINITIONS:
                difference_draws[(pair_name, "roc_auc")].append(
                    values[added_model]["roc_auc"] - values[comparator]["roc_auc"]
                )
                difference_draws[(pair_name, "pr_auc")].append(
                    values[added_model]["pr_auc"] - values[comparator]["pr_auc"]
                )
                difference_draws[(pair_name, "brier_score")].append(
                    values[comparator]["brier_score"] - values[added_model]["brier_score"]
                )

        points = point_metrics.loc[point_metrics["cohort"].eq(cohort)].set_index("model")
        for model_name in ABLATION_MODELS:
            for metric in metrics_for_ci:
                values = np.asarray(interval_draws[(model_name, metric)], dtype=float)
                interval_rows.append(
                    {
                        "population": population,
                        "cohort": cohort,
                        "model": model_name,
                        "metric": metric,
                        "estimate": float(points.loc[model_name, metric]),
                        "ci_lower": float(np.quantile(values, 0.025)),
                        "ci_upper": float(np.quantile(values, 0.975)),
                        "valid_replicates": int(len(values)),
                        "resampling_unit": "patient",
                    }
                )
        for pair_name, added_model, comparator in PAIR_DEFINITIONS:
            point_values = {
                "roc_auc": float(points.loc[added_model, "roc_auc"] - points.loc[comparator, "roc_auc"]),
                "pr_auc": float(points.loc[added_model, "pr_auc"] - points.loc[comparator, "pr_auc"]),
                "brier_score": float(points.loc[comparator, "brier_score"] - points.loc[added_model, "brier_score"]),
            }
            for metric, estimate in point_values.items():
                values = np.asarray(difference_draws[(pair_name, metric)], dtype=float)
                difference_rows.append(
                    {
                        "population": population,
                        "cohort": cohort,
                        "pair": pair_name,
                        "added_model": added_model,
                        "comparator_model": comparator,
                        "metric": metric,
                        "difference_positive_favors_added_model": estimate,
                        "ci_lower": float(np.quantile(values, 0.025)),
                        "ci_upper": float(np.quantile(values, 0.975)),
                        "valid_replicates": int(len(values)),
                        "resampling_unit": "patient",
                    }
                )
    return pd.DataFrame(interval_rows), pd.DataFrame(difference_rows)


def extract_coefficients(population: str, locked: dict, cumulative: dict) -> pd.DataFrame:
    rows = []
    for model_name in ABLATION_MODELS:
        pipeline = locked[model_name]
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
        coefficients = pipeline.named_steps["model"].coef_[0]
        for name, coefficient in zip(names, coefficients):
            rows.append(
                {
                    "population": population,
                    "model": model_name,
                    "input_feature_count": len(cumulative[model_name]),
                    "transformed_feature": name,
                    "coefficient": float(coefficient),
                    "absolute_coefficient": float(abs(coefficient)),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["population", "model", "absolute_coefficient"], ascending=[True, True, False]
    )


def plot_auc_path(comparison: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(16, 13), sharex=True, sharey=True)
    x = np.arange(len(ABLATION_MODELS))
    short_labels = ["A\nContext", "B\n+ABX", "C\n+Any AST", "D\n+PA agg.", "E\nFull"]
    for row_index, population in enumerate(POPULATIONS):
        for col_index, cohort in enumerate(COHORTS):
            axis = axes[row_index, col_index]
            subset = (
                comparison.loc[
                    comparison["population"].eq(population)
                    & comparison["cohort"].eq(cohort)
                ]
                .set_index("model")
                .loc[ABLATION_MODELS]
            )
            y = subset["roc_auc"].to_numpy(float)
            low = y - subset["roc_auc_ci_lower"].to_numpy(float)
            high = subset["roc_auc_ci_upper"].to_numpy(float) - y
            axis.plot(x, y, color="#2F6FA3", linewidth=1.8, zorder=2)
            axis.errorbar(
                x,
                y,
                yerr=[low, high],
                fmt="o",
                markersize=6.5,
                markerfacecolor="white" if population != "all_events" else "#2F6FA3",
                markeredgecolor="#2F6FA3",
                color="#2F6FA3",
                ecolor="#7EA8C9",
                elinewidth=1.3,
                capsize=3,
                zorder=3,
            )
            axis.set_ylim(0.40, 1.00)
            axis.set_xticks(x)
            axis.set_xticklabels(short_labels, fontsize=8)
            axis.grid(axis="y", color="#E6E8EB", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
            n = int(subset["rows"].iloc[0])
            prevalence = float(subset["prevalence"].iloc[0])
            axis.text(
                0.02,
                0.97,
                f"n={n:,}; R={prevalence:.1%}",
                transform=axis.transAxes,
                va="top",
                fontsize=8,
                color="#4A4F55",
            )
            if row_index == 0:
                axis.set_title(COHORT_LABELS[cohort], fontsize=12, fontweight="bold")
            if col_index == 0:
                axis.set_ylabel(f"{POPULATION_LABELS[population]}\nROC-AUC", fontsize=10)
    fig.suptitle("Meropenem ROC-AUC across cumulative feature-group models", fontsize=16, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.95,
        "ARMD-only nested development; locked MIMIC-IV and Local validation; patient-cluster 95% CI",
        ha="center",
        fontsize=10,
        color="#4A4F55",
    )
    fig.tight_layout(rect=(0.03, 0.03, 1, 0.93))
    path = FIG_DIR / "ablation_auc_path.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def plot_adjacent_auc_differences(differences: pd.DataFrame) -> None:
    adjacent = ["B_minus_A", "C_minus_B", "D_minus_C", "E_minus_D"]
    pair_labels = {
        "B_minus_A": "B−A: antibiotics",
        "C_minus_B": "C−B: any-organism AST",
        "D_minus_C": "D−C: PA AST aggregates",
        "E_minus_D": "E−D: last PA result",
    }
    styles = {
        "all_events": ("All events", "#2F6FA3", "o", -0.18),
        "first_event": ("First event", "#D97732", "s", 0.0),
        "recurrent_event": ("Recurrent/later", "#6F757C", "^", 0.18),
    }
    plot_data = differences.loc[
        differences["metric"].eq("roc_auc") & differences["pair"].isin(adjacent)
    ].copy()
    min_value = min(0.0, float(plot_data["ci_lower"].min()))
    max_value = max(0.0, float(plot_data["ci_upper"].max()))
    padding = max(0.015, (max_value - min_value) * 0.08)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), sharex=True, sharey=True)
    base_y = np.arange(len(adjacent))[::-1]
    for axis, cohort in zip(axes, COHORTS):
        axis.axvline(0, color="#3F4348", linewidth=1.0, linestyle="--")
        for population, (label, color, marker, offset) in styles.items():
            subset = (
                plot_data.loc[
                    plot_data["cohort"].eq(cohort)
                    & plot_data["population"].eq(population)
                ]
                .set_index("pair")
                .loc[adjacent]
            )
            estimate = subset["difference_positive_favors_added_model"].to_numpy(float)
            low = estimate - subset["ci_lower"].to_numpy(float)
            high = subset["ci_upper"].to_numpy(float) - estimate
            axis.errorbar(
                estimate,
                base_y + offset,
                xerr=[low, high],
                fmt=marker,
                markersize=6,
                markerfacecolor="white",
                markeredgecolor=color,
                color=color,
                ecolor=color,
                elinewidth=1.4,
                capsize=3,
                label=label,
            )
        axis.set_xlim(min_value - padding, max_value + padding)
        axis.set_xlabel("Paired ΔROC-AUC (positive favors added group)")
        axis.set_title(COHORT_LABELS[cohort], fontsize=12, fontweight="bold")
        axis.grid(axis="x", color="#E6E8EB", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(base_y)
    axes[0].set_yticklabels([pair_labels[pair] for pair in adjacent])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Adjacent ROC-AUC increments from cumulative feature groups", fontsize=15, fontweight="bold", y=1.01)
    fig.text(
        0.5,
        0.02,
        "500 patient-cluster paired bootstrap replicates; intervals crossing zero do not show a stable incremental gain",
        ha="center",
        fontsize=9,
        color="#4A4F55",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.88))
    path = FIG_DIR / "adjacent_auc_differences.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def qa_checks(
    groups: dict,
    cumulative: dict,
    population_matrices: dict,
    predictions: dict,
    metrics: pd.DataFrame,
    intervals: pd.DataFrame,
    differences: pd.DataFrame,
    thresholds: pd.DataFrame,
) -> pd.DataFrame:
    checks = []

    def add(check: str, passed: bool, detail: str) -> None:
        checks.append({"check": check, "passed": bool(passed), "detail": detail})

    flat = sum(groups.values(), [])
    add("feature_partition_69_unique", len(flat) == 69 and len(set(flat)) == 69, str({k: len(v) for k, v in groups.items()}))
    add("cumulative_feature_counts", [len(cumulative[m]) for m in ABLATION_MODELS] == [7, 42, 56, 68, 69], str({m: len(cumulative[m]) for m in ABLATION_MODELS}))
    add("three_populations_present", set(metrics["population"]) == set(POPULATIONS), str(sorted(metrics["population"].unique())))
    add("three_cohorts_per_population", metrics.groupby("population")["cohort"].nunique().eq(3).all(), metrics.groupby("population")["cohort"].nunique().to_dict().__str__())
    add("seven_models_per_population_cohort", metrics.groupby(["population", "cohort"])["model"].nunique().eq(7).all(), "two baselines plus A-E")
    add("minimum_outcome_events", ((metrics["resistant"] >= 50) & ((metrics["rows"] - metrics["resistant"]) >= 50)).all(), f"min_R={metrics['resistant'].min()}, min_nonR={(metrics['rows']-metrics['resistant']).min()}")
    add("bootstrap_intervals_complete", intervals["valid_replicates"].eq(BOOTSTRAP_REPLICATES).all(), f"min={intervals['valid_replicates'].min()}, max={intervals['valid_replicates'].max()}")
    add("bootstrap_intervals_ordered", (intervals["ci_lower"] <= intervals["ci_upper"]).all(), "2.5th <= 97.5th")
    add("paired_bootstrap_complete", differences["valid_replicates"].eq(BOOTSTRAP_REPLICATES).all(), f"min={differences['valid_replicates'].min()}, max={differences['valid_replicates'].max()}")
    add("paired_intervals_ordered", (differences["ci_lower"] <= differences["ci_upper"]).all(), "positive favors added model")
    add("armd_thresholds_meet_target", metrics.loc[metrics["cohort"].eq("armd_mgb_oof"), "sensitivity"].ge(SENSITIVITY_TARGET - 1e-12).all(), f"min={metrics.loc[metrics['cohort'].eq('armd_mgb_oof'),'sensitivity'].min():.6f}")
    add("threshold_selection_armd_only", thresholds["selection_cohort"].eq("armd_mgb_oof").all(), "no external threshold selection")
    add("first_event_one_row_per_patient", all(len(population_matrices[("first_event", source)]) == population_matrices[("first_event", source)]["patient_id"].nunique() for source in SOURCE_FILES), "every source")
    add("recurrent_event_sequence_gt1", all(population_matrices[("recurrent_event", source)]["event_sequence_all"].gt(1).all() for source in SOURCE_FILES), "every source")
    for key, frame in predictions.items():
        population, cohort = key
        add(f"{population}_{cohort}_prediction_key_unique", frame["model_row_id"].is_unique, f"rows={len(frame)}")
        add(f"{population}_{cohort}_binary_complete_label", frame[LABEL].isin([0, 1]).all(), frame[LABEL].value_counts().to_dict().__str__())
        add(f"{population}_{cohort}_patient_one_fold", frame.groupby("patient_id")["patient_fold_5"].nunique().max() == 1, "patient grouped")
        for model_name in ALL_MODELS:
            probability = frame[f"pred__{model_name}"]
            add(f"{population}_{cohort}_{model_name}_probability_valid", probability.notna().all() and probability.between(0, 1).all(), f"min={probability.min():.6f}, max={probability.max():.6f}")
    add("figures_created", all((FIG_DIR / name).exists() for name in ["ablation_auc_path.png", "adjacent_auc_differences.png"]), "two chart-contract outputs")
    return pd.DataFrame(checks)


def main() -> None:
    ensure_dirs()
    pilot.LABEL = LABEL
    feature_spec = json.loads((MATRIX_DIR / "feature_set.json").read_text())
    groups, cumulative = build_feature_groups(feature_spec)
    matrices = load_matrices(feature_spec)

    population_matrices = {
        (population, source): filter_population(frame, population)
        for population in POPULATIONS
        for source, frame in matrices.items()
    }
    all_predictions = {}
    metric_frames = []
    interval_frames = []
    difference_frames = []
    threshold_frames = []
    trace_frames = []
    coefficient_frames = []
    selected_final = {}
    selected_outer = {}
    model_complexity = {}

    for population in POPULATIONS:
        print(f"Running {population}...", flush=True)
        development = population_matrices[(population, "armd_mgb")]
        oof, outer_trace, outer_selected = nested_oof_predictions(
            development, feature_spec, cumulative
        )
        locked, final_trace, final_selected = fit_locked_models(
            development, feature_spec, cumulative
        )
        predictions = {
            "armd_mgb_oof": oof,
            "mimiciv_external": predict_locked(
                population_matrices[(population, "mimiciv")], feature_spec, cumulative, locked
            ),
            "local_hospital_external": predict_locked(
                population_matrices[(population, "local_hospital")], feature_spec, cumulative, locked
            ),
        }
        metrics, thresholds = evaluate_predictions(population, predictions)
        intervals, differences = bootstrap_intervals_and_differences(
            population, predictions, metrics
        )

        for cohort, frame in predictions.items():
            all_predictions[(population, cohort)] = frame
            save_csv(frame, PRED_DIR / population / f"{cohort}.csv")
        population_model_dir = MODEL_DIR / population
        population_model_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        for model_name in ABLATION_MODELS:
            path = population_model_dir / f"locked_{model_name}.joblib"
            joblib.dump(locked[model_name], path)
            path.chmod(0o600)
        save_json(
            locked["last_meropenem_ast"],
            population_model_dir / "locked_last_meropenem_ast.json",
        )

        traces = pd.concat([outer_trace, final_trace], ignore_index=True)
        traces.insert(0, "population", population)
        metric_frames.append(metrics)
        interval_frames.append(intervals)
        difference_frames.append(differences)
        threshold_frames.append(thresholds)
        trace_frames.append(traces)
        coefficient_frames.append(extract_coefficients(population, locked, cumulative))
        selected_final[population] = final_selected
        selected_outer[population] = outer_selected

        model_complexity[population] = {}
        for model_name in ABLATION_MODELS:
            terms = len(locked[model_name].named_steps["preprocess"].get_feature_names_out())
            model_complexity[population][model_name] = {
                "input_features": len(cumulative[model_name]),
                "transformed_terms": terms,
                "development_rows": int(len(development)),
                "development_resistant": int(development[LABEL].sum()),
                "resistant_events_per_transformed_term_descriptive": float(development[LABEL].sum() / terms),
            }
        core_auc = metrics.loc[
            metrics["model"].eq("E_full_core2"), ["cohort", "roc_auc"]
        ]
        print(
            f"Completed {population}: "
            + ", ".join(
                f"{row.cohort} AUC={row.roc_auc:.3f}" for row in core_auc.itertuples()
            ),
            flush=True,
        )

    metrics = pd.concat(metric_frames, ignore_index=True)
    intervals = pd.concat(interval_frames, ignore_index=True)
    differences = pd.concat(difference_frames, ignore_index=True)
    thresholds = pd.concat(threshold_frames, ignore_index=True)
    traces = pd.concat(trace_frames, ignore_index=True)
    coefficients = pd.concat(coefficient_frames, ignore_index=True)

    auc_intervals = intervals.loc[
        intervals["metric"].eq("roc_auc"),
        ["population", "cohort", "model", "ci_lower", "ci_upper", "valid_replicates"],
    ].rename(columns={"ci_lower": "roc_auc_ci_lower", "ci_upper": "roc_auc_ci_upper"})
    comparison = metrics.loc[metrics["model"].isin(ABLATION_MODELS)].merge(
        auc_intervals,
        on=["population", "cohort", "model"],
        how="left",
        validate="one_to_one",
    )

    # Exact reproducibility anchor against the previously completed primary model.
    previous_metrics = pd.read_csv(PRIMARY_DIR / "performance_metrics.csv")
    anchors = []
    for cohort in COHORTS:
        for current_model, previous_model in [
            ("A_context", "core1_logistic"),
            ("E_full_core2", "core2_logistic"),
        ]:
            current = metrics.loc[
                metrics["population"].eq("all_events")
                & metrics["cohort"].eq(cohort)
                & metrics["model"].eq(current_model)
            ].iloc[0]
            previous = previous_metrics.loc[
                previous_metrics["cohort"].eq(cohort)
                & previous_metrics["model"].eq(previous_model)
            ].iloc[0]
            anchors.append(
                {
                    "cohort": cohort,
                    "current_model": current_model,
                    "previous_model": previous_model,
                    "roc_auc_abs_difference": abs(float(current["roc_auc"]) - float(previous["roc_auc"])),
                    "pr_auc_abs_difference": abs(float(current["pr_auc"]) - float(previous["pr_auc"])),
                    "brier_abs_difference": abs(float(current["brier_score"]) - float(previous["brier_score"])),
                }
            )
    anchors = pd.DataFrame(anchors)
    if anchors[["roc_auc_abs_difference", "pr_auc_abs_difference", "brier_abs_difference"]].to_numpy().max() >= 1e-12:
        raise AssertionError("All-event A/E models failed to reproduce prior Core-1/Core-2 results")

    save_csv(metrics, OUT_DIR / "ablation_performance.csv")
    save_csv(intervals, OUT_DIR / "patient_cluster_bootstrap_intervals.csv")
    save_csv(differences, OUT_DIR / "paired_incremental_differences.csv")
    save_csv(thresholds, OUT_DIR / "armd_oof_thresholds.csv")
    save_csv(traces, OUT_DIR / "hyperparameter_selection.csv")
    save_csv(coefficients, OUT_DIR / "locked_model_coefficients.csv")
    save_csv(comparison, OUT_DIR / "ablation_auc_comparison.csv")
    save_csv(anchors, OUT_DIR / "primary_model_reproduction_anchors.csv")
    save_json(
        {
            "version": "meropenem_ablation_v1",
            "groups": groups,
            "cumulative_models": cumulative,
            "group_counts": {name: len(features) for name, features in groups.items()},
            "cumulative_counts": {name: len(features) for name, features in cumulative.items()},
        },
        OUT_DIR / "feature_groups.json",
    )

    plot_auc_path(comparison)
    plot_adjacent_auc_differences(differences)

    checks = qa_checks(
        groups,
        cumulative,
        population_matrices,
        all_predictions,
        metrics,
        intervals,
        differences,
        thresholds,
    )
    save_csv(checks, QA_DIR / "validation_checks.csv")
    failed = checks.loc[~checks["passed"]]

    analysis_spec = {
        "version": "meropenem_ablation_v1",
        "frozen_plan": "output/study_design/meropenem_ablation_analysis_plan.md" if (ROOT / "output/study_design/meropenem_ablation_analysis_plan.md").is_file() else None,
        "target_drug": TARGET_DRUG,
        "outcome": "R vs S+I",
        "index_definition": "14d",
        "development_source": "armd_mgb",
        "external_validation_sources": ["mimiciv", "local_hospital"],
        "populations": POPULATIONS,
        "population_rules": {
            "all_events": "all eligible meropenem rows",
            "first_event": "event_sequence_all == 1",
            "recurrent_event": "event_sequence_all > 1",
        },
        "models": ALL_MODELS,
        "ablation_models": ABLATION_MODELS,
        "feature_groups": groups,
        "cumulative_features": cumulative,
        "pair_definitions": [
            {"pair": name, "added_model": added, "comparator_model": comparator}
            for name, added, comparator in PAIR_DEFINITIONS
        ],
        "regularization_grid": pilot.C_GRID,
        "selected_regularization_c_final": selected_final,
        "selected_regularization_c_by_outer_fold": selected_outer,
        "model_complexity": model_complexity,
        "tuning_metric": "log_loss",
        "class_weight": None,
        "resampling": None,
        "operating_threshold": "population-specific ARMD OOF threshold with sensitivity >= 0.90",
        "external_validation_rule": "matching locked population model; no refitting, feature selection, recalibration, or threshold selection",
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "unit": "patient",
            "interval": "percentile 95%",
            "note": "saved predictions are resampled; nested development is not repeated in each bootstrap",
        },
        "chart_contracts": [
            {
                "question": "How does discrimination change as cumulative feature groups are added?",
                "family": "uncertainty and benchmark",
                "variant": "3x3 ordered dot and interval",
                "palette": "single blue root; fill distinction for population rows",
                "output": "figures/ablation_auc_path.png",
            },
            {
                "question": "Which adjacent feature group adds stable ROC-AUC?",
                "family": "uncertainty and benchmark",
                "variant": "faceted horizontal paired-difference intervals",
                "palette": "blue and orange roots plus neutral; marker shapes distinguish populations",
                "output": "figures/adjacent_auc_differences.png",
            },
        ],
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
            "primary_performance_metrics.csv": file_sha256(PRIMARY_DIR / "performance_metrics.csv"),
        },
        "analysis_script_sha256": file_sha256(Path(__file__).resolve()),
    }
    save_json(analysis_spec, OUT_DIR / "analysis_spec.json")
    summary = {
        "populations": POPULATIONS,
        "ablation_models": ABLATION_MODELS,
        "source_rows": {
            population: {
                source: int(len(population_matrices[(population, source)]))
                for source in SOURCE_FILES
            }
            for population in POPULATIONS
        },
        "qa_checks_passed": int(checks["passed"].sum()),
        "qa_checks_total": int(len(checks)),
        "failed_checks": failed["check"].tolist(),
    }
    save_json(summary, QA_DIR / "run_summary.json")
    if len(failed):
        raise RuntimeError(f"Ablation analysis failed QA: {failed.to_dict('records')}")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
