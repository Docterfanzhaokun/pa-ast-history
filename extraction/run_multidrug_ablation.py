#!/usr/bin/env python3
"""Run frozen A-E feature-group ablation analyses for five additional drugs."""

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

import run_meropenem_ablation as meropenem_ablation
import run_meropenem_pilot as pilot


ROOT = Path(__file__).resolve().parents[1]
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
OUT_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
DRUG_DIR = OUT_DIR / "drugs"
FIG_DIR = OUT_DIR / "figures"
QA_DIR = ROOT / "extraction" / "qa" / "multidrug_ablation_v1"
PLAN = ROOT / "output" / "study_design" / "multidrug_ablation_replication_plan.md"
FEASIBILITY = OUT_DIR / "multidrug_feasibility_profile.csv"

TARGET_DRUGS = [
    "cefepime",
    "ceftazidime",
    "piperacillin_tazobactam",
    "ciprofloxacin",
    "tobramycin",
]
DRUG_LABELS = {
    "cefepime": "Cefepime",
    "ceftazidime": "Ceftazidime",
    "piperacillin_tazobactam": "Piperacillin/tazobactam",
    "ciprofloxacin": "Ciprofloxacin",
    "tobramycin": "Tobramycin",
}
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
LABEL = "outcome_r"
SEED = 20260831
BOOTSTRAP_REPLICATES = 500
SENSITIVITY_TARGET = 0.90

ABLATION_MODELS = [
    "A_context",
    "B_plus_antibiotics",
    "C_plus_any_ast",
    "D_plus_pa_ast_aggregates",
    "E_full_core2",
]
ALL_MODELS = ["development_prevalence", "last_target_ast", *ABLATION_MODELS]
PAIR_DEFINITIONS = [
    ("B_minus_A", "B_plus_antibiotics", "A_context"),
    ("C_minus_B", "C_plus_any_ast", "B_plus_antibiotics"),
    ("D_minus_C", "D_plus_pa_ast_aggregates", "C_plus_any_ast"),
    ("E_minus_D", "E_full_core2", "D_plus_pa_ast_aggregates"),
    ("E_minus_A", "E_full_core2", "A_context"),
    ("E_minus_last_ast", "E_full_core2", "last_target_ast"),
]


def ensure_dirs() -> None:
    for directory in [OUT_DIR, DRUG_DIR, FIG_DIR, QA_DIR]:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory.chmod(0o700)


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    frame.to_csv(path, index=False)
    path.chmod(0o600)


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    path.chmod(0o600)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_drug_matrices(target_drug: str, feature_spec: dict) -> dict[str, pd.DataFrame]:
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
        frame = frame.loc[frame["target_drug"].eq(target_drug)].copy()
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
        selected = frame
    elif population == "first_event":
        selected = frame.loc[frame["event_sequence_all"].eq(1)]
    elif population == "recurrent_event":
        selected = frame.loc[frame["event_sequence_all"].gt(1)]
    else:
        raise ValueError(population)
    return selected.copy().reset_index(drop=True)


def prediction_shell(frame: pd.DataFrame) -> pd.DataFrame:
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
    for model_name in ALL_MODELS:
        output[f"pred__{model_name}"] = np.nan
    return output


def nested_oof_predictions(
    development: pd.DataFrame, feature_spec: dict, cumulative: dict
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    output = prediction_shell(development)
    traces = []
    selected_by_outer = {}
    folds = sorted(development["patient_fold_5"].unique().tolist())
    for outer_fold in folds:
        train_mask = development["patient_fold_5"].ne(outer_fold).to_numpy()
        valid_mask = ~train_mask
        train = development.loc[train_mask]
        valid = development.loc[valid_mask]
        output.loc[valid_mask, "pred__development_prevalence"] = float(
            train[LABEL].mean()
        )
        mapping = pilot.fit_last_ast_rates(train)
        output.loc[valid_mask, "pred__last_target_ast"] = pilot.predict_last_ast(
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
        "last_target_ast": pilot.fit_last_ast_rates(development),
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
    output = prediction_shell(frame)
    output["pred__development_prevalence"] = locked["development_prevalence"]
    output["pred__last_target_ast"] = pilot.predict_last_ast(
        frame, locked["last_target_ast"]
    )
    for model_name in ABLATION_MODELS:
        output[f"pred__{model_name}"] = locked[model_name].predict_proba(
            frame[cumulative[model_name]]
        )[:, 1]
    return output


def evaluate_predictions(
    target_drug: str, population: str, prediction_sets: dict[str, pd.DataFrame]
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
                "target_drug": target_drug,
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
            row["target_drug"] = target_drug
            row["population"] = population
            rows.append(row)
    return pd.DataFrame(rows), thresholds


def bootstrap_intervals_and_differences(
    drug_index: int,
    target_drug: str,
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
    value_models = [*ABLATION_MODELS, "last_target_ast"]
    metrics_for_ci = ["roc_auc", "pr_auc", "brier_score", "sensitivity", "specificity"]
    for cohort_index, cohort in enumerate(COHORTS):
        frame = prediction_sets[cohort]
        groups = {
            patient: np.asarray(indices, dtype=int)
            for patient, indices in frame.groupby("patient_id", sort=False).indices.items()
        }
        patients = np.asarray(list(groups), dtype=object)
        population_index = POPULATIONS.index(population)
        rng = np.random.default_rng(
            SEED + 10000 * drug_index + 1000 * population_index + 100 * cohort_index
        )
        interval_draws = {
            (model, metric): []
            for model in ABLATION_MODELS
            for metric in metrics_for_ci
        }
        difference_draws = {
            (pair, metric): []
            for pair, _, _ in PAIR_DEFINITIONS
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
            for pair, added, comparator in PAIR_DEFINITIONS:
                difference_draws[(pair, "roc_auc")].append(
                    values[added]["roc_auc"] - values[comparator]["roc_auc"]
                )
                difference_draws[(pair, "pr_auc")].append(
                    values[added]["pr_auc"] - values[comparator]["pr_auc"]
                )
                difference_draws[(pair, "brier_score")].append(
                    values[comparator]["brier_score"] - values[added]["brier_score"]
                )
        points = point_metrics.loc[point_metrics["cohort"].eq(cohort)].set_index("model")
        for model_name in ABLATION_MODELS:
            for metric in metrics_for_ci:
                draws = np.asarray(interval_draws[(model_name, metric)], dtype=float)
                interval_rows.append(
                    {
                        "target_drug": target_drug,
                        "population": population,
                        "cohort": cohort,
                        "model": model_name,
                        "metric": metric,
                        "estimate": float(points.loc[model_name, metric]),
                        "ci_lower": float(np.quantile(draws, 0.025)),
                        "ci_upper": float(np.quantile(draws, 0.975)),
                        "valid_replicates": int(len(draws)),
                        "resampling_unit": "patient",
                    }
                )
        for pair, added, comparator in PAIR_DEFINITIONS:
            point_values = {
                "roc_auc": float(points.loc[added, "roc_auc"] - points.loc[comparator, "roc_auc"]),
                "pr_auc": float(points.loc[added, "pr_auc"] - points.loc[comparator, "pr_auc"]),
                "brier_score": float(points.loc[comparator, "brier_score"] - points.loc[added, "brier_score"]),
            }
            for metric, estimate in point_values.items():
                draws = np.asarray(difference_draws[(pair, metric)], dtype=float)
                difference_rows.append(
                    {
                        "target_drug": target_drug,
                        "population": population,
                        "cohort": cohort,
                        "pair": pair,
                        "added_model": added,
                        "comparator_model": comparator,
                        "metric": metric,
                        "difference_positive_favors_added_model": estimate,
                        "ci_lower": float(np.quantile(draws, 0.025)),
                        "ci_upper": float(np.quantile(draws, 0.975)),
                        "valid_replicates": int(len(draws)),
                        "resampling_unit": "patient",
                    }
                )
    return pd.DataFrame(interval_rows), pd.DataFrame(difference_rows)


def extract_coefficients(
    target_drug: str, population: str, locked: dict, cumulative: dict
) -> pd.DataFrame:
    rows = []
    for model_name in ABLATION_MODELS:
        pipeline = locked[model_name]
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
        coefficients = pipeline.named_steps["model"].coef_[0]
        for name, coefficient in zip(names, coefficients):
            rows.append(
                {
                    "target_drug": target_drug,
                    "population": population,
                    "model": model_name,
                    "input_feature_count": len(cumulative[model_name]),
                    "transformed_feature": name,
                    "coefficient": float(coefficient),
                    "absolute_coefficient": float(abs(coefficient)),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["target_drug", "population", "model", "absolute_coefficient"],
        ascending=[True, True, True, False],
    )


def plot_full_model_auc(performance: pd.DataFrame, intervals: pd.DataFrame) -> None:
    interval_view = intervals.loc[
        intervals["model"].eq("E_full_core2") & intervals["metric"].eq("roc_auc"),
        ["target_drug", "population", "cohort", "ci_lower", "ci_upper"],
    ]
    plot_data = performance.loc[
        performance["model"].eq("E_full_core2")
    ].merge(interval_view, on=["target_drug", "population", "cohort"], validate="one_to_one")
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 13), sharex=True, sharey=True)
    y = np.arange(len(TARGET_DRUGS))[::-1]
    for row_index, population in enumerate(POPULATIONS):
        for column_index, cohort in enumerate(COHORTS):
            axis = axes[row_index, column_index]
            subset = (
                plot_data.loc[
                    plot_data["population"].eq(population)
                    & plot_data["cohort"].eq(cohort)
                ]
                .set_index("target_drug")
                .loc[TARGET_DRUGS]
            )
            estimate = subset["roc_auc"].to_numpy(float)
            axis.errorbar(
                estimate,
                y,
                xerr=[
                    estimate - subset["ci_lower"].to_numpy(float),
                    subset["ci_upper"].to_numpy(float) - estimate,
                ],
                fmt="o",
                markersize=6,
                markerfacecolor="white",
                markeredgecolor="#2F6FA3",
                color="#2F6FA3",
                ecolor="#2F6FA3",
                capsize=3,
                linewidth=1.4,
            )
            axis.axvline(0.5, color="#4A4F55", linestyle="--", linewidth=1.0)
            axis.set_xlim(0.45, 1.0)
            axis.grid(axis="x", color="#E6E8EB", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
            if row_index == 0:
                axis.set_title(COHORT_LABELS[cohort], fontsize=11, fontweight="bold")
            if column_index == 0:
                axis.set_ylabel(f"{POPULATION_LABELS[population]}\nTarget drug", fontsize=10)
            if row_index == 2:
                axis.set_xlabel("ROC-AUC with patient-cluster 95% CI")
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels([DRUG_LABELS[drug] for drug in TARGET_DRUGS])
    fig.suptitle("Full Core-2 discrimination across five target drugs", fontsize=15, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.956,
        "ARMD-only nested development; locked MIMIC-IV and Local validation; denominators in feasibility profile",
        ha="center",
        fontsize=9,
        color="#4A4F55",
    )
    fig.tight_layout(rect=(0.03, 0.03, 1, 0.94))
    path = FIG_DIR / "cross_drug_full_model_auc.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def plot_adjacent_differences(differences: pd.DataFrame) -> None:
    adjacent = ["B_minus_A", "C_minus_B", "D_minus_C", "E_minus_D"]
    pair_labels = {
        "B_minus_A": "B−A: antibiotic history",
        "C_minus_B": "C−B: any-organism target-drug AST",
        "D_minus_C": "D−C: PA target-drug AST aggregates",
        "E_minus_D": "E−D: last PA target-drug result",
    }
    styles = {
        "armd_mgb_oof": ("ARMD-MGB OOF", "#2F6FA3", "o", 0.20),
        "mimiciv_external": ("MIMIC-IV external", "#D97732", "s", 0.0),
        "local_hospital_external": ("Local external", "#6F757C", "^", -0.20),
    }
    plot_data = differences.loc[
        differences["metric"].eq("roc_auc") & differences["pair"].isin(adjacent)
    ].copy()
    minimum = min(0.0, float(plot_data["ci_lower"].min()))
    maximum = max(0.0, float(plot_data["ci_upper"].max()))
    padding = max(0.015, (maximum - minimum) * 0.06)
    fig, axes = plt.subplots(4, 3, figsize=(17, 15.5), sharex=True, sharey=True)
    base_y = np.arange(len(TARGET_DRUGS))[::-1]
    for row_index, pair in enumerate(adjacent):
        for column_index, population in enumerate(POPULATIONS):
            axis = axes[row_index, column_index]
            axis.axvline(0, color="#3F4348", linewidth=1.0, linestyle="--")
            for cohort, (label, color, marker, offset) in styles.items():
                subset = (
                    plot_data.loc[
                        plot_data["pair"].eq(pair)
                        & plot_data["population"].eq(population)
                        & plot_data["cohort"].eq(cohort)
                    ]
                    .set_index("target_drug")
                    .loc[TARGET_DRUGS]
                )
                estimate = subset["difference_positive_favors_added_model"].to_numpy(float)
                axis.errorbar(
                    estimate,
                    base_y + offset,
                    xerr=[
                        estimate - subset["ci_lower"].to_numpy(float),
                        subset["ci_upper"].to_numpy(float) - estimate,
                    ],
                    fmt=marker,
                    markersize=5.5,
                    markerfacecolor="white",
                    markeredgecolor=color,
                    color=color,
                    ecolor=color,
                    capsize=2.5,
                    linewidth=1.2,
                    label=label,
                )
            axis.set_xlim(minimum - padding, maximum + padding)
            axis.grid(axis="x", color="#E6E8EB", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
            if row_index == 0:
                axis.set_title(POPULATION_LABELS[population], fontsize=11, fontweight="bold")
            if column_index == 0:
                axis.set_ylabel(f"{pair_labels[pair]}\nTarget drug", fontsize=9)
            if row_index == len(adjacent) - 1:
                axis.set_xlabel("Paired ΔROC-AUC (positive favors added group)")
    axes[0, 0].set_yticks(base_y)
    axes[0, 0].set_yticklabels([DRUG_LABELS[drug] for drug in TARGET_DRUGS])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Adjacent feature-group ROC-AUC increments across five target drugs", fontsize=15, fontweight="bold", y=0.99)
    fig.text(
        0.5,
        0.015,
        "500 patient-cluster paired bootstrap replicates per drug, population, and cohort",
        ha="center",
        fontsize=9,
        color="#4A4F55",
    )
    fig.tight_layout(rect=(0.025, 0.04, 1, 0.93))
    path = FIG_DIR / "cross_drug_adjacent_auc_differences.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def build_qa_checks(
    groups: dict,
    cumulative: dict,
    feasibility: pd.DataFrame,
    population_matrices: dict,
    predictions: dict,
    performance: pd.DataFrame,
    intervals: pd.DataFrame,
    differences: pd.DataFrame,
    thresholds: pd.DataFrame,
    selected_final: dict,
) -> pd.DataFrame:
    checks = []

    def add(check: str, passed: bool, detail: str) -> None:
        checks.append({"check": check, "passed": bool(passed), "detail": detail})

    flat = sum(groups.values(), [])
    add("feature_partition_69_unique", len(flat) == 69 and len(set(flat)) == 69, str({key: len(value) for key, value in groups.items()}))
    add("cumulative_feature_counts", [len(cumulative[model]) for model in ABLATION_MODELS] == [7, 42, 56, 68, 69], str({model: len(cumulative[model]) for model in ABLATION_MODELS}))
    add("five_drugs_present", set(performance["target_drug"]) == set(TARGET_DRUGS), str(sorted(performance["target_drug"].unique())))
    add("all_45_cells_met_frozen_threshold", feasibility["meets_frozen_threshold"].all(), f"passed={int(feasibility['meets_frozen_threshold'].sum())}/45")
    add("performance_shape", len(performance) == 5 * 3 * 3 * 7, f"rows={len(performance)}")
    add("interval_shape", len(intervals) == 5 * 3 * 3 * 5 * 5, f"rows={len(intervals)}")
    add("difference_shape", len(differences) == 5 * 3 * 3 * 6 * 3, f"rows={len(differences)}")
    add("threshold_shape", len(thresholds) == 5 * 3 * 7, f"rows={len(thresholds)}")
    add("bootstrap_complete", intervals["valid_replicates"].eq(BOOTSTRAP_REPLICATES).all() and differences["valid_replicates"].eq(BOOTSTRAP_REPLICATES).all(), f"interval_min={intervals['valid_replicates'].min()}, difference_min={differences['valid_replicates'].min()}")
    add("intervals_ordered", (intervals["ci_lower"] <= intervals["ci_upper"]).all() and (differences["ci_lower"] <= differences["ci_upper"]).all(), "all percentile intervals ordered")
    add("armd_thresholds_only", thresholds["selection_cohort"].eq("armd_mgb_oof").all(), "no external threshold selection")
    add("armd_sensitivity_target_met", performance.loc[performance["cohort"].eq("armd_mgb_oof"), "sensitivity"].ge(SENSITIVITY_TARGET - 1e-12).all(), f"min={performance.loc[performance['cohort'].eq('armd_mgb_oof'),'sensitivity'].min():.6f}")
    selected_values = [value for drug in selected_final.values() for population in drug.values() for value in population.values()]
    add("selected_c_from_frozen_grid", all(value in pilot.C_GRID for value in selected_values), str(sorted(set(selected_values))))
    for drug in TARGET_DRUGS:
        for population in POPULATIONS:
            for source in SOURCE_FILES:
                matrix = population_matrices[(drug, population, source)]
                expected = feasibility.loc[
                    feasibility["target_drug"].eq(drug)
                    & feasibility["population"].eq(population)
                    & feasibility["source"].eq(source)
                ].iloc[0]
                add(
                    f"{drug}_{population}_{source}_profile_reconciles",
                    len(matrix) == expected["rows"] and int(matrix[LABEL].sum()) == expected["resistant"],
                    f"rows={len(matrix)}, R={int(matrix[LABEL].sum())}",
                )
                if population == "first_event":
                    add(
                        f"{drug}_{source}_first_event_one_row_per_patient",
                        len(matrix) == matrix["patient_id"].nunique(),
                        f"rows={len(matrix)}, patients={matrix['patient_id'].nunique()}",
                    )
            for cohort in COHORTS:
                frame = predictions[(drug, population, cohort)]
                add(f"{drug}_{population}_{cohort}_prediction_key_unique", frame["model_row_id"].is_unique, f"rows={len(frame)}")
                add(f"{drug}_{population}_{cohort}_patient_one_fold", frame.groupby("patient_id")["patient_fold_5"].nunique().max() == 1, "patient grouped")
                for model_name in ALL_MODELS:
                    probability = frame[f"pred__{model_name}"]
                    add(
                        f"{drug}_{population}_{cohort}_{model_name}_probability_valid",
                        probability.notna().all() and probability.between(0, 1).all(),
                        f"min={probability.min():.6f}, max={probability.max():.6f}",
                    )
    add("figures_created", all((FIG_DIR / name).exists() for name in ["multidrug_feasibility_matrix.png", "cross_drug_full_model_auc.png", "cross_drug_adjacent_auc_differences.png"]), "three frozen chart outputs")
    return pd.DataFrame(checks)


def main() -> None:
    ensure_dirs()
    pilot.LABEL = LABEL
    feature_spec = json.loads((MATRIX_DIR / "feature_set.json").read_text())
    groups, cumulative = meropenem_ablation.build_feature_groups(feature_spec)
    feasibility = pd.read_csv(FEASIBILITY)
    if not feasibility["meets_frozen_threshold"].all():
        raise RuntimeError("At least one frozen feasibility cell failed; reroute before modeling")

    population_matrices = {}
    all_predictions = {}
    performance_frames = []
    interval_frames = []
    difference_frames = []
    threshold_frames = []
    trace_frames = []
    coefficient_frames = []
    selected_final = {}
    selected_outer = {}
    model_complexity = {}

    for drug_index, target_drug in enumerate(TARGET_DRUGS):
        print(f"=== Running {target_drug} ===", flush=True)
        matrices = load_drug_matrices(target_drug, feature_spec)
        for population in POPULATIONS:
            for source, frame in matrices.items():
                population_matrices[(target_drug, population, source)] = filter_population(
                    frame, population
                )
        selected_final[target_drug] = {}
        selected_outer[target_drug] = {}
        model_complexity[target_drug] = {}
        drug_performance = []
        drug_intervals = []
        drug_differences = []
        drug_thresholds = []
        drug_traces = []
        drug_coefficients = []
        for population in POPULATIONS:
            print(f"Running {target_drug} / {population}...", flush=True)
            development = population_matrices[(target_drug, population, "armd_mgb")]
            oof, outer_trace, outer_selected = nested_oof_predictions(
                development, feature_spec, cumulative
            )
            locked, final_trace, final_selected = fit_locked_models(
                development, feature_spec, cumulative
            )
            prediction_sets = {
                "armd_mgb_oof": oof,
                "mimiciv_external": predict_locked(
                    population_matrices[(target_drug, population, "mimiciv")],
                    feature_spec,
                    cumulative,
                    locked,
                ),
                "local_hospital_external": predict_locked(
                    population_matrices[(target_drug, population, "local_hospital")],
                    feature_spec,
                    cumulative,
                    locked,
                ),
            }
            performance, thresholds = evaluate_predictions(
                target_drug, population, prediction_sets
            )
            intervals, differences = bootstrap_intervals_and_differences(
                drug_index,
                target_drug,
                population,
                prediction_sets,
                performance,
            )
            drug_output = DRUG_DIR / target_drug
            for cohort, frame in prediction_sets.items():
                all_predictions[(target_drug, population, cohort)] = frame
                save_csv(frame, drug_output / "predictions" / population / f"{cohort}.csv")
            model_output = drug_output / "models" / population
            for model_name in ABLATION_MODELS:
                model_output.mkdir(parents=True, exist_ok=True, mode=0o700)
                path = model_output / f"locked_{model_name}.joblib"
                joblib.dump(locked[model_name], path)
                path.chmod(0o600)
            save_json(locked["last_target_ast"], model_output / "locked_last_target_ast.json")

            trace = pd.concat([outer_trace, final_trace], ignore_index=True)
            trace.insert(0, "population", population)
            trace.insert(0, "target_drug", target_drug)
            coefficients = extract_coefficients(
                target_drug, population, locked, cumulative
            )
            drug_performance.append(performance)
            drug_intervals.append(intervals)
            drug_differences.append(differences)
            drug_thresholds.append(thresholds)
            drug_traces.append(trace)
            drug_coefficients.append(coefficients)
            selected_final[target_drug][population] = final_selected
            selected_outer[target_drug][population] = outer_selected
            model_complexity[target_drug][population] = {}
            for model_name in ABLATION_MODELS:
                terms = len(locked[model_name].named_steps["preprocess"].get_feature_names_out())
                model_complexity[target_drug][population][model_name] = {
                    "input_features": len(cumulative[model_name]),
                    "transformed_terms": terms,
                    "development_rows": int(len(development)),
                    "development_resistant": int(development[LABEL].sum()),
                    "resistant_events_per_transformed_term_descriptive": float(development[LABEL].sum() / terms),
                }
            e_auc = performance.loc[
                performance["model"].eq("E_full_core2"), ["cohort", "roc_auc"]
            ]
            print(
                "Completed "
                + target_drug
                + " / "
                + population
                + ": "
                + ", ".join(
                    f"{row.cohort} AUC={row.roc_auc:.3f}" for row in e_auc.itertuples()
                ),
                flush=True,
            )

        drug_performance_frame = pd.concat(drug_performance, ignore_index=True)
        drug_interval_frame = pd.concat(drug_intervals, ignore_index=True)
        drug_difference_frame = pd.concat(drug_differences, ignore_index=True)
        drug_threshold_frame = pd.concat(drug_thresholds, ignore_index=True)
        drug_trace_frame = pd.concat(drug_traces, ignore_index=True)
        drug_coefficient_frame = pd.concat(drug_coefficients, ignore_index=True)
        drug_output = DRUG_DIR / target_drug
        save_csv(drug_performance_frame, drug_output / "ablation_performance.csv")
        save_csv(drug_interval_frame, drug_output / "patient_cluster_bootstrap_intervals.csv")
        save_csv(drug_difference_frame, drug_output / "paired_incremental_differences.csv")
        save_csv(drug_threshold_frame, drug_output / "armd_oof_thresholds.csv")
        save_csv(drug_trace_frame, drug_output / "hyperparameter_selection.csv")
        save_csv(drug_coefficient_frame, drug_output / "locked_model_coefficients.csv")
        performance_frames.append(drug_performance_frame)
        interval_frames.append(drug_interval_frame)
        difference_frames.append(drug_difference_frame)
        threshold_frames.append(drug_threshold_frame)
        trace_frames.append(drug_trace_frame)
        coefficient_frames.append(drug_coefficient_frame)

    performance = pd.concat(performance_frames, ignore_index=True)
    intervals = pd.concat(interval_frames, ignore_index=True)
    differences = pd.concat(difference_frames, ignore_index=True)
    thresholds = pd.concat(threshold_frames, ignore_index=True)
    traces = pd.concat(trace_frames, ignore_index=True)
    coefficients = pd.concat(coefficient_frames, ignore_index=True)
    save_csv(performance, OUT_DIR / "cross_drug_ablation_performance.csv")
    save_csv(intervals, OUT_DIR / "cross_drug_patient_cluster_bootstrap_intervals.csv")
    save_csv(differences, OUT_DIR / "cross_drug_paired_incremental_differences.csv")
    save_csv(thresholds, OUT_DIR / "cross_drug_armd_oof_thresholds.csv")
    save_csv(traces, OUT_DIR / "cross_drug_hyperparameter_selection.csv")
    save_csv(coefficients, OUT_DIR / "cross_drug_locked_model_coefficients.csv")

    plot_full_model_auc(performance, intervals)
    plot_adjacent_differences(differences)
    checks = build_qa_checks(
        groups,
        cumulative,
        feasibility,
        population_matrices,
        all_predictions,
        performance,
        intervals,
        differences,
        thresholds,
        selected_final,
    )
    save_csv(checks, QA_DIR / "multidrug_validation_checks.csv")
    failed = checks.loc[~checks["passed"]]
    analysis_spec = {
        "version": "multidrug_ablation_v1",
        "frozen_plan": str(PLAN.relative_to(ROOT)) if PLAN.is_file() else None,
        "target_drugs": TARGET_DRUGS,
        "outcome": "drug-specific R vs S+I",
        "index_definition": "14d",
        "development_source": "armd_mgb",
        "external_validation_sources": ["mimiciv", "local_hospital"],
        "populations": POPULATIONS,
        "population_rules": {
            "all_events": "all eligible target-drug rows",
            "first_event": "event_sequence_all == 1",
            "recurrent_event": "event_sequence_all > 1",
        },
        "models": ALL_MODELS,
        "ablation_models": ABLATION_MODELS,
        "feature_groups": groups,
        "cumulative_features": cumulative,
        "pair_definitions": [
            {"pair": pair, "added_model": added, "comparator_model": comparator}
            for pair, added, comparator in PAIR_DEFINITIONS
        ],
        "regularization_grid": pilot.C_GRID,
        "selected_regularization_c_final": selected_final,
        "selected_regularization_c_by_outer_fold": selected_outer,
        "model_complexity": model_complexity,
        "tuning_metric": "log_loss",
        "class_weight": None,
        "resampling": None,
        "operating_threshold": "drug- and population-specific ARMD OOF threshold with sensitivity >= 0.90",
        "external_validation_rule": "matching locked drug/population model; no refitting, feature selection, recalibration, or threshold selection",
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "unit": "patient",
            "interval": "percentile 95%",
            "note": "saved predictions are resampled; nested development is not repeated in each bootstrap",
        },
        "chart_contracts": [
            {
                "question": "Do frozen sample-size criteria support five-drug replication?",
                "family": "matrix and cohort",
                "variant": "three-panel annotated heatmap",
                "output": "figures/multidrug_feasibility_matrix.png",
            },
            {
                "question": "How does full-model discrimination vary by drug, population, and cohort?",
                "family": "uncertainty and benchmark",
                "variant": "3x3 horizontal dot and interval",
                "output": "figures/cross_drug_full_model_auc.png",
            },
            {
                "question": "Which adjacent feature groups add reproducible discrimination across drugs?",
                "family": "uncertainty and benchmark",
                "variant": "4x3 paired-difference dot and interval",
                "output": "figures/cross_drug_adjacent_auc_differences.png",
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
            "multidrug_feasibility_profile.csv": file_sha256(FEASIBILITY),
            **({"frozen_plan": file_sha256(PLAN)} if PLAN.is_file() else {}),
        },
        "analysis_script_sha256": file_sha256(Path(__file__).resolve()),
    }
    save_json(analysis_spec, OUT_DIR / "analysis_spec.json")
    summary = {
        "target_drugs": TARGET_DRUGS,
        "populations": POPULATIONS,
        "source_rows": {
            drug: {
                population: {
                    source: int(len(population_matrices[(drug, population, source)]))
                    for source in SOURCE_FILES
                }
                for population in POPULATIONS
            }
            for drug in TARGET_DRUGS
        },
        "qa_checks_passed": int(checks["passed"].sum()),
        "qa_checks_total": int(len(checks)),
        "failed_checks": failed["check"].tolist(),
    }
    save_json(summary, QA_DIR / "multidrug_run_summary.json")
    if len(failed):
        raise RuntimeError(f"Multidrug ablation failed QA: {failed.to_dict('records')}")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
