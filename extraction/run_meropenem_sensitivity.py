#!/usr/bin/env python3
"""Run preregistered meropenem sensitivity and decision-curve analyses.

ARMD-MGB remains the only development source. Every retrained scenario uses
patient-grouped nested validation in ARMD-MGB and a single locked application
to MIMIC-IV and Local Hospital. The primary 14-day predictions are reused for
decision-curve analysis and for the reliable-identity validation subset.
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import run_meropenem_pilot as pilot


ROOT = Path(__file__).resolve().parents[1]
MATRIX_14D = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
MATRIX_30D = ROOT / "extraction" / "model_matrix" / "core2_common_30d_v1"
PRIMARY_DIR = ROOT / "extraction" / "modeling" / "meropenem_v1"
OUT_DIR = ROOT / "extraction" / "modeling" / "meropenem_sensitivity_v1"
PRED_DIR = OUT_DIR / "predictions"
MODEL_DIR = OUT_DIR / "models"
FIG_DIR = OUT_DIR / "figures"
QA_DIR = ROOT / "extraction" / "qa" / "meropenem_sensitivity_v1"

TARGET_DRUG = "meropenem"
BOOTSTRAP_REPLICATES = 500
SEED = 20260831
MODEL_ORDER = pilot.MODEL_ORDER
COHORT_ORDER = ["armd_mgb_oof", "mimiciv_external", "local_hospital_external"]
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

SCENARIOS = [
    {
        "scenario": "nonsusceptible_14d",
        "matrix_dir": MATRIX_14D,
        "index_window": "14d",
        "label": "outcome_nonsusceptible",
        "outcome_definition": "R+I vs S",
        "filter_rule": "all_valid_meropenem",
        "fit_policy": "retrain_armd_nested_then_locked_external",
    },
    {
        "scenario": "rs_only_14d",
        "matrix_dir": MATRIX_14D,
        "index_window": "14d",
        "label": "outcome_rs_complete",
        "outcome_definition": "R vs S; I excluded",
        "filter_rule": "exclude_current_I",
        "fit_policy": "retrain_armd_nested_then_locked_external",
    },
    {
        "scenario": "exclude_multi_phenotype_14d",
        "matrix_dir": MATRIX_14D,
        "index_window": "14d",
        "label": "outcome_r",
        "outcome_definition": "R vs S+I; multi-phenotype event-drug rows excluded",
        "filter_rule": "exclude_multi_phenotype",
        "fit_policy": "retrain_armd_nested_then_locked_external",
    },
    {
        "scenario": "first_event_only_14d",
        "matrix_dir": MATRIX_14D,
        "index_window": "14d",
        "label": "outcome_r",
        "outcome_definition": "R vs S+I; first P. aeruginosa respiratory event only",
        "filter_rule": "event_sequence_all_equals_1",
        "fit_policy": "retrain_armd_nested_then_locked_external",
    },
    {
        "scenario": "index_30d",
        "matrix_dir": MATRIX_30D,
        "index_window": "30d",
        "label": "outcome_r",
        "outcome_definition": "R vs S+I; 30-day index",
        "filter_rule": "all_valid_meropenem",
        "fit_policy": "retrain_armd_nested_then_locked_external",
    },
]

SCENARIO_ORDER = [
    "primary_14d",
    "nonsusceptible_14d",
    "rs_only_14d",
    "exclude_multi_phenotype_14d",
    "first_event_only_14d",
    "reliable_identity_14d",
    "index_30d",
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


def source_files(matrix_dir: Path, index_window: str) -> dict[str, Path]:
    return {
        source: matrix_dir / f"matrix_{source}_index_{index_window}.csv"
        for source in ["armd_mgb", "mimiciv", "local_hospital"]
    }


def load_feature_spec(matrix_dir: Path) -> dict:
    return json.loads((matrix_dir / "feature_set.json").read_text())


def apply_filter(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule == "all_valid_meropenem":
        return frame
    if rule == "exclude_current_I":
        return frame.loc[frame["outcome_rs_complete"].notna()].copy()
    if rule == "exclude_multi_phenotype":
        return frame.loc[
            pd.to_numeric(frame["target_multi_phenotype_flag"], errors="coerce").eq(0)
        ].copy()
    if rule == "event_sequence_all_equals_1":
        return frame.loc[
            pd.to_numeric(frame["event_sequence_all"], errors="coerce").eq(1)
        ].copy()
    if rule == "history_identity_reliable_equals_1":
        return frame.loc[
            pd.to_numeric(frame["history_identity_reliable_flag"], errors="coerce").eq(1)
        ].copy()
    raise ValueError(f"Unknown filter rule: {rule}")


def load_matrices(scenario: dict, feature_spec: dict) -> dict[str, pd.DataFrame]:
    label = scenario["label"]
    needed = {
        "source_database",
        "analysis_event_id",
        "model_row_id",
        "patient_id",
        "patient_fold_5",
        "target_drug",
        "outcome_r",
        "outcome_nonsusceptible",
        "outcome_rs_complete",
        "target_multi_phenotype_flag",
        "event_sequence_all",
        "history_identity_reliable_flag",
        *feature_spec["feature_columns"],
    }
    numeric = set(feature_spec["numeric_feature_columns"])
    matrices: dict[str, pd.DataFrame] = {}
    for source, path in source_files(
        scenario["matrix_dir"], scenario["index_window"]
    ).items():
        header = pd.read_csv(path, nrows=0).columns
        frame = pd.read_csv(
            path,
            usecols=[column for column in header if column in needed],
            low_memory=False,
        )
        frame = frame.loc[frame["target_drug"].eq(TARGET_DRUG)].copy()
        frame = apply_filter(frame, scenario["filter_rule"])
        frame[label] = pd.to_numeric(frame[label], errors="raise").astype(int)
        for column in numeric.intersection(frame.columns):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["patient_fold_5"] = pd.to_numeric(
            frame["patient_fold_5"], errors="raise"
        ).astype(int)
        if not frame[label].isin([0, 1]).all():
            raise AssertionError(f"{scenario['scenario']} {source}: non-binary label")
        if frame[label].nunique() != 2:
            raise AssertionError(f"{scenario['scenario']} {source}: one outcome class")
        matrices[source] = frame.reset_index(drop=True)
    return matrices


def standardize_prediction(
    frame: pd.DataFrame, scenario: str, label: str, outcome_definition: str
) -> pd.DataFrame:
    output = frame.rename(columns={label: "observed_outcome"}).copy()
    output.insert(0, "scenario", scenario)
    output.insert(1, "outcome_definition", outcome_definition)
    return output


def bootstrap_core2_intervals(
    prediction_sets: dict[str, pd.DataFrame], label: str
) -> pd.DataFrame:
    rows: list[dict] = []
    for cohort_index, cohort in enumerate(COHORT_ORDER):
        frame = prediction_sets[cohort]
        groups = {
            patient: indices.to_numpy()
            for patient, indices in frame.groupby("patient_id", sort=False).groups.items()
        }
        patients = np.asarray(list(groups), dtype=object)
        rng = np.random.default_rng(SEED + 100 + cohort_index)
        draws = {metric: [] for metric in ["roc_auc", "pr_auc", "brier_score"]}
        for _ in range(BOOTSTRAP_REPLICATES):
            sampled_patients = rng.choice(patients, size=len(patients), replace=True)
            indices = np.concatenate([groups[patient] for patient in sampled_patients])
            sample = frame.iloc[indices]
            y_true = sample[label].to_numpy(int)
            if len(np.unique(y_true)) < 2:
                continue
            probabilities = sample["pred__core2_logistic"].to_numpy(float)
            draws["roc_auc"].append(roc_auc_score(y_true, probabilities))
            draws["pr_auc"].append(average_precision_score(y_true, probabilities))
            draws["brier_score"].append(brier_score_loss(y_true, probabilities))

        y_true = frame[label].to_numpy(int)
        probabilities = frame["pred__core2_logistic"].to_numpy(float)
        points = {
            "roc_auc": roc_auc_score(y_true, probabilities),
            "pr_auc": average_precision_score(y_true, probabilities),
            "brier_score": brier_score_loss(y_true, probabilities),
        }
        for metric, values in draws.items():
            array = np.asarray(values, dtype=float)
            rows.append(
                {
                    "cohort": cohort,
                    "model": "core2_logistic",
                    "metric": metric,
                    "estimate": float(points[metric]),
                    "ci_lower": float(np.quantile(array, 0.025)),
                    "ci_upper": float(np.quantile(array, 0.975)),
                    "valid_replicates": int(len(array)),
                    "resampling_unit": "patient",
                }
            )
    return pd.DataFrame(rows)


def run_retrained_scenario(scenario: dict) -> tuple:
    feature_spec = load_feature_spec(scenario["matrix_dir"])
    matrices = load_matrices(scenario, feature_spec)
    pilot.LABEL = scenario["label"]
    development = matrices["armd_mgb"]

    oof, outer_trace, selected_outer = pilot.nested_oof_predictions(
        development, feature_spec
    )
    locked, final_trace, selected_final = pilot.fit_locked_models(
        development, feature_spec
    )
    predictions = {
        "armd_mgb_oof": oof,
        "mimiciv_external": pilot.predict_locked(
            matrices["mimiciv"], locked, feature_spec
        ),
        "local_hospital_external": pilot.predict_locked(
            matrices["local_hospital"], locked, feature_spec
        ),
    }
    metrics, thresholds = pilot.evaluate_predictions(predictions)
    intervals = bootstrap_core2_intervals(predictions, scenario["label"])

    scenario_pred_dir = PRED_DIR / scenario["scenario"]
    for cohort, frame in predictions.items():
        save_csv(
            standardize_prediction(
                frame,
                scenario["scenario"],
                scenario["label"],
                scenario["outcome_definition"],
            ),
            scenario_pred_dir / f"{cohort}.csv",
        )

    scenario_model_dir = MODEL_DIR / scenario["scenario"]
    scenario_model_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    for model_name in ["core1_logistic", "core2_logistic"]:
        path = scenario_model_dir / f"locked_{model_name}.joblib"
        joblib.dump(locked[model_name], path)
        path.chmod(0o600)
    save_json(
        locked["last_meropenem_ast"],
        scenario_model_dir / "locked_last_meropenem_ast.json",
    )

    trace = pd.concat([outer_trace, final_trace], ignore_index=True)
    for frame in [metrics, thresholds, intervals, trace]:
        frame.insert(0, "scenario", scenario["scenario"])
    metrics.insert(1, "outcome_definition", scenario["outcome_definition"])
    metrics.insert(2, "index_window", scenario["index_window"])
    metrics.insert(3, "fit_policy", scenario["fit_policy"])
    intervals.insert(1, "outcome_definition", scenario["outcome_definition"])
    counts = metrics.loc[
        metrics["model"].eq("core2_logistic"),
        ["scenario", "outcome_definition", "index_window", "cohort", "rows", "patients", "resistant", "prevalence"],
    ].copy()

    spec = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in scenario.items()},
        "target_drug": TARGET_DRUG,
        "feature_count": len(feature_spec["feature_columns"]),
        "selected_regularization_c_final": selected_final,
        "selected_regularization_c_by_outer_fold": selected_outer,
        "threshold_selection": "scenario-specific ARMD OOF sensitivity >= 0.90; external unchanged",
        "external_validation_rule": "no refitting, feature selection, recalibration, or threshold selection",
        "input_sha256": {
            "feature_set.json": file_sha256(scenario["matrix_dir"] / "feature_set.json"),
            **{
                path.name: file_sha256(path)
                for path in source_files(
                    scenario["matrix_dir"], scenario["index_window"]
                ).values()
            },
        },
        "prediction_files": {
            cohort: str((scenario_pred_dir / f"{cohort}.csv").relative_to(ROOT))
            for cohort in COHORT_ORDER
        },
        "model_dir": str(scenario_model_dir.relative_to(ROOT)),
    }
    return metrics, thresholds, intervals, trace, counts, spec, predictions


def load_primary_predictions() -> dict[str, pd.DataFrame]:
    paths = {
        "armd_mgb_oof": PRIMARY_DIR / "predictions_armd_mgb_oof.csv",
        "mimiciv_external": PRIMARY_DIR / "predictions_mimiciv_external.csv",
        "local_hospital_external": PRIMARY_DIR / "predictions_local_hospital_external.csv",
    }
    return {cohort: pd.read_csv(path) for cohort, path in paths.items()}


def fixed_threshold_metrics(
    prediction_sets: dict[str, pd.DataFrame], threshold_map: dict[str, float]
) -> pd.DataFrame:
    rows = []
    for cohort, frame in prediction_sets.items():
        y_true = frame["outcome_r"].to_numpy(int)
        for model_name in MODEL_ORDER:
            rows.append(
                pilot.performance_row(
                    cohort,
                    model_name,
                    y_true,
                    frame[f"pred__{model_name}"].to_numpy(float),
                    frame["patient_id"].nunique(),
                    threshold_map[model_name],
                )
            )
    return pd.DataFrame(rows)


def save_reference_predictions(
    predictions: dict[str, pd.DataFrame], scenario: str, outcome_definition: str
) -> None:
    for cohort, frame in predictions.items():
        save_csv(
            standardize_prediction(frame, scenario, "outcome_r", outcome_definition),
            PRED_DIR / scenario / f"{cohort}.csv",
        )


def decision_net_benefit(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float
) -> float:
    positive = probabilities >= threshold
    true_positive = np.sum(positive & (y_true == 1))
    false_positive = np.sum(positive & (y_true == 0))
    weight = threshold / (1.0 - threshold)
    return float(true_positive / len(y_true) - false_positive / len(y_true) * weight)


def decision_curve(prediction_sets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    thresholds = np.round(np.arange(0.05, 0.5001, 0.005), 3)
    for cohort in COHORT_ORDER:
        frame = prediction_sets[cohort]
        y_true = frame["outcome_r"].to_numpy(int)
        prevalence = float(y_true.mean())
        for threshold in thresholds:
            strategy_probabilities = {
                **{
                    model_name: frame[f"pred__{model_name}"].to_numpy(float)
                    for model_name in MODEL_ORDER
                },
                "treat_all": np.ones(len(frame), dtype=float),
                "treat_none": np.zeros(len(frame), dtype=float),
            }
            for strategy, probabilities in strategy_probabilities.items():
                rows.append(
                    {
                        "cohort": cohort,
                        "strategy": strategy,
                        "threshold_probability": float(threshold),
                        "net_benefit": decision_net_benefit(
                            y_true, probabilities, float(threshold)
                        ),
                        "rows": int(len(frame)),
                        "patients": int(frame["patient_id"].nunique()),
                        "prevalence": prevalence,
                        "action": "flag as meropenem-resistant / reconsider empirical meropenem",
                    }
                )
    return pd.DataFrame(rows)


def dca_prespecified_bootstrap(
    prediction_sets: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    rows = []
    thresholds = [0.10, 0.20, 0.30]
    for cohort_index, cohort in enumerate(COHORT_ORDER):
        frame = prediction_sets[cohort]
        groups = {
            patient: indices.to_numpy()
            for patient, indices in frame.groupby("patient_id", sort=False).groups.items()
        }
        patients = np.asarray(list(groups), dtype=object)
        rng = np.random.default_rng(SEED + 500 + cohort_index)
        draw_store = {
            (threshold, quantity): []
            for threshold in thresholds
            for quantity in [
                "core2_net_benefit",
                "last_ast_net_benefit",
                "treat_all_net_benefit",
                "core2_minus_last_ast",
                "core2_minus_treat_all",
                "core2_net_reduction_per_100_vs_all",
            ]
        }
        for _ in range(BOOTSTRAP_REPLICATES):
            sampled_patients = rng.choice(patients, size=len(patients), replace=True)
            indices = np.concatenate([groups[patient] for patient in sampled_patients])
            sample = frame.iloc[indices]
            y_true = sample["outcome_r"].to_numpy(int)
            for threshold in thresholds:
                core2 = decision_net_benefit(
                    y_true,
                    sample["pred__core2_logistic"].to_numpy(float),
                    threshold,
                )
                last_ast = decision_net_benefit(
                    y_true,
                    sample["pred__last_meropenem_ast"].to_numpy(float),
                    threshold,
                )
                treat_all = decision_net_benefit(
                    y_true, np.ones(len(sample), dtype=float), threshold
                )
                diff_all = core2 - treat_all
                quantities = {
                    "core2_net_benefit": core2,
                    "last_ast_net_benefit": last_ast,
                    "treat_all_net_benefit": treat_all,
                    "core2_minus_last_ast": core2 - last_ast,
                    "core2_minus_treat_all": diff_all,
                    "core2_net_reduction_per_100_vs_all": diff_all
                    / (threshold / (1 - threshold))
                    * 100,
                }
                for quantity, value in quantities.items():
                    draw_store[(threshold, quantity)].append(value)

        y_true = frame["outcome_r"].to_numpy(int)
        for threshold in thresholds:
            core2 = decision_net_benefit(
                y_true, frame["pred__core2_logistic"].to_numpy(float), threshold
            )
            last_ast = decision_net_benefit(
                y_true, frame["pred__last_meropenem_ast"].to_numpy(float), threshold
            )
            treat_all = decision_net_benefit(
                y_true, np.ones(len(frame), dtype=float), threshold
            )
            diff_all = core2 - treat_all
            points = {
                "core2_net_benefit": core2,
                "last_ast_net_benefit": last_ast,
                "treat_all_net_benefit": treat_all,
                "core2_minus_last_ast": core2 - last_ast,
                "core2_minus_treat_all": diff_all,
                "core2_net_reduction_per_100_vs_all": diff_all
                / (threshold / (1 - threshold))
                * 100,
            }
            for quantity, estimate in points.items():
                values = np.asarray(draw_store[(threshold, quantity)], dtype=float)
                rows.append(
                    {
                        "cohort": cohort,
                        "threshold_probability": threshold,
                        "quantity": quantity,
                        "estimate": float(estimate),
                        "ci_lower": float(np.quantile(values, 0.025)),
                        "ci_upper": float(np.quantile(values, 0.975)),
                        "valid_replicates": int(len(values)),
                        "resampling_unit": "patient",
                    }
                )
    return pd.DataFrame(rows)


def plot_sensitivity_auc(comparison: pd.DataFrame) -> None:
    scenario_labels = {
        "primary_14d": "Primary: R vs S+I, 14d",
        "nonsusceptible_14d": "R+I vs S, 14d",
        "rs_only_14d": "R vs S (I excluded), 14d",
        "exclude_multi_phenotype_14d": "No multi-phenotype, 14d",
        "first_event_only_14d": "First event only, 14d",
        "reliable_identity_14d": "Reliable identity, 14d",
        "index_30d": "R vs S+I, 30d",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 7.6), sharey=True)
    y_positions = np.arange(len(SCENARIO_ORDER))[::-1]
    for axis, cohort in zip(axes, COHORT_ORDER):
        subset = comparison.loc[comparison["cohort"].eq(cohort)].set_index("scenario")
        primary_auc = float(subset.loc["primary_14d", "roc_auc"])
        axis.axvline(primary_auc, color="#8A8F98", linestyle=":", linewidth=1.2)
        for position, scenario in zip(y_positions, SCENARIO_ORDER):
            row = subset.loc[scenario]
            is_primary = scenario == "primary_14d"
            marker = "o" if scenario != "reliable_identity_14d" else "s"
            face = "#2F6FA3" if is_primary else "white"
            axis.errorbar(
                row["roc_auc"],
                position,
                xerr=[[row["roc_auc"] - row["roc_auc_ci_lower"]],
                      [row["roc_auc_ci_upper"] - row["roc_auc"]]],
                fmt=marker,
                markersize=7,
                markerfacecolor=face,
                markeredgecolor="#2F6FA3",
                color="#2F6FA3",
                ecolor="#7EA8C9",
                elinewidth=1.6,
                capsize=3,
            )
            axis.text(
                min(row["roc_auc_ci_upper"] + 0.012, 0.985),
                position,
                f"n={int(row['rows']):,}",
                va="center",
                fontsize=8,
                color="#4A4F55",
            )
        axis.set_xlim(0.50, 1.00)
        axis.set_xlabel("ROC-AUC (patient-cluster 95% CI)")
        axis.set_title(COHORT_LABELS[cohort], fontsize=12, fontweight="bold")
        axis.grid(axis="x", color="#E6E8EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels([scenario_labels[item] for item in SCENARIO_ORDER])
    fig.suptitle("Meropenem Core-2 ROC-AUC across prespecified sensitivity scenarios", fontsize=15, fontweight="bold")
    fig.text(
        0.5,
        0.935,
        "Adult respiratory P. aeruginosa cultures; ARMD-only development and locked external validation",
        ha="center",
        color="#4A4F55",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.91))
    path = FIG_DIR / "sensitivity_core2_auc.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def plot_decision_curves(curve: pd.DataFrame) -> None:
    styles = {
        "core2_logistic": ("Core-2", "#2F6FA3", "-", 2.4),
        "last_meropenem_ast": ("Last meropenem AST", "#D97732", "--", 2.0),
        "core1_logistic": ("Core-1", "#7EA8C9", "-.", 1.7),
        "development_prevalence": ("ARMD prevalence", "#8A8F98", ":", 1.5),
        "treat_all": ("Flag all", "#3F4348", "--", 1.5),
        "treat_none": ("Flag none", "#111111", "-", 1.2),
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.3), sharex=True, sharey=False)
    for axis, cohort in zip(axes, COHORT_ORDER):
        subset = curve.loc[curve["cohort"].eq(cohort)]
        for strategy, (label, color, linestyle, width) in styles.items():
            line = subset.loc[subset["strategy"].eq(strategy)]
            axis.plot(
                line["threshold_probability"],
                line["net_benefit"],
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=width,
            )
        prevalence = float(subset["prevalence"].iloc[0])
        y_min = min(-0.03, float(subset["net_benefit"].quantile(0.01)) - 0.01)
        y_max = max(0.05, float(subset["net_benefit"].max()) * 1.08)
        axis.set_ylim(y_min, y_max)
        axis.set_xlim(0.05, 0.50)
        axis.axhline(0, color="#111111", linewidth=0.7)
        axis.set_title(
            f"{COHORT_LABELS[cohort]}\nprevalence={prevalence:.1%}",
            fontsize=11,
            fontweight="bold",
        )
        axis.set_xlabel("Threshold probability")
        axis.grid(color="#E6E8EB", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Net benefit")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Decision curves for flagging current meropenem resistance", fontsize=15, fontweight="bold", y=1.02)
    fig.text(
        0.5,
        0.01,
        "Independent y-axis ranges by cohort; external probabilities are not recalibrated. A curve above flag-all and flag-none has higher net benefit at that threshold.",
        ha="center",
        fontsize=9,
        color="#4A4F55",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.84))
    path = FIG_DIR / "decision_curves_primary_14d.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def main_qa(
    all_metrics: pd.DataFrame,
    intervals: pd.DataFrame,
    dca_curve: pd.DataFrame,
    dca_summary: pd.DataFrame,
    specs: dict,
) -> pd.DataFrame:
    checks: list[dict] = []

    def add(check: str, passed: bool, detail: str) -> None:
        checks.append({"check": check, "passed": bool(passed), "detail": detail})

    add(
        "all_prespecified_scenarios_present",
        set(all_metrics["scenario"].unique()) == set(SCENARIO_ORDER),
        str(sorted(all_metrics["scenario"].unique())),
    )
    add(
        "all_scenarios_three_cohorts",
        all_metrics.groupby("scenario")["cohort"].nunique().eq(3).all(),
        all_metrics.groupby("scenario")["cohort"].nunique().to_dict().__str__(),
    )
    add(
        "all_scenarios_four_models",
        all_metrics.groupby(["scenario", "cohort"])["model"].nunique().eq(4).all(),
        "four prespecified models",
    )
    add(
        "binary_outcome_counts_valid",
        ((all_metrics["resistant"] > 0) & (all_metrics["resistant"] < all_metrics["rows"])).all(),
        f"min_positive={all_metrics['resistant'].min()}, min_negative={(all_metrics['rows']-all_metrics['resistant']).min()}",
    )
    add(
        "core2_bootstrap_complete",
        intervals["valid_replicates"].eq(BOOTSTRAP_REPLICATES).all(),
        f"min={intervals['valid_replicates'].min()}, max={intervals['valid_replicates'].max()}",
    )
    add(
        "core2_intervals_ordered",
        (intervals["ci_lower"] <= intervals["ci_upper"]).all(),
        "2.5th <= 97.5th percentile",
    )
    add(
        "dca_threshold_range_frozen",
        np.isclose(dca_curve["threshold_probability"].min(), 0.05)
        and np.isclose(dca_curve["threshold_probability"].max(), 0.50),
        f"{dca_curve['threshold_probability'].min()}-{dca_curve['threshold_probability'].max()}",
    )
    add(
        "dca_prespecified_thresholds_only",
        set(dca_summary["threshold_probability"].unique()) == {0.1, 0.2, 0.3},
        str(sorted(dca_summary["threshold_probability"].unique())),
    )
    add(
        "dca_bootstrap_complete",
        dca_summary["valid_replicates"].eq(BOOTSTRAP_REPLICATES).all(),
        f"min={dca_summary['valid_replicates'].min()}, max={dca_summary['valid_replicates'].max()}",
    )
    add(
        "dca_flag_none_zero",
        np.allclose(
            dca_curve.loc[dca_curve["strategy"].eq("treat_none"), "net_benefit"], 0
        ),
        "net benefit = 0",
    )
    add(
        "external_policy_locked",
        all(
            item.get("external_validation_rule", "").startswith("no refitting")
            for item in specs.values()
            if item.get("fit_policy", "").startswith("retrain")
        ),
        "MIMIC-IV and Local never used for fitting or threshold selection",
    )
    add(
        "figures_created",
        all(
            (FIG_DIR / name).exists()
            for name in ["sensitivity_core2_auc.png", "decision_curves_primary_14d.png"]
        ),
        "two frozen chart outputs",
    )
    return pd.DataFrame(checks)


def main() -> None:
    ensure_dirs()
    pilot.LABEL = "outcome_r"
    primary_predictions = load_primary_predictions()
    primary_metrics = pd.read_csv(PRIMARY_DIR / "performance_metrics.csv")
    primary_thresholds = pd.read_csv(PRIMARY_DIR / "armd_oof_thresholds.csv")
    primary_threshold_map = primary_thresholds.set_index("model")["threshold"].to_dict()

    primary_metrics.insert(0, "scenario", "primary_14d")
    primary_metrics.insert(1, "outcome_definition", "R vs S+I")
    primary_metrics.insert(2, "index_window", "14d")
    primary_metrics.insert(3, "fit_policy", "reuse_completed_primary_analysis")
    primary_intervals = bootstrap_core2_intervals(primary_predictions, "outcome_r")
    primary_intervals.insert(0, "scenario", "primary_14d")
    primary_intervals.insert(1, "outcome_definition", "R vs S+I")
    primary_counts = primary_metrics.loc[
        primary_metrics["model"].eq("core2_logistic"),
        ["scenario", "outcome_definition", "index_window", "cohort", "rows", "patients", "resistant", "prevalence"],
    ].copy()
    save_reference_predictions(primary_predictions, "primary_14d", "R vs S+I")

    scenario_metrics = [primary_metrics]
    scenario_intervals = [primary_intervals]
    scenario_counts = [primary_counts]
    threshold_frames = [primary_thresholds.assign(scenario="primary_14d")]
    trace_frames: list[pd.DataFrame] = []
    specs: dict[str, dict] = {
        "primary_14d": {
            "scenario": "primary_14d",
            "matrix_dir": str(MATRIX_14D),
            "index_window": "14d",
            "label": "outcome_r",
            "outcome_definition": "R vs S+I",
            "filter_rule": "all_valid_meropenem",
            "fit_policy": "reuse_completed_primary_analysis",
            "model_source": str(PRIMARY_DIR.relative_to(ROOT)),
            "prediction_files": {
                cohort: str((PRED_DIR / "primary_14d" / f"{cohort}.csv").relative_to(ROOT))
                for cohort in COHORT_ORDER
            },
        }
    }

    for scenario in SCENARIOS:
        print(f"Running {scenario['scenario']}...", flush=True)
        metrics, thresholds, intervals, trace, counts, spec, _ = run_retrained_scenario(scenario)
        scenario_metrics.append(metrics)
        scenario_intervals.append(intervals)
        scenario_counts.append(counts)
        threshold_frames.append(thresholds)
        trace_frames.append(trace)
        specs[scenario["scenario"]] = spec
        print(
            f"Completed {scenario['scenario']}: "
            + ", ".join(
                f"{row.cohort} AUC={row.roc_auc:.3f}"
                for row in metrics.loc[metrics['model'].eq('core2_logistic')].itertuples()
            ),
            flush=True,
        )

    reliable_predictions: dict[str, pd.DataFrame] = {}
    matrix_paths = source_files(MATRIX_14D, "14d")
    for cohort in COHORT_ORDER:
        source = COHORT_SOURCE[cohort]
        flags = pd.read_csv(
            matrix_paths[source],
            usecols=["model_row_id", "target_drug", "history_identity_reliable_flag"],
        )
        flags = flags.loc[flags["target_drug"].eq(TARGET_DRUG)]
        reliable_ids = set(
            flags.loc[
                pd.to_numeric(flags["history_identity_reliable_flag"], errors="coerce").eq(1),
                "model_row_id",
            ]
        )
        reliable_predictions[cohort] = primary_predictions[cohort].loc[
            primary_predictions[cohort]["model_row_id"].isin(reliable_ids)
        ].reset_index(drop=True)
    reliable_metrics = fixed_threshold_metrics(reliable_predictions, primary_threshold_map)
    reliable_metrics.insert(0, "scenario", "reliable_identity_14d")
    reliable_metrics.insert(1, "outcome_definition", "R vs S+I; reliable longitudinal identity")
    reliable_metrics.insert(2, "index_window", "14d")
    reliable_metrics.insert(3, "fit_policy", "reuse_primary_locked_predictions_on_subset")
    reliable_intervals = bootstrap_core2_intervals(reliable_predictions, "outcome_r")
    reliable_intervals.insert(0, "scenario", "reliable_identity_14d")
    reliable_intervals.insert(1, "outcome_definition", "R vs S+I; reliable longitudinal identity")
    reliable_counts = reliable_metrics.loc[
        reliable_metrics["model"].eq("core2_logistic"),
        ["scenario", "outcome_definition", "index_window", "cohort", "rows", "patients", "resistant", "prevalence"],
    ].copy()
    save_reference_predictions(
        reliable_predictions,
        "reliable_identity_14d",
        "R vs S+I; reliable longitudinal identity",
    )
    scenario_metrics.append(reliable_metrics)
    scenario_intervals.append(reliable_intervals)
    scenario_counts.append(reliable_counts)
    specs["reliable_identity_14d"] = {
        "scenario": "reliable_identity_14d",
        "matrix_dir": str(MATRIX_14D),
        "index_window": "14d",
        "label": "outcome_r",
        "outcome_definition": "R vs S+I; reliable longitudinal identity",
        "filter_rule": "history_identity_reliable_equals_1",
        "fit_policy": "reuse_primary_locked_predictions_on_subset",
        "model_source": str(PRIMARY_DIR.relative_to(ROOT)),
        "prediction_files": {
            cohort: str((PRED_DIR / "reliable_identity_14d" / f"{cohort}.csv").relative_to(ROOT))
            for cohort in COHORT_ORDER
        },
    }

    all_metrics = pd.concat(scenario_metrics, ignore_index=True)
    all_intervals = pd.concat(scenario_intervals, ignore_index=True)
    all_counts = pd.concat(scenario_counts, ignore_index=True)
    all_thresholds = pd.concat(threshold_frames, ignore_index=True)
    all_traces = pd.concat(trace_frames, ignore_index=True)

    auc_intervals = all_intervals.loc[all_intervals["metric"].eq("roc_auc"), [
        "scenario", "cohort", "ci_lower", "ci_upper", "valid_replicates"
    ]].rename(columns={"ci_lower": "roc_auc_ci_lower", "ci_upper": "roc_auc_ci_upper"})
    comparison = all_metrics.loc[all_metrics["model"].eq("core2_logistic")].merge(
        auc_intervals, on=["scenario", "cohort"], how="left", validate="one_to_one"
    )
    comparison["scenario_order"] = comparison["scenario"].map(
        {scenario: position for position, scenario in enumerate(SCENARIO_ORDER)}
    )
    comparison["cohort_order"] = comparison["cohort"].map(
        {cohort: position for position, cohort in enumerate(COHORT_ORDER)}
    )
    comparison = comparison.sort_values(["cohort_order", "scenario_order"])

    dca_curve = decision_curve(primary_predictions)
    dca_summary = dca_prespecified_bootstrap(primary_predictions)

    save_csv(all_metrics, OUT_DIR / "scenario_performance.csv")
    save_csv(all_intervals, OUT_DIR / "scenario_core2_patient_bootstrap_intervals.csv")
    save_csv(all_counts, OUT_DIR / "scenario_cohort_counts.csv")
    save_csv(all_thresholds, OUT_DIR / "scenario_armd_oof_thresholds.csv")
    save_csv(all_traces, OUT_DIR / "scenario_hyperparameter_selection.csv")
    save_csv(comparison, OUT_DIR / "scenario_core2_comparison.csv")
    save_csv(dca_curve, OUT_DIR / "dca_curve_points.csv")
    save_csv(dca_summary, OUT_DIR / "dca_prespecified_thresholds.csv")

    plot_sensitivity_auc(comparison)
    plot_decision_curves(dca_curve)

    analysis_spec = {
        "version": "meropenem_sensitivity_v1",
        "frozen_plan": "output/study_design/meropenem_sensitivity_analysis_plan.md" if (ROOT / "output/study_design/meropenem_sensitivity_analysis_plan.md").is_file() else None,
        "target_drug": TARGET_DRUG,
        "scenario_order": SCENARIO_ORDER,
        "scenarios": specs,
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "unit": "patient",
            "interval": "percentile 95%",
            "note": "saved predictions are resampled; model development is not repeated in each bootstrap",
        },
        "decision_curve": {
            "outcome": "current meropenem R",
            "action": "flag as resistant / reconsider empirical meropenem",
            "formula": "TP/N - FP/N * pt/(1-pt)",
            "plot_threshold_range": [0.05, 0.50],
            "tabulated_thresholds": [0.10, 0.20, 0.30],
            "prediction_source": "primary_14d saved predictions; no recalibration",
        },
        "chart_contracts": [
            {
                "question": "Does Core-2 discrimination remain stable across prespecified definitions?",
                "family": "uncertainty and benchmark",
                "variant": "faceted dot and interval",
                "palette": "single blue root; fill and shape provide non-color distinction",
                "output": "figures/sensitivity_core2_auc.png",
            },
            {
                "question": "Does the primary model add net benefit over simple strategies at prespecified thresholds?",
                "family": "comparison and benchmark",
                "variant": "faceted decision curves",
                "palette": "blue and orange roots plus neutral references; line styles provide non-color distinction",
                "output": "figures/decision_curves_primary_14d.png",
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
            "primary_model_spec.json": file_sha256(PRIMARY_DIR / "model_spec.json"),
            "primary_performance_metrics.csv": file_sha256(PRIMARY_DIR / "performance_metrics.csv"),
            **{
                f"14d/{path.name}": file_sha256(path)
                for path in source_files(MATRIX_14D, "14d").values()
            },
            **{
                f"30d/{path.name}": file_sha256(path)
                for path in source_files(MATRIX_30D, "30d").values()
            },
        },
        "analysis_script_sha256": file_sha256(Path(__file__).resolve()),
    }
    save_json(analysis_spec, OUT_DIR / "analysis_spec.json")

    checks = main_qa(all_metrics, all_intervals, dca_curve, dca_summary, specs)
    save_csv(checks, QA_DIR / "validation_checks.csv")
    failed = checks.loc[~checks["passed"]]
    summary = {
        "scenarios": len(SCENARIO_ORDER),
        "qa_checks_passed": int(checks["passed"].sum()),
        "qa_checks_total": int(len(checks)),
        "failed_checks": failed["check"].tolist(),
        "outputs": {
            "performance": str((OUT_DIR / "scenario_performance.csv").relative_to(ROOT)),
            "dca": str((OUT_DIR / "dca_prespecified_thresholds.csv").relative_to(ROOT)),
            "figures": [
                str((FIG_DIR / "sensitivity_core2_auc.png").relative_to(ROOT)),
                str((FIG_DIR / "decision_curves_primary_14d.png").relative_to(ROOT)),
            ],
        },
    }
    save_json(summary, QA_DIR / "run_summary.json")
    if len(failed):
        raise RuntimeError(f"Sensitivity analysis failed QA: {failed.to_dict('records')}")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
