#!/usr/bin/env python3
"""Combine the prespecified meropenem reference with five-drug replication."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.umask(0o077)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MEROPENEM_DIR = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1"
OUT_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
FIG_DIR = OUT_DIR / "figures"
QA_DIR = ROOT / "extraction" / "qa" / "multidrug_ablation_v1"

TARGET_DRUGS = [
    "meropenem",
    "cefepime",
    "ceftazidime",
    "piperacillin_tazobactam",
    "ciprofloxacin",
    "tobramycin",
]
DRUG_LABELS = {
    "meropenem": "Meropenem",
    "cefepime": "Cefepime",
    "ceftazidime": "Ceftazidime",
    "piperacillin_tazobactam": "Piperacillin/tazobactam",
    "ciprofloxacin": "Ciprofloxacin",
    "tobramycin": "Tobramycin",
}
POPULATIONS = ["all_events", "first_event", "recurrent_event"]
POPULATION_LABELS = {
    "all_events": "All eligible events",
    "first_event": "First event per patient",
    "recurrent_event": "Recurrent/later events",
}
COHORTS = ["armd_mgb_oof", "mimiciv_external", "local_hospital_external"]
COHORT_LABELS = {
    "armd_mgb_oof": "ARMD-MGB OOF",
    "mimiciv_external": "MIMIC-IV external",
    "local_hospital_external": "Local external",
}
ADJACENT = ["B_minus_A", "C_minus_B", "D_minus_C", "E_minus_D"]
PAIR_LABELS = {
    "B_minus_A": "B−A: antibiotic history",
    "C_minus_B": "C−B: any-organism target-drug AST",
    "D_minus_C": "D−C: PA target-drug AST aggregates",
    "E_minus_D": "E−D: last PA target-drug result",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)
    path.chmod(0o600)


def save_json(payload: dict, path: Path) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    path.chmod(0o600)


def load_combined(filename_meropenem: str, filename_five: str) -> pd.DataFrame:
    meropenem = pd.read_csv(MEROPENEM_DIR / filename_meropenem)
    meropenem.insert(0, "target_drug", "meropenem")
    meropenem.insert(1, "analysis_source", "prespecified_meropenem_reference")
    five = pd.read_csv(OUT_DIR / filename_five)
    five.insert(1, "analysis_source", "five_drug_frozen_replication")
    for frame in [meropenem, five]:
        for column in ["model", "added_model", "comparator_model"]:
            if column in frame.columns:
                frame[column] = frame[column].replace(
                    {"last_meropenem_ast": "last_target_ast"}
                )
    return pd.concat([meropenem, five], ignore_index=True)


def build_consistency(differences: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    adjacent = differences.loc[
        differences["metric"].eq("roc_auc")
        & differences["pair"].isin(ADJACENT)
    ].copy()
    adjacent["positive_estimate"] = adjacent[
        "difference_positive_favors_added_model"
    ].gt(0)
    adjacent["positive_ci"] = adjacent["ci_lower"].gt(0)
    adjacent["negative_ci"] = adjacent["ci_upper"].lt(0)
    rows = []
    for (population, pair), group in adjacent.groupby(["population", "pair"]):
        external = group.loc[group["cohort"].ne("armd_mgb_oof")]
        rows.append(
            {
                "population": population,
                "pair": pair,
                "cells": int(len(group)),
                "positive_estimate_cells": int(group["positive_estimate"].sum()),
                "positive_ci_cells": int(group["positive_ci"].sum()),
                "negative_ci_cells": int(group["negative_ci"].sum()),
                "external_cells": int(len(external)),
                "external_positive_estimate_cells": int(external["positive_estimate"].sum()),
                "external_positive_ci_cells": int(external["positive_ci"].sum()),
                "median_delta_auc": float(
                    group["difference_positive_favors_added_model"].median()
                ),
                "minimum_delta_auc": float(
                    group["difference_positive_favors_added_model"].min()
                ),
                "maximum_delta_auc": float(
                    group["difference_positive_favors_added_model"].max()
                ),
            }
        )
    summary = pd.DataFrame(rows)

    classification_rows = []
    for (drug, population, pair), group in adjacent.groupby(
        ["target_drug", "population", "pair"]
    ):
        development = group.loc[group["cohort"].eq("armd_mgb_oof")].iloc[0]
        external = group.loc[group["cohort"].ne("armd_mgb_oof")]
        replicated_direction = bool(
            development["difference_positive_favors_added_model"] > 0
            and external["difference_positive_favors_added_model"].gt(0).any()
            and not external["negative_ci"].any()
        )
        stable_positive = bool(
            development["ci_lower"] > 0
            and external["positive_ci"].any()
            and not external["negative_ci"].any()
        )
        classification_rows.append(
            {
                "target_drug": drug,
                "population": population,
                "pair": pair,
                "replicated_positive_direction": replicated_direction,
                "stable_positive_increment": stable_positive,
                "development_delta_auc": float(
                    development["difference_positive_favors_added_model"]
                ),
                "external_positive_estimates": int(
                    external["positive_estimate"].sum()
                ),
                "external_positive_intervals": int(external["positive_ci"].sum()),
                "external_negative_intervals": int(external["negative_ci"].sum()),
            }
        )
    return summary, pd.DataFrame(classification_rows)


def plot_six_drug_auc(performance: pd.DataFrame, intervals: pd.DataFrame) -> None:
    interval_view = intervals.loc[
        intervals["model"].eq("E_full_core2") & intervals["metric"].eq("roc_auc"),
        ["target_drug", "population", "cohort", "ci_lower", "ci_upper"],
    ]
    plot_data = performance.loc[
        performance["model"].eq("E_full_core2")
    ].merge(interval_view, on=["target_drug", "population", "cohort"], validate="one_to_one")
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 14.5), sharex=True, sharey=True)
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
            colors = ["#D97732" if drug == "meropenem" else "#2F6FA3" for drug in TARGET_DRUGS]
            for index, drug in enumerate(TARGET_DRUGS):
                axis.errorbar(
                    estimate[index],
                    y[index],
                    xerr=[
                        [estimate[index] - float(subset.iloc[index]["ci_lower"])],
                        [float(subset.iloc[index]["ci_upper"]) - estimate[index]],
                    ],
                    fmt="o" if drug == "meropenem" else "s",
                    markersize=6,
                    markerfacecolor="white",
                    markeredgecolor=colors[index],
                    color=colors[index],
                    ecolor=colors[index],
                    capsize=3,
                    linewidth=1.3,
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
    fig.suptitle("Full Core-2 discrimination across six target drugs", fontsize=15, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.957,
        "Meropenem (orange circle) was completed first; five drugs (blue squares) used the frozen replication plan",
        ha="center",
        fontsize=9,
        color="#4A4F55",
    )
    fig.tight_layout(rect=(0.03, 0.03, 1, 0.94))
    path = FIG_DIR / "six_drug_full_model_auc.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def plot_six_drug_differences(differences: pd.DataFrame) -> None:
    styles = {
        "armd_mgb_oof": ("ARMD-MGB OOF", "#2F6FA3", "o", 0.20),
        "mimiciv_external": ("MIMIC-IV external", "#D97732", "s", 0.0),
        "local_hospital_external": ("Local external", "#6F757C", "^", -0.20),
    }
    plot_data = differences.loc[
        differences["metric"].eq("roc_auc") & differences["pair"].isin(ADJACENT)
    ].copy()
    minimum = min(0.0, float(plot_data["ci_lower"].min()))
    maximum = max(0.0, float(plot_data["ci_upper"].max()))
    padding = max(0.015, (maximum - minimum) * 0.06)
    fig, axes = plt.subplots(4, 3, figsize=(17, 17), sharex=True, sharey=True)
    base_y = np.arange(len(TARGET_DRUGS))[::-1]
    for row_index, pair in enumerate(ADJACENT):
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
                axis.set_ylabel(f"{PAIR_LABELS[pair]}\nTarget drug", fontsize=9)
            if row_index == len(ADJACENT) - 1:
                axis.set_xlabel("Paired ΔROC-AUC (positive favors added group)")
    axes[0, 0].set_yticks(base_y)
    axes[0, 0].set_yticklabels([DRUG_LABELS[drug] for drug in TARGET_DRUGS])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.956))
    fig.suptitle("Adjacent feature-group ROC-AUC increments across six target drugs", fontsize=15, fontweight="bold", y=0.99)
    fig.text(
        0.5,
        0.012,
        "Patient-cluster paired bootstrap; meropenem reference and five-drug frozen replication",
        ha="center",
        fontsize=9,
        color="#4A4F55",
    )
    fig.tight_layout(rect=(0.025, 0.04, 1, 0.93))
    path = FIG_DIR / "six_drug_adjacent_auc_differences.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    QA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    performance = load_combined(
        "ablation_performance.csv", "cross_drug_ablation_performance.csv"
    )
    intervals = load_combined(
        "patient_cluster_bootstrap_intervals.csv",
        "cross_drug_patient_cluster_bootstrap_intervals.csv",
    )
    differences = load_combined(
        "paired_incremental_differences.csv",
        "cross_drug_paired_incremental_differences.csv",
    )
    consistency, classification = build_consistency(differences)
    save_csv(performance, OUT_DIR / "six_drug_ablation_performance.csv")
    save_csv(intervals, OUT_DIR / "six_drug_patient_cluster_bootstrap_intervals.csv")
    save_csv(differences, OUT_DIR / "six_drug_paired_incremental_differences.csv")
    save_csv(consistency, OUT_DIR / "six_drug_increment_consistency_summary.csv")
    save_csv(classification, OUT_DIR / "six_drug_increment_classification.csv")
    plot_six_drug_auc(performance, intervals)
    plot_six_drug_differences(differences)

    checks = []
    def add(check: str, passed: bool, detail: str) -> None:
        checks.append({"check": check, "passed": bool(passed), "detail": detail})

    add("six_drugs_present", set(performance["target_drug"]) == set(TARGET_DRUGS), str(sorted(performance["target_drug"].unique())))
    add("performance_rows", len(performance) == 6 * 3 * 3 * 7, f"rows={len(performance)}")
    add("interval_rows", len(intervals) == 6 * 3 * 3 * 5 * 5, f"rows={len(intervals)}")
    add("difference_rows", len(differences) == 6 * 3 * 3 * 6 * 3, f"rows={len(differences)}")
    add("consistency_rows", len(consistency) == 3 * 4, f"rows={len(consistency)}")
    add("classification_rows", len(classification) == 6 * 3 * 4, f"rows={len(classification)}")
    add("source_lineage_complete", performance.groupby("analysis_source")["target_drug"].nunique().to_dict() == {"five_drug_frozen_replication": 5, "prespecified_meropenem_reference": 1}, str(performance.groupby("analysis_source")["target_drug"].nunique().to_dict()))
    add("figures_created", all((FIG_DIR / name).exists() for name in ["six_drug_full_model_auc.png", "six_drug_adjacent_auc_differences.png"]), "two six-drug figures")
    checks_frame = pd.DataFrame(checks)
    save_csv(checks_frame, QA_DIR / "six_drug_synthesis_checks.csv")
    failed = checks_frame.loc[~checks_frame["passed"]]
    source_paths = {
        "meropenem_performance": MEROPENEM_DIR / "ablation_performance.csv",
        "meropenem_intervals": MEROPENEM_DIR / "patient_cluster_bootstrap_intervals.csv",
        "meropenem_differences": MEROPENEM_DIR / "paired_incremental_differences.csv",
        "five_drug_performance": OUT_DIR / "cross_drug_ablation_performance.csv",
        "five_drug_intervals": OUT_DIR / "cross_drug_patient_cluster_bootstrap_intervals.csv",
        "five_drug_differences": OUT_DIR / "cross_drug_paired_incremental_differences.csv",
    }
    summary = {
        "version": "six_drug_ablation_synthesis_v1",
        "target_drugs": TARGET_DRUGS,
        "qa_checks_passed": int(checks_frame["passed"].sum()),
        "qa_checks_total": int(len(checks_frame)),
        "failed_checks": failed["check"].tolist(),
        "source_sha256": {name: sha256(path) for name, path in source_paths.items()},
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
    }
    save_json(summary, QA_DIR / "six_drug_synthesis_summary.json")
    if len(failed):
        raise RuntimeError(f"Six-drug synthesis failed QA: {failed.to_dict('records')}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
