#!/usr/bin/env python3
"""Audit frozen sample-size and history-coverage criteria for five target drugs."""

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
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
OUT_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
QA_DIR = ROOT / "extraction" / "qa" / "multidrug_ablation_v1"
FIG_DIR = OUT_DIR / "figures"
PLAN = ROOT / "output" / "study_design" / "multidrug_ablation_replication_plan.md"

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
    "piperacillin_tazobactam": "Piperacillin/\ntazobactam",
    "ciprofloxacin": "Ciprofloxacin",
    "tobramycin": "Tobramycin",
}
SOURCE_FILES = {
    "armd_mgb": MATRIX_DIR / "matrix_armd_mgb_index_14d.csv",
    "mimiciv": MATRIX_DIR / "matrix_mimiciv_index_14d.csv",
    "local_hospital": MATRIX_DIR / "matrix_local_hospital_index_14d.csv",
}
SOURCE_LABELS = {
    "armd_mgb": "ARMD-MGB",
    "mimiciv": "MIMIC-IV",
    "local_hospital": "Local",
}
POPULATIONS = ["all_events", "first_event", "recurrent_event"]
POPULATION_LABELS = {
    "all_events": "All eligible events",
    "first_event": "First event per patient",
    "recurrent_event": "Recurrent/later events",
}


def ensure_dirs() -> None:
    for directory in [OUT_DIR, QA_DIR, FIG_DIR]:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory.chmod(0o700)


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)
    path.chmod(0o600)


def save_json(payload: dict, path: Path) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    path.chmod(0o600)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def population_filter(frame: pd.DataFrame, population: str) -> pd.DataFrame:
    if population == "all_events":
        return frame
    if population == "first_event":
        return frame.loc[frame["event_sequence_all"].eq(1)]
    if population == "recurrent_event":
        return frame.loc[frame["event_sequence_all"].gt(1)]
    raise ValueError(population)


def frozen_thresholds(population: str, source: str) -> dict[str, int]:
    if population == "all_events" and source == "armd_mgb":
        return {"rows": 500, "resistant": 100, "nonresistant": 100, "patients": 300}
    if population == "all_events":
        return {"rows": 300, "resistant": 50, "nonresistant": 50, "patients": 0}
    if source == "armd_mgb":
        return {"rows": 200, "resistant": 50, "nonresistant": 50, "patients": 0}
    return {"rows": 150, "resistant": 30, "nonresistant": 30, "patients": 0}


def eligibility_status(row: dict, thresholds: dict[str, int]) -> tuple[bool, str]:
    minimum_class = min(row["resistant"], row["nonresistant"])
    meets = all(row[key] >= value for key, value in thresholds.items())
    if minimum_class < 20:
        status = "suppress_auc"
    elif minimum_class < 30:
        status = "sparse_exploratory"
    elif meets:
        status = "meets_frozen_threshold"
    else:
        status = "exploratory_below_threshold"
    return meets, status


def build_profile() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    columns = [
        "model_row_id",
        "patient_id",
        "target_drug",
        "event_sequence_all",
        "outcome_r",
        "ast__last_result",
        "ast__last_pa_result",
        "ast__prior_ast_event_count__all_prior",
        "ast__prior_pa_ast_event_count__all_prior",
    ]
    source_frames = {}
    rows = []
    for source, path in SOURCE_FILES.items():
        frame = pd.read_csv(path, usecols=columns, low_memory=False)
        frame = frame.loc[frame["target_drug"].isin(TARGET_DRUGS)].copy()
        frame["outcome_r"] = pd.to_numeric(frame["outcome_r"], errors="raise").astype(int)
        frame["event_sequence_all"] = pd.to_numeric(
            frame["event_sequence_all"], errors="raise"
        ).astype(int)
        source_frames[source] = frame
        for drug in TARGET_DRUGS:
            drug_frame = frame.loc[frame["target_drug"].eq(drug)]
            for population in POPULATIONS:
                group = population_filter(drug_frame, population)
                resistant = int(group["outcome_r"].sum())
                row = {
                    "target_drug": drug,
                    "population": population,
                    "source": source,
                    "rows": int(len(group)),
                    "patients": int(group["patient_id"].nunique()),
                    "resistant": resistant,
                    "nonresistant": int(len(group) - resistant),
                    "prevalence": float(group["outcome_r"].mean()),
                    "prior_any_target_ast_available": float(
                        group["ast__last_result"].fillna("none").ne("none").mean()
                    ),
                    "prior_pa_target_ast_available": float(
                        group["ast__last_pa_result"].fillna("none").ne("none").mean()
                    ),
                    "mean_prior_any_target_ast_events": float(
                        group["ast__prior_ast_event_count__all_prior"].mean()
                    ),
                    "mean_prior_pa_target_ast_events": float(
                        group["ast__prior_pa_ast_event_count__all_prior"].mean()
                    ),
                }
                thresholds = frozen_thresholds(population, source)
                meets, status = eligibility_status(row, thresholds)
                row.update(
                    {
                        "minimum_rows": thresholds["rows"],
                        "minimum_resistant": thresholds["resistant"],
                        "minimum_nonresistant": thresholds["nonresistant"],
                        "minimum_patients": thresholds["patients"],
                        "meets_frozen_threshold": meets,
                        "reporting_status": status,
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows), source_frames


def build_drug_decisions(profile: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for drug in TARGET_DRUGS:
        subset = profile.loc[profile["target_drug"].eq(drug)]
        all_events = subset.loc[subset["population"].eq("all_events")]
        development = all_events.loc[all_events["source"].eq("armd_mgb")].iloc[0]
        external = all_events.loc[all_events["source"].ne("armd_mgb")]
        rows.append(
            {
                "target_drug": drug,
                "train_all_event_models": bool(development["meets_frozen_threshold"]),
                "both_external_all_event_cohorts_meet_threshold": bool(
                    external["meets_frozen_threshold"].all()
                ),
                "full_all_event_replication": bool(
                    development["meets_frozen_threshold"]
                    and external["meets_frozen_threshold"].all()
                ),
                "train_first_event_model": bool(
                    subset.loc[
                        subset["population"].eq("first_event")
                        & subset["source"].eq("armd_mgb"),
                        "meets_frozen_threshold",
                    ].iloc[0]
                ),
                "train_recurrent_event_model": bool(
                    subset.loc[
                        subset["population"].eq("recurrent_event")
                        & subset["source"].eq("armd_mgb"),
                        "meets_frozen_threshold",
                    ].iloc[0]
                ),
                "all_nine_cells_meet_threshold": bool(
                    subset["meets_frozen_threshold"].all()
                ),
                "cells_meeting_threshold": int(subset["meets_frozen_threshold"].sum()),
                "cells_total": int(len(subset)),
            }
        )
    return pd.DataFrame(rows)


def plot_feasibility(profile: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 7.2), sharey=True)
    maximum = float(profile["resistant"].max())
    image = None
    for axis, population in zip(axes, POPULATIONS):
        subset = profile.loc[profile["population"].eq(population)]
        values = np.zeros((len(TARGET_DRUGS), len(SOURCE_FILES)))
        annotations = [["" for _ in SOURCE_FILES] for _ in TARGET_DRUGS]
        for row_index, drug in enumerate(TARGET_DRUGS):
            for column_index, source in enumerate(SOURCE_FILES):
                row = subset.loc[
                    subset["target_drug"].eq(drug) & subset["source"].eq(source)
                ].iloc[0]
                values[row_index, column_index] = row["resistant"]
                marker = "PASS" if row["meets_frozen_threshold"] else "EXPLORE"
                annotations[row_index][column_index] = (
                    f"R {int(row['resistant'])}/{int(row['rows'])}\n"
                    f"{row['prevalence']:.1%}  {marker}"
                )
        image = axis.imshow(values, cmap="Blues", vmin=0, vmax=maximum, aspect="auto")
        for row_index in range(len(TARGET_DRUGS)):
            for column_index in range(len(SOURCE_FILES)):
                text_color = "white" if values[row_index, column_index] > maximum * 0.55 else "#202428"
                axis.text(
                    column_index,
                    row_index,
                    annotations[row_index][column_index],
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=text_color,
                    fontweight="bold" if "PASS" in annotations[row_index][column_index] else "normal",
                )
        axis.set_xticks(range(len(SOURCE_FILES)))
        axis.set_xticklabels(
            [SOURCE_LABELS[source] for source in SOURCE_FILES], rotation=20, ha="right"
        )
        axis.set_title(POPULATION_LABELS[population], fontsize=11, fontweight="bold")
        axis.set_xticks(np.arange(-0.5, len(SOURCE_FILES), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(TARGET_DRUGS), 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.8)
        axis.tick_params(which="minor", bottom=False, left=False)
        axis.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(TARGET_DRUGS)))
    axes[0].set_yticklabels([DRUG_LABELS[drug] for drug in TARGET_DRUGS])
    fig.suptitle("Five-drug modeling feasibility by population and cohort", fontsize=15, fontweight="bold", y=0.99)
    fig.text(
        0.5,
        0.94,
        "Cell text: resistant events / eligible rows, resistance prevalence, frozen-threshold status",
        ha="center",
        fontsize=9,
        color="#4A4F55",
    )
    colorbar_axis = fig.add_axes([0.22, 0.065, 0.60, 0.025])
    colorbar = fig.colorbar(image, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label("Number of resistant events (common scale across panels)")
    fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.20, wspace=0.12)
    path = FIG_DIR / "multidrug_feasibility_matrix.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path.chmod(0o600)


def build_checks(
    profile: pd.DataFrame, source_frames: dict[str, pd.DataFrame], decisions: pd.DataFrame
) -> pd.DataFrame:
    checks = []

    def add(check: str, passed: bool, detail: str) -> None:
        checks.append({"check": check, "passed": bool(passed), "detail": detail})

    add("profile_has_45_cells", len(profile) == 45, f"rows={len(profile)}")
    add(
        "all_five_target_drugs_present",
        set(profile["target_drug"]) == set(TARGET_DRUGS),
        str(sorted(profile["target_drug"].unique())),
    )
    add(
        "three_sources_and_populations",
        profile["source"].nunique() == 3 and profile["population"].nunique() == 3,
        f"sources={profile['source'].nunique()}, populations={profile['population'].nunique()}",
    )
    add("no_empty_cells", profile["rows"].gt(0).all(), f"min_rows={profile['rows'].min()}")
    add(
        "counts_reconcile",
        (profile["resistant"] + profile["nonresistant"]).eq(profile["rows"]).all(),
        "R + non-R = rows",
    )
    add(
        "prevalence_reconciles",
        np.allclose(profile["prevalence"], profile["resistant"] / profile["rows"]),
        "resistant / rows",
    )
    add(
        "coverage_values_valid",
        profile[["prior_any_target_ast_available", "prior_pa_target_ast_available"]]
        .apply(lambda series: series.between(0, 1).all())
        .all(),
        "all in [0,1]",
    )
    for source, frame in source_frames.items():
        add(
            f"{source}_binary_complete_label",
            frame["outcome_r"].isin([0, 1]).all() and frame["outcome_r"].notna().all(),
            f"rows={len(frame)}",
        )
        add(
            f"{source}_unique_model_row_id",
            frame["model_row_id"].is_unique,
            f"unique={frame['model_row_id'].nunique()}",
        )
        first = frame.loc[frame["event_sequence_all"].eq(1)]
        add(
            f"{source}_first_event_one_row_per_patient_drug",
            not first.duplicated(["patient_id", "target_drug"]).any(),
            f"rows={len(first)}",
        )
    add(
        "all_event_development_eligibility_resolved",
        decisions["train_all_event_models"].notna().all(),
        decisions[["target_drug", "train_all_event_models"]].to_dict("records").__str__(),
    )
    add(
        "figure_created",
        (FIG_DIR / "multidrug_feasibility_matrix.png").exists(),
        "frozen chart contract",
    )
    return pd.DataFrame(checks)


def main() -> None:
    ensure_dirs()
    profile, source_frames = build_profile()
    decisions = build_drug_decisions(profile)
    save_csv(profile, OUT_DIR / "multidrug_feasibility_profile.csv")
    save_csv(decisions, OUT_DIR / "multidrug_modeling_decisions.csv")
    plot_feasibility(profile)
    checks = build_checks(profile, source_frames, decisions)
    save_csv(checks, QA_DIR / "feasibility_validation_checks.csv")
    failed = checks.loc[~checks["passed"]]
    summary = {
        "version": "multidrug_ablation_feasibility_v1",
        "frozen_plan": str(PLAN.relative_to(ROOT)) if PLAN.is_file() else None,
        "target_drugs": TARGET_DRUGS,
        "profile_cells": int(len(profile)),
        "all_event_full_replication_drugs": decisions.loc[
            decisions["full_all_event_replication"], "target_drug"
        ].tolist(),
        "first_event_training_drugs": decisions.loc[
            decisions["train_first_event_model"], "target_drug"
        ].tolist(),
        "recurrent_event_training_drugs": decisions.loc[
            decisions["train_recurrent_event_model"], "target_drug"
        ].tolist(),
        "all_nine_cells_meeting_threshold_drugs": decisions.loc[
            decisions["all_nine_cells_meet_threshold"], "target_drug"
        ].tolist(),
        "qa_checks_passed": int(checks["passed"].sum()),
        "qa_checks_total": int(len(checks)),
        "failed_checks": failed["check"].tolist(),
        "input_sha256": {path.name: sha256(path) for path in SOURCE_FILES.values()},
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
    }
    save_json(summary, QA_DIR / "feasibility_run_summary.json")
    if len(failed):
        raise RuntimeError(f"Feasibility audit failed QA: {failed.to_dict('records')}")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
