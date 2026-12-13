#!/usr/bin/env python3
"""Audit Local Hospital feasibility for calibration and temporal validation."""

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
DATA_DIR = ROOT / "extraction" / "data" / "local_core2_v1"
MATRIX_PATH = (
    ROOT
    / "extraction"
    / "model_matrix"
    / "core2_common_v1"
    / "matrix_local_hospital_index_14d.csv"
)
EVENTS_PATH = DATA_DIR / "events_local_v2.csv"
OUTCOMES_PATH = DATA_DIR / "outcomes_local_v2.csv"
PLAN_PATH = (
    ROOT
    / "output"
    / "study_design"
    / "local_temporal_validation_feasibility_plan.md"
)
OUT_DIR = ROOT / "extraction" / "modeling" / "local_temporal_feasibility_v1"
QA_DIR = ROOT / "extraction" / "qa" / "local_temporal_feasibility_v1"
FIG_DIR = OUT_DIR / "figures"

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
PERIODS = ["early_calibration", "late_temporal_test"]
EARLY_TARGET_SHARE = 0.70
MIN_EARLY_DAYS = 365.25 * 2
MIN_LATE_DAYS = 365.25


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


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def population_mask(frame: pd.DataFrame, population: str) -> pd.Series:
    sequence = pd.to_numeric(frame["event_sequence_all"], errors="raise")
    if population == "all_events":
        return pd.Series(True, index=frame.index)
    if population == "first_event":
        return sequence.eq(1)
    if population == "recurrent_event":
        return sequence.gt(1)
    raise ValueError(population)


def thresholds(population: str, period: str) -> dict[str, int]:
    if population == "all_events" and period == "early_calibration":
        return {"label_rows": 500, "resistant": 100, "nonresistant": 100, "label_patients": 300}
    if population == "all_events":
        return {"label_rows": 300, "resistant": 50, "nonresistant": 50, "label_patients": 200}
    if period == "early_calibration":
        return {"label_rows": 200, "resistant": 50, "nonresistant": 50, "label_patients": 0}
    return {"label_rows": 150, "resistant": 30, "nonresistant": 30, "label_patients": 0}


def reporting_status(row: dict, minimums: dict[str, int]) -> tuple[bool, str]:
    meets = all(int(row[key]) >= value for key, value in minimums.items())
    minimum_class = min(int(row["resistant"]), int(row["nonresistant"]))
    if minimum_class < 20:
        status = "suppress_auc"
    elif minimum_class < 30:
        status = "sparse_exploratory"
    elif meets:
        status = "meets_frozen_threshold"
    else:
        status = "exploratory_below_threshold"
    return meets, status


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    events = pd.read_csv(EVENTS_PATH, low_memory=False)
    outcomes = pd.read_csv(OUTCOMES_PATH, low_memory=False)
    matrix = pd.read_csv(
        MATRIX_PATH,
        usecols=[
            "analysis_event_id",
            "patient_id",
            "target_drug",
            "event_sequence_all",
            "outcome_r",
            "culture_time_t0",
        ],
        low_memory=False,
    )
    events["culture_time_t0"] = pd.to_datetime(events["culture_time_t0"], errors="coerce")
    events["event_sequence_all"] = pd.to_numeric(events["event_sequence_all"], errors="raise").astype(int)
    events["index_14d_flag"] = bool_series(events["index_14d_flag"])
    outcomes["target_drug_tested_flag"] = bool_series(outcomes["target_drug_tested_flag"])
    outcomes["target_ast_valid_flag"] = bool_series(outcomes["target_ast_valid_flag"])
    outcomes["outcome_r"] = pd.to_numeric(outcomes["outcome_r"], errors="coerce")
    matrix["culture_time_t0"] = pd.to_datetime(matrix["culture_time_t0"], errors="coerce")
    matrix["event_sequence_all"] = pd.to_numeric(matrix["event_sequence_all"], errors="raise").astype(int)
    matrix["outcome_r"] = pd.to_numeric(matrix["outcome_r"], errors="raise").astype(int)
    return events, outcomes, matrix


def select_cutoff(index_events: pd.DataFrame) -> tuple[pd.Timestamp, pd.DataFrame]:
    minimum = index_events["culture_time_t0"].min()
    maximum = index_events["culture_time_t0"].max()
    quarters = pd.period_range(minimum.to_period("Q"), maximum.to_period("Q"), freq="Q")
    rows = []
    total = int(index_events["analysis_event_id"].nunique())
    for quarter in quarters[1:]:
        cutoff = quarter.start_time
        early = index_events.loc[index_events["culture_time_t0"].lt(cutoff)]
        late = index_events.loc[index_events["culture_time_t0"].ge(cutoff)]
        early_events = int(early["analysis_event_id"].nunique())
        late_events = int(late["analysis_event_id"].nunique())
        early_days = float((cutoff - minimum).total_seconds() / 86400)
        late_days = float((maximum - cutoff).total_seconds() / 86400)
        eligible = early_days >= MIN_EARLY_DAYS and late_days >= MIN_LATE_DAYS
        rows.append(
            {
                "cutoff": cutoff,
                "early_events": early_events,
                "late_events": late_events,
                "early_share": early_events / total,
                "distance_from_70_percent": abs(early_events / total - EARLY_TARGET_SHARE),
                "early_span_days": early_days,
                "late_span_days": late_days,
                "duration_eligible": bool(eligible),
            }
        )
    candidates = pd.DataFrame(rows)
    eligible = candidates.loc[candidates["duration_eligible"]].copy()
    if eligible.empty:
        raise RuntimeError("No quarter boundary satisfies the frozen duration criteria")
    selected = eligible.sort_values(
        ["distance_from_70_percent", "cutoff"], ascending=[True, False]
    ).iloc[0]
    cutoff = pd.Timestamp(selected["cutoff"])
    candidates["selected_cutoff"] = candidates["cutoff"].eq(cutoff)
    return cutoff, candidates


def build_calendar_profile(index_events: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    minimum = index_events["culture_time_t0"].min()
    maximum = index_events["culture_time_t0"].max()
    quarters = pd.period_range(minimum.to_period("Q"), maximum.to_period("Q"), freq="Q")
    rows = []
    for quarter in quarters:
        subset = index_events.loc[index_events["culture_time_t0"].dt.to_period("Q").eq(quarter)]
        quarter_start = quarter.start_time
        quarter_end = quarter.end_time
        if quarter == quarters[0]:
            completeness = "first_partial_quarter"
        elif quarter == quarters[-1]:
            completeness = "last_partial_quarter"
        else:
            completeness = "interior_full_calendar_quarter"
        rows.append(
            {
                "quarter": str(quarter),
                "quarter_start": quarter_start,
                "quarter_end": quarter_end,
                "period": "early_calibration" if quarter_start < cutoff else "late_temporal_test",
                "calendar_completeness": completeness,
                "index_events": int(subset["analysis_event_id"].nunique()),
                "patients": int(subset["patient_id"].nunique()),
                "first_observed_t0": subset["culture_time_t0"].min(),
                "last_observed_t0": subset["culture_time_t0"].max(),
            }
        )
    return pd.DataFrame(rows)


def build_long_frame(
    index_events: pd.DataFrame, outcomes: pd.DataFrame, cutoff: pd.Timestamp
) -> pd.DataFrame:
    event_columns = [
        "analysis_event_id",
        "patient_id",
        "culture_time_t0",
        "event_sequence_all",
        "patient_link_confidence",
        "longitudinal_link_flag",
    ]
    long = outcomes.loc[outcomes["target_drug"].isin(TARGET_DRUGS)].merge(
        index_events[event_columns],
        on=["analysis_event_id", "patient_id"],
        how="inner",
        validate="many_to_one",
    )
    long["period"] = np.where(
        long["culture_time_t0"].lt(cutoff), "early_calibration", "late_temporal_test"
    )
    long["quarter"] = long["culture_time_t0"].dt.to_period("Q").astype(str)
    long["valid_label"] = (
        long["target_ast_valid_flag"] & long["outcome_r"].isin([0, 1])
    )
    return long


def aggregate_profile(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for drug in TARGET_DRUGS:
        drug_frame = long.loc[long["target_drug"].eq(drug)]
        for population in POPULATIONS:
            pop = drug_frame.loc[population_mask(drug_frame, population)]
            for period in PERIODS:
                group = pop.loc[pop["period"].eq(period)]
                labels = group.loc[group["valid_label"]]
                resistant = int(labels["outcome_r"].sum())
                row = {
                    "target_drug": drug,
                    "population": population,
                    "period": period,
                    "index_events": int(group["analysis_event_id"].nunique()),
                    "index_patients": int(group["patient_id"].nunique()),
                    "tested_events": int(group["target_drug_tested_flag"].sum()),
                    "valid_ast_events": int(group["target_ast_valid_flag"].sum()),
                    "label_rows": int(len(labels)),
                    "label_patients": int(labels["patient_id"].nunique()),
                    "resistant": resistant,
                    "nonresistant": int(len(labels) - resistant),
                    "resistance_prevalence": float(labels["outcome_r"].mean()) if len(labels) else np.nan,
                    "testing_rate": float(group["target_drug_tested_flag"].mean()) if len(group) else np.nan,
                    "valid_ast_rate": float(group["target_ast_valid_flag"].mean()) if len(group) else np.nan,
                }
                minimums = thresholds(population, period)
                meets, status = reporting_status(row, minimums)
                row.update(
                    {
                        "minimum_label_rows": minimums["label_rows"],
                        "minimum_resistant": minimums["resistant"],
                        "minimum_nonresistant": minimums["nonresistant"],
                        "minimum_label_patients": minimums["label_patients"],
                        "meets_frozen_threshold": meets,
                        "reporting_status": status,
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows)


def drift_level(value: float) -> str:
    absolute = abs(value)
    if absolute >= 0.10:
        return "high"
    if absolute >= 0.05:
        return "moderate"
    return "low"


def build_drift(profile: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for drug in TARGET_DRUGS:
        for population in POPULATIONS:
            subset = profile.loc[
                profile["target_drug"].eq(drug) & profile["population"].eq(population)
            ].set_index("period")
            early = subset.loc["early_calibration"]
            late = subset.loc["late_temporal_test"]
            prevalence_change = float(late["resistance_prevalence"] - early["resistance_prevalence"])
            testing_change = float(late["valid_ast_rate"] - early["valid_ast_rate"])
            rows.append(
                {
                    "target_drug": drug,
                    "population": population,
                    "early_resistance_prevalence": early["resistance_prevalence"],
                    "late_resistance_prevalence": late["resistance_prevalence"],
                    "resistance_prevalence_change": prevalence_change,
                    "resistance_drift_level": drift_level(prevalence_change),
                    "early_valid_ast_rate": early["valid_ast_rate"],
                    "late_valid_ast_rate": late["valid_ast_rate"],
                    "valid_ast_rate_change": testing_change,
                    "testing_drift_level": drift_level(testing_change),
                }
            )
    return pd.DataFrame(rows)


def build_quarterly(long: pd.DataFrame) -> pd.DataFrame:
    quarter_order = sorted(long["quarter"].unique(), key=lambda value: pd.Period(value, freq="Q"))
    rows = []
    for quarter in quarter_order:
        quarter_frame = long.loc[long["quarter"].eq(quarter)]
        for drug in TARGET_DRUGS:
            drug_frame = quarter_frame.loc[quarter_frame["target_drug"].eq(drug)]
            for population in POPULATIONS:
                group = drug_frame.loc[population_mask(drug_frame, population)]
                labels = group.loc[group["valid_label"]]
                resistant = int(labels["outcome_r"].sum())
                nonresistant = int(len(labels) - resistant)
                rate_reportable = len(labels) >= 20 and resistant >= 5 and nonresistant >= 5
                rows.append(
                    {
                        "quarter": quarter,
                        "target_drug": drug,
                        "population": population,
                        "period": group["period"].iloc[0] if len(group) else None,
                        "index_events": int(group["analysis_event_id"].nunique()),
                        "patients": int(group["patient_id"].nunique()),
                        "tested_events": int(group["target_drug_tested_flag"].sum()),
                        "valid_ast_events": int(group["target_ast_valid_flag"].sum()),
                        "resistant": resistant,
                        "nonresistant": nonresistant,
                        "valid_ast_rate": float(group["target_ast_valid_flag"].mean()) if len(group) else np.nan,
                        "resistance_rate_reportable": bool(rate_reportable),
                        "resistance_prevalence": float(labels["outcome_r"].mean()) if rate_reportable else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def build_patient_overlap(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for drug in TARGET_DRUGS:
        drug_frame = long.loc[long["target_drug"].eq(drug) & long["valid_label"]]
        for population in POPULATIONS:
            group = drug_frame.loc[population_mask(drug_frame, population)]
            early = set(group.loc[group["period"].eq("early_calibration"), "patient_id"])
            late = set(group.loc[group["period"].eq("late_temporal_test"), "patient_id"])
            overlap = early & late
            new_late = late - early
            rows.append(
                {
                    "target_drug": drug,
                    "population": population,
                    "early_patients": len(early),
                    "late_patients": len(late),
                    "overlap_patients": len(overlap),
                    "late_new_patients": len(new_late),
                    "late_new_patient_rate": len(new_late) / len(late) if late else np.nan,
                }
            )
    return pd.DataFrame(rows)


def build_decisions(profile: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for drug in TARGET_DRUGS:
        subset = profile.loc[profile["target_drug"].eq(drug)]
        all_ready = bool(
            subset.loc[subset["population"].eq("all_events"), "meets_frozen_threshold"].all()
        )
        first_ready = bool(
            subset.loc[subset["population"].eq("first_event"), "meets_frozen_threshold"].all()
        )
        recurrent_ready = bool(
            subset.loc[subset["population"].eq("recurrent_event"), "meets_frozen_threshold"].all()
        )
        if all_ready and first_ready and recurrent_ready:
            decision = "full_temporal_path"
        elif all_ready:
            decision = "all_events_temporal_path"
        else:
            decision = "descriptive_only"
        rows.append(
            {
                "target_drug": drug,
                "all_events_ready": all_ready,
                "first_event_ready": first_ready,
                "recurrent_event_ready": recurrent_ready,
                "cells_meeting_threshold": int(subset["meets_frozen_threshold"].sum()),
                "cells_total": int(len(subset)),
                "temporal_validation_decision": decision,
                "eligible_for_calibration_stage": decision != "descriptive_only",
            }
        )
    return pd.DataFrame(rows)


def plot_quarterly(calendar: pd.DataFrame, quarterly: pd.DataFrame, cutoff: pd.Timestamp) -> None:
    quarter_labels = calendar["quarter"].tolist()
    x = np.arange(len(quarter_labels))
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.5), sharex=True)
    axes[0].bar(x, calendar["index_events"], color="#2878B5", edgecolor="#183B56", linewidth=0.6)
    axes[0].set_ylabel("Index events")
    axes[0].set_title("Local 14-day index events by calendar quarter")
    axes[0].grid(axis="y", alpha=0.22)
    all_events = quarterly.loc[quarterly["population"].eq("all_events")]
    palette = ["#2878B5", "#DDAA33", "#E07A3F", "#7A9A39", "#C65A87", "#6B6ECF"]
    for color, drug in zip(palette, TARGET_DRUGS):
        subset = all_events.loc[all_events["target_drug"].eq(drug)].set_index("quarter").reindex(quarter_labels)
        axes[1].plot(x, subset["valid_ast_rate"], marker="o", markersize=3, linewidth=1.5, color=color, label=DRUG_LABELS[drug])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Valid AST coverage")
    axes[1].set_title("Drug-specific valid AST coverage by calendar quarter")
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.37))
    cutoff_period = str(cutoff.to_period("Q"))
    if cutoff_period in quarter_labels:
        cutoff_x = quarter_labels.index(cutoff_period) - 0.5
        for axis in axes:
            axis.axvline(cutoff_x, color="#202428", linestyle="--", linewidth=1.2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(quarter_labels, rotation=45, ha="right")
    fig.suptitle("Local Hospital temporal data coverage", fontsize=15, fontweight="bold")
    fig.text(0.01, 0.01, "Dashed line: frozen temporal cutoff. First and last quarters are partial calendar quarters.", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    path = FIG_DIR / "quarterly_volume_and_ast_coverage.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    path.chmod(0o600)


def plot_late_resistant(profile: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8), sharey=False)
    late = profile.loc[profile["period"].eq("late_temporal_test")]
    palette = ["#2878B5", "#4E95C4", "#74ADD2", "#9AC5E0", "#BFDDEC", "#DCECF5"]
    for axis, population in zip(axes, POPULATIONS):
        subset = late.loc[late["population"].eq(population)].set_index("target_drug").reindex(TARGET_DRUGS)
        bars = axis.bar(np.arange(len(TARGET_DRUGS)), subset["resistant"], color=palette, edgecolor="#183B56", linewidth=0.7)
        threshold = 50 if population == "all_events" else 30
        axis.axhline(threshold, color="#202428", linestyle="--", linewidth=1.2)
        axis.set_xticks(np.arange(len(TARGET_DRUGS)))
        axis.set_xticklabels([DRUG_LABELS[d].replace("/", "/\n") for d in TARGET_DRUGS], rotation=45, ha="right", fontsize=8)
        axis.set_title(population.replace("_", " ").title())
        axis.set_ylabel("Resistant events")
        axis.grid(axis="y", alpha=0.20)
        for bar, value in zip(bars, subset["resistant"]):
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(2, subset["resistant"].max() * 0.015), f"{int(value)}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Late-period resistant events versus frozen minimum", fontsize=15, fontweight="bold")
    fig.text(0.01, 0.01, "Dashed threshold: R≥50 for all events; R≥30 for first and recurrent events.", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    path = FIG_DIR / "late_period_resistant_event_counts.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    path.chmod(0o600)


def plot_prevalence_drift(drift: pd.DataFrame) -> None:
    subset = drift.loc[drift["population"].eq("all_events")].set_index("target_drug").reindex(TARGET_DRUGS)
    y = np.arange(len(TARGET_DRUGS))
    fig, axis = plt.subplots(figsize=(10.5, 6.5))
    for index, drug in enumerate(TARGET_DRUGS):
        early = subset.loc[drug, "early_resistance_prevalence"]
        late = subset.loc[drug, "late_resistance_prevalence"]
        axis.plot([early, late], [index, index], color="#AAB4BC", linewidth=2)
        axis.scatter(early, index, s=58, color="#2878B5", edgecolor="#183B56", label="Early calibration" if index == 0 else None, zorder=3)
        axis.scatter(late, index, s=58, facecolor="white", edgecolor="#E07A3F", linewidth=2, label="Late temporal test" if index == 0 else None, zorder=3)
        axis.text(late + 0.012, index, f"{late:.1%}", va="center", fontsize=8)
    axis.set_yticks(y)
    axis.set_yticklabels([DRUG_LABELS[d] for d in TARGET_DRUGS])
    axis.invert_yaxis()
    axis.set_xlim(0, min(1.0, max(subset["early_resistance_prevalence"].max(), subset["late_resistance_prevalence"].max()) + 0.12))
    axis.set_xlabel("Resistance prevalence among valid AST events")
    axis.set_title("Early versus late resistance prevalence (all events)")
    axis.grid(axis="x", alpha=0.22)
    axis.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    path = FIG_DIR / "early_late_resistance_prevalence.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    path.chmod(0o600)


def build_checks(
    events: pd.DataFrame,
    outcomes: pd.DataFrame,
    index_events: pd.DataFrame,
    matrix: pd.DataFrame,
    long: pd.DataFrame,
    cutoff: pd.Timestamp,
    candidates: pd.DataFrame,
    profile: pd.DataFrame,
) -> pd.DataFrame:
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    add("events_key_unique", events["analysis_event_id"].is_unique, f"rows={len(events)}")
    add(
        "outcome_event_drug_key_unique",
        not outcomes.duplicated(["analysis_event_id", "target_drug"]).any(),
        f"rows={len(outcomes)}",
    )
    slots = outcomes.groupby("analysis_event_id").size()
    add("eight_outcome_slots_per_event", slots.eq(8).all(), str(slots.value_counts().to_dict()))
    add("index_t0_complete", index_events["culture_time_t0"].notna().all(), f"rows={len(index_events)}")
    add("index_event_key_unique", index_events["analysis_event_id"].is_unique, f"rows={len(index_events)}")
    add("selected_cutoff_exists", int(candidates["selected_cutoff"].sum()) == 1, cutoff.isoformat())
    selected = candidates.loc[candidates["selected_cutoff"]].iloc[0]
    add(
        "selected_cutoff_duration_eligible",
        bool(selected["duration_eligible"]),
        f"early_days={selected['early_span_days']:.1f}; late_days={selected['late_span_days']:.1f}",
    )
    add(
        "periods_partition_index_events",
        int(long.groupby("period")["analysis_event_id"].nunique().sum()) == len(index_events),
        str(long.groupby("period")["analysis_event_id"].nunique().to_dict()),
    )
    first_events = int(index_events["event_sequence_all"].eq(1).sum())
    recurrent = int(index_events["event_sequence_all"].gt(1).sum())
    add("first_recurrent_partition", first_events + recurrent == len(index_events), f"first={first_events}; recurrent={recurrent}")
    add(
        "long_has_six_slots_per_index_event",
        long.groupby("analysis_event_id").size().eq(len(TARGET_DRUGS)).all(),
        str(long.groupby("analysis_event_id").size().value_counts().to_dict()),
    )
    matrix = matrix.loc[matrix["target_drug"].isin(TARGET_DRUGS)]
    for drug in TARGET_DRUGS:
        for population in POPULATIONS:
            source = matrix.loc[matrix["target_drug"].eq(drug) & population_mask(matrix, population)]
            observed = profile.loc[
                profile["target_drug"].eq(drug) & profile["population"].eq(population)
            ]
            add(
                f"matrix_reconciliation_{drug}_{population}",
                int(observed["label_rows"].sum()) == len(source)
                and int(observed["resistant"].sum()) == int(source["outcome_r"].sum()),
                f"profile_rows={int(observed['label_rows'].sum())}; matrix_rows={len(source)}; "
                f"profile_R={int(observed['resistant'].sum())}; matrix_R={int(source['outcome_r'].sum())}",
            )
    for drug in TARGET_DRUGS:
        cells = profile.loc[profile["target_drug"].eq(drug)]
        add(
            f"six_period_population_cells_{drug}",
            len(cells) == 6 and not cells.duplicated(["population", "period"]).any(),
            f"cells={len(cells)}",
        )
    return pd.DataFrame(checks)


def main() -> None:
    ensure_dirs()
    events, outcomes, matrix = load_inputs()
    index_events = events.loc[events["index_14d_flag"]].copy()
    cutoff, candidates = select_cutoff(index_events)
    calendar = build_calendar_profile(index_events, cutoff)
    long = build_long_frame(index_events, outcomes, cutoff)
    profile = aggregate_profile(long)
    drift = build_drift(profile)
    quarterly = build_quarterly(long)
    overlap = build_patient_overlap(long)
    decisions = build_decisions(profile)
    checks = build_checks(events, outcomes, index_events, matrix, long, cutoff, candidates, profile)

    save_csv(candidates, OUT_DIR / "cutoff_candidate_profile.csv")
    save_csv(calendar, OUT_DIR / "calendar_quarter_profile.csv")
    save_csv(profile, OUT_DIR / "drug_period_feasibility.csv")
    save_csv(drift, OUT_DIR / "drug_period_drift.csv")
    save_csv(quarterly, OUT_DIR / "quarterly_drug_profile.csv")
    save_csv(overlap, OUT_DIR / "patient_period_overlap.csv")
    save_csv(decisions, OUT_DIR / "temporal_modeling_decisions.csv")
    save_csv(checks, QA_DIR / "validation_checks.csv")

    selected = candidates.loc[candidates["selected_cutoff"]].iloc[0]
    specification = {
        "analysis": "Local Hospital temporal validation feasibility audit",
        "target_drugs": TARGET_DRUGS,
        "populations": POPULATIONS,
        "periods": PERIODS,
        "cutoff_selection": {
            "rule": "eligible calendar-quarter boundary closest to 70% early events; ties choose later",
            "minimum_early_days": MIN_EARLY_DAYS,
            "minimum_late_days": MIN_LATE_DAYS,
            "selected_cutoff": cutoff.isoformat(),
            "early_event_share": float(selected["early_share"]),
        },
        "data_range": {
            "minimum_t0": index_events["culture_time_t0"].min().isoformat(),
            "maximum_t0": index_events["culture_time_t0"].max().isoformat(),
            "index_events": int(len(index_events)),
            "patients": int(index_events["patient_id"].nunique()),
        },
        "thresholds": {
            population: {period: thresholds(population, period) for period in PERIODS}
            for population in POPULATIONS
        },
        "source_hashes": {
            "events_local_v2.csv": sha256(EVENTS_PATH),
            "outcomes_local_v2.csv": sha256(OUTCOMES_PATH),
            "matrix_local_hospital_index_14d.csv": sha256(MATRIX_PATH),
            **({"local_temporal_validation_feasibility_plan.md": sha256(PLAN_PATH)} if PLAN_PATH.is_file() else {}),
        },
        "privacy": "aggregate outputs only; no patient or event identifiers exported",
    }
    save_json(specification, OUT_DIR / "analysis_spec.json")
    summary = {
        "selected_cutoff": cutoff.isoformat(),
        "early_event_share": float(selected["early_share"]),
        "index_events": int(len(index_events)),
        "patients": int(index_events["patient_id"].nunique()),
        "qa_checks_passed": int(checks["passed"].sum()),
        "qa_checks_total": int(len(checks)),
        "failed_checks": checks.loc[~checks["passed"], "check"].tolist(),
        "decisions": decisions.set_index("target_drug")["temporal_validation_decision"].to_dict(),
    }
    save_json(summary, QA_DIR / "run_summary.json")

    plot_quarterly(calendar, quarterly, cutoff)
    plot_late_resistant(profile)
    plot_prevalence_drift(drift)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

