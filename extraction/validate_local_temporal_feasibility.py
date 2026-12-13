#!/usr/bin/env python3
"""Independent checks for the Local temporal feasibility audit."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.umask(0o077)

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "extraction" / "data" / "local_core2_v1"
MODEL_DIR = ROOT / "extraction" / "modeling" / "local_temporal_feasibility_v1"
QA_DIR = ROOT / "extraction" / "qa" / "local_temporal_feasibility_v1"
EVENTS_PATH = DATA_DIR / "events_local_v2.csv"
OUTCOMES_PATH = DATA_DIR / "outcomes_local_v2.csv"
MATRIX_PATH = ROOT / "extraction" / "model_matrix" / "core2_common_v1" / "matrix_local_hospital_index_14d.csv"
PLAN_PATH = ROOT / "output" / "study_design" / "local_temporal_validation_feasibility_plan.md"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def truth(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().str.strip().isin({"true", "1", "yes"})


def select_population(frame: pd.DataFrame, population: str) -> pd.DataFrame:
    sequence = pd.to_numeric(frame["event_sequence_all"], errors="raise")
    if population == "all_events":
        return frame
    if population == "first_event":
        return frame.loc[sequence.eq(1)]
    if population == "recurrent_event":
        return frame.loc[sequence.gt(1)]
    raise ValueError(population)


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    QA_DIR.chmod(0o700)
    specification = json.loads((MODEL_DIR / "analysis_spec.json").read_text())
    saved_profile = pd.read_csv(MODEL_DIR / "drug_period_feasibility.csv")
    saved_drift = pd.read_csv(MODEL_DIR / "drug_period_drift.csv")
    saved_quarterly = pd.read_csv(MODEL_DIR / "quarterly_drug_profile.csv")
    saved_overlap = pd.read_csv(MODEL_DIR / "patient_period_overlap.csv")
    saved_decisions = pd.read_csv(MODEL_DIR / "temporal_modeling_decisions.csv")
    saved_candidates = pd.read_csv(MODEL_DIR / "cutoff_candidate_profile.csv")
    saved_calendar = pd.read_csv(MODEL_DIR / "calendar_quarter_profile.csv")

    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    expected_hashes = specification["source_hashes"]
    current_hashes = {
        "events_local_v2.csv": digest(EVENTS_PATH),
        "outcomes_local_v2.csv": digest(OUTCOMES_PATH),
        "matrix_local_hospital_index_14d.csv": digest(MATRIX_PATH),
        **({"local_temporal_validation_feasibility_plan.md": digest(PLAN_PATH)} if PLAN_PATH.is_file() else {}),
    }
    add("source_hash_keys", set(expected_hashes) == set(current_hashes), "source inventory")
    for name, value in current_hashes.items():
        add(f"source_hash_{name}", expected_hashes.get(name) == value, value)

    events = pd.read_csv(EVENTS_PATH, low_memory=False)
    outcomes = pd.read_csv(OUTCOMES_PATH, low_memory=False)
    matrix = pd.read_csv(
        MATRIX_PATH,
        usecols=["analysis_event_id", "target_drug", "event_sequence_all", "outcome_r"],
        low_memory=False,
    )
    events["culture_time_t0"] = pd.to_datetime(events["culture_time_t0"], errors="coerce")
    events["index_14d_flag"] = truth(events["index_14d_flag"])
    events["event_sequence_all"] = pd.to_numeric(events["event_sequence_all"], errors="raise").astype(int)
    outcomes["target_drug_tested_flag"] = truth(outcomes["target_drug_tested_flag"])
    outcomes["target_ast_valid_flag"] = truth(outcomes["target_ast_valid_flag"])
    outcomes["outcome_r"] = pd.to_numeric(outcomes["outcome_r"], errors="coerce")
    index_events = events.loc[events["index_14d_flag"]].copy()
    cutoff = pd.Timestamp(specification["cutoff_selection"]["selected_cutoff"])

    # Re-select the cutoff independently from event times only.
    minimum = index_events["culture_time_t0"].min()
    maximum = index_events["culture_time_t0"].max()
    quarter_range = pd.period_range(minimum.to_period("Q"), maximum.to_period("Q"), freq="Q")
    total = len(index_events)
    eligible_candidates = []
    for quarter in quarter_range[1:]:
        boundary = quarter.start_time
        early_count = int(index_events["culture_time_t0"].lt(boundary).sum())
        early_days = (boundary - minimum).total_seconds() / 86400
        late_days = (maximum - boundary).total_seconds() / 86400
        if early_days >= 730.5 and late_days >= 365.25:
            eligible_candidates.append((abs(early_count / total - 0.70), -boundary.value, boundary))
    selected = sorted(eligible_candidates)[0][2]
    add("independent_cutoff_reselection", selected == cutoff, f"selected={selected}; saved={cutoff}")
    add(
        "cutoff_does_not_use_outcomes",
        specification["cutoff_selection"]["rule"].startswith("eligible calendar-quarter boundary"),
        specification["cutoff_selection"]["rule"],
    )
    saved_selected = saved_candidates.loc[truth(saved_candidates["selected_cutoff"])]
    add("one_saved_selected_cutoff", len(saved_selected) == 1, f"rows={len(saved_selected)}")
    add(
        "saved_cutoff_matches_spec",
        pd.Timestamp(saved_selected.iloc[0]["cutoff"]) == cutoff,
        str(saved_selected.iloc[0]["cutoff"]),
    )

    target_drugs = specification["target_drugs"]
    populations = specification["populations"]
    periods = specification["periods"]
    long = outcomes.loc[outcomes["target_drug"].isin(target_drugs)].merge(
        index_events[["analysis_event_id", "patient_id", "culture_time_t0", "event_sequence_all"]],
        on=["analysis_event_id", "patient_id"],
        how="inner",
        validate="many_to_one",
    )
    long["period"] = np.where(long["culture_time_t0"].lt(cutoff), periods[0], periods[1])
    long["quarter"] = long["culture_time_t0"].dt.to_period("Q").astype(str)
    long["valid_label"] = long["target_ast_valid_flag"] & long["outcome_r"].isin([0, 1])
    add("independent_long_six_slots", len(long) == len(index_events) * 6, f"rows={len(long)}")
    add("no_event_crosses_periods", long.groupby("analysis_event_id")["period"].nunique().eq(1).all(), "event period unique")

    maximum_numeric_difference = 0.0
    exact_columns = [
        "index_events",
        "index_patients",
        "tested_events",
        "valid_ast_events",
        "label_rows",
        "label_patients",
        "resistant",
        "nonresistant",
    ]
    numeric_columns = ["resistance_prevalence", "testing_rate", "valid_ast_rate"]
    for drug in target_drugs:
        for population in populations:
            population_frame = select_population(long.loc[long["target_drug"].eq(drug)], population)
            for period in periods:
                group = population_frame.loc[population_frame["period"].eq(period)]
                labels = group.loc[group["valid_label"]]
                recomputed = {
                    "index_events": group["analysis_event_id"].nunique(),
                    "index_patients": group["patient_id"].nunique(),
                    "tested_events": group["target_drug_tested_flag"].sum(),
                    "valid_ast_events": group["target_ast_valid_flag"].sum(),
                    "label_rows": len(labels),
                    "label_patients": labels["patient_id"].nunique(),
                    "resistant": labels["outcome_r"].sum(),
                    "nonresistant": len(labels) - labels["outcome_r"].sum(),
                    "resistance_prevalence": labels["outcome_r"].mean(),
                    "testing_rate": group["target_drug_tested_flag"].mean(),
                    "valid_ast_rate": group["target_ast_valid_flag"].mean(),
                }
                saved = saved_profile.loc[
                    saved_profile["target_drug"].eq(drug)
                    & saved_profile["population"].eq(population)
                    & saved_profile["period"].eq(period)
                ].iloc[0]
                exact_match = all(int(saved[column]) == int(recomputed[column]) for column in exact_columns)
                add(f"profile_counts_{drug}_{population}_{period}", exact_match, f"rows={recomputed['label_rows']}; R={recomputed['resistant']}")
                differences = [abs(float(saved[column]) - float(recomputed[column])) for column in numeric_columns]
                maximum_numeric_difference = max(maximum_numeric_difference, *differences)

    # Reconcile early+late and first+recurrent arithmetic.
    for drug in target_drugs:
        matrix_drug = matrix.loc[matrix["target_drug"].eq(drug)]
        for population in populations:
            source = select_population(matrix_drug, population)
            saved = saved_profile.loc[
                saved_profile["target_drug"].eq(drug) & saved_profile["population"].eq(population)
            ]
            add(
                f"matrix_rows_R_{drug}_{population}",
                int(saved["label_rows"].sum()) == len(source)
                and int(saved["resistant"].sum()) == int(pd.to_numeric(source["outcome_r"]).sum()),
                f"rows={len(source)}; R={int(pd.to_numeric(source['outcome_r']).sum())}",
            )
        all_cells = saved_profile.loc[saved_profile["target_drug"].eq(drug) & saved_profile["population"].eq("all_events")].set_index("period")
        first_cells = saved_profile.loc[saved_profile["target_drug"].eq(drug) & saved_profile["population"].eq("first_event")].set_index("period")
        recurrent_cells = saved_profile.loc[saved_profile["target_drug"].eq(drug) & saved_profile["population"].eq("recurrent_event")].set_index("period")
        for period in periods:
            add(
                f"first_recurrent_add_{drug}_{period}",
                int(first_cells.loc[period, "label_rows"] + recurrent_cells.loc[period, "label_rows"])
                == int(all_cells.loc[period, "label_rows"])
                and int(first_cells.loc[period, "resistant"] + recurrent_cells.loc[period, "resistant"])
                == int(all_cells.loc[period, "resistant"]),
                f"all_rows={int(all_cells.loc[period, 'label_rows'])}",
            )

    add("profile_numeric_recomputation", maximum_numeric_difference <= 1e-12, f"max_diff={maximum_numeric_difference:.3g}")

    # Independent drift and overlap checks.
    drift_maximum = 0.0
    overlap_exact = True
    for drug in target_drugs:
        for population in populations:
            cells = saved_profile.loc[
                saved_profile["target_drug"].eq(drug) & saved_profile["population"].eq(population)
            ].set_index("period")
            expected_change = cells.loc[periods[1], "resistance_prevalence"] - cells.loc[periods[0], "resistance_prevalence"]
            saved_change = saved_drift.loc[
                saved_drift["target_drug"].eq(drug) & saved_drift["population"].eq(population),
                "resistance_prevalence_change",
            ].iloc[0]
            drift_maximum = max(drift_maximum, abs(float(expected_change) - float(saved_change)))
            frame = select_population(long.loc[long["target_drug"].eq(drug) & long["valid_label"]], population)
            early = set(frame.loc[frame["period"].eq(periods[0]), "patient_id"])
            late = set(frame.loc[frame["period"].eq(periods[1]), "patient_id"])
            saved_overlap_row = saved_overlap.loc[
                saved_overlap["target_drug"].eq(drug) & saved_overlap["population"].eq(population)
            ].iloc[0]
            overlap_exact &= (
                int(saved_overlap_row["early_patients"]) == len(early)
                and int(saved_overlap_row["late_patients"]) == len(late)
                and int(saved_overlap_row["overlap_patients"]) == len(early & late)
                and int(saved_overlap_row["late_new_patients"]) == len(late - early)
            )
    add("drift_recomputation", drift_maximum <= 1e-12, f"max_diff={drift_maximum:.3g}")
    add("patient_overlap_recomputation", overlap_exact, "all drug-population cells")

    add(
        "quarterly_rows_cover_all_cells",
        len(saved_quarterly) == len(saved_calendar) * len(target_drugs) * len(populations),
        f"rows={len(saved_quarterly)}",
    )
    add(
        "quarterly_small_cell_suppression",
        saved_quarterly.loc[~truth(saved_quarterly["resistance_rate_reportable"]), "resistance_prevalence"].isna().all(),
        "non-reportable quarterly rates are null",
    )
    add(
        "calendar_quarter_event_sum",
        int(saved_calendar["index_events"].sum()) == len(index_events),
        f"sum={int(saved_calendar['index_events'].sum())}",
    )

    expected_decisions = {}
    for drug in target_drugs:
        cells = saved_profile.loc[saved_profile["target_drug"].eq(drug)]
        all_ready = bool(cells.loc[cells["population"].eq("all_events"), "meets_frozen_threshold"].all())
        first_ready = bool(cells.loc[cells["population"].eq("first_event"), "meets_frozen_threshold"].all())
        recurrent_ready = bool(cells.loc[cells["population"].eq("recurrent_event"), "meets_frozen_threshold"].all())
        expected_decisions[drug] = "full_temporal_path" if all_ready and first_ready and recurrent_ready else "all_events_temporal_path" if all_ready else "descriptive_only"
    actual_decisions = saved_decisions.set_index("target_drug")["temporal_validation_decision"].to_dict()
    add("decision_recomputation", expected_decisions == actual_decisions, str(actual_decisions))

    forbidden = {"patient_id", "analysis_event_id", "culture_id", "encounter_id"}
    aggregate_files = [
        MODEL_DIR / "cutoff_candidate_profile.csv",
        MODEL_DIR / "calendar_quarter_profile.csv",
        MODEL_DIR / "drug_period_feasibility.csv",
        MODEL_DIR / "drug_period_drift.csv",
        MODEL_DIR / "quarterly_drug_profile.csv",
        MODEL_DIR / "patient_period_overlap.csv",
        MODEL_DIR / "temporal_modeling_decisions.csv",
    ]
    safe = True
    for path in aggregate_files:
        safe &= not bool(forbidden.intersection(pd.read_csv(path, nrows=0).columns))
    add("aggregate_outputs_exclude_identifiers", safe, f"files={len(aggregate_files)}")
    figures = [
        MODEL_DIR / "figures" / "quarterly_volume_and_ast_coverage.png",
        MODEL_DIR / "figures" / "late_period_resistant_event_counts.png",
        MODEL_DIR / "figures" / "early_late_resistance_prevalence.png",
    ]
    add("figures_present_nonempty", all(path.exists() and path.stat().st_size > 1000 for path in figures), f"files={len(figures)}")

    frame = pd.DataFrame(checks)
    frame.to_csv(QA_DIR / "independent_validation_checks.csv", index=False)
    (QA_DIR / "independent_validation_checks.csv").chmod(0o600)
    summary = {
        "checks_passed": int(frame["passed"].sum()),
        "checks_total": int(len(frame)),
        "failed_checks": frame.loc[~frame["passed"], "check"].tolist(),
        "maximum_profile_numeric_difference": maximum_numeric_difference,
        "maximum_drift_difference": drift_maximum,
        "confidence_assessment": "share_with_caveats" if frame["passed"].all() else "needs_revision",
    }
    (QA_DIR / "independent_validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    (QA_DIR / "independent_validation_summary.json").chmod(0o600)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

