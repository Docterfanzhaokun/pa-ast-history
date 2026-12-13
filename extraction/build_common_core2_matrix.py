#!/usr/bin/env python3
"""Build harmonized event-drug modeling matrices for the three cohorts.

The default output uses the 14-day index definition and an independent 30-day
build is supported for sensitivity analysis. Each row is one eligible index
culture and one target drug with a valid S/I/R result. Identifier, split,
quality, and label columns are retained for reproducibility but are explicitly
excluded from the model feature list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


WINDOWS = ["7d", "30d", "90d", "180d", "365d", "730d", "all_prior"]
COUNT_WINDOWS = ["30d", "90d", "365d", "all_prior"]
EXPOSURE_GROUPS = [
    "any_recorded_antimicrobial",
    "antipseudomonal_beta_lactam",
    "carbapenem",
    "fluoroquinolone",
    "aminoglycoside",
    "anti_mrsa",
    "meropenem",
    "imipenem",
    "ceftazidime",
    "cefepime",
    "piperacillin_tazobactam",
    "ciprofloxacin",
    "tobramycin",
    "amikacin",
]
TARGET_DRUGS = [
    "meropenem",
    "imipenem",
    "ceftazidime",
    "cefepime",
    "piperacillin_tazobactam",
    "ciprofloxacin",
    "tobramycin",
    "amikacin",
]

SOURCE_CONFIG = {
    "armd_mgb": {
        "events": "events_armd.csv",
        "outcomes": "outcomes_armd.csv",
        "prior_ast": "prior_ast_armd.csv",
        "prior_abx": "prior_abx_armd.csv",
        "role": "development",
    },
    "mimiciv": {
        "events": "events_mimic.csv",
        "outcomes": "outcomes_mimic.csv",
        "prior_ast": "prior_ast_mimic.csv",
        "prior_abx": "prior_abx_mimic.csv",
        "role": "external_validation_a",
    },
    "local_hospital": {
        "events": "local_core2_v1/events_local_v2.csv",
        "outcomes": "local_core2_v1/outcomes_local_v2.csv",
        "prior_ast": "local_core2_v1/prior_ast_local_v2.csv",
        "prior_abx": "local_core2_v1/prior_abx_local.csv",
        "role": "external_validation_b",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "model_matrix" / "core2_common_v1",
    )
    parser.add_argument(
        "--qa-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "qa" / "core2_common_v1",
    )
    parser.add_argument("--index-window", choices=["14d", "30d"], default="14d")
    return parser.parse_args()


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype("string").str.lower().isin(["true", "t", "1"])


def digest(value: str, length: int = 24) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def patient_fold(source: str, patient_id: str, folds: int = 5) -> int:
    return int(digest(f"core2-fold-v1|{source}|{patient_id}", 12), 16) % folds


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        dtype={
            "source_database": "string",
            "patient_id": "string",
            "encounter_id": "string",
            "culture_id": "string",
            "analysis_event_id": "string",
            "target_drug": "string",
            "window_label": "string",
            "exposure_group": "string",
        },
        low_memory=False,
    )


def flatten_columns(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    output = frame.copy()
    output.columns = [
        prefix + "__" + "__".join(str(part) for part in column if str(part) != "")
        if isinstance(column, tuple)
        else prefix + "__" + str(column)
        for column in output.columns
    ]
    return output


def build_ast_features(prior_ast: pd.DataFrame) -> pd.DataFrame:
    history = prior_ast.copy()
    numeric_columns = [
        "prior_ast_event_count",
        "prior_ast_r_count",
        "prior_ast_r_rate",
        "prior_pa_ast_event_count",
        "prior_pa_ast_r_count",
        "prior_pa_ast_r_rate",
    ]
    for column in numeric_columns + ["days_since_last_ast"]:
        history[column] = pd.to_numeric(history[column], errors="coerce")
    history = history[history["window_label"].isin(WINDOWS)]
    wide = history.pivot_table(
        index=["analysis_event_id", "target_drug"],
        columns="window_label",
        values=numeric_columns,
        aggfunc="first",
    )
    wide = flatten_columns(wide, "ast").reset_index()

    all_prior = history[history["window_label"].eq("all_prior")].copy()
    if "last_pa_ast" not in all_prior.columns and "last_same_event_pa_ast" in all_prior.columns:
        all_prior["last_pa_ast"] = all_prior["last_same_event_pa_ast"]
    for column in ["last_ast", "last_pa_ast"]:
        all_prior[column] = all_prior.get(column, pd.Series(index=all_prior.index, dtype="string")).fillna("none")
    last = all_prior[
        [
            "analysis_event_id",
            "target_drug",
            "days_since_last_ast",
            "last_ast",
            "last_pa_ast",
        ]
    ].rename(
        columns={
            "days_since_last_ast": "ast__days_since_last",
            "last_ast": "ast__last_result",
            "last_pa_ast": "ast__last_pa_result",
        }
    )
    return wide.merge(last, on=["analysis_event_id", "target_drug"], how="left", validate="one_to_one")


def pivot_abx(
    history: pd.DataFrame, value: str, windows: list[str], prefix: str
) -> pd.DataFrame:
    selected = history[history["window_label"].isin(windows)].copy()
    pivot = selected.pivot_table(
        index="analysis_event_id",
        columns=["exposure_group", "window_label"],
        values=value,
        aggfunc="first",
    )
    pivot = flatten_columns(pivot, prefix)
    return pivot.reset_index()


def build_abx_features(prior_abx: pd.DataFrame) -> pd.DataFrame:
    history = prior_abx[prior_abx["exposure_group"].isin(EXPOSURE_GROUPS)].copy()
    history["prior_abx_any"] = bool_series(history["prior_abx_any"]).astype(int)
    for column in [
        "prior_abx_event_count",
        "prior_abx_distinct_drug_count",
        "days_since_last_exposure",
    ]:
        history[column] = pd.to_numeric(history[column], errors="coerce")

    pieces = [
        pivot_abx(history, "prior_abx_any", WINDOWS, "abx_any"),
        pivot_abx(history, "prior_abx_event_count", WINDOWS, "abx_count"),
        pivot_abx(
            history,
            "prior_abx_distinct_drug_count",
            COUNT_WINDOWS,
            "abx_distinct",
        ),
    ]
    all_prior = history[history["window_label"].eq("all_prior")].pivot_table(
        index="analysis_event_id",
        columns="exposure_group",
        values="days_since_last_exposure",
        aggfunc="first",
    )
    all_prior = flatten_columns(all_prior, "abx_days_since_last").reset_index()
    pieces.append(all_prior)

    output = pieces[0]
    for part in pieces[1:]:
        output = output.merge(part, on="analysis_event_id", how="outer", validate="one_to_one")
    return output


def prepare_source(
    source: str, config: dict[str, str], data_dir: Path, index_window: str
) -> pd.DataFrame:
    events = read_csv(data_dir / config["events"])
    outcomes = read_csv(data_dir / config["outcomes"])
    prior_ast = read_csv(data_dir / config["prior_ast"])
    prior_abx = read_csv(data_dir / config["prior_abx"])

    index_column = f"index_{index_window}_flag"
    events[index_column] = bool_series(events[index_column])
    events = events[events[index_column]].copy()
    outcomes["target_ast_valid_flag"] = bool_series(outcomes["target_ast_valid_flag"])
    outcomes["target_multi_phenotype_flag"] = bool_series(
        outcomes["target_multi_phenotype_flag"]
    )
    outcomes = outcomes[
        outcomes["target_ast_valid_flag"] & outcomes["target_drug"].isin(TARGET_DRUGS)
    ].copy()

    event_columns = [
        "patient_id",
        "analysis_event_id",
        "culture_time_t0",
        "shifted_culture_year",
        "date_shifted_flag",
        "age_group",
        "sex",
        "specimen_subtype",
        "setting_group",
        "event_sequence_all",
        "days_since_previous_pa",
    ]
    optional_event_columns = [
        "longitudinal_link_flag",
        "patient_link_confidence",
        "ambiguous_admission_identity_flag",
    ]
    for column in optional_event_columns:
        if column not in events:
            events[column] = True if column == "longitudinal_link_flag" else "not_applicable"
    event_columns += optional_event_columns

    label_columns = [
        "analysis_event_id",
        "target_drug",
        "target_ast_worst_observed",
        "outcome_r",
        "outcome_nonsusceptible",
        "outcome_rs_complete",
        "target_multi_phenotype_flag",
    ]
    matrix = outcomes[label_columns].merge(
        events[event_columns], on="analysis_event_id", how="inner", validate="many_to_one"
    )
    ast_features = build_ast_features(prior_ast)
    abx_features = build_abx_features(prior_abx)
    matrix = matrix.merge(
        ast_features,
        on=["analysis_event_id", "target_drug"],
        how="left",
        validate="one_to_one",
    ).merge(
        abx_features,
        on="analysis_event_id",
        how="left",
        validate="many_to_one",
    )

    matrix.insert(0, "source_database", source)
    matrix.insert(1, "cohort_role", config["role"])
    matrix["index_definition"] = index_window
    matrix["model_row_id"] = matrix.apply(
        lambda row: "c2r_"
        + digest(
            f"core2-row-v1|{source}|{row['analysis_event_id']}|{row['target_drug']}"
        ),
        axis=1,
    )
    matrix["patient_fold_5"] = matrix["patient_id"].map(
        lambda value: patient_fold(source, str(value))
    )
    matrix["prior_pa_culture_any"] = (
        pd.to_numeric(matrix["event_sequence_all"], errors="coerce").fillna(1) > 1
    ).astype(int)
    matrix["days_since_previous_pa_missing"] = matrix[
        "days_since_previous_pa"
    ].isna().astype(int)
    matrix["history_identity_reliable_flag"] = bool_series(
        matrix["longitudinal_link_flag"]
    ).astype(int)
    matrix["setting_harmonized"] = matrix["setting_group"].map(
        {
            "inpatient": "inpatient",
            "inpatient_linked": "inpatient",
            "outpatient": "outpatient_or_unlinked",
            "unlinked_or_outpatient": "outpatient_or_unlinked",
            "emergency": "emergency_or_urgent",
            "urgent_care": "emergency_or_urgent",
            "unknown": "unknown",
        }
    ).fillna("unknown")
    for window in WINDOWS:
        matrix[f"abx_same_drug_any__{window}"] = sum(
            matrix[f"abx_any__{drug}__{window}"].where(matrix["target_drug"].eq(drug), 0)
            for drug in TARGET_DRUGS
        )
        matrix[f"abx_same_drug_count__{window}"] = sum(
            matrix[f"abx_count__{drug}__{window}"].where(matrix["target_drug"].eq(drug), 0)
            for drug in TARGET_DRUGS
        )
    matrix["abx_same_drug_days_since_last"] = np.nan
    for drug in TARGET_DRUGS:
        source_column = f"abx_days_since_last__{drug}"
        if source_column in matrix:
            matrix.loc[
                matrix["target_drug"].eq(drug),
                "abx_same_drug_days_since_last",
            ] = matrix.loc[matrix["target_drug"].eq(drug), source_column]

    for column in matrix.columns:
        if column.startswith(("ast__prior_ast_event_count", "ast__prior_ast_r_count", "ast__prior_pa_ast_event_count", "ast__prior_pa_ast_r_count", "abx_any__", "abx_count__", "abx_distinct__")):
            matrix[column] = pd.to_numeric(matrix[column], errors="coerce").fillna(0)
    for column in ["outcome_r", "outcome_nonsusceptible", "outcome_rs_complete"]:
        matrix[column] = pd.to_numeric(matrix[column], errors="coerce")
    matrix["target_multi_phenotype_flag"] = matrix[
        "target_multi_phenotype_flag"
    ].astype(int)
    return matrix


def feature_role(column: str) -> str:
    if column in {
        "source_database",
        "cohort_role",
        "patient_id",
        "analysis_event_id",
        "model_row_id",
        "patient_fold_5",
        "index_definition",
        "culture_time_t0",
        "shifted_culture_year",
        "date_shifted_flag",
        "longitudinal_link_flag",
        "patient_link_confidence",
        "ambiguous_admission_identity_flag",
        "history_identity_reliable_flag",
    }:
        return "metadata_or_split"
    if column in {
        "target_drug",
        "target_ast_worst_observed",
        "outcome_r",
        "outcome_nonsusceptible",
        "outcome_rs_complete",
        "target_multi_phenotype_flag",
    }:
        return "label_or_analysis_stratum"
    if column in {"specimen_subtype", "setting_group"}:
        return "source_specific_audit_field"
    if column in {"age_group", "sex", "setting_harmonized"}:
        return "common_core1_feature"
    return "common_core2_feature"


def primary_model_feature(column: str) -> bool:
    if column in {
        "age_group",
        "sex",
        "setting_harmonized",
        "event_sequence_all",
        "days_since_previous_pa",
        "prior_pa_culture_any",
        "days_since_previous_pa_missing",
    }:
        return True
    if column in {
        "ast__days_since_last",
        "ast__last_result",
        "ast__last_pa_result",
        "abx_same_drug_days_since_last",
    }:
        return True
    if column.startswith("ast__") and any(
        column.endswith("__" + window)
        for window in ["30d", "90d", "365d", "all_prior"]
    ):
        return True
    if column.startswith("abx_same_drug_any__") and any(
        column.endswith("__" + window)
        for window in ["30d", "90d", "365d", "all_prior"]
    ):
        return True
    broad_groups = [
        "any_recorded_antimicrobial",
        "antipseudomonal_beta_lactam",
        "carbapenem",
        "fluoroquinolone",
        "aminoglycoside",
        "anti_mrsa",
    ]
    if column.startswith("abx_any__") and any(
        f"__{group}__" in column for group in broad_groups
    ) and any(
        column.endswith("__" + window)
        for window in ["30d", "90d", "365d", "all_prior"]
    ):
        return True
    if column.startswith("abx_days_since_last__") and any(
        column.endswith("__" + group) for group in broad_groups
    ):
        return True
    return False


CULTURE_HISTORY_COLUMNS = {
    "event_sequence_all",
    "days_since_previous_pa",
    "prior_pa_culture_any",
    "days_since_previous_pa_missing",
}


def feature_definition(column: str) -> tuple[str, str, str]:
    role = feature_role(column)
    if role == "metadata_or_split":
        return (
            "Identifier, cohort assignment, split control, or audit field; never a predictor.",
            "Not applicable to modeling.",
            "exclude",
        )
    if role == "label_or_analysis_stratum":
        return (
            "Drug-specific outcome or prespecified analysis stratum.",
            "Missing labels are excluded before matrix construction.",
            "exclude_or_stratify",
        )
    if role == "source_specific_audit_field":
        return (
            "Source-native category retained for audit only; its vocabulary is not semantically aligned across the three cohorts.",
            "Not used as a common predictor.",
            "exclude",
        )
    if column == "age_group":
        return (
            "Age category harmonized across all three sources.",
            "Unknown remains an explicit category if observed.",
            "categorical",
        )
    if column == "setting_harmonized":
        return (
            "At-t0 care setting mapped to inpatient, outpatient_or_unlinked, emergency_or_urgent, or unknown.",
            "Unknown remains an explicit category.",
            "categorical",
        )
    if column in {"sex", "specimen_subtype", "setting_group"}:
        return (
            "Harmonized at-t0 categorical feature.",
            "Unknown remains an explicit category.",
            "categorical",
        )
    if column in CULTURE_HISTORY_COLUMNS:
        return (
            "Sequence or recency of eligible respiratory cultures by specimen or order time.",
            "The timing of clinician-visible positive identification remains unverified.",
            "numeric_history",
        )
    if column.startswith("ast__"):
        return (
            "Target-drug-specific AST history available strictly before t0.",
            "Counts use zero for no recorded history; rates and recency remain missing when undefined and must be imputed within training folds.",
            "numeric_or_categorical_history",
        )
    if column.startswith("abx_"):
        return (
            "Antimicrobial exposure history starting or ending before t0, by drug/class and lookback window.",
            "Any/count fields use zero for no recorded exposure; recency remains missing when no prior exposure and must be imputed within training folds.",
            "numeric_history",
        )
    return (
        "Pre-t0 microbiology-history feature.",
        "Missingness is retained and handled within training folds.",
        "numeric_history",
    )


def build_feature_dictionary(columns: list[str]) -> pd.DataFrame:
    rows = []
    for column in columns:
        role = feature_role(column)
        definition, missing_semantics, transform = feature_definition(column)
        rows.append(
            {
                "feature_name": column,
                "feature_role": role,
                "available_armd_mgb": True,
                "available_mimiciv": True,
                "available_local_hospital": True,
                "time_anchor": (
                    "specimen_or_order_sequence_positive_result_availability_unverified"
                    if column in CULTURE_HISTORY_COLUMNS
                    else "strictly_before_or_known_at_t0"
                    if role.startswith("common_core")
                    else "not_a_predictor"
                ),
                "definition": definition,
                "missing_semantics": missing_semantics,
                "recommended_encoding": transform,
                "include_candidate_model": role.startswith("common_core"),
                "include_primary_model": primary_model_feature(column),
                "leakage_guard": "fit preprocessing only within ARMD training folds"
                if role.startswith("common_core")
                else "excluded from predictors",
            }
        )
    return pd.DataFrame(rows)


def build_qa(
    matrices: dict[str, pd.DataFrame], feature_columns: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    checks = []
    drug_rows = []
    missing_rows = []
    prevalence_rows = []

    def add(source: str, check: str, passed: bool, evidence: object) -> None:
        checks.append(
            {
                "source_database": source,
                "check": check,
                "passed": bool(passed),
                "evidence": evidence,
            }
        )

    reference_columns = list(next(iter(matrices.values())).columns)
    for source, matrix in matrices.items():
        add(source, "model_row_id_unique", matrix["model_row_id"].is_unique, len(matrix))
        add(
            source,
            "event_drug_key_unique",
            ~matrix.duplicated(["analysis_event_id", "target_drug"]).any(),
            len(matrix),
        )
        add(source, "outcome_r_complete", matrix["outcome_r"].notna().all(), len(matrix))
        add(
            source,
            "outcome_r_binary",
            matrix["outcome_r"].dropna().isin([0, 1]).all(),
            sorted(matrix["outcome_r"].dropna().unique().tolist()),
        )
        fold_counts = matrix.groupby("patient_id")["patient_fold_5"].nunique()
        add(source, "patient_assigned_to_one_fold", fold_counts.eq(1).all(), len(fold_counts))
        add(
            source,
            "columns_match_harmonized_schema",
            list(matrix.columns) == reference_columns,
            len(matrix.columns),
        )
        add(
            source,
            "no_free_text_predictor_columns",
            not any(
                token in column.lower()
                for column in feature_columns
                for token in ["department_raw", "diagnosis", "procedure", "barcode", "specimen_no", "name"]
            ),
            len(feature_columns),
        )
        add(
            source,
            "harmonized_setting_has_allowed_values",
            matrix["setting_harmonized"].isin(
                ["inpatient", "outpatient_or_unlinked", "emergency_or_urgent", "unknown"]
            ).all(),
            ",".join(sorted(matrix["setting_harmonized"].unique())),
        )
        same_drug_checks = []
        for window in WINDOWS:
            selected = sum(
                matrix[f"abx_any__{drug}__{window}"].where(
                    matrix["target_drug"].eq(drug), 0
                )
                for drug in TARGET_DRUGS
            )
            same_drug_checks.append(
                matrix[f"abx_same_drug_any__{window}"].fillna(-1).eq(
                    selected.fillna(-1)
                ).all()
            )
        add(
            source,
            "same_drug_exposure_derivation_reconciles",
            all(same_drug_checks),
            f"{sum(same_drug_checks)}/{len(same_drug_checks)} windows",
        )

        for drug, group in matrix.groupby("target_drug", sort=True):
            r_events = int(group["outcome_r"].sum())
            non_r_events = int(len(group) - r_events)
            drug_rows.append(
                {
                    "source_database": source,
                    "target_drug": drug,
                    "valid_event_drug_rows": len(group),
                    "patients": group["patient_id"].nunique(),
                    "R_events": r_events,
                    "non_R_events": non_r_events,
                    "R_rate": float(group["outcome_r"].mean()),
                    "multi_phenotype_rows": int(group["target_multi_phenotype_flag"].sum()),
                }
            )
        for column in feature_columns:
            missing_rows.append(
                {
                    "source_database": source,
                    "feature_name": column,
                    "rows": len(matrix),
                    "missing_rows": int(matrix[column].isna().sum()),
                    "missing_rate": float(matrix[column].isna().mean()),
                }
            )
            if pd.api.types.is_numeric_dtype(matrix[column]):
                prevalence_rows.append(
                    {
                        "source_database": source,
                        "feature_name": column,
                        "nonmissing_rows": int(matrix[column].notna().sum()),
                        "mean": float(pd.to_numeric(matrix[column], errors="coerce").mean()),
                        "zero_rate": float(pd.to_numeric(matrix[column], errors="coerce").eq(0).mean()),
                    }
                )

    checks_df = pd.DataFrame(checks)
    drug_summary = pd.DataFrame(drug_rows)
    missingness = pd.DataFrame(missing_rows)
    prevalence = pd.DataFrame(prevalence_rows)
    return checks_df, drug_summary, missingness, prevalence


def secure_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    path.chmod(0o600)


def main() -> None:
    os.umask(0o077)
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.qa_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.output_dir.chmod(0o700)
    args.qa_dir.chmod(0o700)

    matrices = {
        source: prepare_source(source, config, args.data_dir, args.index_window)
        for source, config in SOURCE_CONFIG.items()
    }
    all_columns = []
    for matrix in matrices.values():
        all_columns.extend(matrix.columns.tolist())
    harmonized_columns = list(dict.fromkeys(all_columns))
    matrices = {
        source: matrix.reindex(columns=harmonized_columns)
        for source, matrix in matrices.items()
    }

    dictionary = build_feature_dictionary(harmonized_columns)
    candidate_feature_columns = dictionary.loc[
        dictionary["include_candidate_model"], "feature_name"
    ].tolist()
    primary_feature_columns = dictionary.loc[
        dictionary["include_primary_model"], "feature_name"
    ].tolist()
    checks, drug_summary, missingness, prevalence = build_qa(
        matrices, candidate_feature_columns
    )

    for source, matrix in matrices.items():
        secure_write(
            matrix,
            args.output_dir / f"matrix_{source}_index_{args.index_window}.csv",
        )
    secure_write(dictionary, args.output_dir / "feature_dictionary.csv")
    secure_write(checks, args.qa_dir / "checks.csv")
    secure_write(drug_summary, args.qa_dir / "drug_class_balance.csv")
    secure_write(missingness, args.qa_dir / "feature_missingness.csv")
    secure_write(prevalence, args.qa_dir / "numeric_feature_profile.csv")

    source_minimum = (
        drug_summary.groupby("target_drug")
        .agg(
            min_valid_rows=("valid_event_drug_rows", "min"),
            min_R_events=("R_events", "min"),
            min_non_R_events=("non_R_events", "min"),
        )
        .reset_index()
    )
    source_minimum["three_source_main_analysis_candidate"] = (
        source_minimum["min_valid_rows"].ge(300)
        & source_minimum["min_R_events"].ge(50)
        & source_minimum["min_non_R_events"].ge(50)
    )
    source_minimum["decision_rule"] = (
        "each_source_valid>=300_and_R>=50_and_nonR>=50;descriptive_feasibility_not_final_drug_selection"
    )
    secure_write(source_minimum, args.qa_dir / "drug_cross_source_feasibility.csv")

    categorical = [
        column
        for column in candidate_feature_columns
        if column in {"age_group", "sex", "setting_harmonized"}
        or column in {"ast__last_result", "ast__last_pa_result"}
    ]
    feature_set = {
        "version": "core2_common_v1",
        "index_definition": args.index_window,
        "development_source": "armd_mgb",
        "external_validation_sources": ["mimiciv", "local_hospital"],
        "primary_label": "outcome_r",
        "secondary_label": "outcome_nonsusceptible",
        "feature_columns": primary_feature_columns,
        "primary_feature_columns": primary_feature_columns,
        "candidate_feature_columns": candidate_feature_columns,
        "categorical_feature_columns": categorical,
        "numeric_feature_columns": [
            column for column in candidate_feature_columns if column not in categorical
        ],
        "metadata_columns": dictionary.loc[
            dictionary["feature_role"].eq("metadata_or_split"), "feature_name"
        ].tolist(),
        "label_and_stratum_columns": dictionary.loc[
            dictionary["feature_role"].eq("label_or_analysis_stratum"),
            "feature_name",
        ].tolist(),
        "preprocessing_rule": "fit all encoding, imputation, scaling, and feature selection within ARMD patient-grouped training folds only",
        "external_validation_rule": "reuse locked columns and preprocessing; never refit on MIMIC-IV or Local before pure external validation",
    }
    feature_set_path = args.output_dir / "feature_set.json"
    feature_set_path.write_text(
        json.dumps(feature_set, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    feature_set_path.chmod(0o600)

    readme = args.output_dir / "README.md"
    readme.write_text(
        "# Three-source common Core-2 matrix v1\n\n"
        "One row equals one index respiratory Pseudomonas aeruginosa culture and one target drug "
        f"with a valid AST result. This build uses the {args.index_window}-day index definition.\n\n"
        "ARMD-MGB is the development cohort. MIMIC-IV and Local Hospital are locked external "
        "validation cohorts. Metadata, identifiers, split controls, labels, and quality flags are "
        "retained in the files but excluded from feature_set.json predictor columns.\n\n"
        "All preprocessing and feature selection must be learned inside ARMD patient-grouped "
        "training folds. Do not fit encoders, imputers, scalers, thresholds, or feature selection "
        "on either external validation cohort.\n",
        encoding="utf-8",
    )
    readme.chmod(0o600)

    if not checks["passed"].all():
        failed = checks.loc[~checks["passed"], ["source_database", "check", "evidence"]]
        raise AssertionError(f"Common Core-2 matrix checks failed:\n{failed.to_string(index=False)}")

    run_summary = {
        "index_definition": args.index_window,
        "primary_feature_count": len(primary_feature_columns),
        "candidate_feature_count": len(candidate_feature_columns),
        "total_columns": len(harmonized_columns),
        "source_rows": {source: len(matrix) for source, matrix in matrices.items()},
        "checks_passed": int(checks["passed"].sum()),
        "checks_total": len(checks),
    }
    summary_path = args.qa_dir / "run_summary.json"
    summary_path.write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary_path.chmod(0o600)


if __name__ == "__main__":
    main()
