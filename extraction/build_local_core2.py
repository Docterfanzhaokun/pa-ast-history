#!/usr/bin/env python3
"""Build a pseudonymized Local Hospital Core-2 layer from read-only raw files.

The raw workbooks contain direct identifiers.  They are used only in memory to
create deterministic patient and encounter hashes.  No name, masked national
identifier, admission number, barcode, specimen number, diagnosis text, or
procedure text is written to the research output.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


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

AST_WINDOWS = [
    ("7d", 7),
    ("30d", 30),
    ("90d", 90),
    ("180d", 180),
    ("365d", 365),
    ("730d", 730),
    ("all_prior", None),
]

HOSPITAL_WINDOWS = [
    ("30d", 30),
    ("90d", 90),
    ("180d", 180),
    ("365d", 365),
    ("730d", 730),
    ("all_prior", None),
]

PA_NAMES = {"铜绿假单胞菌", "铜绿假单胞菌（粘液型）", "铜绿假单胞菌(粘液型)"}
RESPIRATORY_SPECIMENS = {"痰液", "气管吸痰", "导管痰液"}

COMORBIDITY_PATTERNS = {
    "diabetes": r"糖尿病|\bE1[0-4]",
    "diabetes_complicated": r"糖尿病.{0,12}(肾病|神经|视网膜|足|酮症|高渗)|\bE1[0-4][.]?[0-8]",
    "chronic_kidney_disease": r"慢性肾|肾功能不全|尿毒症|\bN1[89]",
    "end_stage_renal_disease": r"终末期肾|尿毒症|\bN18[. ]?[56]",
    "prior_dialysis": r"透析|CRRT|血液滤过",
    "chronic_liver_disease": r"慢性肝|肝硬化|\bK7[0-7]",
    "cirrhosis": r"肝硬化|\bK74",
    "heart_failure": r"心力衰竭|心衰|\bI50",
    "coronary_artery_disease": r"冠心病|心肌梗死|\bI2[0-5]",
    "cerebrovascular_disease": r"脑梗|脑出血|脑卒中|脑血管|\bI6[0-9]",
    "peripheral_vascular_disease": r"外周动脉|周围血管|\bI7[0-9]",
    "hypertension": r"高血压|\bI1[0-5]",
    "copd": r"慢性阻塞性肺|慢阻肺|\bJ44",
    "bronchiectasis": r"支气管扩张|\bJ47",
    "cystic_fibrosis": r"囊性纤维化|\bE84",
    "other_chronic_lung_disease": r"间质性肺|肺纤维化|支气管哮喘|\bJ4[5-6]|\bJ84",
    "solid_tumor": r"恶性肿瘤|癌|肉瘤|\bC(?:[0-7][0-9]|80)",
    "metastatic_cancer": r"转移性|多发转移|\bC7[7-9]",
    "hematologic_malignancy": r"白血病|淋巴瘤|骨髓瘤|骨髓增生异常|\bC(?:8[1-8]|9[0-6])|\bD4[5-7]",
    "transplant": r"移植术后|器官移植|造血干细胞移植|\bZ94",
    "immunosuppression": r"免疫缺陷|免疫抑制",
    "hiv_aids": r"艾滋病|HIV|\bB2[0-4]",
    "neutropenia_history": r"粒细胞缺乏|中性粒细胞减少|\bD70",
    "dementia": r"痴呆|阿尔茨海默|\bF0[0-3]|\bG30",
    "connective_tissue_disease": r"结缔组织病|系统性红斑狼疮|类风湿|硬皮病|\bM(?:0[56]|3[2-6])",
    "peptic_ulcer": r"胃溃疡|十二指肠溃疡|消化性溃疡|\bK2[5-8]",
    "malnutrition": r"营养不良|恶病质|\bE4[0-6]",
    "obesity": r"肥胖|\bE66",
}

PROCEDURE_PATTERNS = {
    "mechanical_ventilation": r"机械通气|呼吸机|气管插管",
    "tracheostomy": r"气管切开",
    "central_venous_catheter": r"中心静脉|深静脉|PICC|CVC",
    "urinary_catheter": r"导尿|留置尿管|尿道导管|膀胱造瘘",
    "dialysis_procedure": r"透析|CRRT|血液滤过",
    "surgery": r"手术|切除|修补|置换|成形术",
    "bronchoscopy": r"支气管镜",
    "endoscopy": r"胃镜|肠镜|结肠镜|十二指肠镜|消化内镜|胆道镜|胰胆管造影|ERCP|内镜.{0,16}(胃|食管|十二指肠|小肠|结肠|直肠|胆管|胰管)",
    "parenteral_nutrition": r"肠外营养|静脉营养",
    "feeding_tube": r"胃管|鼻饲|空肠管",
    "ecmo": r"ECMO|体外膜肺氧合",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(
            os.environ.get(
                "LOCAL_HOSPITAL_SOURCE_ROOT", "./restricted_input/local_hospital"
            )
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "local_core2_v1",
    )
    parser.add_argument(
        "--qa-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "qa" / "local_core2_v1",
    )
    parser.add_argument(
        "--drug-map",
        type=Path,
        help="CSV snapshot of the approved medication classification; defaults to the read-only PostgreSQL query.",
    )
    return parser.parse_args()


def norm_text(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\s+", "", regex=True)
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    )


def norm_admission(series: pd.Series) -> pd.Series:
    value = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.replace(r"[^0-9]", "", regex=True)
        .str.lstrip("0")
    )
    return value.replace("", pd.NA)


def norm_masked_id(series: pd.Series) -> pd.Series:
    value = series.astype("string").str.strip().str.upper().str.replace(r"\s+", "", regex=True)
    valid = value.str.match(r"^[0-9X*]{18}$", na=False) & value.str.count(r"\*").eq(4)
    return value.where(valid)


def identity_token(masked_id: pd.Series, name: pd.Series) -> pd.Series:
    # The masked identifier retains 14 characters and is shared across the two
    # source systems.  Names are used only for collision auditing; including
    # them in the key would split patients when aliases or spelling variants
    # occur.
    return masked_id.where(masked_id.notna())


def parse_datetime_series(series: pd.Series) -> pd.Series:
    value = series.astype("string").str.strip()
    output = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    compact = value.str.match(r"^[0-9]{10}:[0-9]{2}:[0-9]{2}$", na=False)
    output.loc[compact] = pd.to_datetime(
        value.loc[compact], errors="coerce", format="%Y%m%d%H:%M:%S"
    )
    output.loc[~compact] = pd.to_datetime(
        value.loc[~compact], errors="coerce", format="mixed"
    )
    return output


def digest(namespace: str, value: object, length: int = 24) -> str:
    return hashlib.sha256(f"{namespace}|{value}".encode("utf-8")).hexdigest()[:length]


def patient_hash(token: str) -> str:
    return "lhp_" + digest("local-patient-v1", token)


def encounter_hash(admission: str) -> str:
    return "lhe_" + digest("local-encounter-v1", admission)


def safe_mode(series: pd.Series):
    value = series.dropna()
    if value.empty:
        return pd.NA
    modes = value.mode()
    return modes.iloc[0] if not modes.empty else value.iloc[0]


def parse_age(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype("string").str.extract(r"([0-9]{1,3})", expand=False), errors="coerce")


def target_drug(series: pd.Series) -> pd.Series:
    mapping = {
        "美罗培南": "meropenem",
        "美洛培南": "meropenem",
        "亚胺培南": "imipenem",
        "头孢他啶": "ceftazidime",
        "头孢吡肟": "cefepime",
        "哌拉西林/他唑巴坦": "piperacillin_tazobactam",
        "环丙沙星": "ciprofloxacin",
        "妥布霉素": "tobramycin",
        "阿米卡星": "amikacin",
    }
    return series.astype("string").str.strip().map(mapping)


def ast_value(series: pd.Series) -> pd.Series:
    value = series.astype("string").str.strip().str.upper()
    return value.where(value.isin(["S", "I", "R"]))


def age_group(age: float):
    if pd.isna(age) or age < 18:
        return pd.NA
    for low, high, label in [
        (18, 24, "18-24"),
        (25, 34, "25-34"),
        (35, 44, "35-44"),
        (45, 54, "45-54"),
        (55, 64, "55-64"),
        (65, 74, "65-74"),
        (75, 84, "75-84"),
        (85, 89, "85-89"),
    ]:
        if low <= age <= high:
            return label
    return "90+"


def sex_group(value: object) -> str:
    value = str(value).strip()
    if value in {"男", "male", "M"}:
        return "male"
    if value in {"女", "female", "F"}:
        return "female"
    return "unknown"


def specimen_group(value: object) -> str:
    return {
        "痰液": "sputum",
        "气管吸痰": "tracheal_aspirate",
        "导管痰液": "catheter_sputum",
    }.get(str(value).strip(), "other_respiratory")


def source_paths(root: Path) -> dict[str, Path]:
    paths = {
        "micro": root / "microbiology.xlsx",
        "antibiotic": root / "antibiotic_orders.csv",
        "baseline": root / "baseline.xlsx",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required raw source(s): " + "; ".join(missing))
    return paths


def load_microbiology(path: Path) -> pd.DataFrame:
    columns = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19]
    frame = pd.read_excel(path, sheet_name="Sheet1", usecols=columns, dtype=str, engine="openpyxl")
    frame.columns = [
        "source_admission_raw",
        "name_raw",
        "masked_id_raw",
        "age_raw",
        "sex_raw",
        "department_raw",
        "diagnosis_raw",
        "barcode_raw",
        "specimen_no_raw",
        "test_item_raw",
        "specimen_raw",
        "sample_time_raw",
        "review_time_raw",
        "pathogen_raw",
        "antibiotic_raw",
        "result_raw",
        "susceptibility_raw",
        "mdr_raw",
    ]
    frame["admission_norm"] = norm_admission(frame["source_admission_raw"])
    frame["masked_id_norm"] = norm_masked_id(frame["masked_id_raw"])
    frame["identity_token_micro"] = identity_token(frame["masked_id_norm"], frame["name_raw"])
    frame["sample_ts"] = parse_datetime_series(frame["sample_time_raw"])
    frame["review_ts"] = parse_datetime_series(frame["review_time_raw"])
    frame["age_years"] = parse_age(frame["age_raw"])
    frame["target_drug"] = target_drug(frame["antibiotic_raw"])
    frame["ast_normalized"] = ast_value(frame["susceptibility_raw"])
    frame["pathogen_norm"] = frame["pathogen_raw"].astype("string").str.strip()
    frame["specimen_norm"] = frame["specimen_raw"].astype("string").str.strip()
    return frame


def load_antibiotics(path: Path) -> pd.DataFrame:
    columns = [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 19, 20, 21]
    frame = pd.read_csv(path, encoding="gb18030", usecols=columns, dtype=str, low_memory=False)
    frame.columns = [
        "order_type",
        "admission_raw",
        "name_raw",
        "sex_raw",
        "masked_id_raw",
        "admit_dept_raw",
        "discharge_dept_raw",
        "admit_time_raw",
        "discharge_time_raw",
        "drug_name_raw",
        "drug_level_raw",
        "start_time_raw",
        "stop_time_raw",
        "admit_diagnosis_raw",
        "discharge_diagnosis_raw",
        "outcome_raw",
    ]
    frame["admission_norm"] = norm_admission(frame["admission_raw"])
    frame["masked_id_norm"] = norm_masked_id(frame["masked_id_raw"])
    frame["identity_token_order"] = identity_token(frame["masked_id_norm"], frame["name_raw"])
    for raw_name, parsed_name in [
        ("admit_time_raw", "admit_ts"),
        ("discharge_time_raw", "discharge_ts"),
        ("start_time_raw", "start_ts"),
        ("stop_time_raw", "stop_ts"),
    ]:
        frame[parsed_name] = parse_datetime_series(frame[raw_name])
    return frame


def build_admissions(orders: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], set[str]]:
    token_counts = (
        orders.dropna(subset=["admission_norm", "identity_token_order"])
        .groupby("admission_norm")["identity_token_order"]
        .nunique()
    )
    ambiguous = set(token_counts[token_counts > 1].index.astype(str))
    unique_token = (
        orders.loc[~orders["admission_norm"].isin(ambiguous)]
        .dropna(subset=["admission_norm", "identity_token_order"])
        .groupby("admission_norm")["identity_token_order"]
        .first()
        .to_dict()
    )
    grouped = orders.groupby("admission_norm", dropna=False)
    admissions = grouped.agg(
        admit_ts=("admit_ts", "min"),
        discharge_ts=("discharge_ts", "max"),
        admit_dept_raw=("admit_dept_raw", safe_mode),
        discharge_dept_raw=("discharge_dept_raw", safe_mode),
        admit_diagnosis_raw=("admit_diagnosis_raw", safe_mode),
        discharge_diagnosis_raw=("discharge_diagnosis_raw", safe_mode),
        outcome_raw=("outcome_raw", safe_mode),
    ).reset_index()
    admissions["identity_token"] = admissions["admission_norm"].map(unique_token)
    admissions["patient_id"] = admissions.apply(
        lambda row: patient_hash(row["identity_token"])
        if pd.notna(row["identity_token"])
        else patient_hash("ADMISSION_ONLY|" + str(row["admission_norm"])),
        axis=1,
    )
    admissions["longitudinal_link_flag"] = admissions["identity_token"].notna()
    admissions["encounter_id"] = admissions["admission_norm"].astype(str).map(encounter_hash)
    icu_regex = r"ICU|重症医学|重症监护|加强医疗|监护病房"
    admissions["icu_admission_flag"] = (
        admissions["admit_dept_raw"].astype("string").str.contains(icu_regex, case=False, regex=True, na=False)
        | admissions["discharge_dept_raw"].astype("string").str.contains(icu_regex, case=False, regex=True, na=False)
    )
    admissions["transfer_flag"] = (
        admissions["admit_dept_raw"].notna()
        & admissions["discharge_dept_raw"].notna()
        & (norm_text(admissions["admit_dept_raw"]) != norm_text(admissions["discharge_dept_raw"]))
    )
    return admissions, unique_token, ambiguous


def attach_patient_identity(
    micro: pd.DataFrame, admission_tokens: dict[str, str], ambiguous_admissions: set[str]
) -> pd.DataFrame:
    frame = micro.copy()
    frame["identity_token_admission"] = frame["admission_norm"].map(admission_tokens)
    agreement = (
        frame["identity_token_micro"].notna()
        & frame["identity_token_admission"].notna()
        & (frame["identity_token_micro"] == frame["identity_token_admission"])
    )
    conflict = (
        frame["identity_token_micro"].notna()
        & frame["identity_token_admission"].notna()
        & ~agreement
    )
    recovered = frame["identity_token_micro"].isna() & frame["identity_token_admission"].notna()
    micro_only = frame["identity_token_micro"].notna() & frame["identity_token_admission"].isna()
    canonical = frame["identity_token_admission"].where(agreement | recovered)
    canonical = canonical.where(~conflict, pd.NA)
    canonical = canonical.fillna(frame["identity_token_micro"].where(micro_only))
    frame["patient_link_confidence"] = np.select(
        [agreement, recovered, micro_only, conflict],
        ["exact_identity_and_admission", "identity_recovered_from_admission", "micro_identity_only", "identity_conflict"],
        default="admission_only_fallback",
    )
    frame["longitudinal_link_flag"] = canonical.notna()
    frame["identity_token"] = canonical
    frame["patient_id"] = frame.apply(
        lambda row: patient_hash(row["identity_token"])
        if pd.notna(row["identity_token"])
        else patient_hash("ADMISSION_ONLY|" + str(row["admission_norm"])),
        axis=1,
    )
    frame["encounter_id"] = frame["admission_norm"].astype(str).map(encounter_hash)
    frame["ambiguous_admission_identity_flag"] = frame["admission_norm"].isin(ambiguous_admissions)
    return frame


def build_events(micro: pd.DataFrame, admissions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pa = micro[micro["pathogen_norm"].isin(PA_NAMES) & micro["specimen_norm"].isin(RESPIRATORY_SPECIMENS)].copy()
    event_keys = ["patient_id", "encounter_id", "admission_norm", "barcode_raw", "specimen_no_raw"]
    event_base = (
        pa.groupby(event_keys, dropna=False)
        .agg(
            culture_time_t0=("sample_ts", "min"),
            age_years=("age_years", "max"),
            age_value_count=("age_years", "nunique"),
            sex_raw=("sex_raw", safe_mode),
            current_department_raw=("department_raw", safe_mode),
            specimen_type_raw=("specimen_norm", safe_mode),
            source_row_count=("pathogen_norm", "size"),
            organism_variant_count=("pathogen_norm", "nunique"),
            target_drug_tested_count=("target_drug", "nunique"),
            valid_target_drug_count=(
                "target_drug",
                lambda x: x[pa.loc[x.index, "ast_normalized"].notna()].nunique(),
            ),
            patient_link_confidence=("patient_link_confidence", safe_mode),
            longitudinal_link_flag=("longitudinal_link_flag", "min"),
            ambiguous_admission_identity_flag=("ambiguous_admission_identity_flag", "max"),
        )
        .reset_index()
    )
    eligible = event_base[
        event_base["culture_time_t0"].notna()
        & (event_base["valid_target_drug_count"] >= 1)
        & (event_base["age_years"] >= 18)
    ].copy()
    eligible["analysis_event_id"] = eligible.apply(
        lambda row: "local:"
        + digest(
            "local-culture-v2",
            "|".join(
                [
                    str(row["patient_id"]),
                    str(row["encounter_id"]),
                    str(row["barcode_raw"]),
                    str(row["specimen_no_raw"]),
                    str(row["culture_time_t0"]),
                ]
            ),
            32,
        ),
        axis=1,
    )
    eligible["culture_id"] = eligible["analysis_event_id"].str.replace("local:", "lhc_", regex=False)
    eligible["culture_date"] = eligible["culture_time_t0"].dt.date
    eligible["shifted_culture_year"] = eligible["culture_time_t0"].dt.year.astype("Int64")
    eligible["date_shifted_flag"] = False
    eligible["age_group"] = eligible["age_years"].map(age_group)
    eligible["sex"] = eligible["sex_raw"].map(sex_group)
    eligible["specimen_group"] = "respiratory"
    eligible["specimen_subtype"] = eligible["specimen_type_raw"].map(specimen_group)
    eligible["setting_group"] = "inpatient_linked"

    current_admission = admissions[
        ["admission_norm", "admit_ts", "admit_dept_raw", "icu_admission_flag"]
    ].drop_duplicates("admission_norm")
    eligible = eligible.merge(current_admission, on="admission_norm", how="left")
    eligible["current_los_before_t0_days"] = (
        (eligible["culture_time_t0"] - eligible["admit_ts"]).dt.total_seconds() / 86400
    ).where(eligible["admit_ts"].notna() & (eligible["admit_ts"] <= eligible["culture_time_t0"]))
    eligible["current_admission_icu_flag"] = eligible["current_department_raw"].astype("string").str.contains(
        r"ICU|重症医学|重症监护|加强医疗|监护病房", case=False, regex=True, na=False
    )

    eligible = eligible.sort_values(["patient_id", "culture_time_t0", "analysis_event_id"]).reset_index(drop=True)
    eligible["event_sequence_all"] = eligible.groupby("patient_id").cumcount() + 1
    eligible["previous_pa_t0"] = eligible.groupby("patient_id")["culture_time_t0"].shift()
    eligible["days_since_previous_pa"] = (
        eligible["culture_time_t0"] - eligible["previous_pa_t0"]
    ).dt.total_seconds() / 86400
    eligible["index_14d_flag"] = False
    eligible["index_30d_flag"] = False
    for _, indexes in eligible.groupby("patient_id", sort=False).groups.items():
        for days, column in [(14, "index_14d_flag"), (30, "index_30d_flag")]:
            anchor = None
            for idx in indexes:
                current = eligible.at[idx, "culture_time_t0"]
                if anchor is None or current >= anchor + pd.Timedelta(days=days):
                    eligible.at[idx, column] = True
                    anchor = current

    safe_columns = [
        "source_database",
        "patient_id",
        "encounter_id",
        "culture_id",
        "analysis_event_id",
        "culture_time_t0",
        "culture_date",
        "shifted_culture_year",
        "date_shifted_flag",
        "age_years",
        "age_group",
        "sex",
        "specimen_group",
        "specimen_subtype",
        "setting_group",
        "current_department_raw",
        "current_los_before_t0_days",
        "current_admission_icu_flag",
        "source_row_count",
        "organism_variant_count",
        "target_drug_tested_count",
        "valid_target_drug_count",
        "event_sequence_all",
        "days_since_previous_pa",
        "index_14d_flag",
        "index_30d_flag",
        "age_value_count",
        "patient_link_confidence",
        "longitudinal_link_flag",
        "ambiguous_admission_identity_flag",
    ]
    eligible["source_database"] = "local_hospital"
    return eligible, pa


def build_outcomes(events: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    join_keys = ["patient_id", "encounter_id", "admission_norm", "barcode_raw", "specimen_no_raw"]
    lookup = events[join_keys + ["culture_id", "analysis_event_id"]]
    rows = pa.merge(lookup, on=join_keys, how="inner")
    rows = rows[rows["target_drug"].notna()].copy()
    rows["ast_score"] = rows["ast_normalized"].map({"S": 1, "I": 2, "R": 3})
    aggregated = (
        rows.groupby(["patient_id", "culture_id", "analysis_event_id", "target_drug"], dropna=False)
        .agg(
            raw_row_count=("target_drug", "size"),
            valid_ast_row_count=("ast_normalized", "count"),
            ast_s_row_count=("ast_normalized", lambda x: int((x == "S").sum())),
            ast_i_row_count=("ast_normalized", lambda x: int((x == "I").sum())),
            ast_r_row_count=("ast_normalized", lambda x: int((x == "R").sum())),
            target_ast_distinct_phenotype_count=("ast_normalized", "nunique"),
            organism_variant_count=("pathogen_norm", "nunique"),
            quantitative_result_available=("result_raw", lambda x: x.notna().any()),
            worst_score=("ast_score", "max"),
        )
        .reset_index()
    )
    grid = events[["patient_id", "culture_id", "analysis_event_id"]].merge(
        pd.DataFrame({"target_drug": TARGET_DRUGS}), how="cross"
    )
    output = grid.merge(
        aggregated,
        on=["patient_id", "culture_id", "analysis_event_id", "target_drug"],
        how="left",
    )
    count_columns = [
        "raw_row_count",
        "valid_ast_row_count",
        "ast_s_row_count",
        "ast_i_row_count",
        "ast_r_row_count",
        "target_ast_distinct_phenotype_count",
    ]
    output[count_columns] = output[count_columns].fillna(0).astype(int)
    output["target_drug_tested_flag"] = output["raw_row_count"] > 0
    output["target_ast_valid_flag"] = output["valid_ast_row_count"] > 0
    output["target_multi_phenotype_flag"] = output["target_ast_distinct_phenotype_count"] > 1
    output["quantitative_result_available"] = output["quantitative_result_available"].fillna(False)
    output["target_ast_worst_observed"] = output["worst_score"].map({1: "S", 2: "I", 3: "R"})
    output["outcome_r"] = np.where(output["worst_score"].eq(3), 1, np.where(output["worst_score"].notna(), 0, np.nan))
    output["outcome_nonsusceptible"] = np.where(
        output["worst_score"].ge(2), 1, np.where(output["worst_score"].eq(1), 0, np.nan)
    )
    output["outcome_rs_complete"] = np.where(
        output["worst_score"].eq(3), 1, np.where(output["worst_score"].eq(1), 0, np.nan)
    )
    output["source_database"] = "local_hospital"
    output["target_ast_resolution_rule"] = "reported_interpretation;event_worst_R_I_S"
    return output[
        [
            "source_database",
            "patient_id",
            "culture_id",
            "analysis_event_id",
            "target_drug",
            "target_drug_tested_flag",
            "target_ast_valid_flag",
            "raw_row_count",
            "valid_ast_row_count",
            "ast_s_row_count",
            "ast_i_row_count",
            "ast_r_row_count",
            "target_ast_distinct_phenotype_count",
            "organism_variant_count",
            "target_multi_phenotype_flag",
            "quantitative_result_available",
            "target_ast_worst_observed",
            "outcome_r",
            "outcome_nonsusceptible",
            "outcome_rs_complete",
            "target_ast_resolution_rule",
        ]
    ]


def build_prior_ast(events: pd.DataFrame, micro: pd.DataFrame) -> pd.DataFrame:
    history = micro[
        micro["target_drug"].notna()
        & micro["ast_normalized"].notna()
        & micro["review_ts"].notna()
    ].copy()
    history["ast_score"] = history["ast_normalized"].map({"S": 1, "I": 2, "R": 3})
    history["prior_pa"] = history["pathogen_norm"].isin(PA_NAMES)
    history["history_key"] = history.apply(
        lambda row: digest(
            "local-history-v2",
            "|".join(
                [
                    str(row["patient_id"]),
                    str(row["encounter_id"]),
                    str(row["barcode_raw"]),
                    str(row["specimen_no_raw"]),
                    str(row["target_drug"]),
                ]
            ),
        ),
        axis=1,
    )
    history = (
        history.groupby(["patient_id", "target_drug", "history_key"], dropna=False)
        .agg(
            available_time=("review_ts", "max"),
            ast_score=("ast_score", "max"),
            pa_ast_score=("ast_score", lambda x: x[history.loc[x.index, "prior_pa"]].max()),
        )
        .reset_index()
    )
    grouped = {(patient, drug): part.sort_values("available_time") for (patient, drug), part in history.groupby(["patient_id", "target_drug"])}
    records = []
    for event in events.itertuples(index=False):
        for drug in TARGET_DRUGS:
            prior = grouped.get((event.patient_id, drug))
            if prior is None:
                prior = history.iloc[0:0].copy()
                prior["days_before_t0"] = pd.Series(dtype=float)
            else:
                prior = prior[prior["available_time"] < event.culture_time_t0].copy()
                prior["days_before_t0"] = (
                    event.culture_time_t0 - prior["available_time"]
                ).dt.total_seconds() / 86400
            last = prior.iloc[-1] if not prior.empty else None
            for label, days in AST_WINDOWS:
                window = prior if days is None else prior[prior["days_before_t0"] <= days]
                counts = window["ast_score"].value_counts()
                pa_scores = window["pa_ast_score"].dropna()
                pa_counts = pa_scores.value_counts()
                records.append(
                    {
                        "source_database": "local_hospital",
                        "patient_id": event.patient_id,
                        "analysis_event_id": event.analysis_event_id,
                        "target_drug": drug,
                        "window_label": label,
                        "window_days": days,
                        "prior_ast_event_count": len(window),
                        "prior_ast_s_count": int(counts.get(1, 0)),
                        "prior_ast_i_count": int(counts.get(2, 0)),
                        "prior_ast_r_count": int(counts.get(3, 0)),
                        "prior_ast_r_rate": float((window["ast_score"] == 3).mean()) if len(window) else np.nan,
                        "prior_pa_ast_event_count": int(pa_scores.notna().sum()),
                        "prior_pa_ast_s_count": int(pa_counts.get(1, 0)),
                        "prior_pa_ast_i_count": int(pa_counts.get(2, 0)),
                        "prior_pa_ast_r_count": int(pa_counts.get(3, 0)),
                        "prior_pa_ast_r_rate": float((pa_scores == 3).mean()) if len(pa_scores) else np.nan,
                        "days_since_last_ast": float(last["days_before_t0"]) if last is not None else np.nan,
                        "last_ast": {1: "S", 2: "I", 3: "R"}.get(last["ast_score"]) if last is not None else pd.NA,
                        "last_pa_ast": {1: "S", 2: "I", 3: "R"}.get(last["pa_ast_score"]) if last is not None and pd.notna(last["pa_ast_score"]) else pd.NA,
                        "history_availability_rule": "review_time_strictly_before_t0",
                        "history_event_resolution_rule": "patient_admission_barcode_specimen_drug_worst_R_I_S",
                    }
                )
    return pd.DataFrame.from_records(records)


def load_drug_mapping() -> pd.DataFrame:
    sql = """
COPY (
  SELECT trim(drug_name) AS drug_name,
         max(drug_class) AS drug_class,
         max(drug_subclass) AS drug_subclass,
         max(spectrum_group) AS spectrum_group,
         max(mechanism_group) AS mechanism_group,
         max(carbapenem) AS carbapenem,
         max(anti_mrsa_vre) AS anti_mrsa_vre,
         max(antifungal) AS antifungal,
         max(anaerobe_coverage) AS anaerobe_coverage,
         max(anti_pseudomonal) AS anti_pseudomonal
  FROM local_hospital.antibiotic_orders_classified
  GROUP BY trim(drug_name)
  ORDER BY trim(drug_name)
) TO STDOUT WITH (FORMAT CSV, HEADER TRUE)
"""
    environment = os.environ.copy()
    if password := environment.get("RESEARCH_DB_PASSWORD"):
        environment["PGPASSWORD"] = password
    environment["PGOPTIONS"] = "-c default_transaction_read_only=on -c statement_timeout=300000"
    command = [
        environment.get("PSQL_BIN", "psql"),
        "--dbname", environment.get("LOCAL_DATABASE", "local_hospital"),
        "--no-password", "-X", "-v", "ON_ERROR_STOP=1", "-c", sql,
    ]
    result = subprocess.run(command, env=environment, check=True, capture_output=True, text=True)
    return pd.read_csv(io.StringIO(result.stdout), dtype=str)


def map_exposure_groups(orders: pd.DataFrame, mapping: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    frame = orders.copy()
    frame["drug_name_norm"] = frame["drug_name_raw"].astype("string").str.strip()
    mapping = mapping.drop_duplicates("drug_name")
    frame = frame.merge(mapping, left_on="drug_name_norm", right_on="drug_name", how="left")
    mapping_coverage = float(frame["drug_class"].notna().mean())
    name = frame["drug_name_norm"].fillna("")
    specific_patterns = {
        "meropenem": r"美[罗洛]培南",
        "imipenem": r"亚胺培南",
        "ceftazidime": r"头孢他啶",
        "cefepime": r"头孢吡肟",
        "piperacillin_tazobactam": r"哌拉西林.*他唑巴坦",
        "ciprofloxacin": r"环丙沙星",
        "tobramycin": r"妥布霉素",
        "amikacin": r"阿米卡星",
    }
    group_flags = {"any_recorded_antimicrobial": pd.Series(True, index=frame.index)}
    for group, pattern in specific_patterns.items():
        group_flags[group] = name.str.contains(pattern, regex=True, na=False)
    group_flags["carbapenem"] = frame["carbapenem"].astype("string").eq("1") | name.str.contains(
        r"美[罗洛]培南|亚胺培南|厄他培南|多利培南", regex=True, na=False
    )
    group_flags["fluoroquinolone"] = frame["drug_class"].astype("string").str.contains("喹诺酮", na=False)
    group_flags["aminoglycoside"] = frame["drug_class"].astype("string").str.contains("氨基糖苷", na=False)
    group_flags["anti_mrsa"] = frame["anti_mrsa_vre"].astype("string").eq("1")
    group_flags["antipseudomonal_beta_lactam"] = name.str.contains(
        r"哌拉西林.*他唑巴坦|头孢吡肟|头孢他啶|美[罗洛]培南|亚胺培南|氨曲南|头孢洛扎.*他唑巴坦|头孢他啶.*阿维巴坦|头孢哌酮.*舒巴坦",
        regex=True,
        na=False,
    )
    expanded = []
    for group in EXPOSURE_GROUPS:
        part = frame[group_flags[group]].copy()
        part["exposure_group"] = group
        expanded.append(part)
    return pd.concat(expanded, ignore_index=True), mapping_coverage


def build_prior_abx(events: pd.DataFrame, orders: pd.DataFrame, mapping: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    order_frame = orders[orders["start_ts"].notna()].copy()
    order_frame["identity_token"] = order_frame["identity_token_order"]
    order_frame["patient_id"] = order_frame.apply(
        lambda row: patient_hash(row["identity_token"])
        if pd.notna(row["identity_token"])
        else patient_hash("ADMISSION_ONLY|" + str(row["admission_norm"])),
        axis=1,
    )
    order_frame["invalid_interval"] = order_frame["stop_ts"].notna() & (order_frame["stop_ts"] < order_frame["start_ts"])
    order_frame["effective_stop_ts"] = order_frame["stop_ts"]
    order_frame.loc[order_frame["effective_stop_ts"].isna() | order_frame["invalid_interval"], "effective_stop_ts"] = order_frame["start_ts"]
    order_frame["course_key"] = order_frame.apply(
        lambda row: digest(
            "local-abx-course-v1",
            "|".join(
                [
                    str(row["patient_id"]),
                    str(row["admission_norm"]),
                    str(row["drug_name_raw"]),
                    str(row["order_type"]),
                    str(row["start_ts"]),
                    str(row["stop_ts"]),
                ]
            ),
        ),
        axis=1,
    )
    expanded, mapping_coverage = map_exposure_groups(order_frame, mapping)
    groups = {
        key: part.sort_values("start_ts")
        for key, part in expanded.groupby(["patient_id", "exposure_group"])
    }
    records = []
    for event in events.itertuples(index=False):
        for exposure_group in EXPOSURE_GROUPS:
            prior = groups.get((event.patient_id, exposure_group))
            if prior is None:
                prior = expanded.iloc[0:0]
            else:
                prior = prior[prior["start_ts"] < event.culture_time_t0].copy()
                prior["days_since_start"] = (
                    event.culture_time_t0 - prior["start_ts"]
                ).dt.total_seconds() / 86400
            days_since_last = float(prior["days_since_start"].min()) if len(prior) else np.nan
            for label, days in AST_WINDOWS:
                lower = event.culture_time_t0 - pd.Timedelta(days=days) if days is not None else None
                window = prior if days is None else prior[prior["effective_stop_ts"] >= lower]
                if len(window):
                    interval_start = window["start_ts"] if lower is None else window["start_ts"].clip(lower=lower)
                    interval_stop = window["effective_stop_ts"].clip(upper=event.culture_time_t0)
                    exposure_days = ((interval_stop - interval_start).dt.total_seconds() / 86400).clip(lower=0).sum()
                else:
                    exposure_days = 0.0
                records.append(
                    {
                        "source_database": "local_hospital",
                        "patient_id": event.patient_id,
                        "analysis_event_id": event.analysis_event_id,
                        "exposure_group": exposure_group,
                        "window_label": label,
                        "window_days": days,
                        "prior_abx_event_count": int(window["course_key"].nunique()),
                        "prior_abx_distinct_drug_count": int(window["drug_name_norm"].nunique()),
                        "prior_abx_any": bool(len(window)),
                        "days_since_last_exposure": days_since_last,
                        "summed_course_exposure_days": float(exposure_days),
                        "invalid_interval_count": int(window.loc[window["invalid_interval"], "course_key"].nunique()),
                        "current_admission_event_count": int(
                            window.loc[window["admission_norm"].eq(event.admission_norm), "course_key"].nunique()
                        ),
                        "active_at_t0_count": int(
                            window.loc[
                                (window["start_ts"] < event.culture_time_t0)
                                & (window["effective_stop_ts"] >= event.culture_time_t0),
                                "course_key",
                            ].nunique()
                        ),
                        "exposure_availability_rule": "start_time_strictly_before_t0;interval_clipped_at_t0",
                        "exposure_event_resolution_rule": "distinct_patient_admission_drug_order_type_start_stop",
                    }
                )
    return pd.DataFrame.from_records(records), mapping_coverage


def build_hospital_history(events: pd.DataFrame, admissions: pd.DataFrame) -> pd.DataFrame:
    patient_admissions = {patient: part for patient, part in admissions.groupby("patient_id")}
    records = []
    for event in events.itertuples(index=False):
        all_admissions = patient_admissions.get(event.patient_id, admissions.iloc[0:0])
        prior = all_admissions[
            all_admissions["discharge_ts"].notna()
            & (all_admissions["discharge_ts"] < event.culture_time_t0)
            & ~all_admissions["admission_norm"].eq(event.admission_norm)
        ].copy()
        prior["days_since_discharge"] = (
            event.culture_time_t0 - prior["discharge_ts"]
        ).dt.total_seconds() / 86400
        days_since_last = float(prior["days_since_discharge"].min()) if len(prior) else np.nan
        for label, days in HOSPITAL_WINDOWS:
            lower = event.culture_time_t0 - pd.Timedelta(days=days) if days is not None else None
            window = prior if days is None else prior[prior["discharge_ts"] >= lower]
            if len(window):
                interval_start = window["admit_ts"] if lower is None else window["admit_ts"].clip(lower=lower)
                interval_stop = window["discharge_ts"].clip(upper=event.culture_time_t0)
                hospital_days = ((interval_stop - interval_start).dt.total_seconds() / 86400).clip(lower=0).sum()
            else:
                hospital_days = 0.0
            records.append(
                {
                    "source_database": "local_hospital",
                    "patient_id": event.patient_id,
                    "analysis_event_id": event.analysis_event_id,
                    "window_label": label,
                    "window_days": days,
                    "prior_recorded_hospitalization_count": int(len(window)),
                    "prior_recorded_hospital_days": float(hospital_days),
                    "prior_recorded_icu_admission_count": int(window["icu_admission_flag"].sum()),
                    "prior_recorded_transfer_count": int(window["transfer_flag"].sum()),
                    "days_since_last_recorded_hospital_discharge": days_since_last,
                    "current_los_before_t0_days": event.current_los_before_t0_days,
                    "current_admission_icu_flag": event.current_admission_icu_flag,
                    "hospital_history_availability_rule": "recorded_admissions_with_discharge_strictly_before_t0",
                    "hospital_history_scope": "admissions_present_in_antimicrobial_source",
                }
            )
    return pd.DataFrame.from_records(records)


def diagnosis_flags(text: object) -> dict[str, int]:
    value = "" if pd.isna(text) else str(text).upper()
    return {name: int(bool(re.search(pattern, value, flags=re.IGNORECASE))) for name, pattern in COMORBIDITY_PATTERNS.items()}


def load_baseline(path: Path, admissions: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_excel(path, sheet_name="Sheet1", usecols=[0, 11, 12, 13], dtype=str, engine="openpyxl")
    frame.columns = ["admission_raw", "icd_code_raw", "procedure_raw", "procedure_code_raw"]
    frame["admission_norm"] = norm_admission(frame["admission_raw"])
    admission_map = admissions[["admission_norm", "patient_id", "admit_ts", "discharge_ts"]].drop_duplicates("admission_norm")
    return frame.merge(admission_map, on="admission_norm", how="left")


def build_comorbidity(events: pd.DataFrame, admissions: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    patient_admissions = {patient: part for patient, part in admissions.groupby("patient_id")}
    baseline_by_admission = baseline.set_index("admission_norm", drop=False)
    current_by_admission = admissions.set_index("admission_norm", drop=False)
    records = []
    for event in events.itertuples(index=False):
        all_admissions = patient_admissions.get(event.patient_id, admissions.iloc[0:0])
        prior = all_admissions[
            all_admissions["discharge_ts"].notna()
            & (all_admissions["discharge_ts"] < event.culture_time_t0)
            & ~all_admissions["admission_norm"].eq(event.admission_norm)
        ].copy()
        prior_365 = prior[prior["discharge_ts"] >= event.culture_time_t0 - pd.Timedelta(days=365)]
        current_admit_text = ""
        if event.admission_norm in current_by_admission.index:
            current_row = current_by_admission.loc[event.admission_norm]
            if isinstance(current_row, pd.DataFrame):
                current_row = current_row.iloc[0]
            current_admit_text = current_row["admit_diagnosis_raw"]
        all_prior_text = "|".join(prior["discharge_diagnosis_raw"].dropna().astype(str))
        prior_365_text = "|".join(prior_365["discharge_diagnosis_raw"].dropna().astype(str))
        prior_codes = baseline[baseline["admission_norm"].isin(prior["admission_norm"])]["icd_code_raw"].dropna().astype(str)
        prior_365_codes = baseline[baseline["admission_norm"].isin(prior_365["admission_norm"])]["icd_code_raw"].dropna().astype(str)
        all_flags = diagnosis_flags(all_prior_text + "|" + "|".join(prior_codes))
        flags_365 = diagnosis_flags(prior_365_text + "|" + "|".join(prior_365_codes))
        current_flags = diagnosis_flags(current_admit_text)
        record = {
            "source_database": "local_hospital",
            "patient_id": event.patient_id,
            "analysis_event_id": event.analysis_event_id,
            "prior_recorded_admission_count": int(len(prior)),
            "prior_365d_recorded_admission_count": int(len(prior_365)),
            "prior_diagnosis_text_admission_count": int(prior["discharge_diagnosis_raw"].notna().sum()),
            "prior_icd_primary_admission_count": int(prior["admission_norm"].isin(baseline["admission_norm"]).sum()),
            "current_admit_diagnosis_available_flag": bool(pd.notna(current_admit_text) and str(current_admit_text).strip()),
            "comorbidity_resolution_rule": "local_keyword_icd_mapping_v2;prior_discharge_diagnoses_before_t0_plus_current_admit_diagnosis;primary_icd_augmented",
            "charlson_score": np.nan,
            "charlson_not_computable_reason": "only_primary_icd_available_for_subset",
        }
        for name in COMORBIDITY_PATTERNS:
            record[f"{name}_flag_all_prior"] = all_flags[name]
            record[f"{name}_flag_365d"] = flags_365[name]
            record[f"{name}_flag_current_admit"] = current_flags[name]
        record["comorbidity_count_all_prior"] = int(sum(all_flags.values()))
        record["comorbidity_count_365d"] = int(sum(flags_365.values()))
        record["comorbidity_count_current_admit"] = int(sum(current_flags.values()))
        records.append(record)
    return pd.DataFrame.from_records(records)


def build_procedures(events: pd.DataFrame, admissions: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    patient_admissions = {patient: part for patient, part in admissions.groupby("patient_id")}
    records = []
    for event in events.itertuples(index=False):
        all_admissions = patient_admissions.get(event.patient_id, admissions.iloc[0:0])
        prior_admissions = all_admissions[
            all_admissions["discharge_ts"].notna()
            & (all_admissions["discharge_ts"] < event.culture_time_t0)
            & ~all_admissions["admission_norm"].eq(event.admission_norm)
        ][["admission_norm", "discharge_ts"]]
        prior = baseline.merge(prior_admissions, on="admission_norm", how="inner", suffixes=("", "_admission"))
        prior["days_since_discharge"] = (
            event.culture_time_t0 - prior["discharge_ts_admission"]
        ).dt.total_seconds() / 86400
        for label, days in HOSPITAL_WINDOWS:
            admitted_window = prior_admissions if days is None else prior_admissions[
                prior_admissions["discharge_ts"] >= event.culture_time_t0 - pd.Timedelta(days=days)
            ]
            window = prior if days is None else prior[prior["days_since_discharge"] <= days]
            coverage_count = int(window["admission_norm"].nunique())
            coverage_denominator = int(admitted_window["admission_norm"].nunique())
            procedure_text = "|".join(window["procedure_raw"].dropna().astype(str))
            flags = {
                name: int(bool(re.search(pattern, procedure_text, flags=re.IGNORECASE)))
                for name, pattern in PROCEDURE_PATTERNS.items()
            }
            record = {
                "source_database": "local_hospital",
                "patient_id": event.patient_id,
                "analysis_event_id": event.analysis_event_id,
                "window_label": label,
                "window_days": days,
                "prior_recorded_admission_count": coverage_denominator,
                "prior_admission_with_primary_procedure_source_count": coverage_count,
                "procedure_source_coverage_rate": coverage_count / coverage_denominator if coverage_denominator else np.nan,
                "prior_primary_procedure_record_count": int(window["procedure_raw"].notna().sum()),
                "days_since_last_primary_procedure_source": float(window["days_since_discharge"].min()) if len(window) else np.nan,
                "procedure_resolution_rule": "local_procedure_mapping_v2;primary_procedure_only;prior_completed_admissions;zero_is_missing_when_source_coverage_zero",
            }
            for name, value in flags.items():
                record[f"prior_{name}_flag"] = value if coverage_count else pd.NA
            records.append(record)
    return pd.DataFrame.from_records(records)


def secure_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    path.chmod(0o600)


def monotonic_check(frame: pd.DataFrame, keys: list[str], value: str, labels: list[str]) -> bool:
    order = {label: index for index, label in enumerate(labels)}
    test = frame.copy()
    test["_window_order"] = test["window_label"].map(order)
    test = test.sort_values(keys + ["_window_order"])
    return bool(test.groupby(keys)[value].apply(lambda x: x.fillna(0).is_monotonic_increasing).all())


def build_checks(
    events: pd.DataFrame,
    outcomes: pd.DataFrame,
    prior_ast: pd.DataFrame,
    prior_abx: pd.DataFrame,
    hospital: pd.DataFrame,
    comorbidity: pd.DataFrame,
    procedures: pd.DataFrame,
    mapping_coverage: float,
    admission_match_count: int,
    target_admission_count: int,
) -> pd.DataFrame:
    checks = []

    def add(name: str, passed: bool, evidence: object):
        checks.append({"source_database": "local_hospital", "check": name, "passed": bool(passed), "evidence": evidence})

    add("event_key_unique", events["analysis_event_id"].is_unique, events["analysis_event_id"].nunique())
    add("patient_id_is_hash", events["patient_id"].str.match(r"^lhp_[0-9a-f]{24}$").all(), len(events))
    add("encounter_id_is_hash", events["encounter_id"].str.match(r"^lhe_[0-9a-f]{24}$").all(), len(events))
    add("target_admission_link_complete", admission_match_count == target_admission_count, f"{admission_match_count}/{target_admission_count}")
    add("exactly_8_outcome_slots", len(outcomes) == len(events) * 8, len(outcomes))
    add("outcome_key_unique", ~outcomes.duplicated(["analysis_event_id", "target_drug"]).any(), len(outcomes))
    add("exactly_56_prior_ast_rows", len(prior_ast) == len(events) * 8 * 7, len(prior_ast))
    add("prior_ast_key_unique", ~prior_ast.duplicated(["analysis_event_id", "target_drug", "window_label"]).any(), len(prior_ast))
    add(
        "prior_ast_window_monotonic",
        monotonic_check(prior_ast, ["analysis_event_id", "target_drug"], "prior_ast_event_count", [x[0] for x in AST_WINDOWS]),
        "prior_ast_event_count",
    )
    add("exactly_98_prior_abx_rows", len(prior_abx) == len(events) * 14 * 7, len(prior_abx))
    add("prior_abx_key_unique", ~prior_abx.duplicated(["analysis_event_id", "exposure_group", "window_label"]).any(), len(prior_abx))
    add(
        "prior_abx_window_monotonic",
        monotonic_check(prior_abx, ["analysis_event_id", "exposure_group"], "prior_abx_event_count", [x[0] for x in AST_WINDOWS]),
        "prior_abx_event_count",
    )
    add("drug_mapping_coverage_ge_99pct", mapping_coverage >= 0.99, f"{mapping_coverage:.4f}")
    add("exactly_6_hospital_rows", len(hospital) == len(events) * 6, len(hospital))
    add("hospital_key_unique", ~hospital.duplicated(["analysis_event_id", "window_label"]).any(), len(hospital))
    add(
        "hospital_window_monotonic",
        monotonic_check(hospital, ["analysis_event_id"], "prior_recorded_hospitalization_count", [x[0] for x in HOSPITAL_WINDOWS]),
        "prior_recorded_hospitalization_count",
    )
    add("one_comorbidity_row_per_event", len(comorbidity) == len(events), len(comorbidity))
    add("comorbidity_key_unique", comorbidity["analysis_event_id"].is_unique, len(comorbidity))
    add("exactly_6_procedure_rows", len(procedures) == len(events) * 6, len(procedures))
    add("procedure_key_unique", ~procedures.duplicated(["analysis_event_id", "window_label"]).any(), len(procedures))
    add("index_14d_not_exceed_all", int(events["index_14d_flag"].sum()) <= len(events), int(events["index_14d_flag"].sum()))
    add("index_30d_not_exceed_14d", int(events["index_30d_flag"].sum()) <= int(events["index_14d_flag"].sum()), int(events["index_30d_flag"].sum()))
    return pd.DataFrame(checks)


def main() -> None:
    os.umask(0o077)
    args = parse_args()
    paths = source_paths(args.source_root)
    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.qa_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.output_dir.chmod(0o700)
    args.qa_dir.chmod(0o700)

    micro = load_microbiology(paths["micro"])
    orders = load_antibiotics(paths["antibiotic"])
    admissions, admission_tokens, ambiguous_admissions = build_admissions(orders)
    micro = attach_patient_identity(micro, admission_tokens, ambiguous_admissions)

    events_internal, pa_rows = build_events(micro, admissions)
    target_admissions = set(events_internal["admission_norm"].dropna().astype(str))
    admission_match_count = len(target_admissions & set(admissions["admission_norm"].dropna().astype(str)))

    outcomes = build_outcomes(events_internal, pa_rows)
    prior_ast = build_prior_ast(events_internal, micro)
    if args.drug_map is None:
        drug_mapping = load_drug_mapping()
    else:
        drug_mapping = pd.read_csv(args.drug_map, dtype=str)
    prior_abx, mapping_coverage = build_prior_abx(events_internal, orders, drug_mapping)
    hospital = build_hospital_history(events_internal, admissions)
    baseline = load_baseline(paths["baseline"], admissions)
    comorbidity = build_comorbidity(events_internal, admissions, baseline)
    procedures = build_procedures(events_internal, admissions, baseline)

    event_output_columns = [column for column in events_internal.columns if column not in {
        "admission_norm", "barcode_raw", "specimen_no_raw", "sex_raw", "specimen_type_raw", "admit_ts", "admit_dept_raw", "previous_pa_t0"
    }]
    events = events_internal[event_output_columns].copy()

    secure_write(events, args.output_dir / "events_local_v2.csv")
    secure_write(outcomes, args.output_dir / "outcomes_local_v2.csv")
    secure_write(prior_ast, args.output_dir / "prior_ast_local_v2.csv")
    secure_write(prior_abx, args.output_dir / "prior_abx_local.csv")
    secure_write(hospital, args.output_dir / "prior_hospital_local.csv")
    secure_write(comorbidity, args.output_dir / "comorbidity_local.csv")
    secure_write(procedures, args.output_dir / "prior_procedure_local.csv")

    checks = build_checks(
        events,
        outcomes,
        prior_ast,
        prior_abx,
        hospital,
        comorbidity,
        procedures,
        mapping_coverage,
        admission_match_count,
        len(target_admissions),
    )
    linkage_summary = pd.DataFrame(
        [
            {"metric": "eligible_events", "value": len(events)},
            {"metric": "distinct_hashed_patients", "value": events["patient_id"].nunique()},
            {"metric": "distinct_hashed_encounters", "value": events["encounter_id"].nunique()},
            {"metric": "target_encounters_matched_to_admission_source", "value": admission_match_count},
            {"metric": "target_encounters_total", "value": len(target_admissions)},
            {"metric": "longitudinal_identity_event_coverage", "value": float(events["longitudinal_link_flag"].mean())},
            {"metric": "14d_index_events", "value": int(events["index_14d_flag"].sum())},
            {"metric": "30d_index_events", "value": int(events["index_30d_flag"].sum())},
            {"metric": "drug_classification_mapping_coverage", "value": mapping_coverage},
            {"metric": "ambiguous_admission_identity_count_all_source", "value": len(ambiguous_admissions)},
        ]
    )
    risk_register = pd.DataFrame(
        [
            {
                "severity": "medium",
                "risk": "the masked identity is a pseudonymous linkage key, not an official enterprise patient identifier; cross-source names are not reliable enough to form the key",
                "current_action": "use exact masked-identity/admission agreement only; do not use name in the key; conflicts fall back to encounter-only identity",
            },
            {
                "severity": "medium",
                "risk": "hospitalization history is limited to admissions represented in the antimicrobial source",
                "current_action": "feature names use prior_recorded_; retain source-scope flag",
            },
            {
                "severity": "high",
                "risk": "only primary ICD/procedure is available for a subset of admissions",
                "current_action": "do not compute Charlson; expose coverage and treat zero as missing when coverage is zero",
            },
            {
                "severity": "medium",
                "risk": "diagnosis and procedure keyword mappings are source-specific",
                "current_action": "retain as Local source-specific features pending manual chart/code validation",
            },
        ]
    )
    secure_write(checks, args.qa_dir / "checks.csv")
    secure_write(linkage_summary, args.qa_dir / "linkage_summary.csv")
    secure_write(risk_register, args.qa_dir / "risk_register.csv")
    run_summary = {
        "output_dir": str(args.output_dir),
        "qa_dir": str(args.qa_dir),
        "events": len(events),
        "patients": int(events["patient_id"].nunique()),
        "index_14d": int(events["index_14d_flag"].sum()),
        "checks_passed": int(checks["passed"].sum()),
        "checks_total": len(checks),
    }
    (args.qa_dir / "run_summary.json").write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.qa_dir / "run_summary.json").chmod(0o600)
    print(json.dumps(run_summary, ensure_ascii=False))
    if not checks["passed"].all():
        failed = checks.loc[~checks["passed"], "check"].tolist()
        raise RuntimeError("Local Core-2 QA failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
