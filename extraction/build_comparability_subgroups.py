#!/usr/bin/env python3
"""Create cross-cohort comparability table and subgroup failure analysis."""

from __future__ import annotations

import hashlib
import json
import os
import textwrap
from pathlib import Path

os.umask(0o077)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score

import run_meropenem_pilot as pilot


ROOT = Path(__file__).resolve().parents[1]
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
ABLATION_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
MEROPENEM_DIR = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1"
OUT_DIR = ROOT / "output" / "results" / "comparability_subgroups_v1"
SEED = 20260901
BOOTSTRAP_REPLICATES = 500
MIN_ROWS = 100
MIN_RESISTANT = 20
MIN_NONRESISTANT = 20

DRUGS = [
    "meropenem",
    "cefepime",
    "ceftazidime",
    "piperacillin_tazobactam",
    "ciprofloxacin",
    "tobramycin",
]
DRUG_LABELS = {
    "meropenem": "MEM",
    "cefepime": "FEP",
    "ceftazidime": "CAZ",
    "piperacillin_tazobactam": "TZP",
    "ciprofloxacin": "CIP",
    "tobramycin": "TOB",
}
SOURCES = ["armd_mgb", "mimiciv", "local_hospital"]
SOURCE_LABELS = {
    "armd_mgb": "ARMD-MGB",
    "mimiciv": "MIMIC-IV",
    "local_hospital": "Local hospital",
}
SOURCE_COHORT = {
    "armd_mgb": "armd_mgb_oof",
    "mimiciv": "mimiciv_external",
    "local_hospital": "local_hospital_external",
}
COHORT_LABELS = {
    "armd_mgb_oof": "ARMD-MGB (OOF)",
    "mimiciv_external": "MIMIC-IV (external)",
    "local_hospital_external": "Local hospital (external)",
}
SUBGROUP_LEVELS = [
    ("Overall", "All", "Overall"),
    ("Age", "18–44", "Age 18–44 y"),
    ("Age", "45–64", "Age 45–64 y"),
    ("Age", "65–74", "Age 65–74 y"),
    ("Age", "≥75", "Age ≥75 y"),
    ("Sex", "female", "Female"),
    ("Sex", "male", "Male"),
    ("Setting", "Inpatient", "Inpatient"),
    ("Setting", "Other/unknown", "Other/unknown setting"),
    ("Prior PA target-drug AST", "0", "Prior PA AST: 0"),
    ("Prior PA target-drug AST", "1", "Prior PA AST: 1"),
    ("Prior PA target-drug AST", "≥2", "Prior PA AST: ≥2"),
]


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    OUT_DIR.chmod(0o700)


def set_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.0,
            "axes.titlesize": 7.8,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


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


def matrix_path(source: str) -> Path:
    return MATRIX_DIR / f"matrix_{source}_index_14d.csv"


def prediction_path(drug: str, cohort: str) -> Path:
    if drug == "meropenem":
        return MEROPENEM_DIR / "predictions" / "all_events" / f"{cohort}.csv"
    return ABLATION_DIR / "drugs" / drug / "predictions" / "all_events" / f"{cohort}.csv"


def load_six_drug_matrices() -> dict[str, pd.DataFrame]:
    columns = [
        "source_database", "analysis_event_id", "model_row_id", "patient_id",
        "target_drug", "culture_time_t0", "date_shifted_flag", "age_group", "sex",
        "setting_harmonized", "event_sequence_all", "prior_pa_culture_any",
        "history_identity_reliable_flag", "target_multi_phenotype_flag",
        "ast__prior_ast_event_count__all_prior",
        "ast__prior_pa_ast_event_count__all_prior",
        "abx_any__any_recorded_antimicrobial__all_prior",
        "abx_same_drug_any__all_prior", "outcome_r", "outcome_nonsusceptible",
        "outcome_rs_complete",
    ]
    matrices = {}
    for source in SOURCES:
        frame = pd.read_csv(matrix_path(source), usecols=columns, low_memory=False)
        frame = frame.loc[frame["target_drug"].isin(DRUGS)].copy()
        matrices[source] = frame.reset_index(drop=True)
    return matrices


def format_count(numerator: int, denominator: int) -> str:
    return f"{numerator:,} ({100*numerator/denominator:.1f}%)" if denominator else "—"


def build_table_s2(matrices: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []

    def add_text(order: int, section: str, characteristic: str, grain: str,
                 values: dict[str, str], interpretation: str) -> None:
        for source in SOURCES:
            rows.append(
                {
                    "order": order, "section": section, "characteristic": characteristic,
                    "grain": grain, "source": source, "numerator": np.nan,
                    "denominator": np.nan, "percent": np.nan,
                    "value_text": values[source], "interpretation": interpretation,
                }
            )

    def add_numeric(order: int, section: str, characteristic: str, grain: str,
                    values: dict[str, tuple[int, int]], interpretation: str,
                    counts_only: bool = False) -> None:
        for source in SOURCES:
            numerator, denominator = values[source]
            text = f"{numerator:,}" if counts_only else format_count(numerator, denominator)
            rows.append(
                {
                    "order": order, "section": section, "characteristic": characteristic,
                    "grain": grain, "source": source, "numerator": numerator,
                    "denominator": denominator, "percent": 100*numerator/denominator if denominator else np.nan,
                    "value_text": text, "interpretation": interpretation,
                }
            )

    events = {
        source: frame.sort_values(["analysis_event_id", "target_drug"]).drop_duplicates("analysis_event_id")
        for source, frame in matrices.items()
    }
    add_text(
        1, "Cohort structure", "Analysis role", "Cohort",
        {
            "armd_mgb": "Development; nested OOF",
            "mimiciv": "Locked external validation A",
            "local_hospital": "Locked external validation B",
        },
        "No model fitting, feature selection, calibration, or threshold selection used either external cohort.",
    )
    local_dates = pd.to_datetime(events["local_hospital"]["culture_time_t0"], errors="raise")
    add_text(
        2, "Cohort structure", "Calendar-time interpretation", "Cohort",
        {
            "armd_mgb": "Patient-level shifted; calendar years not interpretable",
            "mimiciv": "Patient-level shifted; calendar years not interpretable",
            "local_hospital": f"Actual calendar: {local_dates.min().date()} to {local_dates.max().date()}",
        },
        "Only Local Hospital supports real calendar-time drift analyses.",
    )
    add_numeric(
        3, "Cohort structure", "Patients", "Patient",
        {source: (int(events[source]["patient_id"].nunique()), 1) for source in SOURCES},
        "Unique patients contributing at least one eligible index event.", counts_only=True,
    )
    add_numeric(
        4, "Cohort structure", "Eligible index events", "Event",
        {source: (len(events[source]), 1) for source in SOURCES},
        "One adult respiratory P. aeruginosa index event per analysis_event_id.", counts_only=True,
    )
    add_numeric(
        5, "Cohort structure", "Six-drug event–drug rows", "Event–drug",
        {source: (len(matrices[source]), 1) for source in SOURCES},
        "Rows with a valid current AST outcome for one of the six modelled drugs.", counts_only=True,
    )
    values = {}
    for source in SOURCES:
        counts = events[source].groupby("patient_id")["analysis_event_id"].nunique()
        values[source] = f"{counts.median():.0f} ({counts.quantile(.25):.0f}–{counts.quantile(.75):.0f})"
    add_text(6, "Cohort structure", "Events per patient, median (IQR)", "Patient", values,
             "Repeated events motivate patient-grouped resampling and validation.")
    add_numeric(
        7, "Cohort structure", "First eligible event", "Event",
        {source: (int(events[source]["event_sequence_all"].eq(1).sum()), len(events[source])) for source in SOURCES},
        "First event is defined by event_sequence_all=1.",
    )
    add_numeric(
        8, "Cohort structure", "Recurrent/later event", "Event",
        {source: (int(events[source]["event_sequence_all"].gt(1).sum()), len(events[source])) for source in SOURCES},
        "Events after the first eligible P. aeruginosa event.",
    )
    add_numeric(
        9, "Demographic and encounter fields", "Age group recorded", "Event",
        {source: (int(events[source]["age_group"].notna().sum()), len(events[source])) for source in SOURCES},
        "Age is harmonized into adult age bands; exact age is not used.",
    )
    add_numeric(
        10, "Demographic and encounter fields", "Sex recorded", "Event",
        {source: (int(events[source]["sex"].isin(["female", "male"]).sum()), len(events[source])) for source in SOURCES},
        "Only harmonized female/male source values were present in the common matrices.",
    )
    add_numeric(
        11, "Demographic and encounter fields", "Known encounter setting", "Event",
        {source: (int(events[source]["setting_harmonized"].ne("unknown").sum()), len(events[source])) for source in SOURCES},
        "Outpatient_or_unlinked is retained as a valid harmonized category; only explicit unknown is missing.",
    )
    add_numeric(
        12, "Demographic and encounter fields", "Inpatient setting", "Event",
        {source: (int(events[source]["setting_harmonized"].eq("inpatient").sum()), len(events[source])) for source in SOURCES},
        "Local Hospital is inpatient-only in this extract, so local setting comparisons are not identifiable.",
    )
    add_numeric(
        13, "Longitudinal history", "Reliable longitudinal identity linkage", "Event",
        {source: (int(events[source]["history_identity_reliable_flag"].eq(1).sum()), len(events[source])) for source in SOURCES},
        "Rows failing this flag remain in the primary locked validation but were examined in sensitivity analysis.",
    )
    add_numeric(
        14, "Longitudinal history", "Any prior P. aeruginosa culture", "Event",
        {source: (int(events[source]["prior_pa_culture_any"].eq(1).sum()), len(events[source])) for source in SOURCES},
        "No prior record is not equivalent to proof of no prior culture outside the source system.",
    )
    add_numeric(
        15, "Longitudinal history", "Any recorded prior antimicrobial exposure", "Event",
        {source: (int(events[source]["abx_any__any_recorded_antimicrobial__all_prior"].eq(1).sum()), len(events[source])) for source in SOURCES},
        "This is recorded exposure within each source, not medication reconciliation completeness.",
    )
    add_numeric(
        16, "Longitudinal history", "Any prior target-drug AST", "Event–drug",
        {source: (int(matrices[source]["ast__prior_ast_event_count__all_prior"].gt(0).sum()), len(matrices[source])) for source in SOURCES},
        "Drug-specific history available strictly before the index time.",
    )
    add_numeric(
        17, "Longitudinal history", "Any prior P. aeruginosa target-drug AST", "Event–drug",
        {source: (int(matrices[source]["ast__prior_pa_ast_event_count__all_prior"].gt(0).sum()), len(matrices[source])) for source in SOURCES},
        "This is the principal history-density variable used for subgroup analysis.",
    )
    add_numeric(
        18, "Longitudinal history", "Any prior same-drug exposure", "Event–drug",
        {source: (int(matrices[source]["abx_same_drug_any__all_prior"].eq(1).sum()), len(matrices[source])) for source in SOURCES},
        "Mapped within each source medication dictionary.",
    )
    add_numeric(
        19, "Longitudinal history", "Prior tobramycin exposure among TOB rows", "TOB event–drug",
        {
            source: (
                int(matrices[source].loc[matrices[source]["target_drug"].eq("tobramycin"), "abx_same_drug_any__all_prior"].eq(1).sum()),
                int(matrices[source]["target_drug"].eq("tobramycin").sum()),
            )
            for source in SOURCES
        },
        "Local Hospital contains no mapped tobramycin exposure; this is structural source sparsity, not evidence of no aminoglycoside use.",
    )
    add_numeric(
        20, "Outcome capture", "Intermediate current AST", "Event–drug",
        {source: (int(matrices[source]["outcome_rs_complete"].isna().sum()), len(matrices[source])) for source in SOURCES},
        "Primary outcome treats I with S; alternative handling was evaluated in sensitivity analyses.",
    )
    add_numeric(
        21, "Outcome capture", "Multiple current phenotypes", "Event–drug",
        {source: (int(matrices[source]["target_multi_phenotype_flag"].eq(1).sum()), len(matrices[source])) for source in SOURCES},
        "The exact zero in Local Hospital indicates a source-resolution difference and should not be interpreted as biological absence.",
    )
    add_numeric(
        22, "Data quality", "Complete binary primary outcome", "Event–drug",
        {source: (int(matrices[source]["outcome_r"].isin([0, 1]).sum()), len(matrices[source])) for source in SOURCES},
        "Primary model outcome is R versus S+I.",
    )
    add_numeric(
        23, "Data quality", "Missing patient identifier", "Event–drug",
        {source: (int(matrices[source]["patient_id"].isna().sum()), len(matrices[source])) for source in SOURCES},
        "Zero is required for patient-grouped validation.",
    )
    add_numeric(
        24, "Data quality", "Duplicate model_row_id", "Event–drug",
        {source: (int(matrices[source]["model_row_id"].duplicated(keep=False).sum()), len(matrices[source])) for source in SOURCES},
        "model_row_id is the prediction-to-matrix audit key.",
    )
    add_numeric(
        25, "Data quality", "Duplicate event–drug key", "Event–drug",
        {
            source: (
                int(matrices[source].duplicated(["analysis_event_id", "target_drug"], keep=False).sum()),
                len(matrices[source]),
            )
            for source in SOURCES
        },
        "The intended analysis grain is one row per event and target drug.",
    )
    feature_spec = json.loads((MATRIX_DIR / "feature_set.json").read_text())
    feature_count = len(feature_spec["feature_columns"])
    add_text(
        26, "Data quality", "Common Core-2 predictor columns present", "Cohort",
        {
            source: f"{sum(column in matrices[source].columns or column in pd.read_csv(matrix_path(source), nrows=0).columns for column in feature_spec['feature_columns'])}/{feature_count}"
            for source in SOURCES
        },
        "The same frozen predictor names are passed to all three cohorts.",
    )
    add_text(
        27, "Design exclusions", "AST final report timestamp", "Cohort",
        {source: "Unavailable in common Core-2; not used" for source in SOURCES},
        "The prediction time origin is specimen collection, not final AST reporting.",
    )
    add_text(
        28, "Design exclusions", "Vital signs", "Cohort",
        {source: "Not included" for source in SOURCES},
        "Excluded by the current study design before model development.",
    )

    long = pd.DataFrame(rows).sort_values(["order", "source"]).reset_index(drop=True)
    wide = long.pivot_table(
        index=["order", "section", "characteristic", "grain", "interpretation"],
        columns="source", values="value_text", aggfunc="first",
    ).reset_index()
    wide = wide[[
        "order", "section", "characteristic", "grain",
        "armd_mgb", "mimiciv", "local_hospital", "interpretation",
    ]].sort_values("order")
    return long, wide


def add_subgroup_columns(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    age_map = {
        "18-24": "18–44", "25-34": "18–44", "35-44": "18–44",
        "45-54": "45–64", "55-64": "45–64", "65-74": "65–74",
        "75-84": "≥75", "85-89": "≥75", "90+": "≥75",
    }
    output["Age"] = output["age_group"].map(age_map)
    output["Sex"] = output["sex"]
    output["Setting"] = np.where(
        output["setting_harmonized"].eq("inpatient"), "Inpatient", "Other/unknown"
    )
    counts = pd.to_numeric(output["ast__prior_pa_ast_event_count__all_prior"], errors="coerce")
    output["Prior PA target-drug AST"] = np.select(
        [counts.eq(0), counts.eq(1), counts.ge(2)], ["0", "1", "≥2"], default=None
    )
    return output


def threshold_map() -> dict[str, float]:
    performance = pd.read_csv(ABLATION_DIR / "six_drug_ablation_performance.csv")
    selected = performance.loc[
        performance["population"].eq("all_events")
        & performance["cohort"].eq("armd_mgb_oof")
        & performance["model"].eq("E_full_core2")
    ]
    return selected.set_index("target_drug")["armd_oof_threshold"].to_dict()


def performance_point(frame: pd.DataFrame, threshold: float) -> dict:
    y = frame["outcome_r"].to_numpy(int)
    p = frame["pred__E_full_core2"].to_numpy(float)
    prediction = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    calibration_intercept, calibration_slope = pilot.calibration_parameters(y, p)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "false_negative_rate": float(fn / (tp + fn)) if tp + fn else np.nan,
        "calibration_intercept": float(calibration_intercept),
        "calibration_slope": float(calibration_slope),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def bootstrap_subgroup(
    frame: pd.DataFrame, threshold: float, seed: int
) -> dict[str, np.ndarray]:
    frame = frame.reset_index(drop=True)
    groups = {
        patient: indices.to_numpy()
        for patient, indices in frame.groupby("patient_id", sort=False).groups.items()
    }
    patients = np.asarray(list(groups), dtype=object)
    rng = np.random.default_rng(seed)
    draws = {metric: [] for metric in ["roc_auc", "pr_auc", "brier_score", "false_negative_rate"]}
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_patients = rng.choice(patients, size=len(patients), replace=True)
        indices = np.concatenate([groups[patient] for patient in sampled_patients])
        sample = frame.iloc[indices]
        y = sample["outcome_r"].to_numpy(int)
        p = sample["pred__E_full_core2"].to_numpy(float)
        if np.unique(y).size == 2:
            draws["roc_auc"].append(roc_auc_score(y, p))
            draws["pr_auc"].append(average_precision_score(y, p))
        draws["brier_score"].append(brier_score_loss(y, p))
        positives = y == 1
        if positives.any():
            draws["false_negative_rate"].append(float(np.mean(p[positives] < threshold)))
    return {metric: np.asarray(values, dtype=float) for metric, values in draws.items()}


def compile_subgroups(matrices: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    thresholds = threshold_map()
    metric_rows = []
    interval_rows = []
    manifest_rows = []
    for drug_index, drug in enumerate(DRUGS):
        for source_index, source in enumerate(SOURCES):
            cohort = SOURCE_COHORT[source]
            path = prediction_path(drug, cohort)
            prediction = pd.read_csv(
                path,
                usecols=["model_row_id", "patient_id", "outcome_r", "pred__E_full_core2"],
            )
            matrix = matrices[source].loc[
                matrices[source]["target_drug"].eq(drug),
                [
                    "model_row_id", "age_group", "sex", "setting_harmonized",
                    "ast__prior_pa_ast_event_count__all_prior",
                ],
            ]
            joined = prediction.merge(matrix, on="model_row_id", validate="one_to_one")
            if len(joined) != len(prediction):
                raise AssertionError(f"Incomplete subgroup join: {drug}, {source}")
            joined = add_subgroup_columns(joined)
            manifest_rows.append(
                {
                    "target_drug": drug, "source": source, "cohort": cohort,
                    "prediction_file": str(path.relative_to(ROOT)),
                    "prediction_sha256": sha256(path),
                    "matrix_file": str(matrix_path(source).relative_to(ROOT)),
                    "matrix_sha256": sha256(matrix_path(source)),
                    "joined_rows": len(joined),
                }
            )
            for subgroup_index, (dimension, level, label) in enumerate(SUBGROUP_LEVELS):
                subset = joined if dimension == "Overall" else joined.loc[joined[dimension].eq(level)]
                rows = len(subset)
                patients = subset["patient_id"].nunique()
                resistant = int(subset["outcome_r"].sum())
                nonresistant = rows - resistant
                eligible = rows >= MIN_ROWS and resistant >= MIN_RESISTANT and nonresistant >= MIN_NONRESISTANT
                reason = ""
                if not eligible:
                    failures = []
                    if rows < MIN_ROWS:
                        failures.append(f"rows<{MIN_ROWS}")
                    if resistant < MIN_RESISTANT:
                        failures.append(f"R<{MIN_RESISTANT}")
                    if nonresistant < MIN_NONRESISTANT:
                        failures.append(f"non-R<{MIN_NONRESISTANT}")
                    reason = "; ".join(failures)
                row = {
                    "target_drug": drug, "source": source, "cohort": cohort,
                    "subgroup_order": subgroup_index, "dimension": dimension,
                    "level": level, "subgroup_label": label, "rows": rows,
                    "patients": patients, "resistant": resistant,
                    "nonresistant": nonresistant,
                    "prevalence": resistant / rows if rows else np.nan,
                    "eligible_for_estimation": eligible,
                    "suppression_reason": reason,
                    "armd_oof_locked_threshold": thresholds[drug],
                }
                if eligible:
                    point = performance_point(subset, thresholds[drug])
                    row.update(point)
                    draws = bootstrap_subgroup(
                        subset, thresholds[drug],
                        SEED + drug_index * 10000 + source_index * 1000 + subgroup_index,
                    )
                    for metric, values in draws.items():
                        interval_rows.append(
                            {
                                "target_drug": drug, "source": source, "cohort": cohort,
                                "subgroup_order": subgroup_index, "dimension": dimension,
                                "level": level, "subgroup_label": label, "metric": metric,
                                "estimate": point[metric],
                                "ci_lower": float(np.quantile(values, 0.025)),
                                "ci_upper": float(np.quantile(values, 0.975)),
                                "valid_replicates": len(values),
                                "resampling_unit": "patient",
                            }
                        )
                else:
                    for name in [
                        "roc_auc", "pr_auc", "brier_score", "false_negative_rate",
                        "calibration_intercept", "calibration_slope", "tp", "fp", "tn", "fn",
                    ]:
                        row[name] = np.nan
                metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows)
    intervals = pd.DataFrame(interval_rows)
    if len(intervals):
        wide = intervals.pivot(
            index=["target_drug", "source", "cohort", "subgroup_order", "dimension", "level", "subgroup_label"],
            columns="metric", values=["ci_lower", "ci_upper", "valid_replicates"],
        )
        wide.columns = [f"{metric}_{quantity}" for quantity, metric in wide.columns]
        metrics = metrics.merge(
            wide.reset_index(),
            on=["target_drug", "source", "cohort", "subgroup_order", "dimension", "level", "subgroup_label"],
            how="left", validate="one_to_one",
        )
    return metrics, intervals, pd.DataFrame(manifest_rows)


def table_s2_markdown(wide: pd.DataFrame) -> None:
    columns = ["Section", "Characteristic", "Grain", "ARMD-MGB", "MIMIC-IV", "Local hospital", "Interpretation"]
    view = wide.rename(
        columns={
            "section": "Section", "characteristic": "Characteristic", "grain": "Grain",
            "armd_mgb": "ARMD-MGB", "mimiciv": "MIMIC-IV",
            "local_hospital": "Local hospital", "interpretation": "Interpretation",
        }
    )[columns]
    lines = [
        "# Supplementary Table S2. Cross-cohort data comparability and availability\n",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for values in view.itertuples(index=False, name=None):
        escaped = [str(value).replace("|", "\\|") for value in values]
        lines.append("| " + " | ".join(escaped) + " |")
    lines.append(
        "\nPercentages use the stated grain. A zero recorded history feature means no qualifying record in that source, "
        "not proof that the patient had no exposure or test outside the source system. OOF, out-of-fold; PA, P. aeruginosa.\n"
    )
    path = OUT_DIR / "supplementary_table_s2_comparability.md"
    path.write_text("\n".join(lines))
    path.chmod(0o600)


def render_table_s2(wide: pd.DataFrame) -> None:
    view = wide.rename(
        columns={
            "section": "Section", "characteristic": "Characteristic", "grain": "Grain",
            "armd_mgb": "ARMD-MGB", "mimiciv": "MIMIC-IV",
            "local_hospital": "Local hospital", "interpretation": "Interpretation",
        }
    )[["Section", "Characteristic", "Grain", "ARMD-MGB", "MIMIC-IV", "Local hospital", "Interpretation"]]
    display_view = view.copy()
    display_view["Section"] = display_view["Section"].replace(
        {"Demographic and encounter fields": "Demographics / encounter"}
    )
    wrap_widths = {
        "Section": 26,
        "Characteristic": 38,
        "Grain": 16,
        "ARMD-MGB": 45,
        "MIMIC-IV": 45,
        "Local hospital": 45,
        "Interpretation": 78,
    }
    for column, width in wrap_widths.items():
        display_view[column] = display_view[column].map(
            lambda value: textwrap.fill(str(value), width=width, break_long_words=False)
        )
    fig, ax = plt.subplots(figsize=(16.54, 11.69))
    ax.axis("off")
    ax.text(
        0, 1.022, "Supplementary Table S2 | Cross-cohort data comparability and availability",
        transform=ax.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom",
    )
    artist = ax.table(
        cellText=display_view.values, colLabels=display_view.columns, cellLoc="left", colLoc="left",
        bbox=[0, 0.09, 1, 0.91],
        colWidths=[0.10, 0.145, 0.055, 0.135, 0.135, 0.145, 0.285],
    )
    artist.auto_set_font_size(False)
    artist.set_fontsize(6.25)
    section_colors = {
        section: index % 2 for index, section in enumerate(display_view["Section"].drop_duplicates())
    }
    for (row, column), cell in artist.get_celld().items():
        cell.PAD = 0.03
        cell.set_edgecolor("#D5D5D5")
        cell.set_linewidth(0.35)
        cell.visible_edges = "B"
        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#ECEFF1")
            cell.visible_edges = "TB"
            cell.set_linewidth(0.7)
        else:
            section = display_view.iloc[row - 1]["Section"]
            cell.set_facecolor("#F7F8F9" if section_colors[section] else "white")
            if column == 0 and (row == 1 or display_view.iloc[row - 2]["Section"] != section):
                cell.set_text_props(fontweight="bold")
    note = (
        "Percentages use the stated grain. Absence of a qualifying historical record is not proof of absence outside the source system. "
        "ARMD-MGB and MIMIC-IV calendar dates are patient-level shifted; only Local Hospital supports real calendar-time analyses. "
        "OOF, out-of-fold; PA, P. aeruginosa."
    )
    ax.text(0, 0.06, note, transform=ax.transAxes, fontsize=6.8, va="top", ha="left", wrap=True)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.95, bottom=0.03)
    for suffix in ["pdf", "png"]:
        path = OUT_DIR / f"supplementary_table_s2_comparability.{suffix}"
        kwargs = {"dpi": 400} if suffix == "png" else {}
        fig.savefig(path, bbox_inches="tight", **kwargs)
        path.chmod(0o600)
    plt.close(fig)


def panel_label(ax, label: str) -> None:
    ax.text(-0.18, 1.07, label, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")


def plot_forest_panel(ax, data: pd.DataFrame, metric: str, title: str, label: str,
                      xlim: tuple[float, float], xlabel: str, show_y: bool) -> None:
    data = data.sort_values("subgroup_order")
    y = np.arange(len(SUBGROUP_LEVELS))
    overall = data["dimension"].eq("Overall") & data["eligible_for_estimation"]
    subgroup = ~data["dimension"].eq("Overall") & data["eligible_for_estimation"]
    lower_column = f"{metric}_ci_lower"
    upper_column = f"{metric}_ci_upper"
    for mask, color, marker, size in [
        (subgroup, "#0072B2", "o", 3.4),
        (overall, "#222222", "D", 4.2),
    ]:
        part = data.loc[mask]
        yy = part["subgroup_order"].to_numpy(float)
        estimate = part[metric].to_numpy(float)
        lower = part[lower_column].to_numpy(float)
        upper = part[upper_column].to_numpy(float)
        ax.errorbar(
            estimate, yy, xerr=np.vstack([estimate - lower, upper - estimate]),
            fmt=marker, color=color, ecolor=color, markersize=size,
            elinewidth=0.75, capsize=1.3, zorder=3,
        )
    overall_value = data.loc[data["dimension"].eq("Overall"), metric]
    if overall_value.notna().any():
        ax.axvline(overall_value.dropna().iloc[0], color="#8D8D8D", linestyle="--", linewidth=0.65)
    for boundary in [0.5, 4.5, 6.5, 8.5]:
        ax.axhline(boundary, color="#D9D9D9", linewidth=0.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(len(SUBGROUP_LEVELS) - 0.5, -0.5)
    ax.grid(axis="x", color="#E8E8E8", linewidth=0.4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontweight="bold", pad=5)
    ax.set_xlabel(xlabel)
    if show_y:
        ax.set_yticks(y, [item[2] for item in SUBGROUP_LEVELS])
    else:
        ax.set_yticks(y, [])
    panel_label(ax, label)


def save_figure(fig: plt.Figure, stem: str) -> None:
    for suffix in ["pdf", "svg", "png"]:
        path = OUT_DIR / f"{stem}.{suffix}"
        kwargs = {"dpi": 600} if suffix == "png" else {}
        fig.savefig(path, bbox_inches="tight", **kwargs)
        path.chmod(0o600)
    path = OUT_DIR / f"{stem}.tiff"
    fig.savefig(path, dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    path.chmod(0o600)


def plot_figure_s4(metrics: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(7.20, 6.45))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.28, 1.0], hspace=0.38, wspace=0.30)
    panels = [
        ("meropenem", "mimiciv", "MEM | MIMIC-IV", "a"),
        ("meropenem", "local_hospital", "MEM | Local", "b"),
        ("tobramycin", "mimiciv", "TOB | MIMIC-IV", "c"),
        ("tobramycin", "local_hospital", "TOB | Local", "d"),
    ]
    for column, (drug, source, title, label) in enumerate(panels):
        ax = fig.add_subplot(grid[0, column])
        data = metrics.loc[
            metrics["target_drug"].eq(drug) & metrics["source"].eq(source)
        ]
        plot_forest_panel(
            ax, data, "roc_auc", title, label, (0.40, 1.0), "ROC-AUC", column == 0,
        )
    ax = fig.add_subplot(grid[1, :])
    local_tob = metrics.loc[
        metrics["target_drug"].eq("tobramycin") & metrics["source"].eq("local_hospital")
    ]
    upper = local_tob["false_negative_rate_ci_upper"].max(skipna=True)
    x_max = max(0.40, np.ceil(upper * 10) / 10 + 0.05)
    plot_forest_panel(
        ax, local_tob, "false_negative_rate", "Local TOB locked-threshold failure profile",
        "e", (0, x_max), "False-negative rate", True,
    )
    handles = [
        Line2D([0], [0], marker="D", linestyle="none", color="#222222", markersize=4.5, label="Overall"),
        Line2D([0], [0], marker="o", linestyle="none", color="#0072B2", markersize=4.0, label="Eligible subgroup"),
        Line2D([0], [0], linestyle="--", color="#8D8D8D", linewidth=0.8, label="Overall reference"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.39, 0.004))
    fig.text(
        0.995, 0.062, "Blank rows did not meet ≥100 events, ≥20 R and ≥20 non-R.",
        ha="right", va="bottom", fontsize=6.2, color="#555555",
    )
    fig.subplots_adjust(left=0.135, right=0.995, top=0.96, bottom=0.115)
    save_figure(fig, "supplementary_figure_s4_subgroups_failure")
    plt.close(fig)


def write_caption() -> None:
    text = """# Supplementary Figure S4

Subgroup performance and the principal external failure profile. Panels a–d show ROC-AUC for the meropenem and tobramycin Core-2 models in MIMIC-IV and Local Hospital, stratified by age, sex, encounter setting, and the number of prior P. aeruginosa target-drug AST events. Panel e shows the false-negative rate for resistant tobramycin events in Local Hospital using the drug-specific threshold selected exclusively from ARMD-MGB nested out-of-fold predictions. Points are subgroup estimates and bars are percentile 95% patient-cluster bootstrap intervals based on 500 replicates; diamonds and dashed lines denote the overall cohort estimates. Metrics were suppressed when a subgroup contained fewer than 100 events, fewer than 20 resistant events, or fewer than 20 non-resistant events. Subgroup analyses are descriptive and no multiplicity-adjusted interaction tests were performed. AST, antimicrobial susceptibility testing; PA, P. aeruginosa; R, resistant.
"""
    path = OUT_DIR / "supplementary_figure_s4_caption.md"
    path.write_text(text)
    path.chmod(0o600)


def write_summary(table: pd.DataFrame, metrics: pd.DataFrame) -> None:
    local_tob = metrics.loc[
        metrics["target_drug"].eq("tobramycin")
        & metrics["source"].eq("local_hospital")
        & metrics["eligible_for_estimation"]
    ].copy()
    overall = local_tob.loc[local_tob["dimension"].eq("Overall")].iloc[0]
    eligible_subgroups = local_tob.loc[~local_tob["dimension"].eq("Overall")]
    max_row = eligible_subgroups.loc[eligible_subgroups["false_negative_rate"].idxmax()]
    history = local_tob.loc[local_tob["dimension"].eq("Prior PA target-drug AST")]
    text = f"""# Data comparability and subgroup findings

The three cohorts contain the same 69 frozen Core-2 predictor names and have complete primary outcomes and unique event–drug audit keys. However, they are not measurement-identical. ARMD-MGB and MIMIC-IV calendar dates are patient-level shifted, whereas Local Hospital contains actual dates. Local Hospital is inpatient-only, has no multi-phenotype rows, and has no mapped prior tobramycin exposure. These are structural source differences and must not be interpreted as biological absence.

Prior P. aeruginosa target-drug AST history was recorded in {table.loc[(table.characteristic == 'Any prior P. aeruginosa target-drug AST') & (table.source == 'armd_mgb'), 'percent'].iloc[0]:.1f}% of ARMD-MGB, {table.loc[(table.characteristic == 'Any prior P. aeruginosa target-drug AST') & (table.source == 'mimiciv'), 'percent'].iloc[0]:.1f}% of MIMIC-IV, and {table.loc[(table.characteristic == 'Any prior P. aeruginosa target-drug AST') & (table.source == 'local_hospital'), 'percent'].iloc[0]:.1f}% of Local Hospital event–drug rows. Thus, history density differs across sources even though the variable is technically present in all three.

For local tobramycin, the locked-threshold overall false-negative rate was {overall.false_negative_rate:.3f} ({overall.false_negative_rate_ci_lower:.3f}–{overall.false_negative_rate_ci_upper:.3f}). The highest estimable subgroup false-negative rate was {max_row.false_negative_rate:.3f} in {max_row.subgroup_label} ({max_row.false_negative_rate_ci_lower:.3f}–{max_row.false_negative_rate_ci_upper:.3f}). Subgroups with only one prior PA target-drug AST were suppressed because they contained too few resistant events; this missing estimate should not be interpreted as low risk.

These findings support presenting subgroup results as transportability diagnostics rather than evidence of demographic fairness or causal effect modification.
"""
    path = OUT_DIR / "comparability_subgroup_results_summary.md"
    path.write_text(text)
    path.chmod(0o600)


def main() -> None:
    ensure_dirs()
    set_style()
    matrices = load_six_drug_matrices()
    table_long, table_wide = build_table_s2(matrices)
    metrics, intervals, manifest = compile_subgroups(matrices)
    save_csv(table_long, OUT_DIR / "supplementary_table_s2_source_data.csv")
    save_csv(table_wide.drop(columns="order"), OUT_DIR / "supplementary_table_s2_comparability.csv")
    save_csv(metrics, OUT_DIR / "subgroup_performance_source_data.csv")
    save_csv(intervals, OUT_DIR / "subgroup_patient_bootstrap_intervals.csv")
    save_csv(
        metrics.loc[~metrics["eligible_for_estimation"], [
            "target_drug", "source", "cohort", "dimension", "level",
            "subgroup_label", "rows", "resistant", "nonresistant", "suppression_reason",
        ]],
        OUT_DIR / "subgroup_suppression_log.csv",
    )
    save_csv(manifest, OUT_DIR / "prediction_audit_manifest.csv")
    table_s2_markdown(table_wide)
    render_table_s2(table_wide)
    plot_figure_s4(metrics)
    write_caption()
    write_summary(table_long, metrics)
    feature_spec = json.loads((MATRIX_DIR / "feature_set.json").read_text())
    save_json(
        {
            "version": "comparability_subgroups_v1",
            "development_source": "ARMD-MGB nested OOF",
            "external_validation_sources": ["MIMIC-IV", "Local Hospital"],
            "model": "E_full_core2",
            "feature_count": len(feature_spec["feature_columns"]),
            "subgroup_dimensions": ["age", "sex", "setting", "prior PA target-drug AST count"],
            "minimum_subgroup_requirements": {
                "events": MIN_ROWS, "resistant": MIN_RESISTANT, "nonresistant": MIN_NONRESISTANT,
            },
            "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "unit": "patient", "interval": "percentile 95%"},
            "subgroup_inference": "descriptive; no multiplicity-adjusted interaction tests",
            "structural_source_caveats": [
                "ARMD-MGB and MIMIC-IV calendar dates are patient-level shifted",
                "Local Hospital is inpatient-only in the common cohort",
                "Local Hospital has zero captured multi-phenotype event-drug rows",
                "Local Hospital has zero mapped prior tobramycin exposure",
                "absence of a recorded history event is not proof of absence outside the source system",
            ],
            "input_sha256": {
                "feature_set.json": sha256(MATRIX_DIR / "feature_set.json"),
                **{matrix_path(source).name: sha256(matrix_path(source)) for source in SOURCES},
            },
        },
        OUT_DIR / "analysis_spec.json",
    )
    print(f"Wrote comparability and subgroup package to {OUT_DIR}")


if __name__ == "__main__":
    main()
