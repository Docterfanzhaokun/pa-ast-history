#!/usr/bin/env python3
"""Create Table 1 and a Nature-style precision–recall/calibration figure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["legend.frameon"] = False


ROOT = Path(__file__).resolve().parents[1]
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
MULTI_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
MERO_DIR = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1"
OUTPUT_DIR = ROOT / "output" / "results" / "baseline_pr_calibration_v1"

DRUGS = [
    ("ciprofloxacin", "CIP", "Ciprofloxacin"),
    ("meropenem", "MEM", "Meropenem"),
    ("ceftazidime", "CAZ", "Ceftazidime"),
    ("piperacillin_tazobactam", "TZP", "Piperacillin/tazobactam"),
    ("cefepime", "FEP", "Cefepime"),
    ("tobramycin", "TOB", "Tobramycin"),
]
DRUG_SET = {item[0] for item in DRUGS}
DRUG_META = {drug: {"abbr": abbr, "label": label} for drug, abbr, label in DRUGS}

COHORTS = [
    ("armd_mgb", "armd_mgb_oof", "ARMD–MGB", "Development, nested OOF", "ARMD", "#2B2D42"),
    ("mimiciv", "mimiciv_external", "MIMIC-IV", "External validation A", "MIMIC", "#4C78A8"),
    ("local_hospital", "local_hospital_external", "Local hospital", "External validation B", "Local", "#B44E52"),
]
COHORT_META = {
    source: {"prediction": prediction, "label": label, "role": role, "short": short, "color": color}
    for source, prediction, label, role, short, color in COHORTS
}

TEXT = "#202326"
MUTED = "#626A70"
GUIDE = "#DFE4E7"
SECTION_FILL = "#EDF2F3"
ALT_ROW = "#F8F9F9"
BOOTSTRAP_REPLICATES = 500
CALIBRATION_BINS = 10
PREDICTION_COLUMN = "pred__E_full_core2"

EVENT_COLUMNS = [
    "analysis_event_id",
    "patient_id",
    "target_drug",
    "outcome_r",
    "target_ast_worst_observed",
    "age_group",
    "sex",
    "specimen_subtype",
    "setting_harmonized",
    "event_sequence_all",
    "days_since_previous_pa",
    "prior_pa_culture_any",
    "history_identity_reliable_flag",
    "abx_any__any_recorded_antimicrobial__365d",
    "abx_any__antipseudomonal_beta_lactam__365d",
    "abx_any__carbapenem__365d",
    "abx_any__fluoroquinolone__365d",
    "abx_any__aminoglycoside__365d",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def matrix_path(source: str) -> Path:
    return MATRIX_DIR / f"matrix_{source}_index_14d.csv"


def prediction_root(drug: str) -> Path:
    return MERO_DIR if drug == "meropenem" else MULTI_DIR / "drugs" / drug


def prediction_path(drug: str, prediction_cohort: str) -> Path:
    return prediction_root(drug) / "predictions" / "all_events" / f"{prediction_cohort}.csv"


def save_figure(fig: plt.Figure, stem: Path, dpi: int = 600) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches=None)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches=None)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches=None)
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=dpi,
        bbox_inches=None,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def load_cohort_frames() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, dict]]:
    matrices: dict[str, pd.DataFrame] = {}
    events: dict[str, pd.DataFrame] = {}
    quality: dict[str, dict] = {}
    for source, *_ in COHORTS:
        matrix = pd.read_csv(matrix_path(source), usecols=EVENT_COLUMNS, low_memory=False)
        matrix = matrix.loc[matrix["target_drug"].isin(DRUG_SET)].copy()
        event_fields = [column for column in EVENT_COLUMNS if column not in {"target_drug", "outcome_r", "target_ast_worst_observed"}]
        inconsistent = {
            column: int((matrix.groupby("analysis_event_id")[column].nunique(dropna=False) > 1).sum())
            for column in event_fields
        }
        if any(inconsistent.values()):
            raise ValueError(f"Event-level fields are inconsistent within {source}: {inconsistent}")
        event = matrix.sort_values(["analysis_event_id", "target_drug"]).drop_duplicates("analysis_event_id").copy()
        matrices[source] = matrix
        events[source] = event
        quality[source] = {
            "matrix_rows": int(len(matrix)),
            "index_events": int(event["analysis_event_id"].nunique()),
            "patients": int(event["patient_id"].nunique()),
            "duplicate_event_drug_rows": int(matrix.duplicated(["analysis_event_id", "target_drug"]).sum()),
            "event_level_inconsistencies": inconsistent,
        }
    return matrices, events, quality


def format_count(value: int) -> str:
    return f"{int(value):,}"


def format_binary(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "—"
    return f"{int(numerator):,} ({100 * numerator / denominator:.1f})"


def format_drug_outcome(numerator: int, denominator: int) -> str:
    return f"{int(numerator):,}/{int(denominator):,} ({100 * numerator / denominator:.1f})"


def format_median_iqr(values: pd.Series) -> tuple[str, float, float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return "—", np.nan, np.nan, np.nan
    median = float(clean.median())
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    return f"{median:.1f} [{q1:.1f}–{q3:.1f}]", median, q1, q3


def broad_age(series: pd.Series) -> pd.Series:
    mapping = {
        "18-24": "18–44",
        "25-34": "18–44",
        "35-44": "18–44",
        "45-54": "45–64",
        "55-64": "45–64",
        "65-74": "65–84",
        "75-84": "65–84",
        "85-89": "≥85",
        "90+": "≥85",
    }
    return series.map(mapping).fillna("Unknown")


def table_row(
    row_order: int,
    section: str,
    key: str,
    label: str,
    source: str,
    display: str,
    *,
    statistic_type: str,
    numerator: float | None = None,
    denominator: float | None = None,
    value: float | None = None,
    q1: float | None = None,
    q3: float | None = None,
    missing_n: int = 0,
    analysis_grain: str = "14-day index event",
) -> dict:
    meta = COHORT_META[source]
    return {
        "row_order": row_order,
        "section": section,
        "variable_key": key,
        "characteristic": label,
        "source_database": source,
        "cohort_label": meta["label"],
        "analysis_role": meta["role"],
        "statistic_type": statistic_type,
        "numerator": numerator,
        "denominator": denominator,
        "value": value,
        "q1": q1,
        "q3": q3,
        "missing_n": int(missing_n),
        "display_value": display,
        "analysis_grain": analysis_grain,
    }


def build_table1(matrices: dict[str, pd.DataFrame], events: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict] = []
    order = 0

    def add_count_section(section: str, key: str, label: str, getter, grain: str) -> None:
        nonlocal order
        order += 1
        for source, *_ in COHORTS:
            value = int(getter(source))
            rows.append(table_row(order, section, key, label, source, format_count(value),
                                  statistic_type="count", value=value, analysis_grain=grain))

    def add_binary(section: str, key: str, label: str, getter, denominator_getter=None) -> None:
        nonlocal order
        order += 1
        for source, *_ in COHORTS:
            event = events[source]
            denominator = int(len(event) if denominator_getter is None else denominator_getter(source))
            numerator = int(getter(source))
            rows.append(table_row(order, section, key, label, source, format_binary(numerator, denominator),
                                  statistic_type="n_percent", numerator=numerator, denominator=denominator,
                                  value=(numerator / denominator if denominator else np.nan)))

    add_count_section("Cohort size", "unique_patients", "Unique patients", lambda s: events[s]["patient_id"].nunique(), "patient")
    add_count_section("Cohort size", "index_events", "14-day index events", lambda s: len(events[s]), "14-day index event")
    add_count_section("Cohort size", "event_drug_rows", "Six-drug event–drug rows", lambda s: len(matrices[s]), "event–drug row")

    add_binary("Demographics", "female", "Female sex", lambda s: events[s]["sex"].eq("female").sum())
    for category, key in [("18–44", "age_18_44"), ("45–64", "age_45_64"), ("65–84", "age_65_84"), ("≥85", "age_ge85")]:
        add_binary("Demographics", key, f"Age {category} years", lambda s, category=category: broad_age(events[s]["age_group"]).eq(category).sum())

    for label, category, key in [
        ("Inpatient", "inpatient", "setting_inpatient"),
        ("Outpatient or unlinked", "outpatient_or_unlinked", "setting_outpatient_unlinked"),
        ("Emergency or urgent care", "emergency_or_urgent", "setting_emergency_urgent"),
        ("Setting unknown", "unknown", "setting_unknown"),
    ]:
        add_binary("Clinical context", key, label, lambda s, category=category: events[s]["setting_harmonized"].eq(category).sum())

    add_binary(
        "Respiratory specimen",
        "specimen_subtype_documented",
        "Specimen subtype documented",
        lambda s: events[s]["specimen_subtype"].ne("respiratory_unspecified").sum(),
    )
    specimen_categories = [
        ("Sputum", {"sputum"}, "specimen_sputum"),
        ("BAL, mini-BAL or bronchial sampling", {"bal", "mini_bal", "bronchial_wash", "bronchial_brush"}, "specimen_bronchial"),
        ("Tracheal aspirate", {"tracheal_aspirate"}, "specimen_tracheal"),
    ]
    for label, categories, key in specimen_categories:
        order += 1
        for source, *_ in COHORTS:
            event = events[source]
            known = event["specimen_subtype"].ne("respiratory_unspecified")
            denominator = int(known.sum())
            numerator = int(event.loc[known, "specimen_subtype"].isin(categories).sum())
            rows.append(table_row(
                order, "Respiratory specimen", key, label, source, format_binary(numerator, denominator),
                statistic_type="n_percent_known_subtype", numerator=numerator, denominator=denominator,
                value=(numerator / denominator if denominator else np.nan), missing_n=int((~known).sum()),
            ))
    add_binary(
        "Respiratory specimen",
        "specimen_unspecified",
        "Respiratory subtype unspecified",
        lambda s: events[s]["specimen_subtype"].eq("respiratory_unspecified").sum(),
    )

    add_binary("Pre-index longitudinal history", "prior_pa_culture", "Any prior P. aeruginosa culture",
               lambda s: events[s]["prior_pa_culture_any"].eq(1).sum())
    order += 1
    for source, *_ in COHORTS:
        display, median, q1, q3 = format_median_iqr(
            events[source].loc[events[source]["prior_pa_culture_any"].eq(1), "days_since_previous_pa"]
        )
        denominator = int(events[source]["prior_pa_culture_any"].eq(1).sum())
        rows.append(table_row(
            order, "Pre-index longitudinal history", "days_since_previous_pa", "Days since previous P. aeruginosa culture",
            source, display, statistic_type="median_iqr", denominator=denominator,
            value=median, q1=q1, q3=q3, missing_n=int(denominator - events[source]["days_since_previous_pa"].notna().sum()),
        ))
    add_binary("Pre-index longitudinal history", "history_identity_reliable", "Reliable longitudinal linkage",
               lambda s: events[s]["history_identity_reliable_flag"].eq(1).sum())

    antibiotic_rows = [
        ("Any recorded antimicrobial in prior 365 days", "abx_any__any_recorded_antimicrobial__365d", "abx_any_365d"),
        ("Antipseudomonal β-lactam in prior 365 days", "abx_any__antipseudomonal_beta_lactam__365d", "abx_apbl_365d"),
        ("Carbapenem in prior 365 days", "abx_any__carbapenem__365d", "abx_carbapenem_365d"),
        ("Fluoroquinolone in prior 365 days", "abx_any__fluoroquinolone__365d", "abx_fq_365d"),
        ("Aminoglycoside in prior 365 days", "abx_any__aminoglycoside__365d", "abx_ag_365d"),
    ]
    for label, column, key in antibiotic_rows:
        add_binary("Pre-index antibiotic exposure", key, label, lambda s, column=column: events[s][column].eq(1).sum())

    for drug, abbreviation, label in DRUGS:
        order += 1
        for source, *_ in COHORTS:
            subset = matrices[source].loc[matrices[source]["target_drug"].eq(drug)]
            numerator = int(subset["outcome_r"].sum())
            denominator = int(len(subset))
            rows.append(table_row(
                order, "Drug-specific resistance", f"resistance_{drug}", f"{label} ({abbreviation}), R",
                source, format_drug_outcome(numerator, denominator), statistic_type="r_over_tested_percent",
                numerator=numerator, denominator=denominator, value=numerator / denominator,
                analysis_grain="drug-specific 14-day index event",
            ))

    result = pd.DataFrame(rows)
    return result.sort_values(["row_order", "source_database"], kind="stable").reset_index(drop=True)


def table_display_frame(table: pd.DataFrame) -> pd.DataFrame:
    first = table.drop_duplicates("row_order")[["row_order", "section", "characteristic"]]
    wide = table.pivot(index="row_order", columns="source_database", values="display_value")
    return first.merge(wide, left_on="row_order", right_index=True).sort_values("row_order")


def write_table1_markdown(table: pd.DataFrame, events: dict[str, pd.DataFrame]) -> None:
    wide = table_display_frame(table)
    lines = [
        "# Table 1 | Baseline characteristics of the three 14-day index-event cohorts",
        "",
        "| Characteristic | ARMD–MGB | MIMIC-IV | Local hospital |",
        "|---|---:|---:|---:|",
    ]
    current_section = None
    for row in wide.itertuples(index=False):
        if row.section != current_section:
            lines.append(f"| **{row.section}** |  |  |  |")
            current_section = row.section
        lines.append(f"| {row.characteristic} | {row.armd_mgb} | {row.mimiciv} | {row.local_hospital} |")
    lines.extend([
        "",
        "Values are n (%) unless otherwise indicated; resistance rows are R/tested (%), and days since the previous culture are median [IQR]. The primary descriptive unit is the 14-day index event because model predictions are event-specific; unique patient counts are shown separately. Specimen-subtype percentages use events with a documented subtype as the denominator. ARMD–MGB contains only an unspecified respiratory category and therefore subtype-specific cells are shown as em dashes. Antibiotic exposure denotes a recorded exposure and capture may differ across databases. No hypothesis tests were performed because the cohorts have prespecified development and external-validation roles rather than representing randomized groups.",
    ])
    (OUTPUT_DIR / "table_1_baseline_characteristics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_table1(table: pd.DataFrame, events: dict[str, pd.DataFrame]) -> None:
    wide = table_display_frame(table)
    fig = plt.figure(figsize=(183 / 25.4, 200 / 25.4), facecolor="white")
    ax = fig.add_axes([0.035, 0.15, 0.93, 0.79])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    fig.text(0.035, 0.965, "TABLE 1", fontsize=7.2, fontweight="bold", color=TEXT, ha="left", va="top")
    fig.text(0.145, 0.965, "Baseline characteristics of the three 14-day index-event cohorts",
             fontsize=7.2, color=TEXT, ha="left", va="top")

    column_edges = [0.0, 0.46, 0.64, 0.82, 1.0]
    column_centers = [(column_edges[i] + column_edges[i + 1]) / 2 for i in range(4)]
    header_top = 0.985
    header_bottom = 0.925
    ax.plot([0, 1], [header_top, header_top], color=TEXT, lw=0.9)
    ax.plot([0, 1], [header_bottom, header_bottom], color=TEXT, lw=0.75)
    ax.text(0.01, (header_top + header_bottom) / 2, "Characteristic", ha="left", va="center",
            fontsize=6.1, fontweight="bold", color=TEXT)
    for center, (source, _, label, role, _, _) in zip(column_centers[1:], COHORTS):
        n = len(events[source])
        ax.text(center, (header_top + header_bottom) / 2 + 0.010, label, ha="center", va="center",
                fontsize=5.9, fontweight="bold", color=TEXT)
        ax.text(center, (header_top + header_bottom) / 2 - 0.015, f"{role}\n(n={n:,} events)",
                ha="center", va="center", fontsize=4.6, color=MUTED, linespacing=1.05)

    sections = list(dict.fromkeys(wide["section"].tolist()))
    n_rows = len(wide) + len(sections)
    row_height = (header_bottom - 0.005) / n_rows
    y_top = header_bottom
    current_section = None
    body_index = 0
    for row in wide.itertuples(index=False):
        if row.section != current_section:
            y_bottom = y_top - row_height
            ax.add_patch(plt.Rectangle((0, y_bottom), 1, row_height, transform=ax.transAxes,
                                       facecolor=SECTION_FILL, edgecolor="none"))
            ax.text(0.01, (y_top + y_bottom) / 2, row.section, ha="left", va="center",
                    fontsize=5.55, fontweight="bold", color=TEXT)
            current_section = row.section
            y_top = y_bottom
        y_bottom = y_top - row_height
        if body_index % 2 == 1:
            ax.add_patch(plt.Rectangle((0, y_bottom), 1, row_height, transform=ax.transAxes,
                                       facecolor=ALT_ROW, edgecolor="none"))
        ax.text(0.018, (y_top + y_bottom) / 2, row.characteristic, ha="left", va="center",
                fontsize=5.2, color=TEXT)
        for center, value in zip(column_centers[1:], [row.armd_mgb, row.mimiciv, row.local_hospital]):
            ax.text(center, (y_top + y_bottom) / 2, str(value), ha="center", va="center",
                    fontsize=5.15, color=TEXT)
        y_top = y_bottom
        body_index += 1
    ax.plot([0, 1], [y_top, y_top], color=TEXT, lw=0.8)

    footnote = (
        "Values are n (%) unless otherwise indicated; resistance rows are R/tested (%), and days since the previous culture are median [IQR]. "
        "The descriptive unit is the 14-day index event; patients are shown separately. Specimen-subtype percentages use events with a documented subtype; "
        "ARMD–MGB has only an unspecified respiratory category. Antibiotic exposure denotes a recorded exposure and capture may differ across databases. "
        "No hypothesis tests were performed because cohort roles were prespecified."
    )
    fig.text(0.035, 0.105, footnote, fontsize=4.8, color=TEXT, ha="left", va="top", wrap=True)
    fig.text(0.035, 0.055,
             "Abbreviations: AST, antimicrobial susceptibility testing; BAL, bronchoalveolar lavage; IQR, interquartile range; R, resistant.",
             fontsize=4.7, color=MUTED, ha="left", va="top")
    save_figure(fig, OUTPUT_DIR / "table_1_baseline_characteristics")


def cluster_bootstrap_metrics(frame: pd.DataFrame, seed: int) -> dict:
    y = frame["outcome_r"].to_numpy(dtype=int)
    p = frame[PREDICTION_COLUMN].to_numpy(dtype=float)
    patients = frame["patient_id"].astype(str).to_numpy()
    unique_patients, inverse = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    ap_values: list[float] = []
    brier_values: list[float] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = rng.integers(0, len(unique_patients), size=len(unique_patients))
        cluster_counts = np.bincount(sampled, minlength=len(unique_patients)).astype(float)
        weights = cluster_counts[inverse]
        positive_weight = float(np.dot(weights, y))
        negative_weight = float(weights.sum() - positive_weight)
        if positive_weight <= 0 or negative_weight <= 0:
            continue
        ap_values.append(float(average_precision_score(y, p, sample_weight=weights)))
        brier_values.append(float(brier_score_loss(y, p, sample_weight=weights)))
    return {
        "ap_ci_lower": float(np.percentile(ap_values, 2.5)),
        "ap_ci_upper": float(np.percentile(ap_values, 97.5)),
        "brier_ci_lower": float(np.percentile(brier_values, 2.5)),
        "brier_ci_upper": float(np.percentile(brier_values, 97.5)),
        "valid_replicates": len(ap_values),
    }


def calibration_parameters(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=2000)
    model.fit(logit, y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def equal_frequency_calibration(y: np.ndarray, p: np.ndarray, bins: int = CALIBRATION_BINS) -> pd.DataFrame:
    order = np.argsort(p, kind="mergesort")
    rows = []
    for bin_index, indices in enumerate(np.array_split(order, bins), start=1):
        if len(indices) == 0:
            continue
        rows.append({
            "bin": bin_index,
            "n_bin": int(len(indices)),
            "mean_predicted": float(np.mean(p[indices])),
            "observed_fraction": float(np.mean(y[indices])),
            "min_predicted": float(np.min(p[indices])),
            "max_predicted": float(np.max(p[indices])),
        })
    return pd.DataFrame(rows)


def build_prediction_outputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict] = []
    curve_rows: list[dict] = []
    for drug, abbreviation, drug_label in DRUGS:
        for source, prediction_cohort, cohort_label, role, short, color in COHORTS:
            path = prediction_path(drug, prediction_cohort)
            frame = pd.read_csv(path, low_memory=False)
            y = frame["outcome_r"].to_numpy(dtype=int)
            p = frame[PREDICTION_COLUMN].to_numpy(dtype=float)
            precision, recall, thresholds = precision_recall_curve(y, p)
            for point_index, (x, yy) in enumerate(zip(recall, precision)):
                curve_rows.append({
                    "curve_type": "precision_recall",
                    "target_drug": drug,
                    "drug_abbreviation": abbreviation,
                    "source_database": source,
                    "cohort_label": cohort_label,
                    "point_index": point_index,
                    "x": float(x),
                    "y": float(yy),
                    "threshold": float(thresholds[point_index]) if point_index < len(thresholds) else np.nan,
                    "n_bin": np.nan,
                    "min_predicted": np.nan,
                    "max_predicted": np.nan,
                })
            calibration = equal_frequency_calibration(y, p)
            for point in calibration.itertuples(index=False):
                curve_rows.append({
                    "curve_type": "calibration",
                    "target_drug": drug,
                    "drug_abbreviation": abbreviation,
                    "source_database": source,
                    "cohort_label": cohort_label,
                    "point_index": int(point.bin),
                    "x": float(point.mean_predicted),
                    "y": float(point.observed_fraction),
                    "threshold": np.nan,
                    "n_bin": int(point.n_bin),
                    "min_predicted": float(point.min_predicted),
                    "max_predicted": float(point.max_predicted),
                })
            intercept, slope = calibration_parameters(y, p)
            expected_calibration_error = float(
                np.average(np.abs(calibration["observed_fraction"] - calibration["mean_predicted"]),
                           weights=calibration["n_bin"])
            )
            seed = int(hashlib.sha256(f"{drug}|{source}|prcal".encode()).hexdigest()[:8], 16)
            intervals = cluster_bootstrap_metrics(frame, seed)
            summary_rows.append({
                "target_drug": drug,
                "drug_abbreviation": abbreviation,
                "drug_label": drug_label,
                "source_database": source,
                "prediction_cohort": prediction_cohort,
                "cohort_label": cohort_label,
                "cohort_role": role,
                "n_events": int(len(frame)),
                "n_patients": int(frame["patient_id"].nunique()),
                "n_resistant": int(y.sum()),
                "prevalence": float(y.mean()),
                "mean_predicted_probability": float(p.mean()),
                "average_precision": float(average_precision_score(y, p)),
                "average_precision_ci_lower": intervals["ap_ci_lower"],
                "average_precision_ci_upper": intervals["ap_ci_upper"],
                "brier_score": float(brier_score_loss(y, p)),
                "brier_ci_lower": intervals["brier_ci_lower"],
                "brier_ci_upper": intervals["brier_ci_upper"],
                "calibration_intercept": intercept,
                "calibration_slope": slope,
                "expected_calibration_error_10bin": expected_calibration_error,
                "calibration_bins": CALIBRATION_BINS,
                "bootstrap_replicates": intervals["valid_replicates"],
                "bootstrap_unit": "patient",
                "model": "E_full_core2",
                "outcome_definition": "R vs S+I",
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(curve_rows)


def style_axis(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(labelsize=5.2, width=0.6, length=2.2, pad=1.5)
    ax.grid(color=GUIDE, linewidth=0.45, linestyle="-", alpha=0.75)
    ax.set_axisbelow(True)


def render_pr_calibration(summary: pd.DataFrame, curves: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(183 / 25.4, 153 / 25.4), facecolor="white")
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.08, top=0.875, wspace=0.40, hspace=0.52)
    panel_letters = iter("abcdefghijkl")
    drug_pairs = [(DRUGS[0], DRUGS[1]), (DRUGS[2], DRUGS[3]), (DRUGS[4], DRUGS[5])]

    for row_index, pair in enumerate(drug_pairs):
        for pair_index, (drug, abbreviation, drug_label) in enumerate(pair):
            pr_ax = axes[row_index, pair_index * 2]
            cal_ax = axes[row_index, pair_index * 2 + 1]
            pr_letter = next(panel_letters)
            cal_letter = next(panel_letters)
            style_axis(pr_ax)
            style_axis(cal_ax)

            pr_ax.text(-0.23, 1.08, pr_letter, transform=pr_ax.transAxes, fontsize=8,
                       fontweight="bold", ha="left", va="top", color=TEXT)
            cal_ax.text(-0.23, 1.08, cal_letter, transform=cal_ax.transAxes, fontsize=8,
                        fontweight="bold", ha="left", va="top", color=TEXT)
            pr_ax.set_title(f"{abbreviation}  {drug_label}\nPrecision–recall", loc="left",
                            fontsize=6.2, fontweight="bold", color=TEXT, pad=3)
            cal_ax.set_title("Calibration", loc="left", fontsize=6.2, fontweight="bold", color=TEXT, pad=3)

            cal_ax.plot([0, 1], [0, 1], color="#92999E", linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
            for source, _, cohort_label, _, short, color in COHORTS:
                pr = curves.loc[
                    curves["curve_type"].eq("precision_recall")
                    & curves["target_drug"].eq(drug)
                    & curves["source_database"].eq(source)
                ].sort_values("point_index")
                cal = curves.loc[
                    curves["curve_type"].eq("calibration")
                    & curves["target_drug"].eq(drug)
                    & curves["source_database"].eq(source)
                ].sort_values("point_index")
                metric = summary.loc[
                    summary["target_drug"].eq(drug) & summary["source_database"].eq(source)
                ].iloc[0]
                pr_ax.plot(pr["x"], pr["y"], color=color, linewidth=1.05, zorder=3)
                pr_ax.axhline(metric["prevalence"], color=color, linewidth=0.55,
                              linestyle=(0, (1.5, 2)), alpha=0.42, zorder=1)
                cal_ax.plot(cal["x"], cal["y"], color=color, linewidth=0.9, marker="o",
                            markersize=2.0, markeredgewidth=0, zorder=3)

            annotation_y = [0.20, 0.13, 0.06]
            for (source, _, _, _, short, color), y_position in zip(COHORTS, annotation_y):
                metric = summary.loc[
                    summary["target_drug"].eq(drug) & summary["source_database"].eq(source)
                ].iloc[0]
                pr_ax.text(0.04, y_position, f"{short}  AP {metric['average_precision']:.2f}",
                           transform=pr_ax.transAxes, ha="left", va="center", fontsize=4.7,
                           fontweight="bold", color=color,
                           bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 0.4})
                cal_ax.text(0.96, y_position, f"{short}  Br {metric['brier_score']:.3f}",
                            transform=cal_ax.transAxes, ha="right", va="center", fontsize=4.7,
                            fontweight="bold", color=color,
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 0.4})

            pr_ax.set_xlabel("Recall", fontsize=5.5, labelpad=1.5)
            pr_ax.set_ylabel("Precision", fontsize=5.5, labelpad=1.5)
            cal_ax.set_xlabel("Predicted probability", fontsize=5.5, labelpad=1.5)
            cal_ax.set_ylabel("Observed resistance", fontsize=5.5, labelpad=1.5)

    handles = [
        Line2D([0], [0], color=color, lw=1.4, label=f"{label}  |  {role}")
        for _, _, label, role, _, color in COHORTS
    ] + [Line2D([0], [0], color="#92999E", lw=0.8, linestyle=(0, (3, 2)), label="Ideal calibration")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.947), ncol=4,
               fontsize=5.5, handlelength=2.4, columnspacing=1.6)
    fig.text(0.065, 0.976, "Full Core-2 model (E)", fontsize=6.3, fontweight="bold",
             color=TEXT, ha="left", va="center")
    fig.text(0.99, 0.035,
             "AP, average precision; Br, Brier score. Dotted PR baselines indicate cohort-specific resistance prevalence.",
             fontsize=4.7, color=MUTED, ha="right", va="center")
    save_figure(fig, OUTPUT_DIR / "figure_6_pr_calibration")


def write_caption_and_summary(summary: pd.DataFrame) -> None:
    caption = """# Figure legend

## Figure 6 | Precision–recall performance and calibration of the locked full Core-2 model across three cohorts

Precision–recall and calibration curves for the prespecified complete Core-2 model (E) in ARMD–MGB nested out-of-fold predictions and locked MIMIC-IV and local-hospital external predictions. Drug pairs are arranged by row: ciprofloxacin (CIP) and meropenem (MEM), ceftazidime (CAZ) and piperacillin/tazobactam (TZP), and cefepime (FEP) and tobramycin (TOB). Precision–recall panels report average precision (AP); faint cohort-colored horizontal lines indicate the corresponding resistance prevalence. AP 95% confidence intervals were obtained using 500 patient-cluster bootstrap resamples and are provided in the source summary. Calibration panels show observed resistance against mean predicted probability in ten equal-frequency bins; point size is fixed and does not encode sample size. The grey diagonal denotes ideal calibration. Brier scores (Br; lower is better) are annotated in each panel, with patient-cluster bootstrap intervals provided in the source summary. Calibration intercepts and slopes were estimated by unpenalized logistic recalibration of the observed outcome on the logit of the original prediction and are reported as descriptive diagnostics in the source summary. External predictions were generated without refitting, feature selection, recalibration or threshold selection. The outcome was resistant (R) versus susceptible or intermediate (S+I). Curves and calibration estimates are predictive-performance diagnostics, not causal comparisons between cohorts.
"""
    (OUTPUT_DIR / "figure_6_pr_calibration_caption.md").write_text(caption, encoding="utf-8")

    lines = [
        "# PR曲线与校准结果摘要",
        "",
        "完整E模型在两个外部队列中仍保持较好的排序能力，但校准表现并不完全一致。MIMIC-IV的多数药物校准斜率接近1；本地医院中除妥布霉素外，多数药物校准斜率低于0.82，提示预测概率的离散程度偏大，需要在真正部署前进行独立校准评估。",
        "",
        "| Drug | Cohort | AP (95% CI) | Brier (95% CI) | Calibration intercept | Calibration slope | Prevalence |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for drug, abbreviation, _ in DRUGS:
        for source, *_ in COHORTS:
            row = summary.loc[summary["target_drug"].eq(drug) & summary["source_database"].eq(source)].iloc[0]
            lines.append(
                f"| {abbreviation} | {row['cohort_label']} | {row['average_precision']:.3f} "
                f"({row['average_precision_ci_lower']:.3f}–{row['average_precision_ci_upper']:.3f}) | "
                f"{row['brier_score']:.3f} ({row['brier_ci_lower']:.3f}–{row['brier_ci_upper']:.3f}) | "
                f"{row['calibration_intercept']:.3f} | {row['calibration_slope']:.3f} | {100 * row['prevalence']:.1f}% |"
            )
    lines.extend([
        "",
        "注：校准截距理想值为0，校准斜率理想值为1。Brier score受结局患病率影响，不宜脱离各队列耐药率直接横向排序。外部队列结果为锁定验证，未进行再校准。",
    ])
    (OUTPUT_DIR / "figure_6_pr_calibration_results_cn.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    matrices, events, data_quality = load_cohort_frames()
    table = build_table1(matrices, events)
    table.to_csv(OUTPUT_DIR / "table_1_baseline_characteristics_source_data.csv", index=False)
    write_table1_markdown(table, events)
    render_table1(table, events)

    summary, curves = build_prediction_outputs()
    summary.to_csv(OUTPUT_DIR / "figure_6_pr_calibration_summary.csv", index=False, float_format="%.9f")
    curves.to_csv(OUTPUT_DIR / "figure_6_pr_calibration_curve_source_data.csv.gz", index=False, compression="gzip", float_format="%.9f")
    render_pr_calibration(summary, curves)
    write_caption_and_summary(summary)

    input_paths = [matrix_path(source) for source, *_ in COHORTS]
    input_paths += [prediction_path(drug, prediction) for drug, _, _ in DRUGS for _, prediction, *_ in COHORTS]
    audit = {
        "figure_contract": {
            "backend": "Python",
            "archetype": "quantitative grid",
            "core_conclusion": "The locked full Core-2 model retains useful ranking performance across cohorts, while calibration shifts are more prominent in the local-hospital cohort.",
            "final_figure_size_mm": [183, 153],
            "table_size_mm": [183, 200],
            "panel_map": "Three rows; two drugs per row; paired precision-recall and calibration panels for each drug.",
            "model": "E_full_core2",
            "outcome": "R vs S+I",
            "calibration_bins": "10 equal-frequency bins within each drug-cohort combination",
            "intervals": "500 patient-cluster bootstrap resamples for average precision and Brier score",
        },
        "table_1_contract": {
            "primary_grain": "14-day index event",
            "patient_counts": "reported separately",
            "drug_outcome_grain": "index event x drug",
            "hypothesis_tests": "none; descriptive comparison of prespecified cohort roles",
            "known_noncomparability": "ARMD-MGB respiratory specimen subtype is unspecified",
        },
        "data_quality": data_quality,
        "inputs": {
            str(path.relative_to(ROOT)): {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in input_paths
        },
    }
    output_paths = sorted(path for path in OUTPUT_DIR.iterdir() if path.is_file())
    audit["outputs"] = {
        path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
        for path in output_paths
    }
    (OUTPUT_DIR / "table1_pr_calibration_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
