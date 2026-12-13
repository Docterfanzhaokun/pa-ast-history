#!/usr/bin/env python3
"""Independent data and export validation for Table 1 and Figure 6."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image
from pypdf import PdfReader
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss


ROOT = Path(__file__).resolve().parents[1]
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
MULTI_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
MERO_DIR = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1"
OUTPUT_DIR = ROOT / "output" / "results" / "baseline_pr_calibration_v1"
TABLE_SOURCE = OUTPUT_DIR / "table_1_baseline_characteristics_source_data.csv"
FIGURE_SUMMARY = OUTPUT_DIR / "figure_6_pr_calibration_summary.csv"
CURVE_SOURCE = OUTPUT_DIR / "figure_6_pr_calibration_curve_source_data.csv.gz"

DRUGS = [
    ("ciprofloxacin", "CIP"),
    ("meropenem", "MEM"),
    ("ceftazidime", "CAZ"),
    ("piperacillin_tazobactam", "TZP"),
    ("cefepime", "FEP"),
    ("tobramycin", "TOB"),
]
DRUG_SET = {drug for drug, _ in DRUGS}
COHORTS = [
    ("armd_mgb", "armd_mgb_oof"),
    ("mimiciv", "mimiciv_external"),
    ("local_hospital", "local_hospital_external"),
]
PREDICTION_COLUMN = "pred__E_full_core2"

EVENT_COLUMNS = [
    "analysis_event_id", "patient_id", "target_drug", "outcome_r", "target_ast_worst_observed",
    "age_group", "sex", "specimen_subtype", "setting_harmonized", "days_since_previous_pa",
    "prior_pa_culture_any", "history_identity_reliable_flag",
    "abx_any__any_recorded_antimicrobial__365d",
    "abx_any__antipseudomonal_beta_lactam__365d",
    "abx_any__carbapenem__365d", "abx_any__fluoroquinolone__365d",
    "abx_any__aminoglycoside__365d", "model_row_id", "index_definition", "source_database",
]


def add(checks: list[dict], name: str, passed: bool, evidence: str) -> None:
    checks.append({"check": name, "passed": bool(passed), "evidence": evidence})


def matrix_path(source: str) -> Path:
    return MATRIX_DIR / f"matrix_{source}_index_14d.csv"


def prediction_root(drug: str) -> Path:
    return MERO_DIR if drug == "meropenem" else MULTI_DIR / "drugs" / drug


def prediction_path(drug: str, prediction_cohort: str) -> Path:
    return prediction_root(drug) / "predictions" / "all_events" / f"{prediction_cohort}.csv"


def broad_age(series: pd.Series) -> pd.Series:
    mapping = {
        "18-24": "18–44", "25-34": "18–44", "35-44": "18–44",
        "45-54": "45–64", "55-64": "45–64",
        "65-74": "65–84", "75-84": "65–84",
        "85-89": "≥85", "90+": "≥85",
    }
    return series.map(mapping).fillna("Unknown")


def unpenalized_calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    model = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=2000).fit(logit, y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def expected_table_values(matrix: pd.DataFrame, event: pd.DataFrame) -> dict[str, dict]:
    result: dict[str, dict] = {}

    def count(key: str, value: int) -> None:
        result[key] = {"value": float(value), "numerator": np.nan, "denominator": np.nan,
                       "q1": np.nan, "q3": np.nan, "missing_n": 0}

    def binary(key: str, mask: pd.Series, denominator: int | None = None, missing_n: int = 0) -> None:
        denom = int(len(event) if denominator is None else denominator)
        numerator = int(mask.sum())
        result[key] = {"value": numerator / denom if denom else np.nan, "numerator": float(numerator),
                       "denominator": float(denom), "q1": np.nan, "q3": np.nan, "missing_n": int(missing_n)}

    count("unique_patients", event["patient_id"].nunique())
    count("index_events", len(event))
    count("event_drug_rows", len(matrix))
    binary("female", event["sex"].eq("female"))
    age = broad_age(event["age_group"])
    binary("age_18_44", age.eq("18–44"))
    binary("age_45_64", age.eq("45–64"))
    binary("age_65_84", age.eq("65–84"))
    binary("age_ge85", age.eq("≥85"))
    binary("setting_inpatient", event["setting_harmonized"].eq("inpatient"))
    binary("setting_outpatient_unlinked", event["setting_harmonized"].eq("outpatient_or_unlinked"))
    binary("setting_emergency_urgent", event["setting_harmonized"].eq("emergency_or_urgent"))
    binary("setting_unknown", event["setting_harmonized"].eq("unknown"))

    known = event["specimen_subtype"].ne("respiratory_unspecified")
    binary("specimen_subtype_documented", known)
    known_n = int(known.sum())
    missing_n = int((~known).sum())
    binary("specimen_sputum", event.loc[known, "specimen_subtype"].eq("sputum"), known_n, missing_n)
    binary("specimen_bronchial", event.loc[known, "specimen_subtype"].isin({"bal", "mini_bal", "bronchial_wash", "bronchial_brush"}), known_n, missing_n)
    binary("specimen_tracheal", event.loc[known, "specimen_subtype"].eq("tracheal_aspirate"), known_n, missing_n)
    binary("specimen_unspecified", event["specimen_subtype"].eq("respiratory_unspecified"))

    binary("prior_pa_culture", event["prior_pa_culture_any"].eq(1))
    prior_values = pd.to_numeric(
        event.loc[event["prior_pa_culture_any"].eq(1), "days_since_previous_pa"], errors="coerce"
    ).dropna()
    result["days_since_previous_pa"] = {
        "value": float(prior_values.median()), "numerator": np.nan,
        "denominator": float(event["prior_pa_culture_any"].eq(1).sum()),
        "q1": float(prior_values.quantile(0.25)), "q3": float(prior_values.quantile(0.75)),
        "missing_n": int(event["prior_pa_culture_any"].eq(1).sum() - len(prior_values)),
    }
    binary("history_identity_reliable", event["history_identity_reliable_flag"].eq(1))
    binary("abx_any_365d", event["abx_any__any_recorded_antimicrobial__365d"].eq(1))
    binary("abx_apbl_365d", event["abx_any__antipseudomonal_beta_lactam__365d"].eq(1))
    binary("abx_carbapenem_365d", event["abx_any__carbapenem__365d"].eq(1))
    binary("abx_fq_365d", event["abx_any__fluoroquinolone__365d"].eq(1))
    binary("abx_ag_365d", event["abx_any__aminoglycoside__365d"].eq(1))

    for drug, _ in DRUGS:
        subset = matrix.loc[matrix["target_drug"].eq(drug)]
        numerator = int(subset["outcome_r"].sum())
        denominator = int(len(subset))
        result[f"resistance_{drug}"] = {
            "value": numerator / denominator,
            "numerator": float(numerator), "denominator": float(denominator),
            "q1": np.nan, "q3": np.nan, "missing_n": 0,
        }
    return result


def same_or_nan(left: float, right: float, tolerance: float = 1e-9) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=tolerance)


def check_export_bundle(checks: list[dict], stem: str, size_mm: tuple[float, float]) -> None:
    for extension in ["svg", "pdf", "png", "tiff"]:
        path = OUTPUT_DIR / f"{stem}.{extension}"
        add(checks, f"{stem}_{extension}_exists", path.exists() and path.stat().st_size > 0,
            f"bytes={path.stat().st_size if path.exists() else 0}")

    svg_path = OUTPUT_DIR / f"{stem}.svg"
    root = ET.parse(svg_path).getroot()
    text_nodes = [node for node in root.iter() if node.tag.endswith("text")]
    add(checks, f"{stem}_svg_text_editable", len(text_nodes) > 25, f"text_nodes={len(text_nodes)}")

    for extension in ["png", "tiff"]:
        path = OUTPUT_DIR / f"{stem}.{extension}"
        with Image.open(path) as image:
            dpi = image.info.get("dpi", (0, 0))
            width_mm = image.size[0] / float(dpi[0]) * 25.4
            height_mm = image.size[1] / float(dpi[1]) * 25.4
            add(checks, f"{stem}_{extension}_600dpi",
                all(abs(float(value) - 600) < 0.2 for value in dpi), f"dpi={dpi}")
            add(checks, f"{stem}_{extension}_physical_size",
                abs(width_mm - size_mm[0]) < 0.15 and abs(height_mm - size_mm[1]) < 0.15,
                f"pixels={image.size}; size_mm=({width_mm:.3f},{height_mm:.3f})")
            thumbnail = image.convert("RGB").resize((256, 256))
            extrema = thumbnail.getextrema()
            add(checks, f"{stem}_{extension}_not_blank",
                min(high - low for low, high in extrema) > 45, f"extrema={extrema}")

    reader = PdfReader(str(OUTPUT_DIR / f"{stem}.pdf"))
    add(checks, f"{stem}_pdf_one_page", len(reader.pages) == 1, f"pages={len(reader.pages)}")
    page = reader.pages[0]
    width_mm = float(page.mediabox.width) / 72 * 25.4
    height_mm = float(page.mediabox.height) / 72 * 25.4
    add(checks, f"{stem}_pdf_physical_size",
        abs(width_mm - size_mm[0]) < 0.15 and abs(height_mm - size_mm[1]) < 0.15,
        f"size_mm=({width_mm:.3f},{height_mm:.3f})")
    add(checks, f"{stem}_pdf_text_extractable", len(page.extract_text() or "") > 500,
        f"characters={len(page.extract_text() or '')}")


def main() -> None:
    checks: list[dict] = []
    table = pd.read_csv(TABLE_SOURCE)
    add(checks, "table1_has_93_long_format_rows", len(table) == 93, f"rows={len(table)}")
    add(checks, "table1_has_31_characteristics", table["variable_key"].nunique() == 31,
        f"characteristics={table['variable_key'].nunique()}")
    add(checks, "table1_has_three_cohorts", set(table["source_database"]) == {item[0] for item in COHORTS},
        f"cohorts={sorted(table['source_database'].unique())}")
    add(checks, "table1_has_no_p_values", not any(column.lower() in {"p", "pvalue", "p_value", "p-value"} for column in table.columns),
        f"columns={list(table.columns)}")

    quality_profile: dict[str, dict] = {}
    for source, _ in COHORTS:
        matrix = pd.read_csv(matrix_path(source), usecols=EVENT_COLUMNS, low_memory=False)
        matrix = matrix.loc[matrix["target_drug"].isin(DRUG_SET)].copy()
        event_fields = [column for column in EVENT_COLUMNS if column not in {"target_drug", "outcome_r", "target_ast_worst_observed", "model_row_id"}]
        inconsistent = {
            column: int((matrix.groupby("analysis_event_id")[column].nunique(dropna=False) > 1).sum())
            for column in event_fields
        }
        event = matrix.sort_values(["analysis_event_id", "target_drug"]).drop_duplicates("analysis_event_id")
        duplicate_event_drug = int(matrix.duplicated(["analysis_event_id", "target_drug"]).sum())
        duplicate_model_rows = int(matrix["model_row_id"].duplicated().sum())
        invalid_outcomes = int((~matrix["target_ast_worst_observed"].isin({"S", "I", "R"})
                                | ~matrix["outcome_r"].isin({0, 1})
                                | matrix["outcome_r"].ne(matrix["target_ast_worst_observed"].eq("R").astype(int))).sum())
        invalid_scope = int((matrix["source_database"].ne(source) | matrix["index_definition"].ne("14d")).sum())
        quality_profile[source] = {
            "rows": int(len(matrix)), "events": int(len(event)), "patients": int(event["patient_id"].nunique()),
            "duplicate_event_drug_rows": duplicate_event_drug,
            "duplicate_model_row_ids": duplicate_model_rows,
            "invalid_outcomes": invalid_outcomes,
            "invalid_scope_rows": invalid_scope,
            "event_level_inconsistencies": inconsistent,
        }
        add(checks, f"{source}_event_drug_unique", duplicate_event_drug == 0, f"duplicates={duplicate_event_drug}")
        add(checks, f"{source}_model_row_unique", duplicate_model_rows == 0, f"duplicates={duplicate_model_rows}")
        add(checks, f"{source}_outcome_domain_valid", invalid_outcomes == 0, f"invalid={invalid_outcomes}")
        add(checks, f"{source}_scope_valid", invalid_scope == 0, f"invalid={invalid_scope}")
        add(checks, f"{source}_event_fields_consistent", not any(inconsistent.values()),
            f"inconsistent={sum(inconsistent.values())}")

        expected = expected_table_values(matrix, event)
        cohort_table = table.loc[table["source_database"].eq(source)].set_index("variable_key")
        for key, values in expected.items():
            row = cohort_table.loc[key]
            comparisons = [
                same_or_nan(row["value"], values["value"]),
                same_or_nan(row["numerator"], values["numerator"]),
                same_or_nan(row["denominator"], values["denominator"]),
                same_or_nan(row["q1"], values["q1"]),
                same_or_nan(row["q3"], values["q3"]),
                int(row["missing_n"]) == int(values["missing_n"]),
            ]
            add(checks, f"table1_{source}_{key}_reconciles", all(comparisons),
                f"display={row['display_value']}")

    summary = pd.read_csv(FIGURE_SUMMARY)
    curves = pd.read_csv(CURVE_SOURCE)
    add(checks, "figure6_summary_has_18_drug_cohort_rows", len(summary) == 18, f"rows={len(summary)}")
    add(checks, "figure6_calibration_has_180_bins",
        len(curves.loc[curves["curve_type"].eq("calibration")]) == 180,
        f"rows={len(curves.loc[curves['curve_type'].eq('calibration')])}")
    add(checks, "figure6_curve_values_in_unit_square",
        curves["x"].between(0, 1).all() and curves["y"].between(0, 1).all(),
        f"x=({curves['x'].min():.6f},{curves['x'].max():.6f}); y=({curves['y'].min():.6f},{curves['y'].max():.6f})")

    prediction_profile: dict[str, dict] = {}
    for drug, abbreviation in DRUGS:
        for source, prediction_cohort in COHORTS:
            prediction = pd.read_csv(prediction_path(drug, prediction_cohort), low_memory=False)
            y = prediction["outcome_r"].to_numpy(dtype=int)
            p = prediction[PREDICTION_COLUMN].to_numpy(dtype=float)
            row = summary.loc[summary["target_drug"].eq(drug) & summary["source_database"].eq(source)].iloc[0]
            intercept, slope = unpenalized_calibration(y, p)
            recalculated = {
                "n_events": len(prediction),
                "n_patients": prediction["patient_id"].nunique(),
                "n_resistant": int(y.sum()),
                "prevalence": float(y.mean()),
                "mean_predicted_probability": float(p.mean()),
                "average_precision": float(average_precision_score(y, p)),
                "brier_score": float(brier_score_loss(y, p)),
                "calibration_intercept": intercept,
                "calibration_slope": slope,
            }
            prediction_profile[f"{drug}:{source}"] = recalculated
            numeric_ok = all(
                same_or_nan(row[key], value, 5e-9) for key, value in recalculated.items()
            )
            add(checks, f"figure6_{drug}_{source}_metrics_reconcile", numeric_ok,
                f"AP={recalculated['average_precision']:.6f}; Br={recalculated['brier_score']:.6f}")
            add(checks, f"figure6_{drug}_{source}_predictions_valid",
                set(np.unique(y)).issubset({0, 1}) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
                f"n={len(y)}; prevalence={y.mean():.6f}")
            add(checks, f"figure6_{drug}_{source}_prediction_rows_unique",
                prediction["model_row_id"].is_unique,
                f"duplicates={prediction['model_row_id'].duplicated().sum()}")
            add(checks, f"figure6_{drug}_{source}_bootstrap_intervals_cover_point",
                row["average_precision_ci_lower"] <= row["average_precision"] <= row["average_precision_ci_upper"]
                and row["brier_ci_lower"] <= row["brier_score"] <= row["brier_ci_upper"]
                and int(row["bootstrap_replicates"]) == 500,
                f"AP_CI=({row['average_precision_ci_lower']:.4f},{row['average_precision_ci_upper']:.4f}); Br_CI=({row['brier_ci_lower']:.4f},{row['brier_ci_upper']:.4f})")

            calibration = curves.loc[
                curves["curve_type"].eq("calibration")
                & curves["target_drug"].eq(drug)
                & curves["source_database"].eq(source)
            ]
            weights = calibration["n_bin"].to_numpy(dtype=float)
            weighted_pred = float(np.average(calibration["x"], weights=weights))
            weighted_obs = float(np.average(calibration["y"], weights=weights))
            add(checks, f"figure6_{drug}_{source}_calibration_bins_reconcile",
                int(weights.sum()) == len(prediction)
                and math.isclose(weighted_pred, p.mean(), abs_tol=5e-9)
                and math.isclose(weighted_obs, y.mean(), abs_tol=5e-9),
                f"bins_n={int(weights.sum())}; weighted_pred={weighted_pred:.6f}; weighted_obs={weighted_obs:.6f}")

    check_export_bundle(checks, "table_1_baseline_characteristics", (183, 200))
    check_export_bundle(checks, "figure_6_pr_calibration", (183, 153))

    table_svg = "\n".join(text.strip() for text in ET.parse(OUTPUT_DIR / "table_1_baseline_characteristics.svg").getroot().itertext() if text.strip())
    figure_svg = "\n".join(text.strip() for text in ET.parse(OUTPUT_DIR / "figure_6_pr_calibration.svg").getroot().itertext() if text.strip())
    for phrase in [*table.loc[table.variable_key.isin(["unique_patients", "index_events", "event_drug_rows"]), "display_value"].astype(str), "Meropenem (MEM), R"]:
        add(checks, f"table1_svg_contains_{phrase.replace(' ', '_')}", phrase in table_svg, f"phrase={phrase}")
    for phrase in ["Full Core-2 model (E)", "Precision–recall", "Calibration", "CIP", "MEM", "CAZ", "TZP", "FEP", "TOB", "Ideal calibration"]:
        add(checks, f"figure6_svg_contains_{phrase.replace(' ', '_')}", phrase in figure_svg, f"phrase={phrase}")

    caption = (OUTPUT_DIR / "figure_6_pr_calibration_caption.md").read_text(encoding="utf-8")
    add(checks, "figure6_caption_defines_bootstrap", "500 patient-cluster bootstrap" in caption,
        "bootstrap definition present")
    add(checks, "figure6_caption_defines_calibration_bins", "ten equal-frequency bins" in caption,
        "binning definition present")
    add(checks, "figure6_caption_states_locked_external_validation",
        "without refitting, feature selection, recalibration or threshold selection" in caption,
        "external lock present")
    table_md = (OUTPUT_DIR / "table_1_baseline_characteristics.md").read_text(encoding="utf-8")
    add(checks, "table1_note_states_event_grain", "primary descriptive unit is the 14-day index event" in table_md,
        "event grain stated")
    add(checks, "table1_note_states_specimen_noncomparability", "only an unspecified respiratory category" in table_md,
        "specimen limitation stated")
    add(checks, "table1_note_avoids_hypothesis_tests", "No hypothesis tests were performed" in table_md,
        "descriptive comparison stated")

    failures = [item for item in checks if not item["passed"]]
    report = {
        "overall_assessment": "Ready to share" if not failures else "Needs revision",
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failures),
        "checks_failed": len(failures),
        "table_grain": "14-day index event; unique patients reported separately; resistance outcomes at event-drug grain",
        "figure_model": "Locked full Core-2 model E; ARMD-MGB nested OOF and two external cohorts",
        "quality_profile": quality_profile,
        "prediction_metric_profile": prediction_profile,
        "material_caveats": [
            "Repeated index events may arise from the same patient; descriptive percentages are event-level.",
            "ARMD-MGB does not preserve respiratory specimen subtype granularity, so subtype-specific comparisons with the other cohorts are not available.",
            "Nineteen local-hospital index events have unreliable longitudinal identity linkage; this is displayed in Table 1.",
            "Recorded antibiotic exposure reflects source-specific capture and is not assumed to be complete or directly causal.",
            "Brier scores depend on resistance prevalence and should not be ranked across cohorts without considering prevalence.",
            "Calibration curves use ten equal-frequency bins and are descriptive; no external recalibration was performed.",
        ],
        "failed_checks": failures,
    }
    with (OUTPUT_DIR / "table1_pr_calibration_validation_checks.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["check", "passed", "evidence"])
        writer.writeheader()
        writer.writerows(checks)
    (OUTPUT_DIR / "table1_pr_calibration_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary_text = (
        "# Table 1 and Figure 6 validation summary\n\n"
        f"- Overall assessment: **{report['overall_assessment']}**\n"
        f"- Checks passed: **{report['checks_passed']}/{report['checks_total']}**\n"
        "- Table 1: all 31 characteristics across three cohorts independently reconciled to the frozen six-drug matrices.\n"
        "- Figure 6: all 18 drug–cohort AP, Brier, prevalence, calibration-intercept and calibration-slope estimates independently recomputed.\n"
        "- Export QA: editable SVG, single-page vector PDF, and 600-dpi PNG/TIFF bundles checked at final physical size.\n"
        "- Required caveats: event-level repeated observations, specimen-subtype noncomparability, source-specific antibiotic capture and prevalence-dependent Brier scores.\n"
    )
    (OUTPUT_DIR / "table1_pr_calibration_validation_summary.md").write_text(summary_text, encoding="utf-8")
    if failures:
        raise SystemExit(f"Validation failed: {len(failures)} checks")


if __name__ == "__main__":
    main()
