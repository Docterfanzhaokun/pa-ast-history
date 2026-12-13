#!/usr/bin/env python3
"""Independently validate Figure 5 counts, exports and embedded labels."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image, ImageStat
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output" / "results" / "study_flowchart_v1"
FIGURE_STEM = OUTPUT_DIR / "figure_5_study_flowchart"
SOURCE_CSV = OUTPUT_DIR / "figure_5_study_flowchart_source_data.csv"

EVENT_FILES = {
    "armd_mgb": ROOT / "extraction" / "data" / "events_armd.csv",
    "mimiciv": ROOT / "extraction" / "data" / "events_mimic.csv",
    "local_hospital": ROOT / "extraction" / "data" / "local_core2_v1" / "events_local_v2.csv",
}
MATRIX_FILES = {
    source: ROOT / "extraction" / "model_matrix" / "core2_common_v1" / f"matrix_{source}_index_14d.csv"
    for source in EVENT_FILES
}
DRUGS = {
    "ciprofloxacin",
    "meropenem",
    "ceftazidime",
    "piperacillin_tazobactam",
    "cefepime",
    "tobramycin",
}


def add(checks: list[dict], name: str, passed: bool, evidence: str) -> None:
    checks.append({"check": name, "passed": bool(passed), "evidence": evidence})


def is_true(value: str) -> bool:
    return str(value).strip().lower() in {"true", "t", "1"}


def independently_count_events(path: Path) -> dict:
    patients: set[str] = set()
    events: set[str] = set()
    index_events: set[str] = set()
    duplicate_rows = 0
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            event = row["analysis_event_id"]
            if event in events:
                duplicate_rows += 1
            events.add(event)
            patients.add(row["patient_id"])
            if is_true(row["index_14d_flag"]):
                index_events.add(event)
    return {
        "eligible_culture_events": len(events),
        "eligible_patients": len(patients),
        "index_events_14d": len(index_events),
        "duplicate_event_rows": duplicate_rows,
    }


def independently_count_matrix(path: Path, expected_source: str) -> dict:
    rows = 0
    resistant = 0
    nonresistant = 0
    events: set[str] = set()
    patients: set[str] = set()
    event_drug: set[tuple[str, str]] = set()
    model_rows: set[str] = set()
    duplicate_event_drug = 0
    duplicate_model_rows = 0
    invalid_rows = 0
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            drug = row["target_drug"]
            if drug not in DRUGS:
                continue
            rows += 1
            outcome = int(float(row["outcome_r"]))
            event = row["analysis_event_id"]
            key = (event, drug)
            if key in event_drug:
                duplicate_event_drug += 1
            event_drug.add(key)
            if row["model_row_id"] in model_rows:
                duplicate_model_rows += 1
            model_rows.add(row["model_row_id"])
            events.add(event)
            patients.add(row["patient_id"])
            resistant += outcome
            nonresistant += 1 - outcome
            valid = (
                row["source_database"] == expected_source
                and row["index_definition"] == "14d"
                and row["target_ast_worst_observed"] in {"S", "I", "R"}
                and outcome in {0, 1}
                and outcome == int(row["target_ast_worst_observed"] == "R")
            )
            if not valid:
                invalid_rows += 1
    return {
        "primary_six_event_drug_rows": rows,
        "primary_six_analyzable_events": len(events),
        "primary_six_analyzable_patients": len(patients),
        "resistant_rows": resistant,
        "nonresistant_rows": nonresistant,
        "duplicate_event_drug_rows": duplicate_event_drug,
        "duplicate_model_row_ids": duplicate_model_rows,
        "invalid_domain_or_outcome_rows": invalid_rows,
    }


def main() -> None:
    checks: list[dict] = []
    independently_derived: dict[str, dict] = {}

    with SOURCE_CSV.open(newline="", encoding="utf-8") as handle:
        source_rows = {row["source_database"]: row for row in csv.DictReader(handle)}
    add(checks, "source_data_has_three_cohorts", set(source_rows) == set(EVENT_FILES),
        f"cohorts={sorted(source_rows)}")

    numeric_fields = [
        "eligible_culture_events",
        "eligible_patients",
        "index_events_14d",
        "primary_six_analyzable_events",
        "primary_six_analyzable_patients",
        "primary_six_event_drug_rows",
        "resistant_rows",
        "nonresistant_rows",
    ]

    for source in EVENT_FILES:
        event_counts = independently_count_events(EVENT_FILES[source])
        matrix_counts = independently_count_matrix(MATRIX_FILES[source], source)
        combined = {**event_counts, **matrix_counts}
        independently_derived[source] = combined
        add(checks, f"{source}_eligible_event_rows_unique", event_counts["duplicate_event_rows"] == 0,
            f"duplicates={event_counts['duplicate_event_rows']}")
        add(checks, f"{source}_event_drug_key_unique", matrix_counts["duplicate_event_drug_rows"] == 0,
            f"duplicates={matrix_counts['duplicate_event_drug_rows']}")
        add(checks, f"{source}_model_row_id_unique", matrix_counts["duplicate_model_row_ids"] == 0,
            f"duplicates={matrix_counts['duplicate_model_row_ids']}")
        add(checks, f"{source}_domain_and_outcome_valid", matrix_counts["invalid_domain_or_outcome_rows"] == 0,
            f"invalid={matrix_counts['invalid_domain_or_outcome_rows']}")
        add(checks, f"{source}_index_events_reconcile_with_six_drug_events",
            event_counts["index_events_14d"] == matrix_counts["primary_six_analyzable_events"],
            f"index={event_counts['index_events_14d']}; analyzable={matrix_counts['primary_six_analyzable_events']}")
        for field in numeric_fields:
            displayed = int(source_rows[source][field])
            independently_counted = int(combined[field])
            add(checks, f"{source}_{field}_reconciles", displayed == independently_counted,
                f"source_data={displayed}; independent={independently_counted}")
        add(checks, f"{source}_outcome_count_identity",
            matrix_counts["primary_six_event_drug_rows"] == matrix_counts["resistant_rows"] + matrix_counts["nonresistant_rows"],
            f"{matrix_counts['primary_six_event_drug_rows']}={matrix_counts['resistant_rows']}+{matrix_counts['nonresistant_rows']}")

    expected_total = sum(int(row["primary_six_event_drug_rows"]) for row in source_rows.values())
    add(checks, "total_event_drug_rows_matches_matrices", expected_total == sum(int(v["primary_six_event_drug_rows"]) for v in independently_derived.values()), f"total={expected_total}")

    svg_root = ET.parse(FIGURE_STEM.with_suffix(".svg")).getroot()
    svg_text_nodes = [node for node in svg_root.iter() if node.tag.endswith("text")]
    svg_text = "\n".join(text.strip() for text in svg_root.itertext() if text.strip())
    add(checks, "svg_text_is_editable", len(svg_text_nodes) >= 45, f"text_nodes={len(svg_text_nodes)}")
    required_svg_text = [
        "ARMD–MGB", "MIMIC-IV", "Local hospital", "14-day index-event construction",
        "Six prespecified drug-specific outcomes", *(format(int(r["primary_six_event_drug_rows"]), ",") for r in source_rows.values()), f"{expected_total:,}",
        "Patient-grouped nested CV", "No refitting, selection, recalibration or threshold tuning",
    ]
    for phrase in required_svg_text:
        add(checks, f"svg_contains_{phrase.replace(' ', '_')[:36]}", phrase in svg_text,
            f"phrase={phrase}")

    for extension in ["svg", "pdf", "png", "tiff"]:
        path = FIGURE_STEM.with_suffix(f".{extension}")
        add(checks, f"{extension}_export_exists", path.exists() and path.stat().st_size > 0,
            f"bytes={path.stat().st_size if path.exists() else 0}")

    for extension in ["png", "tiff"]:
        path = FIGURE_STEM.with_suffix(f".{extension}")
        with Image.open(path) as image:
            dpi = image.info.get("dpi", (0, 0))
            width_mm = image.size[0] / float(dpi[0]) * 25.4
            height_mm = image.size[1] / float(dpi[1]) * 25.4
            add(checks, f"{extension}_resolution_600dpi",
                all(abs(float(value) - 600) < 0.2 for value in dpi), f"dpi={dpi}")
            add(checks, f"{extension}_physical_size_183x178mm",
                abs(width_mm - 183) < 0.15 and abs(height_mm - 178) < 0.15,
                f"pixels={image.size}; size_mm=({width_mm:.3f},{height_mm:.3f})")
            thumbnail = image.convert("RGB").resize((256, 256))
            extrema = thumbnail.getextrema()
            dynamic = min(high - low for low, high in extrema)
            add(checks, f"{extension}_not_blank", dynamic > 50, f"channel_dynamic_range={dynamic}")

    reader = PdfReader(str(FIGURE_STEM.with_suffix(".pdf")))
    add(checks, "pdf_has_one_page", len(reader.pages) == 1, f"pages={len(reader.pages)}")
    page = reader.pages[0]
    width_mm = float(page.mediabox.width) / 72 * 25.4
    height_mm = float(page.mediabox.height) / 72 * 25.4
    add(checks, "pdf_physical_size_183x178mm",
        abs(width_mm - 183) < 0.15 and abs(height_mm - 178) < 0.15,
        f"size_mm=({width_mm:.3f},{height_mm:.3f})")
    pdf_text = page.extract_text() or ""
    add(checks, "pdf_text_extractable", "ARMD–MGB" in pdf_text and f"{expected_total:,}" in pdf_text,
        f"characters={len(pdf_text)}")

    caption = (OUTPUT_DIR / "figure_5_study_flowchart_caption.md").read_text(encoding="utf-8")
    add(checks, "caption_states_unrecoverable_upstream_counts",
        "cannot be reconstructed" in caption and "not shown" in caption,
        "explicit limitation present")
    add(checks, "caption_states_repeated_event_caveat",
        "Repeated index events" in caption, "repeated-event caveat present")
    add(checks, "caption_states_locked_external_validation",
        "without refitting, feature selection, recalibration or threshold selection" in caption,
        "external-validation lock stated")

    failures = [item for item in checks if not item["passed"]]
    report = {
        "overall_assessment": "Ready to share" if not failures else "Needs revision",
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failures),
        "checks_failed": len(failures),
        "data_grain": "One patient-specific 14-day respiratory P. aeruginosa index event and one primary drug with valid S/I/R AST per analysis row",
        "independently_derived_counts": independently_derived,
        "known_caveats": [
            "Eligible-event source tables are already harmonized; counts excluded before these tables were created are not recoverable and are not displayed.",
            "An index event may contribute up to six drug-specific rows, and a patient may contribute repeated index events when separated by the prespecified window.",
            "The outcome is R versus S+I; intermediate is grouped with susceptible for the present primary analysis.",
            "Vital signs are intentionally excluded from the current Core-2 predictor set.",
            "ARMD-MGB is the development cohort; MIMIC-IV and the local-hospital cohort are locked external validations.",
        ],
        "failed_checks": failures,
    }

    with (OUTPUT_DIR / "figure_5_study_flowchart_validation_checks.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["check", "passed", "evidence"])
        writer.writeheader()
        writer.writerows(checks)
    (OUTPUT_DIR / "figure_5_study_flowchart_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = (
        "# Figure 5 validation summary\n\n"
        f"- Overall assessment: **{report['overall_assessment']}**\n"
        f"- Checks passed: **{report['checks_passed']}/{report['checks_total']}**\n"
        f"- Independently reconciled event–drug rows: **{expected_total:,}**\n"
        "- Export QA: editable SVG, single-page vector PDF, 600-dpi PNG and 600-dpi LZW TIFF.\n"
        "- Scope note: pre-harmonization exclusion counts are not recoverable from the frozen event tables and are intentionally omitted.\n"
    )
    (OUTPUT_DIR / "figure_5_study_flowchart_validation_summary.md").write_text(summary, encoding="utf-8")
    if failures:
        raise SystemExit(f"Validation failed: {len(failures)} checks")


if __name__ == "__main__":
    main()
