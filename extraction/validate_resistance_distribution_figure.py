#!/usr/bin/env python3
"""Independent source-data and export checks for Figure 1."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MATRIX_DIR = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
OUTPUT_DIR = ROOT / "output" / "results" / "resistance_distribution_v1"
SOURCE_DATA = OUTPUT_DIR / "figure_1_resistance_distribution_source_data.csv"
FIGURE_STEM = OUTPUT_DIR / "figure_1_resistance_distribution"

MATRICES = {
    "armd_mgb": MATRIX_DIR / "matrix_armd_mgb_index_14d.csv",
    "mimiciv": MATRIX_DIR / "matrix_mimiciv_index_14d.csv",
    "local_hospital": MATRIX_DIR / "matrix_local_hospital_index_14d.csv",
}


def add_check(checks: list[dict], name: str, passed: bool, evidence: str) -> None:
    checks.append({"check": name, "passed": bool(passed), "evidence": evidence})


def independently_aggregate() -> tuple[dict, dict]:
    aggregate = defaultdict(lambda: {"n": 0, "r": 0, "non_r": 0, "patients": set()})
    quality = {}
    for expected_source, path in MATRICES.items():
        event_drug_keys = set()
        model_row_ids = set()
        duplicate_event_drug = 0
        duplicate_model_rows = 0
        invalid_rows = 0
        total_rows = 0
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                total_rows += 1
                source = row["source_database"]
                drug = row["target_drug"]
                ast = row["target_ast_worst_observed"]
                outcome = int(float(row["outcome_r"]))
                key = (row["analysis_event_id"], drug)
                model_row_id = row["model_row_id"]

                if key in event_drug_keys:
                    duplicate_event_drug += 1
                event_drug_keys.add(key)
                if model_row_id in model_row_ids:
                    duplicate_model_rows += 1
                model_row_ids.add(model_row_id)

                valid = (
                    source == expected_source
                    and row["index_definition"] == "14d"
                    and ast in {"S", "I", "R"}
                    and outcome in {0, 1}
                    and outcome == int(ast == "R")
                )
                if not valid:
                    invalid_rows += 1

                cell = aggregate[(source, drug)]
                cell["n"] += 1
                cell["r"] += outcome
                cell["non_r"] += 1 - outcome
                cell["patients"].add(row["patient_id"])

        quality[expected_source] = {
            "rows": total_rows,
            "duplicate_event_drug_rows": duplicate_event_drug,
            "duplicate_model_row_ids": duplicate_model_rows,
            "invalid_domain_or_outcome_rows": invalid_rows,
        }
    return aggregate, quality


def main() -> None:
    checks: list[dict] = []
    aggregate, quality = independently_aggregate()

    with SOURCE_DATA.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    add_check(checks, "source_data_has_24_cohort_drug_cells", len(source_rows) == 24, f"rows={len(source_rows)}")

    for source, q in quality.items():
        add_check(checks, f"{source}_event_drug_key_unique", q["duplicate_event_drug_rows"] == 0,
                  f'duplicates={q["duplicate_event_drug_rows"]}')
        add_check(checks, f"{source}_model_row_id_unique", q["duplicate_model_row_ids"] == 0,
                  f'duplicates={q["duplicate_model_row_ids"]}')
        add_check(checks, f"{source}_domain_and_outcome_valid", q["invalid_domain_or_outcome_rows"] == 0,
                  f'invalid_rows={q["invalid_domain_or_outcome_rows"]}')

    svg_root = ET.parse(FIGURE_STEM.with_suffix(".svg")).getroot()
    svg_text = "\n".join(text.strip() for text in svg_root.itertext() if text.strip())
    main_cells = 0

    for row in source_rows:
        key = (row["source_database"], row["target_drug"])
        cell = aggregate[key]
        n = int(row["n_valid_ast"])
        r = int(row["n_resistant_r"])
        non_r = int(row["n_nonresistant_si"])
        patients = int(row["n_patients"])
        pct_r = float(row["pct_resistant_r"])
        pct_non_r = float(row["pct_nonresistant_si"])

        reconciled = n == cell["n"] and r == cell["r"] and non_r == cell["non_r"] and patients == len(cell["patients"])
        add_check(checks, f'{row["source_database"]}_{row["target_drug"]}_raw_reconciliation', reconciled,
                  f"n={n}; R={r}; S/I={non_r}; patients={patients}")
        add_check(checks, f'{row["source_database"]}_{row["target_drug"]}_count_identity', n == r + non_r,
                  f"{n}={r}+{non_r}")
        add_check(checks, f'{row["source_database"]}_{row["target_drug"]}_percentage_identity',
                  math.isclose(pct_r + pct_non_r, 100.0, abs_tol=1e-5),
                  f"{pct_r:.6f}+{pct_non_r:.6f}")

        if row["included_in_main_figure"] == "True":
            main_cells += 1
            expected_text = [f"{r:,}", f"{pct_r:.1f}%", f"{non_r:,}", f"{pct_non_r:.1f}%"]
            labels_present = all(item in svg_text for item in expected_text)
            add_check(checks, f'{row["source_database"]}_{row["target_drug"]}_labels_in_svg', labels_present,
                      " | ".join(expected_text))

    add_check(checks, "main_figure_has_18_cohort_drug_cells", main_cells == 18, f"cells={main_cells}")
    add_check(checks, "svg_text_is_editable", sum(1 for node in svg_root.iter() if node.tag.endswith("text")) > 0,
              f'text_nodes={sum(1 for node in svg_root.iter() if node.tag.endswith("text"))}')

    for extension in ["svg", "pdf", "png", "tiff"]:
        path = FIGURE_STEM.with_suffix(f".{extension}")
        add_check(checks, f"{extension}_export_exists", path.exists() and path.stat().st_size > 0,
                  f"bytes={path.stat().st_size if path.exists() else 0}")

    for extension in ["png", "tiff"]:
        with Image.open(FIGURE_STEM.with_suffix(f".{extension}")) as image:
            dpi = image.info.get("dpi", (0, 0))
            passed = image.size == (4322, 3968) and all(abs(float(value) - 600) < 0.1 for value in dpi)
            add_check(checks, f"{extension}_dimensions_and_resolution", passed,
                      f"pixels={image.size}; dpi={dpi}")

    failures = [row for row in checks if not row["passed"]]
    report = {
        "overall_assessment": "Ready to share" if not failures else "Needs revision",
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failures),
        "checks_failed": len(failures),
        "data_grain": "One 14-day index respiratory P. aeruginosa culture event and one drug with valid S/I/R AST per row",
        "outcome_definition": "R vs S+I",
        "known_caveats": [
            "Percentages are descriptive and use drug-specific valid-AST denominators.",
            "Repeated index events may arise from the same patient; counts are events, not unique patients.",
            "Amikacin and imipenem remain in source data but are outside the frozen six-drug main figure scope because MIMIC-IV coverage is limited.",
            "Cross-cohort differences may reflect case mix, laboratory practice, breakpoint era, and testing policy; they are not causal effects.",
        ],
        "quality_profile": quality,
        "failed_checks": failures,
    }

    with (OUTPUT_DIR / "figure_1_resistance_distribution_validation_checks.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["check", "passed", "evidence"])
        writer.writeheader()
        writer.writerows(checks)

    with (OUTPUT_DIR / "figure_1_resistance_distribution_validation_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    if failures:
        raise SystemExit(f"Validation failed: {len(failures)} checks")


if __name__ == "__main__":
    main()
