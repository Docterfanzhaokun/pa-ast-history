#!/usr/bin/env python3
"""Create a Nature-style study flowchart from frozen three-cohort data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7


ROOT = Path(__file__).resolve().parents[1]
EVENT_FILES = {
    "armd_mgb": ROOT / "extraction" / "data" / "events_armd.csv",
    "mimiciv": ROOT / "extraction" / "data" / "events_mimic.csv",
    "local_hospital": ROOT / "extraction" / "data" / "local_core2_v1" / "events_local_v2.csv",
}
MATRIX_FILES = {
    source: ROOT / "extraction" / "model_matrix" / "core2_common_v1" / f"matrix_{source}_index_14d.csv"
    for source in EVENT_FILES
}
OUTPUT_DIR = ROOT / "output" / "results" / "study_flowchart_v1"
FIGURE_STEM = OUTPUT_DIR / "figure_5_study_flowchart"

DRUGS = [
    "ciprofloxacin",
    "meropenem",
    "ceftazidime",
    "piperacillin_tazobactam",
    "cefepime",
    "tobramycin",
]

COHORTS = [
    ("armd_mgb", "ARMD–MGB", "Development source", "#2B2D42", "#EEF0F4"),
    ("mimiciv", "MIMIC-IV", "External validation A", "#4C78A8", "#EDF4F8"),
    ("local_hospital", "Local hospital", "External validation B", "#B44E52", "#FAEFF0"),
]

TEXT = "#202326"
MUTED = "#5D656B"
LINE = "#596168"
COMMON_FILL = "#EAF2F2"
COMMON_EDGE = "#4C777C"
FEATURE_FILL = "#F2F0F7"
FEATURE_EDGE = "#726B91"
MODEL_FILL = "#F8EEF2"
MODEL_EDGE = "#A24D67"
NOTE_FILL = "#F5F6F6"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin({"true", "t", "1"})


def assemble_source_data() -> pd.DataFrame:
    rows: list[dict] = []
    for source, label, role, _, _ in COHORTS:
        events = pd.read_csv(EVENT_FILES[source], low_memory=False)
        matrix = pd.read_csv(
            MATRIX_FILES[source],
            usecols=[
                "source_database",
                "patient_id",
                "analysis_event_id",
                "model_row_id",
                "target_drug",
                "target_ast_worst_observed",
                "outcome_r",
                "index_definition",
            ],
            low_memory=False,
        )
        six = matrix.loc[matrix["target_drug"].isin(DRUGS)].copy()
        rows.append(
            {
                "source_database": source,
                "cohort_label": label,
                "analysis_role": role,
                "eligible_culture_events": int(events["analysis_event_id"].nunique()),
                "eligible_patients": int(events["patient_id"].nunique()),
                "index_events_14d": int(bool_series(events["index_14d_flag"]).sum()),
                "primary_six_analyzable_events": int(six["analysis_event_id"].nunique()),
                "primary_six_analyzable_patients": int(six["patient_id"].nunique()),
                "primary_six_event_drug_rows": int(len(six)),
                "resistant_rows": int(six["outcome_r"].sum()),
                "nonresistant_rows": int((1 - six["outcome_r"]).sum()),
                "outcome_definition": "R vs S+I",
                "index_definition": "first eligible event within each patient-specific 14-day window",
            }
        )
    return pd.DataFrame(rows)


def add_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    face: str,
    edge: str,
    linewidth: float = 0.9,
    radius: float = 0.018,
    linestyle: str = "-",
    zorder: int = 3,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        transform=ax.transAxes,
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def add_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = LINE,
    linewidth: float = 0.9,
    mutation_scale: float = 8,
    connectionstyle: str = "arc3",
    zorder: int = 1,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            color=color,
            connectionstyle=connectionstyle,
            shrinkA=1.5,
            shrinkB=1.5,
            zorder=zorder,
        )
    )


def add_cohort_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    role: str,
    color: str,
    pale: str,
    patients: int,
    events: int,
) -> None:
    add_box(ax, x, y, w, h, face=pale, edge=color, linewidth=1.05)
    ax.add_patch(
        FancyBboxPatch(
            (x, y + h - 0.022),
            w,
            0.022,
            boxstyle="round,pad=0,rounding_size=0.014",
            transform=ax.transAxes,
            facecolor=color,
            edgecolor=color,
            linewidth=0,
            zorder=4,
        )
    )
    ax.text(x + w / 2, y + h * 0.69, label, ha="center", va="center", fontsize=8.0,
            fontweight="bold", color=TEXT, transform=ax.transAxes, zorder=5)
    ax.text(x + w / 2, y + h * 0.48, role, ha="center", va="center", fontsize=6.0,
            color=MUTED, transform=ax.transAxes, zorder=5)
    ax.text(x + w / 2, y + h * 0.24, f"{patients:,} patients  |  {events:,} cultures",
            ha="center", va="center", fontsize=6.35, color=TEXT, transform=ax.transAxes, zorder=5)


def add_count_pills(ax: plt.Axes, data: pd.DataFrame, y: float, field: str, suffix: str) -> None:
    xs = [0.185, 0.50, 0.815]
    for (source, label, _, color, pale), x in zip(COHORTS, xs):
        value = int(data.loc[data["source_database"].eq(source), field].iloc[0])
        add_box(ax, x - 0.112, y, 0.224, 0.036, face=pale, edge=color, linewidth=0.7, radius=0.012, zorder=4)
        ax.text(x, y + 0.018, f"{label}  {value:,} {suffix}", ha="center", va="center",
                fontsize=5.8, color=TEXT, transform=ax.transAxes, zorder=5)


def render_flowchart(data: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(183 / 25.4, 178 / 25.4), facecolor="white")
    ax = fig.add_axes([0.025, 0.025, 0.95, 0.95])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    # Section 1: source cohorts.
    ax.text(0.015, 0.972, "SOURCE COHORTS", fontsize=6.1, fontweight="bold", color=MUTED,
            ha="left", va="top", transform=ax.transAxes)
    ax.text(0.985, 0.972, "Eligible respiratory P. aeruginosa cultures with ≥1 valid target-drug AST",
            fontsize=5.8, color=MUTED, ha="right", va="top", transform=ax.transAxes)

    source_x = [0.025, 0.3575, 0.69]
    source_y, source_w, source_h = 0.817, 0.285, 0.118
    for (source, label, role, color, pale), x in zip(COHORTS, source_x):
        row = data.loc[data["source_database"].eq(source)].iloc[0]
        add_cohort_box(
            ax, x, source_y, source_w, source_h, label, role, color, pale,
            int(row["eligible_patients"]), int(row["eligible_culture_events"]),
        )
        add_arrow(ax, (x + source_w / 2, source_y - 0.002), (x + source_w / 2, 0.765))

    # Section 2: index-event construction.
    add_box(ax, 0.105, 0.668, 0.79, 0.092, face=COMMON_FILL, edge=COMMON_EDGE, linewidth=1.0)
    ax.text(0.50, 0.736, "14-day index-event construction", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=TEXT, transform=ax.transAxes)
    ax.text(0.50, 0.704, "Retain the first eligible culture within each patient-specific 14-day window",
            ha="center", va="center", fontsize=6.15, color=TEXT, transform=ax.transAxes)
    add_count_pills(ax, data, 0.636, "index_events_14d", "events")

    add_arrow(ax, (0.50, 0.635), (0.50, 0.602))

    # Section 3: drug-specific analysis rows.
    add_box(ax, 0.105, 0.486, 0.79, 0.112, face=COMMON_FILL, edge=COMMON_EDGE, linewidth=1.0)
    ax.text(0.50, 0.573, "Six prespecified drug-specific outcomes", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=TEXT, transform=ax.transAxes)
    ax.text(0.50, 0.546, "CIP  ·  MEM  ·  CAZ  ·  TZP  ·  FEP  ·  TOB",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color=COMMON_EDGE,
            transform=ax.transAxes)
    ax.text(0.50, 0.516, "Valid S/I/R only  |  R = 1, S/I = 0  |  one row = index event × drug",
            ha="center", va="center", fontsize=6.0, color=TEXT, transform=ax.transAxes)
    add_count_pills(ax, data, 0.454, "primary_six_event_drug_rows", "rows")
    total_rows = int(data["primary_six_event_drug_rows"].sum())

    add_arrow(ax, (0.50, 0.453), (0.50, 0.418))

    # Section 4: nested feature sets.
    ax.text(0.015, 0.426, "PRE-INDEX CORE-2 PREDICTORS", fontsize=6.1, fontweight="bold", color=MUTED,
            ha="left", va="bottom", transform=ax.transAxes)
    ax.text(0.985, 0.426, f"{total_rows:,} event–drug rows  |  vital signs excluded", fontsize=5.8, color=MUTED,
            ha="right", va="bottom", transform=ax.transAxes)

    feature_specs = [
        ("A", "Context", "Demographics\nand setting"),
        ("B", "+ antibiotics", "Prior exposure\nhistory"),
        ("C", "+ any AST", "Same-drug,\nany organism"),
        ("D", "+ PA aggregates", "Same-drug\nhistory"),
        ("E", "+ last PA AST", "Most recent\nsame-drug result"),
    ]
    feature_x = [0.025, 0.222, 0.419, 0.616, 0.813]
    feature_y, feature_w, feature_h = 0.306, 0.162, 0.096
    for i, ((letter, title, subtitle), x) in enumerate(zip(feature_specs, feature_x)):
        edge = MODEL_EDGE if letter == "E" else FEATURE_EDGE
        face = MODEL_FILL if letter == "E" else FEATURE_FILL
        add_box(ax, x, feature_y, feature_w, feature_h, face=face, edge=edge, linewidth=0.9)
        ax.text(x + 0.020, feature_y + feature_h - 0.020, letter, ha="center", va="center",
                fontsize=7.2, fontweight="bold", color="white", transform=ax.transAxes,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": edge, "edgecolor": edge, "linewidth": 0}, zorder=6)
        ax.text(x + feature_w * 0.58, feature_y + feature_h * 0.65, title,
                ha="center", va="center", fontsize=6.1, fontweight="bold", color=TEXT,
                transform=ax.transAxes)
        ax.text(x + feature_w * 0.52, feature_y + feature_h * 0.30, subtitle,
                ha="center", va="center", fontsize=5.35, color=MUTED, linespacing=1.12,
                transform=ax.transAxes)
        if i < len(feature_specs) - 1:
            add_arrow(ax, (x + feature_w + 0.003, feature_y + feature_h / 2),
                      (feature_x[i + 1] - 0.003, feature_y + feature_h / 2),
                      color=FEATURE_EDGE, linewidth=0.75, mutation_scale=6.5)

    e_center = feature_x[-1] + feature_w / 2
    development_center = 0.035 + 0.33 / 2
    ax.plot([e_center, e_center, development_center], [feature_y - 0.002, 0.272, 0.272],
            color=MODEL_EDGE, linewidth=0.9, transform=ax.transAxes, zorder=1, clip_on=False)
    add_arrow(ax, (development_center, 0.272), (development_center, 0.246),
              color=MODEL_EDGE, linewidth=0.9)

    # Section 5: development, locking and external validation.
    development = (0.035, 0.145, 0.33, 0.098)
    locked = (0.414, 0.153, 0.172, 0.082)
    external = (0.635, 0.145, 0.33, 0.098)
    add_box(ax, *development, face="#EEF0F4", edge="#2B2D42", linewidth=1.0)
    add_box(ax, *locked, face=MODEL_FILL, edge=MODEL_EDGE, linewidth=1.0)
    add_box(ax, *external, face="#F2F5F7", edge="#4F758A", linewidth=1.0)

    ax.text(development[0] + development[2] / 2, 0.218, "ARMD–MGB development",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=TEXT, transform=ax.transAxes)
    ax.text(development[0] + development[2] / 2, 0.181,
            "Patient-grouped nested CV · OOF predictions\nDrug-specific threshold: sensitivity ≥0.90",
            ha="center", va="center", fontsize=5.55, color=TEXT, linespacing=1.25, transform=ax.transAxes)

    ax.text(locked[0] + locked[2] / 2, locked[1] + locked[3] * 0.62, "LOCK",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=MODEL_EDGE, transform=ax.transAxes)
    ax.text(locked[0] + locked[2] / 2, locked[1] + locked[3] * 0.29,
            "Full E model\n+ thresholds", ha="center", va="center", fontsize=5.45,
            color=TEXT, linespacing=1.15, transform=ax.transAxes)

    ax.text(external[0] + external[2] / 2, 0.218, "Two external validations",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=TEXT, transform=ax.transAxes)
    ax.text(external[0] + external[2] / 2, 0.181,
            "MIMIC-IV + local hospital\nNo refitting, selection, recalibration or threshold tuning",
            ha="center", va="center", fontsize=5.35, color=TEXT, linespacing=1.25, transform=ax.transAxes)

    add_arrow(ax, (development[0] + development[2] + 0.003, 0.194), (locked[0] - 0.003, 0.194),
              color=MODEL_EDGE, linewidth=1.0)
    add_arrow(ax, (locked[0] + locked[2] + 0.003, 0.194), (external[0] - 0.003, 0.194),
              color=MODEL_EDGE, linewidth=1.0)

    # Reporting endpoint and caveat.
    add_arrow(ax, (external[0] + external[2] / 2, 0.143), (external[0] + external[2] / 2, 0.112),
              color=LINE)
    add_box(ax, 0.16, 0.036, 0.68, 0.071, face=NOTE_FILL, edge="#9AA1A6", linewidth=0.8)
    ax.text(0.50, 0.082, "REPORT", ha="center", va="center", fontsize=6.1,
            fontweight="bold", color=MUTED, transform=ax.transAxes)
    ax.text(0.50, 0.058,
            "Drug-specific discrimination · classification at frozen thresholds · calibration · exact linear contributions",
            ha="center", va="center", fontsize=5.55, color=TEXT, transform=ax.transAxes)

    fig.savefig(FIGURE_STEM.with_suffix(".svg"), bbox_inches=None)
    fig.savefig(FIGURE_STEM.with_suffix(".pdf"), bbox_inches=None)
    fig.savefig(FIGURE_STEM.with_suffix(".png"), dpi=600, bbox_inches=None)
    fig.savefig(
        FIGURE_STEM.with_suffix(".tiff"),
        dpi=600,
        bbox_inches=None,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def write_caption(data: pd.DataFrame) -> None:
    by_source = data.set_index("source_database")
    caption = f"""# Figure legend

## Figure 5 | Cohort assembly and locked external-validation workflow

Respiratory *Pseudomonas aeruginosa* culture events with at least one valid target-drug antimicrobial-susceptibility testing (AST) result were identified in ARMD–MGB, MIMIC-IV and the local-hospital Core-2 source tables. These source tables contained {int(by_source.loc['armd_mgb', 'eligible_culture_events']):,}, {int(by_source.loc['mimiciv', 'eligible_culture_events']):,} and {int(by_source.loc['local_hospital', 'eligible_culture_events']):,} eligible culture events from {int(by_source.loc['armd_mgb', 'eligible_patients']):,}, {int(by_source.loc['mimiciv', 'eligible_patients']):,} and {int(by_source.loc['local_hospital', 'eligible_patients']):,} patients, respectively. Retaining the first eligible culture within each patient-specific 14-day window yielded {int(by_source.loc['armd_mgb', 'index_events_14d']):,}, {int(by_source.loc['mimiciv', 'index_events_14d']):,} and {int(by_source.loc['local_hospital', 'index_events_14d']):,} index events. Six prespecified drug outcomes—ciprofloxacin (CIP), meropenem (MEM), ceftazidime (CAZ), piperacillin/tazobactam (TZP), cefepime (FEP) and tobramycin (TOB)—were encoded as resistant (R) versus susceptible or intermediate (S+I). One index event could therefore contribute multiple event–drug rows; the final matrices contained {int(by_source.loc['armd_mgb', 'primary_six_event_drug_rows']):,}, {int(by_source.loc['mimiciv', 'primary_six_event_drug_rows']):,} and {int(by_source.loc['local_hospital', 'primary_six_event_drug_rows']):,} rows, respectively ({int(data['primary_six_event_drug_rows'].sum()):,} total). Five nested pre-index predictor sets were evaluated without vital signs. ARMD–MGB was used for patient-grouped nested cross-validation and out-of-fold prediction. The complete E model and drug-specific thresholds selected to achieve sensitivity ≥0.90 in ARMD–MGB were then locked and applied to MIMIC-IV and the local-hospital cohort without refitting, feature selection, recalibration or threshold selection. Repeated index events from the same patient were permitted when separated by the prespecified window. Counts before construction of the frozen eligible-event tables cannot be reconstructed from the current analytic files and are therefore not shown.
"""
    (OUTPUT_DIR / "figure_5_study_flowchart_caption.md").write_text(caption, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = assemble_source_data()
    data.to_csv(OUTPUT_DIR / "figure_5_study_flowchart_source_data.csv", index=False)
    render_flowchart(data)
    write_caption(data)

    audit = {
        "figure_contract": {
            "backend": "Python",
            "archetype": "schematic-led composite",
            "core_conclusion": "A harmonized six-drug Core-2 pipeline uses ARMD–MGB for development and keeps MIMIC-IV and the local-hospital cohort for locked external validation.",
            "final_size_mm": [183, 178],
            "outcome": "R vs S+I",
            "index_definition": "first eligible event within each patient-specific 14-day window",
            "threshold_rule": "drug-specific ARMD-MGB nested OOF sensitivity >=0.90; frozen externally",
            "upstream_exclusion_counts": "not recoverable from frozen eligible-event tables and intentionally omitted",
        },
        "inputs": {
            str(path.relative_to(ROOT)): {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in [*EVENT_FILES.values(), *MATRIX_FILES.values()]
        },
        "source_counts": data.to_dict(orient="records"),
    }
    output_paths = [
        FIGURE_STEM.with_suffix(extension)
        for extension in [".svg", ".pdf", ".png", ".tiff"]
    ] + [
        OUTPUT_DIR / "figure_5_study_flowchart_source_data.csv",
        OUTPUT_DIR / "figure_5_study_flowchart_caption.md",
    ]
    audit["outputs"] = {
        path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
        for path in output_paths
    }
    (OUTPUT_DIR / "figure_5_study_flowchart_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
