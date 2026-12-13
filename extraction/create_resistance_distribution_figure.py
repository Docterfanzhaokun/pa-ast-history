#!/usr/bin/env python3
"""Build the three-cohort antimicrobial resistance distribution figure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


# Editable text in vector exports is mandatory for the publication figure.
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
QA_REFERENCE = ROOT / "extraction" / "qa" / "core2_common_v1" / "drug_class_balance.csv"
OUTPUT_DIR = ROOT / "output" / "results" / "resistance_distribution_v1"

COHORTS = [
    {
        "source_database": "armd_mgb",
        "cohort": "ARMD–MGB",
        "role": "Development cohort",
        "file": MATRIX_DIR / "matrix_armd_mgb_index_14d.csv",
    },
    {
        "source_database": "mimiciv",
        "cohort": "MIMIC-IV",
        "role": "External validation cohort A",
        "file": MATRIX_DIR / "matrix_mimiciv_index_14d.csv",
    },
    {
        "source_database": "local_hospital",
        "cohort": "Local hospital",
        "role": "External validation cohort B",
        "file": MATRIX_DIR / "matrix_local_hospital_index_14d.csv",
    },
]

DRUG_META = {
    "amikacin": ("AMK", "Amikacin"),
    "cefepime": ("FEP", "Cefepime"),
    "ceftazidime": ("CAZ", "Ceftazidime"),
    "ciprofloxacin": ("CIP", "Ciprofloxacin"),
    "imipenem": ("IPM", "Imipenem"),
    "meropenem": ("MEM", "Meropenem"),
    "piperacillin_tazobactam": ("TZP", "Piperacillin/tazobactam"),
    "tobramycin": ("TOB", "Tobramycin"),
}

# Frozen primary six-drug scope used by the multidrug modeling program.
MAIN_DRUGS = [
    "ciprofloxacin",
    "meropenem",
    "ceftazidime",
    "piperacillin_tazobactam",
    "cefepime",
    "tobramycin",
]

RESISTANT_COLOR = "#B44E52"
NONRESISTANT_COLOR = "#D7E4E8"
TEXT_DARK = "#202326"
TEXT_MUTED = "#646B70"
GUIDE_COLOR = "#E7EAEC"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_and_validate() -> tuple[pd.DataFrame, dict]:
    usecols = [
        "source_database",
        "cohort_role",
        "analysis_event_id",
        "target_drug",
        "target_ast_worst_observed",
        "outcome_r",
        "patient_id",
        "index_definition",
        "model_row_id",
    ]
    summary_rows: list[dict] = []
    audit: dict = {"inputs": {}, "cohorts": {}}

    for cohort_meta in COHORTS:
        path = cohort_meta["file"]
        data = pd.read_csv(path, usecols=usecols)
        source = cohort_meta["source_database"]

        assert set(data["source_database"].unique()) == {source}
        assert set(data["index_definition"].astype(str).unique()) == {"14d"}
        assert data["model_row_id"].is_unique
        assert not data.duplicated(["analysis_event_id", "target_drug"]).any()
        assert data["outcome_r"].notna().all()
        assert set(data["outcome_r"].astype(int).unique()).issubset({0, 1})
        assert set(data["target_ast_worst_observed"].unique()).issubset({"S", "I", "R"})
        outcome_expected = data["target_ast_worst_observed"].eq("R").astype(int)
        assert np.array_equal(data["outcome_r"].astype(int).to_numpy(), outcome_expected.to_numpy())

        total_index_events = int(data["analysis_event_id"].nunique())
        for drug, group in data.groupby("target_drug", sort=True):
            assert drug in DRUG_META
            n_valid = int(len(group))
            n_resistant = int(group["outcome_r"].sum())
            n_nonresistant = n_valid - n_resistant
            abbreviation, drug_label = DRUG_META[drug]
            included = drug in MAIN_DRUGS
            if included:
                exclusion_reason = ""
            elif drug == "amikacin":
                exclusion_reason = "Outside frozen six-drug primary scope; MIMIC-IV valid AST n=265"
            elif drug == "imipenem":
                exclusion_reason = "Outside frozen six-drug primary scope; MIMIC-IV valid AST n=34"
            else:
                exclusion_reason = "Outside frozen six-drug primary scope"

            summary_rows.append(
                {
                    "source_database": source,
                    "cohort": cohort_meta["cohort"],
                    "cohort_role": cohort_meta["role"],
                    "total_index_events": total_index_events,
                    "target_drug": drug,
                    "drug_abbreviation": abbreviation,
                    "drug_label": drug_label,
                    "included_in_main_figure": included,
                    "exclusion_reason": exclusion_reason,
                    "n_valid_ast": n_valid,
                    "n_patients": int(group["patient_id"].nunique()),
                    "n_resistant_r": n_resistant,
                    "n_nonresistant_si": n_nonresistant,
                    "pct_resistant_r": 100.0 * n_resistant / n_valid,
                    "pct_nonresistant_si": 100.0 * n_nonresistant / n_valid,
                    "ast_coverage_pct_of_index_events": 100.0 * n_valid / total_index_events,
                    "outcome_definition": "R vs S+I",
                    "index_definition": "14-day index respiratory P. aeruginosa culture",
                }
            )

        audit["inputs"][source] = {
            "sha256": sha256(path),
            "rows": int(len(data)),
            "unique_index_events": total_index_events,
            "duplicate_event_drug_rows": int(data.duplicated(["analysis_event_id", "target_drug"]).sum()),
            "duplicate_model_row_ids": int(data["model_row_id"].duplicated().sum()),
        }

    summary = pd.DataFrame(summary_rows)
    reference = pd.read_csv(QA_REFERENCE)
    merged = summary.merge(
        reference,
        on=["source_database", "target_drug"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    assert (merged["_merge"] == "both").all()
    checks = {
        "valid_event_drug_rows": bool((merged["n_valid_ast"] == merged["valid_event_drug_rows"]).all()),
        "patients": bool((merged["n_patients"] == merged["patients"]).all()),
        "R_events": bool((merged["n_resistant_r"] == merged["R_events"]).all()),
        "non_R_events": bool((merged["n_nonresistant_si"] == merged["non_R_events"]).all()),
        "R_rate": bool(np.allclose(merged["pct_resistant_r"] / 100.0, merged["R_rate"], rtol=0, atol=1e-12)),
    }
    assert all(checks.values())
    audit["reference_reconciliation"] = checks
    audit["reference_sha256"] = sha256(QA_REFERENCE)

    order_map = {drug: i + 1 for i, drug in enumerate(MAIN_DRUGS)}
    cohort_order = {cohort["source_database"]: i + 1 for i, cohort in enumerate(COHORTS)}
    summary["cohort_order"] = summary["source_database"].map(cohort_order)
    summary["display_order"] = summary["target_drug"].map(order_map)
    summary = summary.sort_values(
        ["cohort_order", "included_in_main_figure", "display_order", "target_drug"],
        ascending=[True, False, True, True],
    ).reset_index(drop=True)
    return summary, audit


def add_segment_labels(ax, y: float, row: pd.Series) -> None:
    resistant_pct = float(row["pct_resistant_r"])
    nonresistant_pct = float(row["pct_nonresistant_si"])
    resistant_label = f'{int(row["n_resistant_r"]):,}\n{resistant_pct:.1f}%'
    nonresistant_label = f'{int(row["n_nonresistant_si"]):,}\n{nonresistant_pct:.1f}%'

    ax.text(
        resistant_pct / 2,
        y,
        resistant_label,
        ha="center",
        va="center",
        color="white",
        fontsize=5.7,
        fontweight="bold",
        linespacing=0.92,
    )
    ax.text(
        resistant_pct + nonresistant_pct / 2,
        y,
        nonresistant_label,
        ha="center",
        va="center",
        color=TEXT_DARK,
        fontsize=5.7,
        linespacing=0.92,
    )


def make_figure(summary: pd.DataFrame, output_stem: Path) -> None:
    width_in = 183 / 25.4
    height_in = 168 / 25.4
    fig, axes = plt.subplots(3, 1, figsize=(width_in, height_in), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.965, top=0.855, bottom=0.105, hspace=0.30)

    y = np.arange(len(MAIN_DRUGS))
    drug_abbreviations = [DRUG_META[drug][0] for drug in MAIN_DRUGS]

    for panel_idx, (ax, cohort_meta) in enumerate(zip(axes, COHORTS)):
        source = cohort_meta["source_database"]
        panel = (
            summary.loc[
                (summary["source_database"] == source) & summary["included_in_main_figure"]
            ]
            .set_index("target_drug")
            .loc[MAIN_DRUGS]
            .reset_index()
        )
        r_pct = panel["pct_resistant_r"].to_numpy()
        nr_pct = panel["pct_nonresistant_si"].to_numpy()

        for guide in (25, 50, 75):
            ax.axvline(guide, color=GUIDE_COLOR, lw=0.55, zorder=0)
        ax.barh(y, r_pct, height=0.66, color=RESISTANT_COLOR, edgecolor="none", zorder=2)
        ax.barh(y, nr_pct, left=r_pct, height=0.66, color=NONRESISTANT_COLOR,
                edgecolor="none", zorder=1)

        for yi, (_, row) in zip(y, panel.iterrows()):
            add_segment_labels(ax, yi, row)

        ax.set_yticks(y)
        ax.set_yticklabels(drug_abbreviations, fontsize=7.2, fontweight="bold")
        ax.tick_params(axis="y", length=0, pad=7)
        ax.set_xlim(0, 100)
        ax.set_ylim(len(MAIN_DRUGS) - 0.45, -0.55)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.tick_params(axis="x", bottom=False, top=False, labelbottom=False, labeltop=False)

        n_events = int(panel["total_index_events"].iloc[0])
        ax.text(
            -0.085,
            1.075,
            chr(ord("a") + panel_idx),
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            ha="left",
            va="bottom",
            color=TEXT_DARK,
        )
        ax.text(
            0,
            1.075,
            f'{cohort_meta["cohort"]}  |  {cohort_meta["role"]}',
            transform=ax.transAxes,
            fontsize=7.4,
            fontweight="bold",
            ha="left",
            va="bottom",
            color=TEXT_DARK,
        )
        ax.text(
            1,
            1.075,
            f'{n_events:,} index cultures',
            transform=ax.transAxes,
            fontsize=6.5,
            ha="right",
            va="bottom",
            color=TEXT_MUTED,
        )

    scale_ax = fig.add_axes([0.115, 0.895, 0.850, 0.001], facecolor="none")
    scale_ax.set_xlim(0, 100)
    scale_ax.set_ylim(0, 1)
    scale_ax.spines["left"].set_visible(False)
    scale_ax.spines["right"].set_visible(False)
    scale_ax.spines["bottom"].set_visible(False)
    scale_ax.spines["top"].set_visible(True)
    scale_ax.spines["top"].set_linewidth(0.65)
    scale_ax.xaxis.set_ticks_position("top")
    scale_ax.set_xticks([0, 25, 50, 75, 100])
    scale_ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=6.4)
    scale_ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False,
                         length=3, width=0.65, pad=3)
    scale_ax.set_yticks([])
    scale_ax.set_xlabel("Proportion of valid antimicrobial susceptibility results", fontsize=7)
    scale_ax.xaxis.set_label_position("top")
    scale_ax.xaxis.labelpad = 7

    legend_handles = [
        Patch(facecolor=RESISTANT_COLOR, edgecolor="none", label="Resistant (R)"),
        Patch(facecolor=NONRESISTANT_COLOR, edgecolor="none", label="Non-resistant (S/I)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.982),
        ncol=2,
        fontsize=6.8,
        handlelength=2.0,
        handleheight=0.9,
        columnspacing=2.4,
    )

    fig.text(
        0.115,
        0.038,
        "Values inside segments are n and %. For each drug, the denominator is the number of 14-day index "
        "respiratory P. aeruginosa culture events with a valid S/I/R result; I is grouped with S in the primary "
        "R versus S+I definition.",
        ha="left",
        va="bottom",
        fontsize=5.7,
        color=TEXT_MUTED,
        linespacing=1.18,
        wrap=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches=None)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches=None)
    fig.savefig(output_stem.with_suffix(".png"), dpi=600, bbox_inches=None)
    fig.savefig(
        output_stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches=None,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source_data, audit = load_and_validate()
    source_csv = OUTPUT_DIR / "figure_1_resistance_distribution_source_data.csv"
    source_data.to_csv(source_csv, index=False, float_format="%.6f")

    output_stem = OUTPUT_DIR / "figure_1_resistance_distribution"
    make_figure(source_data, output_stem)

    audit["figure_contract"] = {
        "core_conclusion": "Resistance composition differs across the development and two external validation cohorts.",
        "archetype": "quantitative grid",
        "backend": "Python/matplotlib",
        "final_size_mm": [183, 168],
        "panel_map": {
            "a": "ARMD-MGB development cohort",
            "b": "MIMIC-IV external validation cohort A",
            "c": "Local hospital external validation cohort B",
        },
        "outcome_definition": "R vs S+I",
        "denominator": "Valid S/I/R result for the drug at a 14-day index respiratory P. aeruginosa culture event",
        "primary_drugs": MAIN_DRUGS,
    }
    audit["outputs"] = {
        path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
        for path in [
            source_csv,
            output_stem.with_suffix(".svg"),
            output_stem.with_suffix(".pdf"),
            output_stem.with_suffix(".png"),
            output_stem.with_suffix(".tiff"),
        ]
    }
    with (OUTPUT_DIR / "figure_1_resistance_distribution_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
