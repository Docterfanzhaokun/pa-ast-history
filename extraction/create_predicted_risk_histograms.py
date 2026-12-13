#!/usr/bin/env python3
"""Reproduce Supplementary Figure S4 from aggregate bins or archived Model E predictions."""

from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator


DRUGS = (
    ("ciprofloxacin", "CIP", "Ciprofloxacin"),
    ("meropenem", "MEM", "Meropenem"),
    ("ceftazidime", "CAZ", "Ceftazidime"),
    ("piperacillin_tazobactam", "TZP", "Piperacillin/tazobactam"),
    ("cefepime", "FEP", "Cefepime"),
    ("tobramycin", "TOB", "Tobramycin"),
)
COHORTS = (
    ("armd_mgb", "armd_mgb_oof", "ARMD–MGB", "Development · nested OOF", "#2B2D42"),
    ("mimiciv", "mimiciv_external", "MIMIC-IV", "External validation A", "#4C78A8"),
    ("local_hospital", "local_hospital_external", "Local hospital", "External validation B", "#B44E52"),
)
BIN_WIDTH = 5
N_BINS = 100 // BIN_WIDTH
INTERIOR_EDGES = tuple(percent / 100 for percent in range(BIN_WIDTH, 100, BIN_WIDTH))
PROBABILITY_COLUMN = "pred__E_full_core2"
FIELDS = (
    "target_drug", "drug_abbreviation", "source_database", "prediction_cohort",
    "bin_lower_pct", "bin_upper_pct", "bin_right_inclusive", "events_in_bin",
    "evaluable_events", "percent_of_evaluable_events",
)
EXPECTED_GROUPS = {(drug, source) for drug, _, _ in DRUGS for source, *_ in COHORTS}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def aggregate_predictions(modeling: Path, figure6_summary: Path) -> list[dict]:
    reference = {
        (row["target_drug"], row["source_database"]): row
        for row in read_rows(figure6_summary)
    }
    if set(reference) != EXPECTED_GROUPS:
        raise ValueError("Figure 6 summary must contain all 18 drug–cohort combinations.")
    bins = []
    for drug, abbreviation, _ in DRUGS:
        folder = (
            modeling / "meropenem_ablation_v1" if drug == "meropenem"
            else modeling / "multidrug_ablation_v1" / "drugs" / drug
        )
        for source, cohort, *_ in COHORTS:
            rows = read_rows(folder / "predictions" / "all_events" / f"{cohort}.csv")
            probabilities = [float(row[PROBABILITY_COLUMN]) for row in rows]
            outcomes = [int(row["outcome_r"]) for row in rows]
            expected = reference[drug, source]
            n = len(rows)
            if not n or any(not 0 <= p <= 1 for p in probabilities) or set(outcomes) - {0, 1}:
                raise ValueError(f"Invalid Model E predictions or outcomes for {drug}, {source}.")
            brier = math.fsum((p - y) ** 2 for p, y in zip(probabilities, outcomes)) / n
            mean_risk = math.fsum(probabilities) / n
            if (
                n != int(expected["n_events"])
                or sum(outcomes) != int(expected["n_resistant"])
                or abs(mean_risk - float(expected["mean_predicted_probability"])) > 1e-9
                or abs(brier - float(expected["brier_score"])) > 1e-9
            ):
                raise ValueError(f"Archived predictions do not match Figure 6 for {drug}, {source}.")

            counts = [0] * N_BINS
            for probability in probabilities:
                index = bisect_right(INTERIOR_EDGES, probability)
                counts[index] += 1
            for index, count in enumerate(counts):
                bins.append({
                    "target_drug": drug,
                    "drug_abbreviation": abbreviation,
                    "source_database": source,
                    "prediction_cohort": cohort,
                    "bin_lower_pct": index * BIN_WIDTH,
                    "bin_upper_pct": (index + 1) * BIN_WIDTH,
                    "bin_right_inclusive": int(index == N_BINS - 1),
                    "events_in_bin": count,
                    "evaluable_events": n,
                    "percent_of_evaluable_events": f"{100 * count / n:.10f}",
                })
    return bins


def validate_bins(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["target_drug"], row["source_database"]), []).append(row)
    if set(groups) != EXPECTED_GROUPS:
        raise ValueError("Source data must contain all 18 drug–cohort combinations.")
    for key, group in groups.items():
        group.sort(key=lambda row: int(row["bin_lower_pct"]))
        total = int(group[0]["evaluable_events"])
        counts = [int(row["events_in_bin"]) for row in group]
        if len(group) != N_BINS or total <= 0 or min(counts) < 0 or sum(counts) != total:
            raise ValueError(f"Invalid bin counts for {key}.")
        for index, (row, count) in enumerate(zip(group, counts)):
            if (
                int(row["bin_lower_pct"]) != index * BIN_WIDTH
                or int(row["bin_upper_pct"]) != (index + 1) * BIN_WIDTH
                or int(row["bin_right_inclusive"]) != int(index == N_BINS - 1)
                or int(row["evaluable_events"]) != total
                or abs(float(row["percent_of_evaluable_events"]) - 100 * count / total) > 1e-8
            ):
                raise ValueError(f"Invalid bin definition or percentage for {key}, bin {index + 1}.")
    return groups


def plot(groups: dict[tuple[str, str], list[dict]], output_dir: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "axes.labelcolor": "#202326",
        "text.color": "#202326",
    })
    fig, axes = plt.subplots(6, 3, figsize=(6.7, 8.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.125, right=0.972, top=0.900, bottom=0.075, wspace=0.18, hspace=0.46)
    highest = max(float(row["percent_of_evaluable_events"]) for group in groups.values() for row in group)
    tick_step = 20 if highest > 45 else 10
    y_top = min(100, math.ceil(highest / tick_step) * tick_step)
    y_limit = min(108, max(y_top, highest + 0.15 * y_top))
    for col, (_, _, label, role, color) in enumerate(COHORTS):
        center = axes[0, col].get_position().x0 + axes[0, col].get_position().width / 2
        fig.text(center, 0.969, label, ha="center", va="center", color=color, size=11, weight="bold")
        fig.text(center, 0.949, role, ha="center", va="center", color="#53606A", size=7.4)
    for line, (drug, abbreviation, label) in enumerate(DRUGS):
        drug_title = axes[line, 0].get_position()
        fig.text(drug_title.x0, drug_title.y1 + 0.010, f"{label} ({abbreviation})", va="bottom",
                 ha="left", size=8.4, weight="bold")
        for col, (source, _, _, _, color) in enumerate(COHORTS):
            ax = axes[line, col]
            group = groups[drug, source]
            ax.bar(
                [int(row["bin_lower_pct"]) for row in group],
                [float(row["percent_of_evaluable_events"]) for row in group],
                width=BIN_WIDTH, align="edge", color=color, edgecolor="white", linewidth=0.35,
            )
            ax.text(
                0.98, 0.95, f"n = {int(group[0]['evaluable_events']):,}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.2, color="#45515B",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
            )
            ax.set_xlim(0, 100)
            ax.set_ylim(0, y_limit)
            ax.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
            ax.yaxis.set_major_locator(FixedLocator(range(0, y_top + 1, tick_step)))
            ax.grid(axis="y", color="#DFE4E7", linewidth=0.48)
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", length=2, width=0.55, pad=2, labelsize=7.1,
                           left=(col == 0), bottom=(line == len(DRUGS) - 1))
    fig.text(0.039, 0.48, "Evaluable events per bin (%)", rotation=90, ha="center", va="center", size=9)
    fig.text(0.553, 0.025, "Predicted probability of resistance (%)", ha="center", size=9)
    stem = output_dir / "Supplementary_Figure_S4_predicted_risk_histograms"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=240)
    fig.savefig(stem.with_suffix(".tiff"), dpi=1000, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source-data", type=Path, help="Aggregate S4 CSV for regenerating the figure.")
    inputs.add_argument("--predictions-root", type=Path, help="Restricted extraction/modeling directory.")
    parser.add_argument("--figure6-summary", type=Path, help="Figure_6_source_data_2.csv for prediction checks.")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.predictions_root and not args.figure6_summary:
        parser.error("--figure6-summary is required with --predictions-root")
    rows = (
        read_rows(args.source_data) if args.source_data
        else aggregate_predictions(args.predictions_root, args.figure6_summary)
    )
    groups = validate_bins(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.predictions_root:
        with (args.output_dir / "Supplementary_Figure_S4_source_data.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    plot(groups, args.output_dir)
    n_events = sum(int(group[0]["evaluable_events"]) for group in groups.values())
    print(f"Validated {len(groups)} panels, {len(rows)} bins and {n_events:,} evaluable event–drug predictions.")


if __name__ == "__main__":
    main()
