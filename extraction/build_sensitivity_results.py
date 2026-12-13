#!/usr/bin/env python3
"""Compile six-drug sensitivity results and create Nature-style supplements."""

from __future__ import annotations

import hashlib
import json
import os
import string
from pathlib import Path

os.umask(0o077)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "results" / "sensitivity_analysis_v1"
ABLATION_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
MER_SENS_DIR = ROOT / "extraction" / "modeling" / "meropenem_sensitivity_v1"
EXT_DIR = ROOT / "extraction" / "modeling" / "multidrug_sensitivity_extension_v1"
TEMP_DIR = ROOT / "extraction" / "modeling" / "local_temporal_calibration_v1"
MATRIX_14D = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
MATRIX_30D = ROOT / "extraction" / "model_matrix" / "core2_common_30d_v1"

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
DRUG_LONG = {
    "meropenem": "Meropenem",
    "cefepime": "Cefepime",
    "ceftazidime": "Ceftazidime",
    "piperacillin_tazobactam": "Piperacillin/tazobactam",
    "ciprofloxacin": "Ciprofloxacin",
    "tobramycin": "Tobramycin",
}
COHORTS = ["armd_mgb_oof", "mimiciv_external", "local_hospital_external"]
COHORT_LABELS = {
    "armd_mgb_oof": "ARMD-MGB (OOF)",
    "mimiciv_external": "MIMIC-IV (external)",
    "local_hospital_external": "Local hospital (external)",
}
COHORT_SOURCE = {
    "armd_mgb_oof": "armd_mgb",
    "mimiciv_external": "mimiciv",
    "local_hospital_external": "local_hospital",
}
SCENARIOS = [
    "primary_14d",
    "first_event_only_14d",
    "index_30d",
    "nonsusceptible_14d",
    "rs_only_14d",
]
SENSITIVITY_SCENARIOS = [
    "first_event_only_14d",
    "index_30d",
    "nonsusceptible_14d",
    "rs_only_14d",
]
SCENARIO_LABELS = {
    "primary_14d": "Primary: all events, 14-d index",
    "first_event_only_14d": "First event only, 14-d index",
    "index_30d": "All events, 30-d index",
    "nonsusceptible_14d": "R+I vs S, 14-d index",
    "rs_only_14d": "R vs S; I excluded, 14-d index",
}
SCENARIO_SHORT = {
    "first_event_only_14d": "First event",
    "index_30d": "30-d index",
    "nonsusceptible_14d": "R+I vs S",
    "rs_only_14d": "I excluded",
}
SCENARIO_COLORS = {
    "first_event_only_14d": "#0072B2",
    "index_30d": "#E69F00",
    "nonsusceptible_14d": "#009E73",
    "rs_only_14d": "#8E5AA9",
}
SCENARIO_MARKERS = {
    "first_event_only_14d": "o",
    "index_30d": "s",
    "nonsusceptible_14d": "^",
    "rs_only_14d": "D",
}


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    OUT_DIR.chmod(0o700)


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


def set_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.0,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.8,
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


def metric_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    performance = pd.read_csv(ABLATION_DIR / "six_drug_ablation_performance.csv")
    intervals = pd.read_csv(ABLATION_DIR / "six_drug_patient_cluster_bootstrap_intervals.csv")
    primary_metrics = performance.loc[
        performance["model"].eq("E_full_core2")
        & performance["population"].isin(["all_events", "first_event"])
    ].copy()
    primary_metrics["scenario"] = primary_metrics["population"].map(
        {"all_events": "primary_14d", "first_event": "first_event_only_14d"}
    )
    primary_metrics["outcome_definition"] = "R vs S+I"
    primary_metrics["index_window"] = "14d"
    metric_columns = [
        "target_drug", "scenario", "outcome_definition", "index_window",
        "cohort", "model", "rows", "patients", "resistant", "prevalence",
        "roc_auc", "pr_auc", "brier_score", "calibration_intercept",
        "calibration_slope",
    ]
    primary_metrics = primary_metrics[metric_columns]

    primary_intervals = intervals.loc[
        intervals["model"].eq("E_full_core2")
        & intervals["population"].isin(["all_events", "first_event"])
        & intervals["metric"].isin(["roc_auc", "pr_auc", "brier_score"])
    ].copy()
    primary_intervals["scenario"] = primary_intervals["population"].map(
        {"all_events": "primary_14d", "first_event": "first_event_only_14d"}
    )
    interval_columns = [
        "target_drug", "scenario", "cohort", "model", "metric", "estimate",
        "ci_lower", "ci_upper", "valid_replicates", "resampling_unit",
    ]
    primary_intervals = primary_intervals[interval_columns]

    extension_metrics = pd.concat(
        [pd.read_csv(EXT_DIR / f"metrics_{drug}.csv") for drug in DRUGS if drug != "meropenem"],
        ignore_index=True,
    )[metric_columns]
    extension_intervals = pd.concat(
        [pd.read_csv(EXT_DIR / f"intervals_{drug}.csv") for drug in DRUGS if drug != "meropenem"],
        ignore_index=True,
    )[interval_columns]

    mer_metrics = pd.read_csv(MER_SENS_DIR / "scenario_performance.csv")
    mer_metrics = mer_metrics.loc[
        mer_metrics["model"].eq("core2_logistic")
        & mer_metrics["scenario"].isin(["nonsusceptible_14d", "rs_only_14d", "index_30d"])
    ].copy()
    mer_metrics.insert(0, "target_drug", "meropenem")
    mer_metrics["model"] = "E_full_core2"
    mer_metrics = mer_metrics[metric_columns]

    mer_intervals = pd.read_csv(MER_SENS_DIR / "scenario_core2_patient_bootstrap_intervals.csv")
    mer_intervals = mer_intervals.loc[
        mer_intervals["scenario"].isin(["nonsusceptible_14d", "rs_only_14d", "index_30d"])
    ].copy()
    mer_intervals.insert(0, "target_drug", "meropenem")
    mer_intervals["model"] = "E_full_core2"
    mer_intervals = mer_intervals[interval_columns]

    all_metrics = pd.concat([primary_metrics, extension_metrics, mer_metrics], ignore_index=True)
    all_intervals = pd.concat(
        [primary_intervals, extension_intervals, mer_intervals], ignore_index=True
    )
    return all_metrics, all_intervals


def matrix_i_counts() -> pd.DataFrame:
    rows: list[dict] = []
    for matrix_dir, window, scenarios in [
        (MATRIX_14D, "14d", ["primary_14d", "first_event_only_14d", "nonsusceptible_14d", "rs_only_14d"]),
        (MATRIX_30D, "30d", ["index_30d"]),
    ]:
        for cohort in COHORTS:
            source = COHORT_SOURCE[cohort]
            path = matrix_dir / f"matrix_{source}_index_{window}.csv"
            frame = pd.read_csv(
                path,
                usecols=[
                    "target_drug", "patient_id", "event_sequence_all",
                    "outcome_r", "outcome_nonsusceptible", "outcome_rs_complete",
                ],
                low_memory=False,
            )
            for drug in DRUGS:
                base = frame.loc[frame["target_drug"].eq(drug)].copy()
                for scenario in scenarios:
                    selected = base
                    if scenario == "first_event_only_14d":
                        selected = selected.loc[
                            pd.to_numeric(selected["event_sequence_all"], errors="coerce").eq(1)
                        ]
                    i_count = int(selected["outcome_rs_complete"].isna().sum())
                    rows.append(
                        {
                            "target_drug": drug,
                            "scenario": scenario,
                            "cohort": cohort,
                            "intermediate_rows": i_count,
                        }
                    )
    return pd.DataFrame(rows)


def compile_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics, intervals = metric_inputs()
    interval_wide = intervals.pivot(
        index=["target_drug", "scenario", "cohort"],
        columns="metric",
        values=["ci_lower", "ci_upper", "valid_replicates"],
    )
    interval_wide.columns = [f"{metric}_{quantity}" for quantity, metric in interval_wide.columns]
    interval_wide = interval_wide.reset_index()
    compiled = metrics.merge(
        interval_wide,
        on=["target_drug", "scenario", "cohort"],
        how="left",
        validate="one_to_one",
    ).merge(
        matrix_i_counts(),
        on=["target_drug", "scenario", "cohort"],
        how="left",
        validate="one_to_one",
    )
    compiled["drug_order"] = compiled["target_drug"].map({drug: i for i, drug in enumerate(DRUGS)})
    compiled["scenario_order"] = compiled["scenario"].map({scenario: i for i, scenario in enumerate(SCENARIOS)})
    compiled["cohort_order"] = compiled["cohort"].map({cohort: i for i, cohort in enumerate(COHORTS)})
    compiled = compiled.sort_values(["cohort_order", "drug_order", "scenario_order"]).reset_index(drop=True)
    compiled["drug_abbreviation"] = compiled["target_drug"].map(DRUG_LABELS)
    compiled["scenario_label"] = compiled["scenario"].map(SCENARIO_LABELS)
    primary = compiled.loc[
        compiled["scenario"].eq("primary_14d"),
        ["target_drug", "cohort", "roc_auc", "pr_auc", "brier_score"],
    ].rename(
        columns={
            "roc_auc": "primary_roc_auc",
            "pr_auc": "primary_pr_auc",
            "brier_score": "primary_brier_score",
        }
    )
    deltas = compiled.loc[compiled["scenario"].isin(SENSITIVITY_SCENARIOS)].merge(
        primary, on=["target_drug", "cohort"], validate="many_to_one"
    )
    for metric in ["roc_auc", "pr_auc", "brier_score"]:
        deltas[f"delta_{metric}"] = deltas[metric] - deltas[f"primary_{metric}"]
    return compiled, deltas


def format_estimate_ci(row: pd.Series, metric: str) -> str:
    return (
        f"{row[metric]:.3f} "
        f"({row[f'{metric}_ci_lower']:.3f}–{row[f'{metric}_ci_upper']:.3f})"
    )


def publication_table(compiled: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in compiled.itertuples(index=False):
        series = pd.Series(row._asdict())
        rows.append(
            {
                "Cohort": COHORT_LABELS[row.cohort],
                "Drug": row.drug_abbreviation,
                "Scenario": row.scenario_label,
                "Events / patients": f"{row.rows:,} / {row.patients:,}",
                "Positive, n (%)": f"{row.resistant:,} ({row.prevalence * 100:.1f})",
                "I, n": f"{int(row.intermediate_rows):,}",
                "ROC-AUC (95% CI)": format_estimate_ci(series, "roc_auc"),
                "AP (95% CI)": format_estimate_ci(series, "pr_auc"),
                "Brier (95% CI)": format_estimate_ci(series, "brier_score"),
                "Cal. int.": f"{row.calibration_intercept:.2f}",
                "Cal. slope": f"{row.calibration_slope:.2f}",
            }
        )
    return pd.DataFrame(rows)


def render_table_page(frame: pd.DataFrame, cohort: str, output_png: Path | None = None, pdf=None) -> None:
    columns = [
        "Drug", "Scenario", "Events / patients", "Positive, n (%)", "I, n",
        "ROC-AUC (95% CI)", "AP (95% CI)", "Brier (95% CI)", "Cal. int.", "Cal. slope",
    ]
    view = frame.loc[frame["Cohort"].eq(COHORT_LABELS[cohort]), columns]
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.text(
        0.0, 1.035, "Supplementary Table S1 | Six-drug sensitivity analyses",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=11.0, fontweight="bold",
    )
    ax.text(
        0.0, 1.005, COHORT_LABELS[cohort], transform=ax.transAxes,
        ha="left", va="bottom", fontsize=9.0, fontweight="bold", color="#333333",
    )
    table = ax.table(
        cellText=view.values,
        colLabels=columns,
        cellLoc="left",
        colLoc="left",
        bbox=[0.0, 0.085, 1.0, 0.90],
        colWidths=[0.055, 0.184, 0.082, 0.097, 0.042, 0.132, 0.125, 0.132, 0.073, 0.078],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6.25)
    for (row, column), cell in table.get_celld().items():
        cell.PAD = 0.04
        cell.set_edgecolor("#D4D4D4")
        cell.set_linewidth(0.35)
        cell.visible_edges = "B"
        if row == 0:
            cell.set_text_props(fontweight="bold", color="black")
            cell.set_facecolor("#ECEFF1")
            cell.visible_edges = "TB"
            cell.set_linewidth(0.7)
        else:
            drug_block = (row - 1) // len(SCENARIOS)
            cell.set_facecolor("#F7F8F9" if drug_block % 2 else "white")
            if column == 0 and (row - 1) % len(SCENARIOS) == 0:
                cell.set_text_props(fontweight="bold")
    note = (
        "Positive denotes the scenario-specific positive outcome. I is the number of intermediate AST rows in the "
        "underlying scenario subset; for ‘I excluded’, these rows were omitted before model fitting and evaluation. "
        "Intervals are 95% patient-cluster bootstrap intervals (500 valid replicates). ARMD-MGB values are nested OOF; "
        "MIMIC-IV and Local Hospital are locked external validations. AP, average precision; Cal., calibration."
    )
    ax.text(0.0, 0.055, note, transform=ax.transAxes, ha="left", va="top", fontsize=6.2, wrap=True)
    fig.subplots_adjust(left=0.025, right=0.985, top=0.92, bottom=0.04)
    if pdf is not None:
        pdf.savefig(fig, bbox_inches="tight")
    if output_png is not None:
        fig.savefig(output_png, dpi=400, bbox_inches="tight")
        output_png.chmod(0o600)
    plt.close(fig)


def render_table(table: pd.DataFrame) -> None:
    pdf_path = OUT_DIR / "supplementary_table_s1.pdf"
    with PdfPages(pdf_path) as pdf:
        for cohort in COHORTS:
            render_table_page(
                table,
                cohort,
                OUT_DIR / f"supplementary_table_s1_{cohort}.png",
                pdf,
            )
    pdf_path.chmod(0o600)


def panel_label(ax, label: str) -> None:
    ax.text(-0.18, 1.08, label, transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="top")


def save_figure(fig: plt.Figure, stem: str, dpi: int = 600) -> None:
    for suffix in ["pdf", "svg", "png"]:
        path = OUT_DIR / f"{stem}.{suffix}"
        kwargs = {"dpi": dpi} if suffix == "png" else {}
        fig.savefig(path, bbox_inches="tight", **kwargs)
        path.chmod(0o600)
    tiff_path = OUT_DIR / f"{stem}.tiff"
    fig.savefig(tiff_path, dpi=dpi, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    tiff_path.chmod(0o600)


def plot_sensitivity_deltas(deltas: pd.DataFrame) -> None:
    metric_specs = [
        ("delta_roc_auc", "Δ ROC-AUC"),
        ("delta_pr_auc", "Δ average precision"),
        ("delta_brier_score", "Δ Brier score\n(negative is better)"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(7.20, 6.55), sharey=True)
    y = np.arange(len(DRUGS))
    offsets = np.linspace(-0.21, 0.21, len(SENSITIVITY_SCENARIOS))
    limits = {}
    for metric, _ in metric_specs:
        maximum = float(np.nanmax(np.abs(deltas[metric])))
        limits[metric] = max(0.025, np.ceil(maximum * 20) / 20 + 0.01)
    for row_index, (metric, metric_label) in enumerate(metric_specs):
        for column_index, cohort in enumerate(COHORTS):
            ax = axes[row_index, column_index]
            ax.axvline(0, color="#5B5B5B", linewidth=0.7, linestyle="--", zorder=0)
            ax.grid(axis="x", color="#E4E4E4", linewidth=0.45, zorder=0)
            subset = deltas.loc[deltas["cohort"].eq(cohort)]
            for offset, scenario in zip(offsets, SENSITIVITY_SCENARIOS):
                values = (
                    subset.loc[subset["scenario"].eq(scenario)]
                    .set_index("target_drug")
                    .reindex(DRUGS)[metric]
                    .to_numpy(float)
                )
                ax.scatter(
                    values, y + offset, s=19, marker=SCENARIO_MARKERS[scenario],
                    facecolor=SCENARIO_COLORS[scenario], edgecolor="white", linewidth=0.35, zorder=3,
                )
            ax.set_xlim(-limits[metric], limits[metric])
            ax.set_ylim(len(DRUGS) - 0.5, -0.5)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
            if column_index == 0:
                ax.set_yticks(y, [DRUG_LABELS[drug] for drug in DRUGS])
                ax.set_ylabel(metric_label, labelpad=16)
            else:
                ax.tick_params(labelleft=False)
            if row_index == 0:
                ax.set_title(COHORT_LABELS[cohort], pad=7, fontweight="bold")
            if row_index == 2:
                ax.set_xlabel("Change from primary analysis")
            panel_label(ax, string.ascii_uppercase[row_index * 3 + column_index])
    handles = [
        Line2D(
            [0], [0], linestyle="none", marker=SCENARIO_MARKERS[scenario], markersize=5.0,
            markerfacecolor=SCENARIO_COLORS[scenario], markeredgecolor="white",
            label=SCENARIO_SHORT[scenario],
        )
        for scenario in SENSITIVITY_SCENARIOS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.54, -0.005))
    fig.subplots_adjust(left=0.13, right=0.99, top=0.94, bottom=0.095, wspace=0.24, hspace=0.40)
    save_figure(fig, "supplementary_figure_s1_sensitivity_deltas")
    plt.close(fig)


def wilson_interval(successes: np.ndarray, totals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = 1.959963984540054
    p = successes / totals
    denominator = 1 + z**2 / totals
    center = (p + z**2 / (2 * totals)) / denominator
    half = z * np.sqrt(p * (1 - p) / totals + z**2 / (4 * totals**2)) / denominator
    return center - half, center + half


def plot_temporal_recalibration() -> None:
    bins = pd.read_csv(TEMP_DIR / "calibration_bins_late.csv")
    bins = bins.loc[
        bins["population"].eq("all_events")
        & bins["model_family"].eq("E_full_core2")
        & bins["period"].eq("late_temporal_test")
        & bins["method"].isin(["raw_locked", "intercept_only"])
    ].copy()
    summary = pd.read_csv(TEMP_DIR / "primary_all_event_summary.csv")
    summary = summary.loc[
        summary["model_family"].eq("E_full_core2")
        & summary["period"].eq("late_temporal_test")
        & summary["method"].isin(["raw_locked", "intercept_only"])
    ].copy()
    decisions = pd.read_csv(TEMP_DIR / "primary_calibration_decisions.csv")
    temporal_drugs = [drug for drug in DRUGS if drug != "tobramycin"]
    fig, axes = plt.subplots(2, 3, figsize=(7.20, 4.95))
    raw_color = "#666666"
    recal_color = "#0072B2"
    for index, drug in enumerate(temporal_drugs):
        ax = axes.flat[index]
        ax.plot([0, 1], [0, 1], color="#B9B9B9", linestyle="--", linewidth=0.8, zorder=0)
        drug_bins = bins.loc[bins["target_drug"].eq(drug)]
        for method, color, marker, label in [
            ("raw_locked", raw_color, "o", "Raw locked"),
            ("intercept_only", recal_color, "s", "Intercept recalibration"),
        ]:
            part = drug_bins.loc[drug_bins["method"].eq(method)].sort_values("bin")
            lower, upper = wilson_interval(part["resistant"].to_numpy(float), part["rows"].to_numpy(float))
            observed = part["observed_resistance_rate"].to_numpy(float)
            ax.errorbar(
                part["mean_predicted_probability"], observed,
                yerr=np.vstack([observed - lower, upper - observed]),
                color=color, marker=marker, markersize=3.2, linewidth=0.9,
                elinewidth=0.55, capsize=1.4, label=label, zorder=2,
            )
        raw = summary.loc[
            summary["target_drug"].eq(drug) & summary["method"].eq("raw_locked")
        ].iloc[0]
        ax.set_title(
            f"{DRUG_LABELS[drug]}  n={int(raw['rows']):,}; R={int(raw['resistant'])} ({raw['prevalence']*100:.1f}%)",
            loc="left", pad=5, fontweight="bold",
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(color="#E8E8E8", linewidth=0.45)
        ax.spines[["top", "right"]].set_visible(False)
        if index % 3 == 0:
            ax.set_ylabel("Observed resistance")
        if index >= 3:
            ax.set_xlabel("Predicted probability")
        panel_label(ax, string.ascii_uppercase[index])

    forest = axes.flat[5]
    forest.axvline(0, color="#666666", linestyle="--", linewidth=0.8)
    forest.grid(axis="x", color="#E8E8E8", linewidth=0.45)
    decision_order = temporal_drugs
    forest_data = decisions.set_index("target_drug").reindex(decision_order)
    y = np.arange(len(decision_order))
    estimate = forest_data["raw_minus_intercept_only_brier"].to_numpy(float)
    lower = forest_data["ci_lower"].to_numpy(float)
    upper = forest_data["ci_upper"].to_numpy(float)
    forest.errorbar(
        estimate, y, xerr=np.vstack([estimate - lower, upper - estimate]),
        fmt="o", color=recal_color, ecolor=recal_color, markersize=4.0,
        elinewidth=0.9, capsize=2.0,
    )
    forest.set_yticks(y, [DRUG_LABELS[drug] for drug in decision_order])
    forest.set_ylim(len(decision_order) - 0.5, -0.5)
    maximum = max(abs(lower.min()), abs(upper.max()))
    limit = np.ceil(maximum * 1000) / 1000 + 0.001
    forest.set_xlim(-limit, limit)
    forest.set_xlabel("Raw − recalibrated Brier\n(positive favours recalibration)")
    forest.set_title("Late-period Brier difference", loc="left", pad=5, fontweight="bold")
    forest.spines[["top", "right", "left"]].set_visible(False)
    forest.tick_params(axis="y", length=0)
    panel_label(forest, "F")
    handles = [
        Line2D([0], [0], color=raw_color, marker="o", linewidth=0.9, markersize=4, label="Raw locked"),
        Line2D([0], [0], color=recal_color, marker="s", linewidth=0.9, markersize=4, label="Intercept recalibration"),
        Line2D([0], [0], color="#B9B9B9", linestyle="--", linewidth=0.8, label="Ideal calibration"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.94, bottom=0.14, wspace=0.34, hspace=0.38)
    save_figure(fig, "supplementary_figure_s2_local_temporal_recalibration")
    plt.close(fig)
    save_csv(bins, OUT_DIR / "supplementary_figure_s2_calibration_source_data.csv")
    save_csv(decisions, OUT_DIR / "supplementary_figure_s2_brier_source_data.csv")


def write_markdown(table: pd.DataFrame) -> None:
    path = OUT_DIR / "supplementary_table_s1.md"
    chunks = ["# Supplementary Table S1. Six-drug sensitivity analyses\n"]
    for cohort in COHORTS:
        chunks.append(f"\n## {COHORT_LABELS[cohort]}\n")
        view = table.loc[table["Cohort"].eq(COHORT_LABELS[cohort])].drop(columns="Cohort")
        headers = [str(column) for column in view.columns]
        chunks.append("| " + " | ".join(headers) + " |")
        chunks.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for values in view.itertuples(index=False, name=None):
            escaped = [str(value).replace("|", "\\|") for value in values]
            chunks.append("| " + " | ".join(escaped) + " |")
    chunks.append(
        "\n\nPositive denotes the scenario-specific positive outcome. I is the number of intermediate AST rows "
        "in the underlying scenario subset; for the I-excluded analysis these rows were omitted. "
        "Confidence intervals are percentile 95% patient-cluster bootstrap intervals based on 500 valid replicates.\n"
    )
    path.write_text("\n".join(chunks) + "\n")
    path.chmod(0o600)


def write_captions() -> None:
    text = """# Supplementary figure captions

## Supplementary Figure S1

Sensitivity of six drug-specific Core-2 models to analytic definitions. Points show the change in ROC-AUC (A–C), average precision (D–F), and Brier score (G–I) relative to the primary all-event, 14-day-index analysis. Columns show ARMD-MGB nested out-of-fold development estimates, MIMIC-IV locked external validation, and Local Hospital locked external validation. The four sensitivity analyses retained only the first eligible event per patient, used a 30-day index window, classified intermediate results as positive (R+I vs S), or excluded intermediate results (R vs S). Negative changes in Brier score indicate improvement. Changes are descriptive contrasts between separately fitted models; absolute estimates and patient-cluster bootstrap intervals are reported in Supplementary Table S1. AP, average precision; CAZ, ceftazidime; CIP, ciprofloxacin; FEP, cefepime; MEM, meropenem; TOB, tobramycin; TZP, piperacillin/tazobactam.

## Supplementary Figure S2

Local temporal recalibration of locked Core-2 predictions. Panels A–E show decile calibration in the late local test period for raw probabilities and probabilities after intercept-only recalibration fitted exclusively in the earlier local calibration period; vertical bars are Wilson 95% confidence intervals for observed resistance proportions and the dashed diagonal denotes ideal calibration. Panel F shows the paired patient-cluster bootstrap difference in Brier score (raw minus recalibrated; 500 valid replicates). Positive values favour recalibration. Tobramycin was not included because the prespecified local temporal split did not support a formal calibration analysis. Recalibration is a secondary local transportability analysis and does not replace or modify the original locked external validation.
"""
    path = OUT_DIR / "supplementary_figure_captions.md"
    path.write_text(text)
    path.chmod(0o600)


def prediction_manifest(compiled: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in compiled.itertuples(index=False):
        if row.scenario in ["primary_14d", "first_event_only_14d"]:
            population = "all_events" if row.scenario == "primary_14d" else "first_event"
            if row.target_drug == "meropenem":
                path = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1" / "predictions" / population / f"{row.cohort}.csv"
            else:
                path = ABLATION_DIR / "drugs" / row.target_drug / "predictions" / population / f"{row.cohort}.csv"
            outcome_column = "outcome_r"
            prediction_column = "pred__E_full_core2"
        elif row.target_drug == "meropenem":
            path = MER_SENS_DIR / "predictions" / row.scenario / f"{row.cohort}.csv"
            outcome_column = "observed_outcome"
            prediction_column = "pred__core2_logistic"
        else:
            path = EXT_DIR / "predictions" / row.target_drug / row.scenario / f"{row.cohort}.csv"
            outcome_column = "observed_outcome"
            prediction_column = "pred__E_full_core2"
        rows.append(
            {
                "target_drug": row.target_drug,
                "scenario": row.scenario,
                "cohort": row.cohort,
                "prediction_file": str(path.relative_to(ROOT)),
                "prediction_sha256": sha256(path),
                "outcome_column": outcome_column,
                "prediction_column": prediction_column,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    set_style()
    compiled, deltas = compile_table()
    table = publication_table(compiled)
    save_csv(compiled.drop(columns=["drug_order", "scenario_order", "cohort_order"]), OUT_DIR / "supplementary_table_s1_source_data.csv")
    save_csv(table, OUT_DIR / "supplementary_table_s1.csv")
    save_csv(deltas.drop(columns=["drug_order", "scenario_order", "cohort_order"]), OUT_DIR / "supplementary_figure_s1_source_data.csv")
    save_csv(prediction_manifest(compiled), OUT_DIR / "prediction_audit_manifest.csv")
    write_markdown(table)
    render_table(table)
    plot_sensitivity_deltas(deltas)
    plot_temporal_recalibration()
    write_captions()
    output_files = sorted(path for path in OUT_DIR.iterdir() if path.is_file())
    save_json(
        {
            "version": "sensitivity_analysis_v1",
            "development_source": "ARMD-MGB",
            "external_validation_sources": ["MIMIC-IV", "Local Hospital"],
            "model": "E_full_core2",
            "scenario_order": SCENARIOS,
            "table_rows": int(len(compiled)),
            "bootstrap": {"replicates": 500, "unit": "patient", "interval": "percentile 95%"},
            "temporal_recalibration": {
                "calibration_period": "Local Hospital before 2022-07-01",
                "test_period": "Local Hospital on/after 2022-07-01",
                "primary_method": "intercept-only recalibration fitted in early period",
                "formal_drugs": [drug for drug in DRUGS if drug != "tobramycin"],
                "external_validation_status": "secondary analysis; original locked external validation unchanged",
            },
            "outputs": {path.name: sha256(path) for path in output_files},
        },
        OUT_DIR / "analysis_spec.json",
    )
    print(f"Wrote {len(compiled)} sensitivity rows to {OUT_DIR}")


if __name__ == "__main__":
    main()
