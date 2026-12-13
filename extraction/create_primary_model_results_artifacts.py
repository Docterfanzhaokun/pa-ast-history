#!/usr/bin/env python3
"""Create the primary model performance table and Figures 2–4."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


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
MULTI_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
MERO_DIR = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1"
MATRIX = ROOT / "extraction" / "model_matrix" / "core2_common_v1" / "matrix_armd_mgb_index_14d.csv"
OUTPUT_DIR = ROOT / "output" / "results" / "primary_model_results_v1"

PRIMARY_MODEL = "E_full_core2"
DRUGS = [
    ("ciprofloxacin", "CIP", "Ciprofloxacin"),
    ("meropenem", "MEM", "Meropenem"),
    ("ceftazidime", "CAZ", "Ceftazidime"),
    ("piperacillin_tazobactam", "TZP", "Piperacillin/tazobactam"),
    ("cefepime", "FEP", "Cefepime"),
    ("tobramycin", "TOB", "Tobramycin"),
]
DRUG_META = {drug: {"abbreviation": abbreviation, "label": label} for drug, abbreviation, label in DRUGS}

COHORTS = [
    ("armd_mgb_oof", "ARMD–MGB", "Development, nested OOF", "#2B2D42"),
    ("mimiciv_external", "MIMIC-IV", "External validation A", "#4C78A8"),
    ("local_hospital_external", "Local hospital", "External validation B", "#B44E52"),
]
COHORT_META = {
    cohort: {"label": label, "role": role, "color": color}
    for cohort, label, role, color in COHORTS
}

MODELS = [
    ("A_context", "A", "Context", "#AEB7C2"),
    ("B_plus_antibiotics", "B", "+ antibiotic history", "#8AA4C2"),
    ("C_plus_any_ast", "C", "+ any-organism AST", "#667FB1"),
    ("D_plus_pa_ast_aggregates", "D", "+ PA AST aggregates", "#5D5891"),
    ("E_full_core2", "E", "+ last PA AST", "#B44E68"),
]
MODEL_META = {
    model: {"short": short, "label": label, "color": color}
    for model, short, label, color in MODELS
}

PALE_BAND = "#EEF3F5"
TEXT_DARK = "#202326"
TEXT_MUTED = "#646B70"
GUIDE = "#E3E7EA"
CONTRIBUTION_CMAP = LinearSegmentedColormap.from_list("value_blue_magenta", ["#138FD5", "#7A70BA", "#EB2D78"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prediction_root(drug: str) -> Path:
    if drug == "meropenem":
        return MERO_DIR
    return MULTI_DIR / "drugs" / drug


def prediction_path(drug: str, cohort: str) -> Path:
    return prediction_root(drug) / "predictions" / "all_events" / f"{cohort}.csv"


def model_path(drug: str) -> Path:
    return prediction_root(drug) / "models" / "all_events" / "locked_E_full_core2.joblib"


def coefficient_path(drug: str) -> Path:
    return prediction_root(drug) / "locked_model_coefficients.csv"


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


def load_reference_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    performance = pd.read_csv(MULTI_DIR / "six_drug_ablation_performance.csv")
    intervals = pd.read_csv(MULTI_DIR / "six_drug_patient_cluster_bootstrap_intervals.csv")
    expected_cells = 6 * 3 * 5
    selected = performance.loc[
        performance["population"].eq("all_events")
        & performance["model"].isin([model for model, *_ in MODELS])
    ]
    assert len(selected) == expected_cells
    selected_intervals = intervals.loc[
        intervals["population"].eq("all_events")
        & intervals["model"].isin([model for model, *_ in MODELS])
        & intervals["metric"].eq("roc_auc")
    ]
    assert len(selected_intervals) == expected_cells
    assert selected_intervals["valid_replicates"].eq(500).all()
    return performance, intervals


def load_predictions(performance: pd.DataFrame) -> tuple[dict, dict, dict]:
    predictions: dict[tuple[str, str], pd.DataFrame] = {}
    thresholds: dict[str, float] = {}
    audit: dict = {"prediction_files": {}, "checks": []}

    for drug, _, _ in DRUGS:
        primary_perf = performance.loc[
            performance["target_drug"].eq(drug)
            & performance["population"].eq("all_events")
            & performance["model"].eq(PRIMARY_MODEL)
        ]
        values = primary_perf["armd_oof_threshold"].unique()
        assert len(values) == 1
        thresholds[drug] = float(values[0])

        for cohort, _, _, _ in COHORTS:
            path = prediction_path(drug, cohort)
            frame = pd.read_csv(path)
            required = {"model_row_id", "patient_id", "outcome_r"} | {
                f"pred__{model}" for model, *_ in MODELS
            }
            assert required.issubset(frame.columns)
            assert frame["model_row_id"].is_unique
            assert frame["outcome_r"].notna().all()
            assert set(frame["outcome_r"].astype(int).unique()).issubset({0, 1})
            for model, *_ in MODELS:
                probabilities = frame[f"pred__{model}"]
                assert probabilities.notna().all()
                assert probabilities.between(0, 1).all()

            expected = primary_perf.loc[primary_perf["cohort"].eq(cohort)].iloc[0]
            assert len(frame) == int(expected["rows"])
            assert int(frame["outcome_r"].sum()) == int(expected["resistant"])
            predictions[(drug, cohort)] = frame
            audit["prediction_files"][f"{drug}:{cohort}"] = {
                "sha256": sha256(path),
                "rows": int(len(frame)),
                "patients": int(frame["patient_id"].nunique()),
                "resistant": int(frame["outcome_r"].sum()),
            }
    return predictions, thresholds, audit


def build_table_data(
    predictions: dict,
    thresholds: dict,
    performance: pd.DataFrame,
    intervals: pd.DataFrame,
    audit: dict,
) -> pd.DataFrame:
    rows: list[dict] = []
    max_metric_difference = 0.0

    for cohort, cohort_label, role, _ in COHORTS:
        for drug, abbreviation, drug_label in DRUGS:
            frame = predictions[(drug, cohort)]
            y = frame["outcome_r"].astype(int).to_numpy()
            probability = frame[f"pred__{PRIMARY_MODEL}"].to_numpy()
            threshold = thresholds[drug]
            predicted = (probability >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
            precision = precision_score(y, predicted, zero_division=0)
            recall = recall_score(y, predicted, zero_division=0)
            accuracy = accuracy_score(y, predicted)
            f1 = f1_score(y, predicted, zero_division=0)
            auc = roc_auc_score(y, probability)

            reference = performance.loc[
                performance["target_drug"].eq(drug)
                & performance["population"].eq("all_events")
                & performance["cohort"].eq(cohort)
                & performance["model"].eq(PRIMARY_MODEL)
            ].iloc[0]
            ci = intervals.loc[
                intervals["target_drug"].eq(drug)
                & intervals["population"].eq("all_events")
                & intervals["cohort"].eq(cohort)
                & intervals["model"].eq(PRIMARY_MODEL)
                & intervals["metric"].eq("roc_auc")
            ].iloc[0]
            differences = [
                abs(auc - float(reference["roc_auc"])),
                abs(precision - float(reference["ppv"])),
                abs(recall - float(reference["sensitivity"])),
            ]
            max_metric_difference = max(max_metric_difference, *differences)
            assert max(differences) < 1e-12
            assert abs(auc - float(ci["estimate"])) < 1e-12

            rows.append(
                {
                    "cohort": cohort,
                    "cohort_label": cohort_label,
                    "cohort_role": role,
                    "target_drug": drug,
                    "drug_abbreviation": abbreviation,
                    "drug_label": drug_label,
                    "n_events": int(len(frame)),
                    "n_patients": int(frame["patient_id"].nunique()),
                    "n_observed_nonresistant_si": int((y == 0).sum()),
                    "n_observed_resistant_r": int((y == 1).sum()),
                    "threshold": threshold,
                    "true_negative": int(tn),
                    "false_positive": int(fp),
                    "false_negative": int(fn),
                    "true_positive": int(tp),
                    "precision_ppv": precision,
                    "recall_sensitivity": recall,
                    "accuracy": accuracy,
                    "f1_score": f1,
                    "roc_auc": auc,
                    "roc_auc_ci_lower": float(ci["ci_lower"]),
                    "roc_auc_ci_upper": float(ci["ci_upper"]),
                    "bootstrap_replicates": int(ci["valid_replicates"]),
                    "resampling_unit": str(ci["resampling_unit"]),
                    "outcome_definition": "R vs S+I",
                    "threshold_origin": "ARMD-MGB nested OOF; sensitivity target >=0.90",
                }
            )
    audit["checks"].append(
        {
            "check": "table_metrics_reconcile_with_frozen_results",
            "passed": True,
            "max_absolute_difference": max_metric_difference,
        }
    )
    return pd.DataFrame(rows)


def render_table(table_data: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(183 / 25.4, 166 / 25.4), facecolor="white")
    ax = fig.add_axes([0.025, 0.145, 0.95, 0.765])
    ax.set_axis_off()

    columns = [
        ("Drug", 0.115),
        ("Thr.", 0.060),
        ("TN", 0.055),
        ("FP", 0.055),
        ("FN", 0.055),
        ("TP", 0.055),
        ("Prec.", 0.072),
        ("Rec.", 0.072),
        ("Acc.", 0.068),
        ("F1", 0.060),
        ("AUC (95% CI)", 0.163),
    ]
    total_width = sum(width for _, width in columns)
    columns = [(label, width / total_width) for label, width in columns]
    x_edges = np.concatenate([[0], np.cumsum([width for _, width in columns])])
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2

    header_top = 0.985
    group_height = 0.045
    header_height = 0.052
    body_top = header_top - group_height - header_height
    body_rows = 3 * (1 + len(DRUGS))
    row_height = (body_top - 0.015) / body_rows

    ax.plot([0, 1], [header_top, header_top], color=TEXT_DARK, lw=0.9, clip_on=False)
    ax.plot([0, 1], [body_top, body_top], color=TEXT_DARK, lw=0.75, clip_on=False)
    ax.text((x_edges[2] + x_edges[6]) / 2, header_top - group_height / 2, "Confusion matrix",
            ha="center", va="center", fontsize=6.4, fontweight="bold")
    ax.text((x_edges[6] + x_edges[10]) / 2, header_top - group_height / 2, "Operating characteristics",
            ha="center", va="center", fontsize=6.4, fontweight="bold")
    ax.text((x_edges[10] + x_edges[11]) / 2, header_top - group_height / 2, "Discrimination",
            ha="center", va="center", fontsize=6.4, fontweight="bold")

    for x, (label, _) in zip(x_centers, columns):
        ax.text(x, body_top + header_height / 2, label, ha="center", va="center",
                fontsize=6.1, fontweight="bold", color=TEXT_DARK)

    y_top = body_top
    for cohort, cohort_label, role, _ in COHORTS:
        y_bottom = y_top - row_height
        ax.add_patch(plt.Rectangle((0, y_bottom), 1, row_height, facecolor=PALE_BAND,
                                   edgecolor="none", transform=ax.transAxes))
        subset = table_data.loc[table_data["cohort"].eq(cohort)]
        n_events = int(subset["n_events"].sum())
        ax.text(0.008, (y_top + y_bottom) / 2,
                f"{cohort_label}  |  {role}", ha="left", va="center",
                fontsize=6.3, fontweight="bold", color=TEXT_DARK)
        ax.text(0.992, (y_top + y_bottom) / 2,
                f"drug-specific events; total rows = {n_events:,}", ha="right", va="center",
                fontsize=5.5, color=TEXT_MUTED)
        y_top = y_bottom

        for drug, abbreviation, _ in DRUGS:
            row = subset.loc[subset["target_drug"].eq(drug)].iloc[0]
            y_bottom = y_top - row_height
            values = [
                abbreviation,
                f'{row["threshold"]:.3f}',
                f'{int(row["true_negative"]):,}',
                f'{int(row["false_positive"]):,}',
                f'{int(row["false_negative"]):,}',
                f'{int(row["true_positive"]):,}',
                f'{row["precision_ppv"]:.2f}',
                f'{row["recall_sensitivity"]:.2f}',
                f'{row["accuracy"]:.2f}',
                f'{row["f1_score"]:.2f}',
                f'{row["roc_auc"]:.2f} ({row["roc_auc_ci_lower"]:.2f}–{row["roc_auc_ci_upper"]:.2f})',
            ]
            for col_idx, (x, value) in enumerate(zip(x_centers, values)):
                ax.text(x_edges[col_idx] + 0.008 if col_idx == 0 else x,
                        (y_top + y_bottom) / 2, value,
                        ha="left" if col_idx == 0 else "center", va="center",
                        fontsize=5.85, color=TEXT_DARK,
                        fontweight="bold" if col_idx == 0 else "normal")
            y_top = y_bottom
        ax.plot([0, 1], [y_top, y_top], color="#AEB5BA", lw=0.45, clip_on=False)

    ax.plot([0, 1], [y_top, y_top], color=TEXT_DARK, lw=0.9, clip_on=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    fig.text(0.025, 0.955,
             "TABLE 2  |  Classification and discrimination of the prespecified full Core-2 model.",
             ha="left", va="top", fontsize=7.2, fontweight="bold", color=TEXT_DARK)
    footnote = (
        "Thresholds were selected separately for each drug in ARMD–MGB nested out-of-fold predictions to achieve "
        "sensitivity ≥0.90, then applied unchanged to both external cohorts. Negative class=S/I; positive class=R. "
        "Precision=positive predictive value; recall=sensitivity. AUC intervals are 95% patient-cluster bootstrap "
        "intervals (500 resamples). TN, true negative; FP, false positive; FN, false negative; TP, true positive."
    )
    fig.text(0.025, 0.105, footnote, ha="left", va="top", fontsize=5.55,
             color=TEXT_MUTED, linespacing=1.25, wrap=True)
    save_figure(fig, OUTPUT_DIR / "table_2_primary_model_performance")


def write_table_markdown(table_data: pd.DataFrame) -> None:
    path = OUTPUT_DIR / "table_2_primary_model_performance.md"
    lines = [
        "# Table 2 | Classification and discrimination of the prespecified full Core-2 model",
        "",
    ]
    for cohort, cohort_label, role, _ in COHORTS:
        lines.extend(
            [
                f"## {cohort_label} — {role}",
                "",
                "| Drug | Threshold | TN | FP | FN | TP | Precision | Recall | Accuracy | F1 | AUC (95% CI) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        subset = table_data.loc[table_data["cohort"].eq(cohort)]
        for drug, abbreviation, _ in DRUGS:
            row = subset.loc[subset["target_drug"].eq(drug)].iloc[0]
            lines.append(
                f'| {abbreviation} | {row["threshold"]:.3f} | {int(row["true_negative"]):,} | '
                f'{int(row["false_positive"]):,} | {int(row["false_negative"]):,} | '
                f'{int(row["true_positive"]):,} | {row["precision_ppv"]:.2f} | '
                f'{row["recall_sensitivity"]:.2f} | {row["accuracy"]:.2f} | '
                f'{row["f1_score"]:.2f} | {row["roc_auc"]:.2f} '
                f'({row["roc_auc_ci_lower"]:.2f}–{row["roc_auc_ci_upper"]:.2f}) |'
            )
        lines.append("")
    lines.extend(
        [
            "Thresholds were fixed in ARMD–MGB nested out-of-fold predictions at the drug-specific operating point "
            "with sensitivity ≥0.90 and were not reselected in either external cohort. Negative class=S/I; positive "
            "class=R. AUC intervals are 95% patient-cluster bootstrap intervals from 500 resamples.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_roc_source(
    predictions: dict,
    performance: pd.DataFrame,
    intervals: pd.DataFrame,
    cross_cohort: bool,
) -> pd.DataFrame:
    rows: list[dict] = []
    cohorts = [cohort for cohort, *_ in COHORTS] if cross_cohort else ["armd_mgb_oof"]
    models = [PRIMARY_MODEL] if cross_cohort else [model for model, *_ in MODELS]

    for drug, abbreviation, drug_label in DRUGS:
        for cohort in cohorts:
            frame = predictions[(drug, cohort)]
            y = frame["outcome_r"].astype(int).to_numpy()
            for model in models:
                probability = frame[f"pred__{model}"].to_numpy()
                fpr, tpr, roc_thresholds = roc_curve(y, probability, drop_intermediate=True)
                auc = roc_auc_score(y, probability)
                reference = performance.loc[
                    performance["target_drug"].eq(drug)
                    & performance["population"].eq("all_events")
                    & performance["cohort"].eq(cohort)
                    & performance["model"].eq(model)
                ].iloc[0]
                ci = intervals.loc[
                    intervals["target_drug"].eq(drug)
                    & intervals["population"].eq("all_events")
                    & intervals["cohort"].eq(cohort)
                    & intervals["model"].eq(model)
                    & intervals["metric"].eq("roc_auc")
                ].iloc[0]
                assert abs(auc - float(reference["roc_auc"])) < 1e-12
                assert abs(auc - float(ci["estimate"])) < 1e-12
                for point_index, (x, y_value, threshold) in enumerate(zip(fpr, tpr, roc_thresholds)):
                    rows.append(
                        {
                            "target_drug": drug,
                            "drug_abbreviation": abbreviation,
                            "drug_label": drug_label,
                            "cohort": cohort,
                            "cohort_label": COHORT_META[cohort]["label"],
                            "model": model,
                            "model_short": MODEL_META[model]["short"],
                            "point_index": point_index,
                            "false_positive_rate": float(x),
                            "true_positive_rate": float(y_value),
                            "threshold": float(threshold),
                            "roc_auc": auc,
                            "roc_auc_ci_lower": float(ci["ci_lower"]),
                            "roc_auc_ci_upper": float(ci["ci_upper"]),
                            "n_events": int(len(frame)),
                            "n_resistant": int((frame["outcome_r"] == 1).sum()),
                            "bootstrap_replicates": int(ci["valid_replicates"]),
                        }
                    )
    return pd.DataFrame(rows)


def style_roc_axis(ax: plt.Axes) -> None:
    ax.plot([0, 1], [0, 1], color="#BFC5C9", lw=0.7, ls="--", zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(labelsize=5.8, length=2.5, width=0.6)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)


def render_development_roc(source: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(183 / 25.4, 137 / 25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.105, top=0.855, wspace=0.22, hspace=0.27)

    for panel_idx, (ax, (drug, abbreviation, _)) in enumerate(zip(axes.flat, DRUGS)):
        style_roc_axis(ax)
        panel = source.loc[source["target_drug"].eq(drug)]
        handles = []
        labels = []
        for model, short, _, color in MODELS:
            curve = panel.loc[panel["model"].eq(model)].sort_values("point_index")
            ax.plot(curve["false_positive_rate"], curve["true_positive_rate"],
                    color=color, lw=1.25 if model == PRIMARY_MODEL else 0.9,
                    alpha=1.0 if model == PRIMARY_MODEL else 0.92)
            row = curve.iloc[0]
            handles.append(Line2D([0], [0], color=color, lw=1.4 if model == PRIMARY_MODEL else 1.0))
            labels.append(
                f'{short}  {row["roc_auc"]:.2f} ({row["roc_auc_ci_lower"]:.2f}–{row["roc_auc_ci_upper"]:.2f})'
            )
        ax.legend(handles, labels, loc="lower right", fontsize=4.65,
                  handlelength=1.5, handletextpad=0.45, borderpad=0.15, labelspacing=0.15)
        ax.text(-0.17, 1.04, chr(ord("a") + panel_idx), transform=ax.transAxes,
                fontsize=8, fontweight="bold", ha="left", va="bottom")
        ax.text(0.0, 1.04, abbreviation, transform=ax.transAxes,
                fontsize=7.2, fontweight="bold", ha="left", va="bottom")

    shared_handles = [Line2D([0], [0], color=color, lw=1.6 if model == PRIMARY_MODEL else 1.1)
                      for model, _, _, color in MODELS]
    shared_labels = [f"{short}: {label}" for model, short, label, _ in MODELS]
    fig.legend(shared_handles, shared_labels, ncol=5, loc="upper center",
               bbox_to_anchor=(0.54, 0.98), fontsize=5.35, columnspacing=1.2,
               handlelength=1.6, handletextpad=0.45)
    fig.supxlabel("False-positive rate", fontsize=6.7, y=0.035)
    fig.supylabel("True-positive rate", fontsize=6.7, x=0.025)
    save_figure(fig, OUTPUT_DIR / "figure_2_development_ablation_roc")


def render_cross_cohort_roc(source: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(183 / 25.4, 137 / 25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.105, top=0.885, wspace=0.28, hspace=0.27)

    for panel_idx, (ax, (drug, abbreviation, _)) in enumerate(zip(axes.flat, DRUGS)):
        style_roc_axis(ax)
        panel = source.loc[source["target_drug"].eq(drug)]
        handles = []
        labels = []
        for cohort, cohort_label, _, color in COHORTS:
            curve = panel.loc[panel["cohort"].eq(cohort)].sort_values("point_index")
            ax.plot(curve["false_positive_rate"], curve["true_positive_rate"],
                    color=color, lw=1.15, alpha=0.98)
            row = curve.iloc[0]
            handles.append(Line2D([0], [0], color=color, lw=1.2))
            labels.append(
                f'{cohort_label}  {row["roc_auc"]:.2f} '
                f'({row["roc_auc_ci_lower"]:.2f}–{row["roc_auc_ci_upper"]:.2f})'
            )
        ax.legend(handles, labels, loc="lower right", fontsize=4.6,
                  handlelength=1.4, handletextpad=0.4, borderpad=0.15, labelspacing=0.18)
        ax.text(-0.17, 1.04, chr(ord("a") + panel_idx), transform=ax.transAxes,
                fontsize=8, fontweight="bold", ha="left", va="bottom")
        ax.text(0.0, 1.04, abbreviation, transform=ax.transAxes,
                fontsize=7.2, fontweight="bold", ha="left", va="bottom")

    shared_handles = [Line2D([0], [0], color=color, lw=1.4) for _, _, _, color in COHORTS]
    shared_labels = [f"{label}: {role}" for _, label, role, _ in COHORTS]
    fig.legend(shared_handles, shared_labels, ncol=3, loc="upper center",
               bbox_to_anchor=(0.54, 0.985), fontsize=5.6, columnspacing=1.8,
               handlelength=1.7, handletextpad=0.45)
    fig.supxlabel("False-positive rate", fontsize=6.7, y=0.035)
    fig.supylabel("True-positive rate", fontsize=6.7, x=0.025)
    save_figure(fig, OUTPUT_DIR / "figure_3_cross_cohort_roc")


def period_label(value: str) -> str:
    return {
        "30d": "30 d",
        "90d": "90 d",
        "365d": "365 d",
        "all_prior": "all history",
    }.get(value, value.replace("d", " d"))


def humanize_feature(name: str) -> str:
    value = name.replace("categorical__", "").replace("numeric__", "")
    missing = value.startswith("missingindicator_")
    if missing:
        value = value.replace("missingindicator_", "", 1)

    direct = {
        "prior_pa_culture_any": "Prior PA culture",
        "days_since_previous_pa": "Days since prior PA culture",
        "days_since_previous_pa_missing": "No prior PA interval",
        "event_sequence_all": "PA event sequence",
    }
    label = direct.get(value)

    if label is None and value.startswith("ast__last_pa_result_"):
        label = f'Last PA AST = {value.rsplit("_", 1)[-1]}'
    if label is None and value.startswith("ast__last_result_"):
        label = f'Last AST = {value.rsplit("_", 1)[-1]}'
    if label is None and value.startswith("age_group_"):
        label = f'Age {value.replace("age_group_", "")} yr'
    if label is None and value.startswith("sex_"):
        label = f'Sex = {value.replace("sex_", "").title()}'
    if label is None and value.startswith("setting_harmonized_"):
        setting = value.replace("setting_harmonized_", "").replace("_", " ")
        label = f'Setting = {setting}'

    ast_patterns = [
        ("ast__prior_pa_ast_r_rate__", "Prior PA R rate"),
        ("ast__prior_pa_ast_r_count__", "Prior PA R count"),
        ("ast__prior_pa_ast_event_count__", "Prior PA AST count"),
        ("ast__prior_ast_r_rate__", "Prior AST R rate"),
        ("ast__prior_ast_r_count__", "Prior AST R count"),
        ("ast__prior_ast_event_count__", "Prior AST count"),
    ]
    if label is None:
        for prefix, base_label in ast_patterns:
            if value.startswith(prefix):
                label = f'{base_label} | {period_label(value.replace(prefix, ""))}'
                break

    if label is None and value.startswith("abx_same_drug_any__"):
        label = f'Same-drug exposure | {period_label(value.replace("abx_same_drug_any__", ""))}'
    if label is None and value.startswith("abx_any__"):
        parts = value.replace("abx_any__", "").split("__")
        drug_class = parts[0].replace("_", " ")
        drug_class = {
            "anti mrsa": "anti-MRSA",
            "antipseudomonal beta lactam": "antipseudomonal beta-lactam",
            "any recorded antimicrobial": "any antimicrobial",
        }.get(drug_class, drug_class)
        period = period_label(parts[1]) if len(parts) > 1 else ""
        label = f'{drug_class[0].upper() + drug_class[1:]} exposure | {period}'
    if label is None and value.startswith("abx_days_since_last__"):
        drug_class = value.replace("abx_days_since_last__", "").replace("_", " ")
        drug_class = {
            "anti mrsa": "anti-MRSA",
            "antipseudomonal beta lactam": "antipseudomonal beta-lactam",
            "any recorded antimicrobial": "any antimicrobial",
        }.get(drug_class, drug_class)
        label = f'Days since {drug_class}'
    if label is None and value == "ast__days_since_last":
        label = "Days since prior AST"
    if label is None:
        label = value.replace("__", " | ").replace("_", " ")
    if missing:
        label = f"Missing: {label}"
    return label


def normalized_feature_value(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    output = np.full(values.shape, 0.5, dtype=float)
    if not finite.any():
        return output
    low, high = np.quantile(values[finite], [0.01, 0.99])
    if abs(high - low) < 1e-12:
        output[finite] = 0.5
    else:
        output[finite] = np.clip((values[finite] - low) / (high - low), 0, 1)
    output[~finite] = 0.0
    return output


def build_contribution_data(audit: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = {drug: joblib.load(model_path(drug)) for drug, _, _ in DRUGS}
    feature_union = sorted({feature for model in models.values() for feature in model.feature_names_in_})
    matrix = pd.read_csv(
        MATRIX,
        usecols=["target_drug", "model_row_id"] + feature_union,
    )
    summary_rows: list[dict] = []
    point_frames: list[pd.DataFrame] = []
    decomposition_errors = {}
    coefficient_errors = {}

    for panel_index, (drug, abbreviation, drug_label) in enumerate(DRUGS):
        pipeline = models[drug]
        features = list(pipeline.feature_names_in_)
        data = matrix.loc[matrix["target_drug"].eq(drug)].copy()
        transformed = pipeline.named_steps["preprocess"].transform(data[features])
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        transformed = np.asarray(transformed, dtype=float)
        feature_names = np.asarray(pipeline.named_steps["preprocess"].get_feature_names_out())
        coefficients = np.asarray(pipeline.named_steps["model"].coef_[0], dtype=float)
        intercept = float(pipeline.named_steps["model"].intercept_[0])
        contributions = transformed * coefficients
        reconstructed = contributions.sum(axis=1) + intercept
        decision = pipeline.decision_function(data[features])
        decomposition_error = float(np.max(np.abs(reconstructed - decision)))
        assert decomposition_error < 1e-12
        decomposition_errors[drug] = decomposition_error

        coefficient_table = pd.read_csv(coefficient_path(drug))
        coefficient_table = coefficient_table.loc[
            coefficient_table["population"].eq("all_events")
            & coefficient_table["model"].eq(PRIMARY_MODEL)
        ].set_index("transformed_feature")
        assert set(feature_names) == set(coefficient_table.index)
        coefficient_difference = float(
            np.max(np.abs(coefficients - coefficient_table.loc[feature_names, "coefficient"].to_numpy()))
        )
        assert coefficient_difference < 1e-12
        coefficient_errors[drug] = coefficient_difference

        mean_absolute = np.mean(np.abs(contributions), axis=0)
        top_indices = np.argsort(mean_absolute)[::-1][:9]
        other_indices = np.setdiff1d(np.arange(contributions.shape[1]), top_indices)

        for rank, feature_index in enumerate(top_indices, start=1):
            feature_name = str(feature_names[feature_index])
            feature_label = humanize_feature(feature_name)
            summary_rows.append(
                {
                    "target_drug": drug,
                    "drug_abbreviation": abbreviation,
                    "drug_label": drug_label,
                    "rank": rank,
                    "transformed_feature": feature_name,
                    "feature_label": feature_label,
                    "coefficient": float(coefficients[feature_index]),
                    "mean_absolute_contribution": float(mean_absolute[feature_index]),
                    "n_events": int(len(data)),
                    "is_other": False,
                    "other_feature_count": 0,
                }
            )
            point_frames.append(
                pd.DataFrame(
                    {
                        "target_drug": drug,
                        "drug_abbreviation": abbreviation,
                        "rank": rank,
                        "point_index": np.arange(len(data)),
                        "transformed_feature": feature_name,
                        "feature_label": feature_label,
                        "contribution_log_odds": contributions[:, feature_index],
                        "normalized_feature_value": normalized_feature_value(transformed[:, feature_index]),
                        "is_other": False,
                    }
                )
            )

        other_contribution = contributions[:, other_indices].sum(axis=1)
        other_count = int(len(other_indices))
        other_label = f"Other {other_count} transformed features"
        summary_rows.append(
            {
                "target_drug": drug,
                "drug_abbreviation": abbreviation,
                "drug_label": drug_label,
                "rank": 10,
                "transformed_feature": "other_transformed_features",
                "feature_label": other_label,
                "coefficient": np.nan,
                "mean_absolute_contribution": float(np.mean(np.abs(other_contribution))),
                "n_events": int(len(data)),
                "is_other": True,
                "other_feature_count": other_count,
            }
        )
        point_frames.append(
            pd.DataFrame(
                {
                    "target_drug": drug,
                    "drug_abbreviation": abbreviation,
                    "rank": 10,
                    "point_index": np.arange(len(data)),
                    "transformed_feature": "other_transformed_features",
                    "feature_label": other_label,
                    "contribution_log_odds": other_contribution,
                    "normalized_feature_value": np.nan,
                    "is_other": True,
                }
            )
        )

    audit["checks"].append(
        {
            "check": "linear_contributions_reconstruct_locked_model_decision_function",
            "passed": True,
            "maximum_absolute_error_by_drug": decomposition_errors,
        }
    )
    audit["checks"].append(
        {
            "check": "pipeline_coefficients_match_frozen_coefficient_tables",
            "passed": True,
            "maximum_absolute_error_by_drug": coefficient_errors,
        }
    )
    return pd.DataFrame(summary_rows), pd.concat(point_frames, ignore_index=True)


def render_contribution_figure(summary: pd.DataFrame, points: pd.DataFrame) -> dict:
    fig, axes = plt.subplots(3, 2, figsize=(183 / 25.4, 174 / 25.4))
    fig.subplots_adjust(left=0.225, right=0.94, bottom=0.08, top=0.955, wspace=0.52, hspace=0.38)
    clipping = {}

    for panel_idx, (ax, (drug, abbreviation, _)) in enumerate(zip(axes.flat, DRUGS)):
        panel_summary = summary.loc[summary["target_drug"].eq(drug)].sort_values("rank")
        panel_points = points.loc[points["target_drug"].eq(drug)]
        actual_values = panel_points["contribution_log_odds"].abs().to_numpy()
        display_limit = max(0.5, float(np.quantile(actual_values, 0.999)))
        clipped_total = int((actual_values > display_limit).sum())
        clipping[drug] = {
            "display_limit": display_limit,
            "clipped_points": clipped_total,
            "total_points": int(len(actual_values)),
            "clipped_fraction": clipped_total / len(actual_values),
        }

        for row_index, (_, summary_row) in enumerate(panel_summary.iterrows()):
            feature_points = panel_points.loc[panel_points["rank"].eq(int(summary_row["rank"]))]
            values = feature_points["contribution_log_odds"].to_numpy()
            rng = np.random.default_rng(20260901 + panel_idx * 100 + row_index)
            jitter = rng.uniform(-0.24, 0.24, size=len(values))
            y = np.full(len(values), row_index, dtype=float) + jitter
            display_x = np.clip(values, -display_limit, display_limit)
            within = np.abs(values) <= display_limit
            is_other = bool(summary_row["is_other"])

            if is_other:
                ax.scatter(display_x[within], y[within], s=1.2, color="#8D949A", alpha=0.38,
                           edgecolors="none", rasterized=True, zorder=2)
            else:
                colors = feature_points["normalized_feature_value"].to_numpy()
                ax.scatter(display_x[within], y[within], s=1.25, c=colors[within], cmap=CONTRIBUTION_CMAP,
                           norm=Normalize(0, 1), alpha=0.55, edgecolors="none", rasterized=True, zorder=2)
            if (~within).any():
                right = values > display_limit
                left = values < -display_limit
                ax.scatter(np.full(right.sum(), display_limit), y[right], s=5.5, marker=">",
                           color="#B44E68" if not is_other else "#6F767B", alpha=0.75,
                           edgecolors="none", rasterized=True, zorder=3)
                ax.scatter(np.full(left.sum(), -display_limit), y[left], s=5.5, marker="<",
                           color="#4C78A8" if not is_other else "#6F767B", alpha=0.75,
                           edgecolors="none", rasterized=True, zorder=3)
            ax.axhline(row_index, color=GUIDE, lw=0.35, zorder=0)

        ax.axvline(0, color="#8A9095", lw=0.65, zorder=1)
        ax.set_yticks(range(len(panel_summary)))
        ax.set_yticklabels(panel_summary["feature_label"], fontsize=4.9)
        ax.set_ylim(len(panel_summary) - 0.45, -0.55)
        ax.set_xlim(-display_limit * 1.04, display_limit * 1.04)
        ax.tick_params(axis="x", labelsize=5.2, length=2.3, width=0.55)
        ax.tick_params(axis="y", length=0, pad=2.5)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.65)
        n_events = int(panel_summary["n_events"].iloc[0])
        ax.text(-0.23, 1.04, chr(ord("a") + panel_idx), transform=ax.transAxes,
                fontsize=8, fontweight="bold", ha="left", va="bottom")
        ax.text(0.0, 1.04, f"{abbreviation}  |  n={n_events:,}", transform=ax.transAxes,
                fontsize=6.8, fontweight="bold", ha="left", va="bottom")
        ax.set_xlabel("Linear contribution to log odds", fontsize=5.7, labelpad=2)

    color_ax = fig.add_axes([0.955, 0.36, 0.012, 0.30])
    scalar = plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=CONTRIBUTION_CMAP)
    colorbar = fig.colorbar(scalar, cax=color_ax)
    colorbar.set_ticks([0, 1])
    colorbar.set_ticklabels(["Low", "High"])
    colorbar.ax.tick_params(labelsize=5.2, length=2, width=0.5)
    colorbar.set_label("Transformed feature value", fontsize=5.6, labelpad=2)
    colorbar.ax.yaxis.set_label_position("left")
    save_figure(fig, OUTPUT_DIR / "figure_4_linear_contribution_summary")
    return clipping


def write_captions() -> None:
    text = """# Figure legends

## Figure 2 | Incremental feature information improves antibiotic-specific resistance discrimination in the development cohort

Receiver operating characteristic curves for five prespecified, nested logistic-regression models in ARMD–MGB nested out-of-fold predictions. Panels show **a**, ciprofloxacin; **b**, meropenem; **c**, ceftazidime; **d**, piperacillin/tazobactam; **e**, cefepime; and **f**, tobramycin. Model A contains context variables; B adds prior antibiotic exposures; C adds prior same-drug AST across any organism; D adds *Pseudomonas aeruginosa*-specific same-drug AST aggregates; and E adds the last *P. aeruginosa* same-drug AST result. Legends report ROC-AUC with 95% patient-cluster bootstrap intervals from 500 resamples. The development curves are based on nested out-of-fold predictions; saved predictions, rather than the complete nested fitting process, were resampled for interval estimation.

## Figure 3 | The locked full Core-2 model retains discrimination across two external validation cohorts

Receiver operating characteristic curves of the prespecified full Core-2 model (E) in ARMD–MGB nested out-of-fold predictions and locked MIMIC-IV and local-hospital external predictions. Panels show **a**, ciprofloxacin; **b**, meropenem; **c**, ceftazidime; **d**, piperacillin/tazobactam; **e**, cefepime; and **f**, tobramycin. External predictions were generated without refitting, feature selection, recalibration or threshold selection. Legends report ROC-AUC with 95% patient-cluster bootstrap intervals from 500 resamples. No cross-cohort AUC hypothesis tests were prespecified; the curves and intervals are descriptive validation evidence.

## Figure 4 | Longitudinal susceptibility history dominates the locked linear model contributions

Distributions of exact feature-level linear contributions to the log odds from the locked full Core-2 logistic-regression models fitted in ARMD–MGB. Panels show **a**, ciprofloxacin; **b**, meropenem; **c**, ceftazidime; **d**, piperacillin/tazobactam; **e**, cefepime; and **f**, tobramycin. The nine transformed features with the largest mean absolute contribution are shown separately; all remaining transformed features are summed within each event. Each point is one eligible index event. Color represents the within-feature transformed value from low to high; the aggregated remainder is shown in grey. Linear contributions are coefficient × transformed feature value and reconstruct the model decision function, together with the intercept, to numerical precision. For legibility, approximately 0.1% or fewer of extreme points per panel are placed at the relevant axis boundary and marked with triangular symbols; untruncated values are retained in the accompanying source data. These are predictive model contributions, not causal effects.
"""
    (OUTPUT_DIR / "figure_2_to_4_captions.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    performance, intervals = load_reference_results()
    predictions, thresholds, audit = load_predictions(performance)
    audit["figure_contract"] = {
        "backend": "Python",
        "archetype": "quantitative grids",
        "primary_model": PRIMARY_MODEL,
        "outcome": "R vs S+I",
        "threshold_rule": "drug-specific ARMD-MGB nested OOF sensitivity >=0.90; frozen externally",
        "figure_2_claim": "Incremental historical information improves development discrimination.",
        "figure_3_claim": "The locked full model retains discrimination across external cohorts.",
        "figure_4_claim": "Longitudinal AST information dominates exact linear model contributions.",
    }

    table_data = build_table_data(predictions, thresholds, performance, intervals, audit)
    table_data.to_csv(OUTPUT_DIR / "table_2_primary_model_performance.csv", index=False, float_format="%.9f")
    render_table(table_data)
    write_table_markdown(table_data)

    development_roc = build_roc_source(predictions, performance, intervals, cross_cohort=False)
    development_roc.to_csv(
        OUTPUT_DIR / "figure_2_development_ablation_roc_source_data.csv.gz",
        index=False,
        float_format="%.9f",
        compression="gzip",
    )
    render_development_roc(development_roc)

    cross_cohort_roc = build_roc_source(predictions, performance, intervals, cross_cohort=True)
    cross_cohort_roc.to_csv(
        OUTPUT_DIR / "figure_3_cross_cohort_roc_source_data.csv.gz",
        index=False,
        float_format="%.9f",
        compression="gzip",
    )
    render_cross_cohort_roc(cross_cohort_roc)

    contribution_summary, contribution_points = build_contribution_data(audit)
    contribution_summary.to_csv(
        OUTPUT_DIR / "figure_4_linear_contribution_summary.csv", index=False, float_format="%.9f"
    )
    contribution_points.to_csv(
        OUTPUT_DIR / "figure_4_linear_contribution_points.csv.gz",
        index=False,
        float_format="%.9f",
        compression="gzip",
    )
    audit["figure_4_display_clipping"] = render_contribution_figure(
        contribution_summary, contribution_points
    )
    write_captions()

    inputs = [
        MULTI_DIR / "six_drug_ablation_performance.csv",
        MULTI_DIR / "six_drug_patient_cluster_bootstrap_intervals.csv",
        MATRIX,
    ]
    inputs.extend(prediction_path(drug, cohort) for drug, *_ in DRUGS for cohort, *_ in COHORTS)
    inputs.extend(model_path(drug) for drug, *_ in DRUGS)
    inputs.extend(coefficient_path(drug) for drug, *_ in DRUGS)
    audit["input_hashes"] = {str(path.relative_to(ROOT)): sha256(path) for path in inputs}
    output_files = [path for path in OUTPUT_DIR.iterdir() if path.is_file()]
    audit["outputs"] = {
        path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
        for path in sorted(output_files)
        if path.name != "primary_model_results_audit.json"
    }
    with (OUTPUT_DIR / "primary_model_results_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
