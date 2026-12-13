#!/usr/bin/env python3
"""Build locked-threshold clinical utility tables and decision curves."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.umask(0o077)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "results" / "clinical_utility_v1"
ABLATION_DIR = ROOT / "extraction" / "modeling" / "multidrug_ablation_v1"
MEROPENEM_DIR = ROOT / "extraction" / "modeling" / "meropenem_ablation_v1"
SEED = 20260901
BOOTSTRAP_REPLICATES = 500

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
PRESPECIFIED_DCA_THRESHOLDS = [0.10, 0.20, 0.30]
DCA_GRID = np.round(np.arange(0.05, 0.4001, 0.005), 3)


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    OUT_DIR.chmod(0o700)


def set_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.0,
            "axes.titlesize": 8.1,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.7,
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


def prediction_path(drug: str, cohort: str) -> Path:
    if drug == "meropenem":
        return MEROPENEM_DIR / "predictions" / "all_events" / f"{cohort}.csv"
    return ABLATION_DIR / "drugs" / drug / "predictions" / "all_events" / f"{cohort}.csv"


def prediction_columns(drug: str) -> tuple[str, str]:
    last_ast = "pred__last_meropenem_ast" if drug == "meropenem" else "pred__last_target_ast"
    return "pred__E_full_core2", last_ast


def load_predictions() -> tuple[dict[tuple[str, str], pd.DataFrame], pd.DataFrame]:
    prediction_sets: dict[tuple[str, str], pd.DataFrame] = {}
    manifest = []
    for drug in DRUGS:
        core2_column, last_ast_column = prediction_columns(drug)
        for cohort in COHORTS:
            path = prediction_path(drug, cohort)
            frame = pd.read_csv(
                path,
                usecols=[
                    "patient_id", "analysis_event_id", "outcome_r",
                    core2_column, last_ast_column,
                ],
            )
            frame["outcome_r"] = pd.to_numeric(frame["outcome_r"], errors="raise").astype(int)
            for column in [core2_column, last_ast_column]:
                frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
                if not frame[column].between(0, 1).all():
                    raise AssertionError(f"Probability outside [0,1]: {drug}, {cohort}, {column}")
            prediction_sets[(drug, cohort)] = frame
            manifest.append(
                {
                    "target_drug": drug,
                    "cohort": cohort,
                    "prediction_file": str(path.relative_to(ROOT)),
                    "prediction_sha256": sha256(path),
                    "outcome_column": "outcome_r",
                    "core2_column": core2_column,
                    "last_ast_column": last_ast_column,
                }
            )
    return prediction_sets, pd.DataFrame(manifest)


def locked_thresholds() -> dict[str, float]:
    performance = pd.read_csv(ABLATION_DIR / "six_drug_ablation_performance.csv")
    selected = performance.loc[
        performance["population"].eq("all_events")
        & performance["cohort"].eq("armd_mgb_oof")
        & performance["model"].eq("E_full_core2")
    ]
    if selected["target_drug"].nunique() != len(DRUGS):
        raise AssertionError("Missing ARMD-MGB OOF thresholds")
    return selected.set_index("target_drug")["armd_oof_threshold"].to_dict()


def safe_divide(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def operating_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    predicted = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "sensitivity": safe_divide(tp, tp + fn),
        "specificity": safe_divide(tn, tn + fp),
        "ppv": safe_divide(tp, tp + fp),
        "npv": safe_divide(tn, tn + fn),
        "false_negative_rate": safe_divide(fn, tp + fn),
        "flagged_resistant_rate": float(predicted.mean()),
    }


def patient_groups(frame: pd.DataFrame) -> tuple[np.ndarray, dict]:
    groups = {
        patient: indices.to_numpy()
        for patient, indices in frame.groupby("patient_id", sort=False).groups.items()
    }
    return np.asarray(list(groups), dtype=object), groups


def operating_bootstrap(
    drug_index: int, cohort_index: int, frame: pd.DataFrame,
    probability_column: str, threshold: float,
) -> tuple[dict, dict[str, np.ndarray]]:
    y = frame["outcome_r"].to_numpy(int)
    p = frame[probability_column].to_numpy(float)
    point = operating_metrics(y, p, threshold)
    patients, groups = patient_groups(frame)
    rng = np.random.default_rng(SEED + drug_index * 100 + cohort_index)
    metric_names = [
        "sensitivity", "specificity", "ppv", "npv",
        "false_negative_rate", "flagged_resistant_rate",
    ]
    draws = {metric: [] for metric in metric_names}
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_patients = rng.choice(patients, size=len(patients), replace=True)
        indices = np.concatenate([groups[patient] for patient in sampled_patients])
        sample = frame.iloc[indices]
        metrics = operating_metrics(
            sample["outcome_r"].to_numpy(int),
            sample[probability_column].to_numpy(float),
            threshold,
        )
        for metric in metric_names:
            if np.isfinite(metrics[metric]):
                draws[metric].append(metrics[metric])
    arrays = {metric: np.asarray(values, dtype=float) for metric, values in draws.items()}
    intervals = {
        metric: {
            "lower": float(np.quantile(values, 0.025)),
            "upper": float(np.quantile(values, 0.975)),
            "valid_replicates": int(len(values)),
        }
        for metric, values in arrays.items()
    }
    return {**point, "intervals": intervals}, arrays


def net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    positive = p >= threshold
    tp = int(np.sum(positive & (y == 1)))
    fp = int(np.sum(positive & (y == 0)))
    weight = threshold / (1 - threshold)
    return float(tp / len(y) - fp / len(y) * weight)


def dca_curve_rows(
    drug: str, cohort: str, frame: pd.DataFrame,
    core2_column: str, last_ast_column: str,
) -> list[dict]:
    y = frame["outcome_r"].to_numpy(int)
    rows = []
    for threshold in DCA_GRID:
        strategy_probabilities = {
            "Core-2": frame[core2_column].to_numpy(float),
            "Last AST": frame[last_ast_column].to_numpy(float),
            "Flag all resistant": np.ones(len(frame), dtype=float),
            "Flag none resistant": np.zeros(len(frame), dtype=float),
        }
        for strategy, probabilities in strategy_probabilities.items():
            rows.append(
                {
                    "target_drug": drug,
                    "cohort": cohort,
                    "strategy": strategy,
                    "threshold_probability": float(threshold),
                    "net_benefit": net_benefit(y, probabilities, float(threshold)),
                    "rows": int(len(frame)),
                    "patients": int(frame["patient_id"].nunique()),
                    "prevalence": float(y.mean()),
                    "clinical_action": "flag predicted resistance and reconsider the indexed empirical antibiotic",
                }
            )
    return rows


def delta_net_benefit_bootstrap(
    drug_index: int, cohort_index: int, drug: str, cohort: str,
    frame: pd.DataFrame, core2_column: str, last_ast_column: str,
) -> list[dict]:
    y = frame["outcome_r"].to_numpy(int)
    core2 = frame[core2_column].to_numpy(float)
    last_ast = frame[last_ast_column].to_numpy(float)
    patients, groups = patient_groups(frame)
    rng = np.random.default_rng(SEED + 5000 + drug_index * 100 + cohort_index)
    rows = []
    for threshold in PRESPECIFIED_DCA_THRESHOLDS:
        point = net_benefit(y, core2, threshold) - net_benefit(y, last_ast, threshold)
        draws = []
        for _ in range(BOOTSTRAP_REPLICATES):
            sampled_patients = rng.choice(patients, size=len(patients), replace=True)
            indices = np.concatenate([groups[patient] for patient in sampled_patients])
            sample = frame.iloc[indices]
            sample_y = sample["outcome_r"].to_numpy(int)
            delta = net_benefit(
                sample_y, sample[core2_column].to_numpy(float), threshold
            ) - net_benefit(
                sample_y, sample[last_ast_column].to_numpy(float), threshold
            )
            draws.append(delta)
        array = np.asarray(draws, dtype=float)
        weight = threshold / (1 - threshold)
        rows.append(
            {
                "target_drug": drug,
                "cohort": cohort,
                "threshold_probability": threshold,
                "core2_minus_last_ast_net_benefit": float(point),
                "ci_lower": float(np.quantile(array, 0.025)),
                "ci_upper": float(np.quantile(array, 0.975)),
                "valid_replicates": int(len(array)),
                "net_benefit_equivalent_per_100": float(point / weight * 100),
                "resampling_unit": "patient",
            }
        )
    return rows


def compile_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions, manifest = load_predictions()
    thresholds = locked_thresholds()
    operating_rows = []
    interval_rows = []
    dca_rows = []
    delta_rows = []
    for drug_index, drug in enumerate(DRUGS):
        core2_column, last_ast_column = prediction_columns(drug)
        for cohort_index, cohort in enumerate(COHORTS):
            frame = predictions[(drug, cohort)]
            threshold = float(thresholds[drug])
            result, _ = operating_bootstrap(
                drug_index, cohort_index, frame, core2_column, threshold
            )
            y = frame["outcome_r"].to_numpy(int)
            operating_rows.append(
                {
                    "target_drug": drug,
                    "cohort": cohort,
                    "rows": int(len(frame)),
                    "patients": int(frame["patient_id"].nunique()),
                    "resistant": int(y.sum()),
                    "prevalence": float(y.mean()),
                    "armd_oof_locked_threshold": threshold,
                    **{name: result[name] for name in ["tp", "fp", "tn", "fn"]},
                    **{
                        name: result[name]
                        for name in [
                            "sensitivity", "specificity", "ppv", "npv",
                            "false_negative_rate", "flagged_resistant_rate",
                        ]
                    },
                    "threshold_selection_source": "ARMD-MGB nested OOF",
                    "external_application": "locked; no threshold reselection or recalibration",
                }
            )
            for metric, interval in result["intervals"].items():
                interval_rows.append(
                    {
                        "target_drug": drug,
                        "cohort": cohort,
                        "metric": metric,
                        "estimate": result[metric],
                        "ci_lower": interval["lower"],
                        "ci_upper": interval["upper"],
                        "valid_replicates": interval["valid_replicates"],
                        "resampling_unit": "patient",
                    }
                )
            dca_rows.extend(
                dca_curve_rows(drug, cohort, frame, core2_column, last_ast_column)
            )
            delta_rows.extend(
                delta_net_benefit_bootstrap(
                    drug_index, cohort_index, drug, cohort, frame,
                    core2_column, last_ast_column,
                )
            )
    return (
        pd.DataFrame(operating_rows),
        pd.DataFrame(interval_rows),
        pd.DataFrame(dca_rows),
        pd.DataFrame(delta_rows),
        manifest,
    )


def merge_operating_intervals(
    operating: pd.DataFrame, intervals: pd.DataFrame
) -> pd.DataFrame:
    wide = intervals.pivot(
        index=["target_drug", "cohort"],
        columns="metric",
        values=["ci_lower", "ci_upper", "valid_replicates"],
    )
    wide.columns = [f"{metric}_{quantity}" for quantity, metric in wide.columns]
    return operating.merge(wide.reset_index(), on=["target_drug", "cohort"], validate="one_to_one")


def estimate_ci(row: pd.Series, metric: str) -> str:
    return f"{row[metric]:.3f} ({row[f'{metric}_ci_lower']:.3f}–{row[f'{metric}_ci_upper']:.3f})"


def publication_table(merged: pd.DataFrame) -> pd.DataFrame:
    order_drug = {drug: index for index, drug in enumerate(DRUGS)}
    order_cohort = {cohort: index for index, cohort in enumerate(COHORTS)}
    view = merged.assign(
        drug_order=merged["target_drug"].map(order_drug),
        cohort_order=merged["cohort"].map(order_cohort),
    ).sort_values(["drug_order", "cohort_order"])
    rows = []
    for row in view.itertuples(index=False):
        series = pd.Series(row._asdict())
        rows.append(
            {
                "Drug": DRUG_LABELS[row.target_drug],
                "Cohort": COHORT_LABELS[row.cohort],
                "Events / patients": f"{row.rows:,} / {row.patients:,}",
                "R, n (%)": f"{row.resistant:,} ({row.prevalence*100:.1f})",
                "Threshold": f"{row.armd_oof_locked_threshold:.3f}",
                "TP / FP / TN / FN": f"{row.tp:,} / {row.fp:,} / {row.tn:,} / {row.fn:,}",
                "Sensitivity (95% CI)": estimate_ci(series, "sensitivity"),
                "Specificity (95% CI)": estimate_ci(series, "specificity"),
                "PPV (95% CI)": estimate_ci(series, "ppv"),
                "NPV (95% CI)": estimate_ci(series, "npv"),
                "FNR (95% CI)": estimate_ci(series, "false_negative_rate"),
                "Flagged resistant, n (%)": f"{row.tp + row.fp:,} ({row.flagged_resistant_rate*100:.1f})",
            }
        )
    return pd.DataFrame(rows)


def write_markdown(table: pd.DataFrame) -> None:
    headers = [str(column) for column in table.columns]
    lines = [
        "# Table 2. Locked-threshold clinical operating characteristics\n",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for values in table.itertuples(index=False, name=None):
        escaped = [str(value).replace("|", "\\|") for value in values]
        lines.append("| " + " | ".join(escaped) + " |")
    lines.append(
        "\nThresholds were selected separately for each drug using ARMD-MGB nested OOF predictions to achieve "
        "approximately 90% sensitivity, and then applied without modification to MIMIC-IV and Local Hospital. "
        "Confidence intervals are percentile 95% patient-cluster bootstrap intervals (500 replicates). "
        "FNR, false-negative rate; NPV, negative predictive value; PPV, positive predictive value.\n"
    )
    path = OUT_DIR / "table2_clinical_operating_characteristics.md"
    path.write_text("\n".join(lines))
    path.chmod(0o600)


def render_table(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(16.54, 11.69))
    ax.axis("off")
    ax.text(
        0.0, 1.025, "Table 2 | Locked-threshold clinical operating characteristics",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=12, fontweight="bold",
    )
    columns = list(table.columns)
    col_widths = [0.037, 0.083, 0.071, 0.064, 0.044, 0.082, 0.105, 0.105, 0.095, 0.095, 0.090, 0.129]
    artist = ax.table(
        cellText=table.values,
        colLabels=columns,
        cellLoc="left",
        colLoc="left",
        bbox=[0.0, 0.105, 1.0, 0.89],
        colWidths=col_widths,
    )
    artist.auto_set_font_size(False)
    artist.set_fontsize(6.8)
    for (row, column), cell in artist.get_celld().items():
        cell.PAD = 0.035
        cell.set_edgecolor("#D5D5D5")
        cell.set_linewidth(0.4)
        cell.visible_edges = "B"
        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#ECEFF1")
            cell.visible_edges = "TB"
            cell.set_linewidth(0.7)
        else:
            drug_block = (row - 1) // len(COHORTS)
            cell.set_facecolor("#F7F8F9" if drug_block % 2 else "white")
            if column == 0 and (row - 1) % len(COHORTS) == 0:
                cell.set_text_props(fontweight="bold")
    note = (
        "Each drug-specific threshold was selected in ARMD-MGB nested OOF predictions to achieve approximately 90% sensitivity and "
        "was applied unchanged to both external cohorts. Intervals are percentile 95% patient-cluster bootstrap intervals (500 replicates). "
        "‘Flagged resistant’ denotes events in which the indexed empirical antibiotic would be reconsidered. FNR, false-negative rate; "
        "NPV, negative predictive value; PPV, positive predictive value."
    )
    ax.text(0.0, 0.072, note, transform=ax.transAxes, ha="left", va="top", fontsize=7.0, wrap=True)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.95, bottom=0.03)
    for suffix in ["pdf", "png"]:
        path = OUT_DIR / f"table2_clinical_operating_characteristics.{suffix}"
        kwargs = {"dpi": 400} if suffix == "png" else {}
        fig.savefig(path, bbox_inches="tight", **kwargs)
        path.chmod(0o600)
    plt.close(fig)


def panel_label(ax, label: str) -> None:
    ax.text(-0.18, 1.08, label, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")


def save_figure(fig: plt.Figure, stem: str) -> None:
    for suffix in ["pdf", "svg", "png"]:
        path = OUT_DIR / f"{stem}.{suffix}"
        kwargs = {"dpi": 600} if suffix == "png" else {}
        fig.savefig(path, bbox_inches="tight", **kwargs)
        path.chmod(0o600)
    path = OUT_DIR / f"{stem}.tiff"
    fig.savefig(path, dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    path.chmod(0o600)


def plot_clinical_utility(dca: pd.DataFrame, deltas: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(7.20, 5.15))
    colors = {
        "Core-2": "#0072B2",
        "Last AST": "#D55E00",
        "Flag all resistant": "#8C8C8C",
        "Flag none resistant": "#222222",
    }
    styles = {
        "Core-2": "-",
        "Last AST": "-",
        "Flag all resistant": "--",
        "Flag none resistant": ":",
    }
    meropenem = dca.loc[dca["target_drug"].eq("meropenem")]
    for column, cohort in enumerate(COHORTS):
        ax = axes[0, column]
        subset = meropenem.loc[meropenem["cohort"].eq(cohort)]
        for strategy in ["Flag all resistant", "Flag none resistant", "Last AST", "Core-2"]:
            part = subset.loc[subset["strategy"].eq(strategy)]
            ax.plot(
                part["threshold_probability"], part["net_benefit"],
                color=colors[strategy], linestyle=styles[strategy],
                linewidth=1.25 if strategy in ["Core-2", "Last AST"] else 0.85,
                zorder=3 if strategy == "Core-2" else 2,
            )
        prevalence = subset["prevalence"].iloc[0]
        ax.set_title(f"MEM | {COHORT_LABELS[cohort]}\nresistance={prevalence*100:.1f}%", loc="left", fontweight="bold")
        ax.set_xlim(0.05, 0.40)
        ax.set_ylim(-0.10, 0.52)
        ax.axhline(0, color="#444444", linewidth=0.55)
        ax.grid(color="#E7E7E7", linewidth=0.45)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Resistance threshold probability")
        if column == 0:
            ax.set_ylabel("Net benefit")
        panel_label(ax, chr(ord("a") + column))

    threshold_colors = {0.10: "#0072B2", 0.20: "#E69F00", 0.30: "#009E73"}
    threshold_markers = {0.10: "o", 0.20: "s", 0.30: "^"}
    y = np.arange(len(DRUGS))
    offsets = {0.10: -0.18, 0.20: 0.0, 0.30: 0.18}
    maximum = max(abs(deltas["ci_lower"].min()), abs(deltas["ci_upper"].max()))
    x_limit = np.ceil(maximum * 20) / 20 + 0.01
    for column, cohort in enumerate(COHORTS):
        ax = axes[1, column]
        subset = deltas.loc[deltas["cohort"].eq(cohort)]
        ax.axvline(0, color="#555555", linestyle="--", linewidth=0.75)
        ax.grid(axis="x", color="#E7E7E7", linewidth=0.45)
        for threshold in PRESPECIFIED_DCA_THRESHOLDS:
            part = (
                subset.loc[subset["threshold_probability"].eq(threshold)]
                .set_index("target_drug")
                .reindex(DRUGS)
            )
            estimate = part["core2_minus_last_ast_net_benefit"].to_numpy(float)
            lower = part["ci_lower"].to_numpy(float)
            upper = part["ci_upper"].to_numpy(float)
            ax.errorbar(
                estimate, y + offsets[threshold],
                xerr=np.vstack([estimate - lower, upper - estimate]),
                fmt=threshold_markers[threshold], color=threshold_colors[threshold],
                ecolor=threshold_colors[threshold], markersize=3.5,
                elinewidth=0.8, capsize=1.6, zorder=3,
            )
        ax.set_xlim(-x_limit, x_limit)
        ax.set_ylim(len(DRUGS) - 0.5, -0.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(COHORT_LABELS[cohort], loc="left", fontweight="bold")
        ax.set_xlabel("Δ net benefit: Core-2 − last AST")
        if column == 0:
            ax.set_yticks(y, [DRUG_LABELS[drug] for drug in DRUGS])
        else:
            ax.tick_params(labelleft=False)
        panel_label(ax, chr(ord("d") + column))

    method_handles = [
        Line2D([0], [0], color=colors[strategy], linestyle=styles[strategy], linewidth=1.2, label=strategy)
        for strategy in ["Core-2", "Last AST", "Flag all resistant", "Flag none resistant"]
    ]
    threshold_handles = [
        Line2D(
            [0], [0], linestyle="none", marker=threshold_markers[threshold], markersize=4.5,
            markerfacecolor=threshold_colors[threshold], markeredgecolor=threshold_colors[threshold],
            label=f"{int(threshold*100)}% threshold",
        )
        for threshold in PRESPECIFIED_DCA_THRESHOLDS
    ]
    fig.legend(
        handles=method_handles + threshold_handles,
        loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.53, -0.006),
        handlelength=2.0, columnspacing=0.9,
    )
    fig.subplots_adjust(left=0.10, right=0.99, top=0.94, bottom=0.14, wspace=0.30, hspace=0.40)
    save_figure(fig, "figure7_clinical_utility")
    plt.close(fig)


def write_caption() -> None:
    text = """# Figure 7. Locked-model clinical utility across three cohorts

Decision-curve and operating-threshold evaluation of the drug-specific Core-2 models. Panels a–c show decision curves for meropenem in ARMD-MGB nested out-of-fold predictions, MIMIC-IV locked external validation, and Local Hospital locked external validation. Net benefit was calculated for the action of flagging predicted resistance and reconsidering the indexed empirical antibiotic. Panels d–f show the paired difference in net benefit between Core-2 and the most recent target-drug AST result for all six antibiotics at predefined resistance threshold probabilities of 10%, 20%, and 30%; bars are percentile 95% patient-cluster bootstrap intervals based on 500 replicates. Positive differences favour Core-2; a difference of 0.02 corresponds to two additional net beneficial decisions per 100 evaluated events. The 5%–40% decision-curve range and three highlighted thresholds are exploratory values defined for this analysis and are not treatment recommendations. CAZ, ceftazidime; CIP, ciprofloxacin; FEP, cefepime; MEM, meropenem; TOB, tobramycin; TZP, piperacillin/tazobactam.

For Table 2, each drug-specific classification threshold was selected exclusively from ARMD-MGB nested out-of-fold predictions to achieve approximately 90% sensitivity and was then applied unchanged to MIMIC-IV and Local Hospital. No external threshold reselection or recalibration was performed.
"""
    path = OUT_DIR / "figure7_caption.md"
    path.write_text(text)
    path.chmod(0o600)


def main() -> None:
    ensure_dirs()
    set_style()
    operating, intervals, dca, deltas, manifest = compile_results()
    merged = merge_operating_intervals(operating, intervals)
    table = publication_table(merged)
    save_csv(operating, OUT_DIR / "table2_operating_point_source_data.csv")
    save_csv(intervals, OUT_DIR / "table2_patient_bootstrap_intervals.csv")
    save_csv(merged, OUT_DIR / "table2_merged_source_data.csv")
    save_csv(table, OUT_DIR / "table2_clinical_operating_characteristics.csv")
    save_csv(dca, OUT_DIR / "figure7_decision_curve_source_data.csv")
    save_csv(deltas, OUT_DIR / "figure7_delta_net_benefit_source_data.csv")
    save_csv(manifest, OUT_DIR / "prediction_audit_manifest.csv")
    write_markdown(table)
    render_table(table)
    plot_clinical_utility(dca, deltas)
    write_caption()
    save_json(
        {
            "version": "clinical_utility_v1",
            "model": "E_full_core2",
            "development_source": "ARMD-MGB nested OOF",
            "external_validation_sources": ["MIMIC-IV", "Local Hospital"],
            "classification_threshold_rule": "drug-specific ARMD-MGB OOF threshold with sensitivity >= 0.90",
            "external_threshold_policy": "locked; no reselection or recalibration",
            "decision_curve_action": "flag predicted resistance and reconsider the indexed empirical antibiotic",
            "decision_curve_range": [0.05, 0.40],
            "prespecified_summary_thresholds": PRESPECIFIED_DCA_THRESHOLDS,
            "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "unit": "patient", "interval": "percentile 95%"},
            "reviewer_risk": "threshold probabilities are exploratory and have not been elicited from a formal clinical utility study",
            "prediction_files": manifest.to_dict(orient="records"),
        },
        OUT_DIR / "analysis_spec.json",
    )
    print(f"Wrote clinical utility package to {OUT_DIR}")


if __name__ == "__main__":
    main()
