#!/usr/bin/env python3
"""Extend prespecified sensitivity analyses to five non-meropenem drugs.

For each drug and scenario, ARMD-MGB is the only development cohort. The
Core-2 model is retrained with patient-grouped nested cross-validation and is
then applied once, without modification, to MIMIC-IV and Local Hospital.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

os.umask(0o077)

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import run_meropenem_pilot as pilot


ROOT = Path(__file__).resolve().parents[1]
MATRIX_14D = ROOT / "extraction" / "model_matrix" / "core2_common_v1"
MATRIX_30D = ROOT / "extraction" / "model_matrix" / "core2_common_30d_v1"
OUT_DIR = ROOT / "extraction" / "modeling" / "multidrug_sensitivity_extension_v1"
PRED_DIR = OUT_DIR / "predictions"
MODEL_DIR = OUT_DIR / "models"
SEED = 20260831
BOOTSTRAP_REPLICATES = 500

TARGET_DRUGS = [
    "cefepime",
    "ceftazidime",
    "piperacillin_tazobactam",
    "ciprofloxacin",
    "tobramycin",
]
COHORT_ORDER = ["armd_mgb_oof", "mimiciv_external", "local_hospital_external"]
SOURCE_TO_COHORT = {
    "armd_mgb": "armd_mgb_oof",
    "mimiciv": "mimiciv_external",
    "local_hospital": "local_hospital_external",
}
SCENARIOS = [
    {
        "scenario": "nonsusceptible_14d",
        "matrix_dir": MATRIX_14D,
        "window": "14d",
        "label": "outcome_nonsusceptible",
        "definition": "R+I vs S",
        "filter": "all",
    },
    {
        "scenario": "rs_only_14d",
        "matrix_dir": MATRIX_14D,
        "window": "14d",
        "label": "outcome_rs_complete",
        "definition": "R vs S; I excluded",
        "filter": "exclude_I",
    },
    {
        "scenario": "index_30d",
        "matrix_dir": MATRIX_30D,
        "window": "30d",
        "label": "outcome_r",
        "definition": "R vs S+I; 30-day index",
        "filter": "all",
    },
]


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    frame.to_csv(path, index=False)
    path.chmod(0o600)


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    path.chmod(0o600)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matrix_paths(matrix_dir: Path, window: str) -> dict[str, Path]:
    return {
        source: matrix_dir / f"matrix_{source}_index_{window}.csv"
        for source in ["armd_mgb", "mimiciv", "local_hospital"]
    }


def load_matrices(drug: str, scenario: dict, feature_spec: dict) -> dict[str, pd.DataFrame]:
    label = scenario["label"]
    required = {
        "source_database",
        "analysis_event_id",
        "model_row_id",
        "patient_id",
        "patient_fold_5",
        "target_drug",
        "event_sequence_all",
        "outcome_r",
        "outcome_nonsusceptible",
        "outcome_rs_complete",
        *feature_spec["feature_columns"],
    }
    numeric = set(feature_spec["numeric_feature_columns"])
    matrices: dict[str, pd.DataFrame] = {}
    for source, path in matrix_paths(scenario["matrix_dir"], scenario["window"]).items():
        header = pd.read_csv(path, nrows=0).columns
        frame = pd.read_csv(
            path,
            usecols=[column for column in header if column in required],
            low_memory=False,
        )
        frame = frame.loc[frame["target_drug"].eq(drug)].copy()
        if scenario["filter"] == "exclude_I":
            frame = frame.loc[frame["outcome_rs_complete"].notna()].copy()
        frame[label] = pd.to_numeric(frame[label], errors="raise").astype(int)
        frame["patient_fold_5"] = pd.to_numeric(
            frame["patient_fold_5"], errors="raise"
        ).astype(int)
        frame["event_sequence_all"] = pd.to_numeric(
            frame["event_sequence_all"], errors="raise"
        ).astype(int)
        for column in numeric.intersection(frame.columns):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if not frame[label].isin([0, 1]).all() or frame[label].nunique() != 2:
            raise AssertionError(f"Invalid binary outcome: {drug}, {scenario['scenario']}, {source}")
        matrices[source] = frame.reset_index(drop=True)
    return matrices


def prediction_shell(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    output = frame[
        [
            "source_database",
            "analysis_event_id",
            "model_row_id",
            "patient_id",
            "patient_fold_5",
            "event_sequence_all",
            label,
        ]
    ].copy()
    output["pred__E_full_core2"] = np.nan
    return output


def nested_oof(
    development: pd.DataFrame, feature_spec: dict, label: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pilot.LABEL = label
    features = feature_spec["feature_columns"]
    output = prediction_shell(development, label)
    traces: list[dict] = []
    selected: dict[str, float] = {}
    folds = sorted(development["patient_fold_5"].unique().tolist())
    for outer_fold in folds:
        train_mask = development["patient_fold_5"].ne(outer_fold).to_numpy()
        train = development.loc[train_mask]
        valid = development.loc[~train_mask]
        inner_folds = sorted(train["patient_fold_5"].unique().tolist())
        chosen_c, trace = pilot.tune_regularization(
            train,
            feature_spec,
            features,
            inner_folds,
            "E_full_core2",
            str(outer_fold),
        )
        traces.extend(trace)
        selected[str(outer_fold)] = chosen_c
        model = pilot.make_logistic_pipeline(feature_spec, features, chosen_c)
        model.fit(train[features], train[label])
        output.loc[~train_mask, "pred__E_full_core2"] = model.predict_proba(
            valid[features]
        )[:, 1]
    if output["pred__E_full_core2"].isna().any():
        raise AssertionError("Incomplete ARMD-MGB out-of-fold predictions")
    return output, pd.DataFrame(traces), selected


def fit_locked(
    development: pd.DataFrame, feature_spec: dict, label: str
) -> tuple[object, pd.DataFrame, float]:
    pilot.LABEL = label
    features = feature_spec["feature_columns"]
    folds = sorted(development["patient_fold_5"].unique().tolist())
    chosen_c, trace = pilot.tune_regularization(
        development,
        feature_spec,
        features,
        folds,
        "E_full_core2",
        "final_full_armd",
    )
    model = pilot.make_logistic_pipeline(feature_spec, features, chosen_c)
    model.fit(development[features], development[label])
    return model, pd.DataFrame(trace), chosen_c


def locked_predictions(
    frame: pd.DataFrame, model: object, feature_spec: dict, label: str
) -> pd.DataFrame:
    output = prediction_shell(frame, label)
    output["pred__E_full_core2"] = model.predict_proba(
        frame[feature_spec["feature_columns"]]
    )[:, 1]
    return output


def metric_row(
    drug: str, scenario: dict, cohort: str, frame: pd.DataFrame
) -> dict:
    y = frame[scenario["label"]].to_numpy(int)
    p = frame["pred__E_full_core2"].to_numpy(float)
    intercept, slope = pilot.calibration_parameters(y, p)
    return {
        "target_drug": drug,
        "scenario": scenario["scenario"],
        "outcome_definition": scenario["definition"],
        "index_window": scenario["window"],
        "cohort": cohort,
        "model": "E_full_core2",
        "rows": int(len(frame)),
        "patients": int(frame["patient_id"].nunique()),
        "resistant": int(y.sum()),
        "intermediate": int(
            (pd.to_numeric(frame.get("outcome_nonsusceptible"), errors="coerce")
             - pd.to_numeric(frame.get("outcome_r"), errors="coerce")).fillna(0).sum()
        ) if "outcome_nonsusceptible" in frame and "outcome_r" in frame else np.nan,
        "prevalence": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "calibration_intercept": float(intercept),
        "calibration_slope": float(slope),
    }


def bootstrap_intervals(
    drug_index: int, scenario_index: int, drug: str, scenario: dict,
    cohort: str, frame: pd.DataFrame
) -> list[dict]:
    label = scenario["label"]
    groups = {
        patient: indices.to_numpy()
        for patient, indices in frame.groupby("patient_id", sort=False).groups.items()
    }
    patients = np.asarray(list(groups), dtype=object)
    rng = np.random.default_rng(SEED + drug_index * 1000 + scenario_index * 100 + COHORT_ORDER.index(cohort))
    draws = {metric: [] for metric in ["roc_auc", "pr_auc", "brier_score"]}
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = rng.choice(patients, size=len(patients), replace=True)
        indices = np.concatenate([groups[patient] for patient in sampled])
        sample = frame.iloc[indices]
        y = sample[label].to_numpy(int)
        if np.unique(y).size < 2:
            continue
        p = sample["pred__E_full_core2"].to_numpy(float)
        draws["roc_auc"].append(roc_auc_score(y, p))
        draws["pr_auc"].append(average_precision_score(y, p))
        draws["brier_score"].append(brier_score_loss(y, p))
    point = metric_row(drug, scenario, cohort, frame)
    rows = []
    for metric, values in draws.items():
        array = np.asarray(values, dtype=float)
        rows.append(
            {
                "target_drug": drug,
                "scenario": scenario["scenario"],
                "outcome_definition": scenario["definition"],
                "cohort": cohort,
                "model": "E_full_core2",
                "metric": metric,
                "estimate": point[metric],
                "ci_lower": float(np.quantile(array, 0.025)),
                "ci_upper": float(np.quantile(array, 0.975)),
                "valid_replicates": int(len(array)),
                "resampling_unit": "patient",
            }
        )
    return rows


def run_drug(drug: str) -> None:
    drug_index = TARGET_DRUGS.index(drug)
    metrics: list[dict] = []
    intervals: list[dict] = []
    traces: list[pd.DataFrame] = []
    specs: dict[str, dict] = {}
    for scenario_index, scenario in enumerate(SCENARIOS):
        print(f"Running {drug} / {scenario['scenario']}", flush=True)
        feature_spec = json.loads((scenario["matrix_dir"] / "feature_set.json").read_text())
        matrices = load_matrices(drug, scenario, feature_spec)
        oof, outer_trace, selected_outer = nested_oof(
            matrices["armd_mgb"], feature_spec, scenario["label"]
        )
        locked, final_trace, selected_final = fit_locked(
            matrices["armd_mgb"], feature_spec, scenario["label"]
        )
        predictions = {
            "armd_mgb_oof": oof,
            "mimiciv_external": locked_predictions(
                matrices["mimiciv"], locked, feature_spec, scenario["label"]
            ),
            "local_hospital_external": locked_predictions(
                matrices["local_hospital"], locked, feature_spec, scenario["label"]
            ),
        }
        for cohort, frame in predictions.items():
            standardized = frame.rename(columns={scenario["label"]: "observed_outcome"}).copy()
            standardized.insert(0, "target_drug", drug)
            standardized.insert(1, "scenario", scenario["scenario"])
            standardized.insert(2, "outcome_definition", scenario["definition"])
            save_csv(
                standardized,
                PRED_DIR / drug / scenario["scenario"] / f"{cohort}.csv",
            )
            metrics.append(metric_row(drug, scenario, cohort, frame))
            intervals.extend(
                bootstrap_intervals(
                    drug_index, scenario_index, drug, scenario, cohort, frame
                )
            )
        model_path = MODEL_DIR / drug / scenario["scenario"] / "locked_E_full_core2.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        joblib.dump(locked, model_path)
        model_path.chmod(0o600)
        trace = pd.concat([outer_trace, final_trace], ignore_index=True)
        trace.insert(0, "target_drug", drug)
        trace.insert(1, "scenario", scenario["scenario"])
        traces.append(trace)
        paths = matrix_paths(scenario["matrix_dir"], scenario["window"])
        specs[scenario["scenario"]] = {
            "outcome_definition": scenario["definition"],
            "index_window": scenario["window"],
            "filter": scenario["filter"],
            "selected_regularization_c_final": selected_final,
            "selected_regularization_c_by_outer_fold": selected_outer,
            "feature_count": len(feature_spec["feature_columns"]),
            "input_sha256": {
                "feature_set.json": sha256(scenario["matrix_dir"] / "feature_set.json"),
                **{path.name: sha256(path) for path in paths.values()},
            },
        }
        print(
            f"Completed {drug} / {scenario['scenario']}: "
            + ", ".join(
                f"{row['cohort']} AUC={row['roc_auc']:.3f}"
                for row in metrics if row["target_drug"] == drug and row["scenario"] == scenario["scenario"]
            ),
            flush=True,
        )

    save_csv(pd.DataFrame(metrics), OUT_DIR / f"metrics_{drug}.csv")
    save_csv(pd.DataFrame(intervals), OUT_DIR / f"intervals_{drug}.csv")
    save_csv(pd.concat(traces, ignore_index=True), OUT_DIR / f"hyperparameters_{drug}.csv")
    save_json(
        {
            "version": "multidrug_sensitivity_extension_v1",
            "target_drug": drug,
            "development_source": "armd_mgb",
            "external_validation_sources": ["mimiciv", "local_hospital"],
            "model": "E_full_core2",
            "fit_policy": "ARMD-MGB patient-grouped nested development; locked external application",
            "scenarios": specs,
            "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "unit": "patient"},
            "software_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
            },
        },
        OUT_DIR / f"analysis_spec_{drug}.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drug", choices=TARGET_DRUGS, required=True)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    run_drug(args.drug)
    pilot.LABEL = "outcome_r"


if __name__ == "__main__":
    main()
