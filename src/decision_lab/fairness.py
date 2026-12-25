"""Test-set approval rate and cost by age band and foreign_worker.

This is a check on the lab, not a production fairness audit.
`personal_status_sex` stays out of the default feature set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from decision_lab.data import (
    DEFAULT_FEATURE_COLUMNS,
    EXCLUDED_COLUMNS,
    RANDOM_SEED,
    default_feature_frame,
    load_decoded,
    project_root,
    split_train_test,
)
from decision_lab.evaluate import approve_mask, bad_labels, decision_cost, good_probabilities
from decision_lab.train import models_dir, reports_dir

AGE_BANDS = (
    ("under_25", 0, 24),
    ("25_34", 25, 34),
    ("35_44", 35, 44),
    ("45_plus", 45, 200),
)
SLICE_COLUMNS = ("age_band", "foreign_worker")


def metrics_path() -> Path:
    return reports_dir() / "tabular_metrics.json"


def age_band(age: int) -> str:
    for name, low, high in AGE_BANDS:
        if low <= int(age) <= high:
            return name
    raise ValueError(f"Age {age} is outside the configured bands")


def load_saved_metrics() -> dict[str, Any]:
    path = metrics_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run `uv run python -m decision_lab.train` first."
        )
    return json.loads(path.read_text())


def _slice_metrics(frame: pd.DataFrame, approved: pd.Series) -> dict[str, float | int]:
    y_bad = bad_labels(frame)
    metrics = decision_cost(y_bad, approved.to_numpy())
    metrics["bad_rate"] = float(y_bad.mean()) if len(frame) else 0.0
    return metrics


def _group_rows(
    frame: pd.DataFrame,
    approved: pd.Series,
    column: str,
) -> list[dict[str, Any]]:
    rows = []
    if column == "age_band":
        order = [name for name, _, _ in AGE_BANDS]
        grouped = {str(value): group for value, group in frame.groupby(column, observed=False)}
        items = [(value, grouped[value]) for value in order if value in grouped]
    else:
        items = [(str(value), group) for value, group in frame.groupby(column, observed=False, sort=True)]
    for value, group in items:
        metrics = _slice_metrics(group, approved.loc[group.index])
        rows.append({"slice": column, "value": str(value), **metrics})
    return rows


def score_model_slices(
    name: str,
    threshold: float,
    test: pd.DataFrame,
) -> dict[str, Any]:
    model_path = models_dir() / f"{name}.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing fitted pipeline: {model_path}")
    pipeline = joblib.load(model_path)
    features = default_feature_frame(test)
    if "personal_status_sex" in features.columns:
        raise RuntimeError("personal_status_sex leaked into the default feature set")
    if list(features.columns) != list(DEFAULT_FEATURE_COLUMNS):
        raise RuntimeError("Default feature columns changed")

    p_good = good_probabilities(pipeline, features)
    approved = pd.Series(approve_mask(p_good, threshold), index=test.index)
    sliced = test.copy()
    sliced["age_band"] = sliced["age"].map(age_band)

    return {
        "model": name,
        "threshold": threshold,
        "model_path": str(model_path.relative_to(project_root())),
        "overall": _slice_metrics(sliced, approved),
        "by_age_band": _group_rows(sliced, approved, "age_band"),
        "by_foreign_worker": _group_rows(sliced, approved, "foreign_worker"),
    }


def build_fairness_report(seed: int = RANDOM_SEED) -> dict[str, Any]:
    saved = load_saved_metrics()
    _, test = split_train_test(load_decoded(), seed=seed)
    models = []
    for entry in saved["models"]:
        threshold = float(entry["cost_min_threshold"]["threshold"])
        models.append(score_model_slices(entry["model"], threshold, test))

    return {
        "note": (
            "This is a check on the lab, not a production fairness audit. "
            "The data are historical, already approved, and oversample bad loans."
        ),
        "seed": seed,
        "n_test": int(len(test)),
        "features": list(DEFAULT_FEATURE_COLUMNS),
        "excluded_features": list(EXCLUDED_COLUMNS),
        "threshold_source": "cost_min_threshold from reports/tabular_metrics.json",
        "approval_rule": "approve when P(good) >= threshold",
        "cost": {"approve_bad": 5, "decline_good": 1, "correct": 0},
        "age_bands": [
            {"name": name, "min_age": low, "max_age": high} for name, low, high in AGE_BANDS
        ],
        "models": models,
    }


def _fmt_rate(value: float) -> str:
    return f"{value:.1%}"


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Fairness slice",
        "",
        payload["note"],
        "",
        "This is a learning lab, not a tool for real lending.",
        "",
        f"- Test rows: {payload['n_test']}",
        f"- Seed: {payload['seed']}",
        f"- Thresholds: {payload['threshold_source']}",
        f"- Approval rule: {payload['approval_rule']}",
        "- Cost: approve a bad loan = 5, decline a good loan = 1, correct = 0",
        "- `personal_status_sex` stays excluded from the default features",
        "- Age bands: under 25, 25-34, 35-44, 45+",
        "",
        "The test fold has only 5 `foreign_worker=yes` rows, so that slice is too small for a stable comparison.",
        "",
    ]
    for model in payload["models"]:
        overall = model["overall"]
        lines.extend(
            [
                f"## {model['model']}",
                "",
                f"Cost-minimizing threshold: {model['threshold']:.2f}",
                "",
                (
                    f"Overall: approval rate {_fmt_rate(overall['approval_rate'])}, "
                    f"total cost {overall['total_cost']}, "
                    f"mean cost {overall['mean_cost']:.2f}."
                ),
                "",
                "### Age band",
                "",
                "| Band | n | Bad rate | Approval rate | Total cost | Mean cost |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in model["by_age_band"]:
            lines.append(
                f"| {row['value']} | {row['n']} | {_fmt_rate(row['bad_rate'])} | "
                f"{_fmt_rate(row['approval_rate'])} | {row['total_cost']} | {row['mean_cost']:.2f} |"
            )
        lines.extend(
            [
                "",
                "### foreign_worker",
                "",
                "| Value | n | Bad rate | Approval rate | Total cost | Mean cost |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in model["by_foreign_worker"]:
            lines.append(
                f"| {row['value']} | {row['n']} | {_fmt_rate(row['bad_rate'])} | "
                f"{_fmt_rate(row['approval_rate'])} | {row['total_cost']} | {row['mean_cost']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def write_reports(payload: dict[str, Any] | None = None) -> dict[str, Path]:
    payload = payload or build_fairness_report()
    reports_dir().mkdir(parents=True, exist_ok=True)
    json_path = reports_dir() / "fairness_slice.json"
    md_path = reports_dir() / "fairness_slice.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    md_path.write_text(render_markdown(payload))
    return {"json": json_path, "markdown": md_path}


def main() -> None:
    paths = write_reports()
    print(paths["markdown"].read_text())
    print(f"wrote {paths['json']}")
    print(f"wrote {paths['markdown']}")


if __name__ == "__main__":
    main()
