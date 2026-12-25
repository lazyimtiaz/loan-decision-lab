"""Train majority, logistic regression, and random forest pipelines.

Uses the existing stratified split and seed. `personal_status_sex` stays
out of the default feature set. This is a learning lab, not a tool for
real lending.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from decision_lab.data import (
    DEFAULT_FEATURE_COLUMNS,
    EXCLUDED_COLUMNS,
    NUMERIC_COLUMNS,
    RANDOM_SEED,
    TARGET_COLUMN,
    default_feature_frame,
    load_decoded,
    project_root,
    split_train_test,
)
from decision_lab.evaluate import (
    DEFAULT_THRESHOLD,
    bad_labels,
    choose_cost_threshold,
    good_probabilities,
    score_at_threshold,
)

CATEGORICAL_FEATURES = tuple(
    name for name in DEFAULT_FEATURE_COLUMNS if name not in NUMERIC_COLUMNS
)


def reports_dir() -> Path:
    return project_root() / "reports"


def models_dir() -> Path:
    return reports_dir() / "models"


def make_preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(NUMERIC_COLUMNS)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )


def make_pipeline(estimator: Any, *, scale_numeric: bool) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )


def build_models(seed: int = RANDOM_SEED) -> dict[str, Pipeline]:
    return {
        "majority": make_pipeline(
            DummyClassifier(strategy="prior", random_state=seed),
            scale_numeric=False,
        ),
        "logistic_regression": make_pipeline(
            LogisticRegression(max_iter=1000, random_state=seed),
            scale_numeric=True,
        ),
        "random_forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                random_state=seed,
                n_jobs=1,
            ),
            scale_numeric=False,
        ),
    }


def _xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features = default_feature_frame(frame)
    if "personal_status_sex" in features.columns:
        raise RuntimeError("personal_status_sex leaked into the default feature set")
    target = frame[TARGET_COLUMN].astype(str)
    return features, target


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, Any]:
    x_train, y_train = _xy(train)
    x_test, _ = _xy(test)
    pipeline.fit(x_train, y_train)

    train_bad = bad_labels(train)
    test_bad = bad_labels(test)
    train_p_good = good_probabilities(pipeline, x_train)
    test_p_good = good_probabilities(pipeline, x_test)

    chosen = choose_cost_threshold(train_bad, train_p_good)
    chosen_threshold = float(chosen["threshold"])
    return {
        "model": name,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "features": list(DEFAULT_FEATURE_COLUMNS),
        "excluded_features": list(EXCLUDED_COLUMNS),
        "threshold_0_5": {
            "train": score_at_threshold(train_bad, train_p_good, DEFAULT_THRESHOLD),
            "test": score_at_threshold(test_bad, test_p_good, DEFAULT_THRESHOLD),
        },
        "cost_min_threshold": {
            "chosen_on": "train",
            "threshold": chosen_threshold,
            "train": score_at_threshold(train_bad, train_p_good, chosen_threshold),
            "test": score_at_threshold(test_bad, test_p_good, chosen_threshold),
        },
    }


def train_and_evaluate(seed: int = RANDOM_SEED) -> dict[str, Any]:
    decoded = load_decoded()
    train, test = split_train_test(decoded, seed=seed)
    models = build_models(seed)
    results = []
    models_dir().mkdir(parents=True, exist_ok=True)

    for name, pipeline in models.items():
        result = evaluate_model(name, pipeline, train, test)
        model_path = models_dir() / f"{name}.joblib"
        joblib.dump(pipeline, model_path, compress=3)
        result["model_path"] = str(model_path.relative_to(project_root()))
        results.append(result)

    payload = {
        "seed": seed,
        "positive_class_for_auc": "bad",
        "approval_rule": "approve when P(good) >= threshold",
        "recall_bad": "share of actual bad loans that were declined",
        "cost": {
            "approve_bad": 5,
            "decline_good": 1,
            "correct": 0,
        },
        "models": results,
    }
    metrics_path = reports_dir() / "tabular_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n")
    payload["metrics_path"] = str(metrics_path.relative_to(project_root()))
    return payload


def _print_summary(payload: dict[str, Any]) -> None:
    print(f"seed: {payload['seed']}")
    print(f"metrics: {payload['metrics_path']}")
    for result in payload["models"]:
        test_default = result["threshold_0_5"]["test"]
        test_tuned = result["cost_min_threshold"]["test"]
        print()
        print(result["model"])
        print(f"  saved: {result['model_path']}")
        print(
            "  test @ 0.5: "
            f"AUC={test_default['roc_auc']:.3f}  "
            f"recall_bad={test_default['recall_bad']:.3f}  "
            f"cost={test_default['total_cost']}"
        )
        print(
            "  test @ cost-min "
            f"(t={result['cost_min_threshold']['threshold']:.2f} from train): "
            f"AUC={test_tuned['roc_auc']:.3f}  "
            f"recall_bad={test_tuned['recall_bad']:.3f}  "
            f"cost={test_tuned['total_cost']}"
        )


def main() -> None:
    _print_summary(train_and_evaluate())


if __name__ == "__main__":
    main()
