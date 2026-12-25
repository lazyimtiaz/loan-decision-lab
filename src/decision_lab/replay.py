"""Replay one held-out case: hide the outcome, decide, then score.

This is a learning lab, not a tool for real lending.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import joblib
import pandas as pd

from decision_lab.data import (
    COLUMN_DESCRIPTIONS,
    COST_APPROVE_BAD,
    COST_DECLINE_GOOD,
    DEFAULT_FEATURE_COLUMNS,
    TARGET_COLUMN,
    default_feature_frame,
    load_decoded,
    split_train_test,
)
from decision_lab.evaluate import DEFAULT_THRESHOLD, good_probabilities
from decision_lab.train import models_dir, reports_dir

Decision = Literal["approve", "decline"]
MODEL_NAMES = ("logistic_regression", "random_forest")


@dataclass(frozen=True)
class CaseView:
    index: int
    facts: dict[str, Any]
    outcome: str


@dataclass(frozen=True)
class ModelCall:
    name: str
    p_good: float
    threshold: float
    decision: Decision


def load_test_cases() -> pd.DataFrame:
    _, test = split_train_test(load_decoded())
    return test


def load_models() -> dict[str, Any]:
    models = {}
    for name in MODEL_NAMES:
        path = models_dir() / f"{name}.joblib"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run `uv run python -m decision_lab.train` first."
            )
        models[name] = joblib.load(path)
    return models


def load_thresholds() -> dict[str, float]:
    metrics_path = reports_dir() / "tabular_metrics.json"
    thresholds = {name: DEFAULT_THRESHOLD for name in MODEL_NAMES}
    if not metrics_path.is_file():
        return thresholds
    payload = json.loads(metrics_path.read_text())
    for result in payload.get("models", []):
        name = result.get("model")
        if name in thresholds:
            thresholds[name] = float(result["cost_min_threshold"]["threshold"])
    return thresholds


def case_view(test: pd.DataFrame, index: int) -> CaseView:
    if index < 0 or index >= len(test):
        raise IndexError(f"Case index {index} is outside the test set")
    row = test.iloc[index]
    facts = {column: row[column] for column in DEFAULT_FEATURE_COLUMNS}
    return CaseView(index=index, facts=facts, outcome=str(row[TARGET_COLUMN]))


def fact_table(view: CaseView) -> pd.DataFrame:
    rows = []
    for column in DEFAULT_FEATURE_COLUMNS:
        value = view.facts[column]
        if hasattr(value, "item"):
            value = value.item()
        rows.append(
            {
                "field": column,
                "value": str(value),
                "meaning": COLUMN_DESCRIPTIONS[column],
            }
        )
    return pd.DataFrame(rows)


def model_calls(
    test: pd.DataFrame,
    index: int,
    models: dict[str, Any] | None = None,
    thresholds: dict[str, float] | None = None,
) -> list[ModelCall]:
    models = models or load_models()
    thresholds = thresholds or load_thresholds()
    features = default_feature_frame(test.iloc[[index]])
    calls = []
    for name in MODEL_NAMES:
        p_good = float(good_probabilities(models[name], features)[0])
        threshold = float(thresholds[name])
        decision: Decision = "approve" if p_good >= threshold else "decline"
        calls.append(
            ModelCall(
                name=name,
                p_good=p_good,
                threshold=threshold,
                decision=decision,
            )
        )
    return calls


def decision_cost(decision: Decision, outcome: str) -> int:
    if decision == "approve" and outcome == "bad":
        return COST_APPROVE_BAD
    if decision == "decline" and outcome == "good":
        return COST_DECLINE_GOOD
    return 0


def empty_scoreboard() -> dict[str, dict[str, float | int]]:
    players = ("you", *MODEL_NAMES, "always_approve")
    return {
        player: {
            "cases": 0,
            "total_cost": 0,
            "approvals": 0,
            "approved_bad": 0,
        }
        for player in players
    }


def record_score(
    board: dict[str, dict[str, float | int]],
    player: str,
    decision: Decision,
    outcome: str,
) -> None:
    row = board[player]
    row["cases"] = int(row["cases"]) + 1
    row["total_cost"] = int(row["total_cost"]) + decision_cost(decision, outcome)
    if decision == "approve":
        row["approvals"] = int(row["approvals"]) + 1
        if outcome == "bad":
            row["approved_bad"] = int(row["approved_bad"]) + 1


def scoreboard_frame(board: dict[str, dict[str, float | int]]) -> pd.DataFrame:
    rows = []
    labels = {
        "you": "You",
        "logistic_regression": "Logistic regression",
        "random_forest": "Random forest",
        "always_approve": "Always approve",
    }
    for player, stats in board.items():
        cases = int(stats["cases"])
        approvals = int(stats["approvals"])
        rows.append(
            {
                "player": labels.get(player, player),
                "cases": cases,
                "total_cost": int(stats["total_cost"]),
                "mean_cost": (int(stats["total_cost"]) / cases) if cases else 0.0,
                "approval_rate": (approvals / cases) if cases else 0.0,
                "default_rate_among_approvals": (
                    int(stats["approved_bad"]) / approvals if approvals else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)
