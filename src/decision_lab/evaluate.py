"""Score approve/decline decisions on South German Credit.

Positive class for ranking is `bad` (default). A loan is approved when
P(good) is at least the threshold. This is a learning lab, not a tool
for real lending.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from decision_lab.data import COST_APPROVE_BAD, COST_DECLINE_GOOD, TARGET_COLUMN

DEFAULT_THRESHOLD = 0.5
THRESHOLD_GRID = tuple(round(x, 2) for x in np.linspace(0.0, 1.0, 101))


def bad_labels(frame: pd.DataFrame) -> np.ndarray:
    return (frame[TARGET_COLUMN].astype(str) == "bad").to_numpy()


def good_probabilities(model: Any, features: pd.DataFrame) -> np.ndarray:
    """Return P(good) for each row, using the fitted classifier's class order."""
    classes = [str(label) for label in model.classes_]
    if "good" not in classes:
        raise ValueError(f"Model classes do not include 'good': {classes}")
    proba = model.predict_proba(features)
    return proba[:, classes.index("good")]


def approve_mask(p_good: np.ndarray, threshold: float) -> np.ndarray:
    return p_good >= threshold


def decision_cost(y_bad: np.ndarray, approved: np.ndarray) -> dict[str, float | int]:
    """Apply the lab cost matrix to approve/decline choices."""
    approved = np.asarray(approved, dtype=bool)
    y_bad = np.asarray(y_bad, dtype=bool)
    declined = ~approved
    approve_bad = int(np.sum(approved & y_bad))
    decline_good = int(np.sum(declined & ~y_bad))
    decline_bad = int(np.sum(declined & y_bad))
    approve_good = int(np.sum(approved & ~y_bad))
    n = int(len(y_bad))
    n_bad = int(np.sum(y_bad))
    n_approved = int(np.sum(approved))
    total = COST_APPROVE_BAD * approve_bad + COST_DECLINE_GOOD * decline_good
    return {
        "n": n,
        "approved": n_approved,
        "declined": n - n_approved,
        "approve_bad": approve_bad,
        "decline_good": decline_good,
        "approve_good": approve_good,
        "decline_bad": decline_bad,
        "total_cost": total,
        "mean_cost": (total / n) if n else 0.0,
        "approval_rate": (n_approved / n) if n else 0.0,
        "default_rate_among_approvals": (approve_bad / n_approved) if n_approved else 0.0,
        "recall_bad": (decline_bad / n_bad) if n_bad else 0.0,
    }


def roc_auc_bad(y_bad: np.ndarray, p_good: np.ndarray) -> float:
    """ROC-AUC for ranking defaults. Constant scores return 0.5."""
    y_bad = np.asarray(y_bad, dtype=bool)
    p_bad = 1.0 - np.asarray(p_good, dtype=float)
    if y_bad.min() == y_bad.max():
        return 0.5
    if np.allclose(p_bad, p_bad[0]):
        return 0.5
    return float(roc_auc_score(y_bad, p_bad))


def score_at_threshold(
    y_bad: np.ndarray,
    p_good: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    metrics = decision_cost(y_bad, approve_mask(p_good, threshold))
    metrics["threshold"] = float(threshold)
    metrics["roc_auc"] = roc_auc_bad(y_bad, p_good)
    return metrics


def sweep_thresholds(
    y_bad: np.ndarray,
    p_good: np.ndarray,
    thresholds: tuple[float, ...] = THRESHOLD_GRID,
) -> list[dict[str, float | int]]:
    return [score_at_threshold(y_bad, p_good, threshold) for threshold in thresholds]


def choose_cost_threshold(
    y_bad: np.ndarray,
    p_good: np.ndarray,
    thresholds: tuple[float, ...] = THRESHOLD_GRID,
) -> dict[str, float | int]:
    """Pick the training-fold threshold with the lowest cost.

    Ties go to higher recall on bad loans, then to the threshold closest to 0.5.
    """
    scored = sweep_thresholds(y_bad, p_good, thresholds)
    return min(
        scored,
        key=lambda row: (
            row["total_cost"],
            -float(row["recall_bad"]),
            abs(float(row["threshold"]) - DEFAULT_THRESHOLD),
        ),
    )
