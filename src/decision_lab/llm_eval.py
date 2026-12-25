"""Score the local LLM on a fixed 40-row test sample.

Compares cost with the saved tabular models on the same cases.
This is a learning lab, not a tool for real lending.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from decision_lab.data import (
    RANDOM_SEED,
    TARGET_COLUMN,
    default_feature_frame,
    load_decoded,
    project_root,
    split_train_test,
)
from decision_lab.evaluate import (
    DEFAULT_THRESHOLD,
    approve_mask,
    bad_labels,
    decision_cost,
    good_probabilities,
)
from decision_lab.llm import (
    MODEL_FILENAME,
    MODEL_REPO,
    SAMPLE_SEED,
    SAMPLE_SIZE,
    LocalLLM,
    download_model,
    gguf_path,
)
from decision_lab.train import models_dir as tabular_models_dir
from decision_lab.train import reports_dir

TABULAR_MODELS = ("majority", "logistic_regression", "random_forest")


def sample_test_cases(
    test: pd.DataFrame,
    *,
    n: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
) -> pd.DataFrame:
    """Fixed stratified sample from the held-out test fold."""
    sample, _ = train_test_split(
        test,
        train_size=n,
        random_state=seed,
        stratify=test[TARGET_COLUMN],
    )
    return sample.reset_index(drop=True)


def _tabular_thresholds() -> dict[str, dict[str, float]]:
    metrics_path = reports_dir() / "tabular_metrics.json"
    payload = json.loads(metrics_path.read_text())
    thresholds: dict[str, dict[str, float]] = {}
    for result in payload["models"]:
        thresholds[result["model"]] = {
            "threshold_0_5": DEFAULT_THRESHOLD,
            "cost_min_threshold": float(result["cost_min_threshold"]["threshold"]),
        }
    return thresholds


def score_tabular_on_sample(sample: pd.DataFrame) -> dict[str, Any]:
    y_bad = bad_labels(sample)
    features = default_feature_frame(sample)
    thresholds = _tabular_thresholds()
    scored: dict[str, Any] = {}
    for name in TABULAR_MODELS:
        pipeline = joblib.load(tabular_models_dir() / f"{name}.joblib")
        p_good = good_probabilities(pipeline, features)
        model_scores = {}
        for label, threshold in thresholds[name].items():
            metrics = decision_cost(y_bad, approve_mask(p_good, threshold))
            metrics["threshold"] = threshold
            model_scores[label] = metrics
        scored[name] = model_scores
    return scored


def score_llm_decisions(sample: pd.DataFrame, decisions: list[str]) -> dict[str, Any]:
    approved = np.array([decision == "approve" for decision in decisions], dtype=bool)
    return decision_cost(bad_labels(sample), approved)


def run_llm_eval(*, download: bool = False) -> dict[str, Any]:
    if download or not gguf_path().is_file():
        download_model()

    decoded = load_decoded()
    _, test = split_train_test(decoded, seed=RANDOM_SEED)
    sample = sample_test_cases(test)
    llm = LocalLLM()

    cases: list[dict[str, Any]] = []
    for index, row in sample.iterrows():
        result = llm.decide(row)
        outcome = str(row[TARGET_COLUMN])
        decision = result["decision"]
        if decision == "approve" and outcome == "bad":
            cost = 5
        elif decision == "decline" and outcome == "good":
            cost = 1
        else:
            cost = 0
        cases.append(
            {
                "sample_index": int(index),
                "decision": decision,
                "reason": result["reason"],
                "parse_ok": bool(result["parse_ok"]),
                "outcome": outcome,
                "cost": cost,
            }
        )
        print(
            f"[{index + 1:02d}/{len(sample)}] {decision:7s} "
            f"outcome={outcome:4s} cost={cost} parse_ok={result['parse_ok']}"
        )

    llm_metrics = score_llm_decisions(sample, [case["decision"] for case in cases])
    always_approve = decision_cost(
        bad_labels(sample), np.ones(len(sample), dtype=bool)
    )
    payload = {
        "model": "Qwen2.5-1.5B-Instruct",
        "quantization": "Q4_K_M",
        "repo": MODEL_REPO,
        "filename": MODEL_FILENAME,
        "backend": "llama-cpp-python CPU",
        "sample_size": int(len(sample)),
        "sample_seed": SAMPLE_SEED,
        "split_seed": RANDOM_SEED,
        "sample_class_counts": {
            "good": int((sample[TARGET_COLUMN].astype(str) == "good").sum()),
            "bad": int((sample[TARGET_COLUMN].astype(str) == "bad").sum()),
        },
        "cost": {"approve_bad": 5, "decline_good": 1, "correct": 0},
        "parse_failures": int(sum(1 for case in cases if not case["parse_ok"])),
        "llm": llm_metrics,
        "always_approve": always_approve,
        "tabular": score_tabular_on_sample(sample),
        "cases": cases,
    }
    out_path = reports_dir() / "llm_comparison.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    payload["report_path"] = str(out_path.relative_to(project_root()))
    return payload


def _print_summary(payload: dict[str, Any]) -> None:
    print()
    print(f"sample: {payload['sample_size']} test cases, seed {payload['sample_seed']}")
    print(f"class counts: {payload['sample_class_counts']}")
    print(f"parse failures: {payload['parse_failures']}")
    print(f"LLM cost: {payload['llm']['total_cost']}")
    print(f"always-approve cost: {payload['always_approve']['total_cost']}")
    for name, scores in payload["tabular"].items():
        print(
            f"{name}: cost@0.5={scores['threshold_0_5']['total_cost']}  "
            f"cost@cost-min={scores['cost_min_threshold']['total_cost']}"
        )
    print(f"report: {payload['report_path']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download Qwen2.5-1.5B-Instruct Q4_K_M and/or score a 40-case "
            "local LLM sample. Learning lab only; not for real lending."
        )
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="download the GGUF weights before scoring",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="download the GGUF weights and exit",
    )
    args = parser.parse_args(argv)
    if args.download_only:
        path = download_model()
        print(path)
        return
    _print_summary(run_llm_eval(download=args.download))


if __name__ == "__main__":
    main()
