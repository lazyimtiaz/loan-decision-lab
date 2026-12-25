"""Local Qwen2.5-1.5B-Instruct decisions for South German Credit cases.

The model reads a short case brief with no outcome and must return JSON
`{decision, reason}`. This is a learning lab, not a tool for real lending.
No paid APIs are used.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from decision_lab.data import (
    COLUMN_DESCRIPTIONS,
    DEFAULT_FEATURE_COLUMNS,
    EXCLUDED_COLUMNS,
    TARGET_COLUMN,
    project_root,
)

MODEL_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
MODEL_FILENAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/"
    "resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
)
SAMPLE_SIZE = 40
SAMPLE_SEED = 42
N_CTX = 2048
MAX_TOKENS = 160
USER_AGENT = "loan-decision-lab/0.1 (local educational GGUF download)"

SYSTEM_PROMPT = """You are scoring historical loan applications for a learning lab.
This is not a real lending decision.
Read the case facts. The repayment outcome is hidden.
Reply with a single JSON object and nothing else:
{"decision": "approve" or "decline", "reason": "one short sentence"}
Approve only if the facts suggest the loan is likely to be repaid.
"""


def models_dir() -> Path:
    return project_root() / "models"


def gguf_path() -> Path:
    return models_dir() / MODEL_FILENAME


def download_model(*, force: bool = False) -> Path:
    """Download Qwen2.5-1.5B-Instruct Q4_K_M if it is not already present."""
    path = gguf_path()
    if path.is_file() and path.stat().st_size > 0 and not force:
        return path
    models_dir().mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": USER_AGENT})
    tmp_path = path.with_suffix(".gguf.partial")
    try:
        with urllib.request.urlopen(request, timeout=120) as response, tmp_path.open(
            "wb"
        ) as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    except urllib.error.URLError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise SystemExit(f"Failed to download {MODEL_URL}: {exc}") from exc
    tmp_path.replace(path)
    return path


def row_to_brief(row: pd.Series) -> str:
    """Turn one decoded row into a short case brief with no outcome."""
    lines = [
        "Historical loan application. Outcome is hidden.",
        "Decide approve or decline from these facts:",
    ]
    for column in DEFAULT_FEATURE_COLUMNS:
        value = row[column]
        description = COLUMN_DESCRIPTIONS[column]
        lines.append(f"- {column}: {value} ({description})")
    omitted = ", ".join((*EXCLUDED_COLUMNS, TARGET_COLUMN))
    lines.append(f"Omitted fields: {omitted}.")
    return "\n".join(lines)


def parse_decision(text: str) -> dict[str, str]:
    """Parse `{decision, reason}` from model text, including fenced JSON."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"No JSON object in model output: {text!r}")
        cleaned = cleaned[start : end + 1]
    payload = json.loads(cleaned)
    decision = str(payload.get("decision", "")).strip().lower()
    reason = str(payload.get("reason", "")).strip()
    if decision not in {"approve", "decline"}:
        raise ValueError(f"decision must be approve or decline, got {decision!r}")
    if not reason:
        raise ValueError("reason is empty")
    return {"decision": decision, "reason": reason}


class LocalLLM:
    """CPU llama.cpp wrapper around the local Q4_K_M GGUF."""

    def __init__(self, model_path: Path | None = None) -> None:
        from llama_cpp import Llama

        path = model_path or gguf_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run `uv run python -m decision_lab.llm --download`."
            )
        self.model_path = path
        self._llm = Llama(
            model_path=str(path),
            n_ctx=N_CTX,
            n_gpu_layers=0,
            verbose=False,
        )

    def complete(self, brief: str) -> str:
        result = self._llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": brief},
            ],
            temperature=0.0,
            max_tokens=MAX_TOKENS,
        )
        return str(result["choices"][0]["message"]["content"])

    def decide(self, row: pd.Series, *, retries: int = 1) -> dict[str, Any]:
        brief = row_to_brief(row)
        last_error = ""
        raw = ""
        for _ in range(retries + 1):
            raw = self.complete(brief)
            try:
                parsed = parse_decision(raw)
                parsed["raw"] = raw
                parsed["parse_ok"] = True
                return parsed
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = str(exc)
        return {
            "decision": "decline",
            "reason": f"Unparseable model output; defaulted to decline. {last_error}",
            "raw": raw,
            "parse_ok": False,
        }


def main() -> None:
    path = download_model()
    print(f"{MODEL_REPO} {MODEL_FILENAME}")
    print(path)


if __name__ == "__main__":
    main()
