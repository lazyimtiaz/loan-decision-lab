"""Load, decode, and split South German Credit (UCI 573).

This is a learning dataset, not a source for real lending decisions.
`personal_status_sex` is decoded and documented, then left out of the
default feature set.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
TEST_SIZE = 0.2

RAW_GERMAN_COLUMNS = (
    "laufkont",
    "laufzeit",
    "moral",
    "verw",
    "hoehe",
    "sparkont",
    "beszeit",
    "rate",
    "famges",
    "buerge",
    "wohnzeit",
    "verm",
    "alter",
    "weitkred",
    "wohn",
    "bishkred",
    "beruf",
    "pers",
    "telef",
    "gastarb",
    "kredit",
)

COLUMN_NAMES = {
    "laufkont": "status",
    "laufzeit": "duration",
    "moral": "credit_history",
    "verw": "purpose",
    "hoehe": "amount",
    "sparkont": "savings",
    "beszeit": "employment_duration",
    "rate": "installment_rate",
    "famges": "personal_status_sex",
    "buerge": "other_debtors",
    "wohnzeit": "present_residence",
    "verm": "property",
    "alter": "age",
    "weitkred": "other_installment_plans",
    "wohn": "housing",
    "bishkred": "number_credits",
    "beruf": "job",
    "pers": "people_liable",
    "telef": "telephone",
    "gastarb": "foreign_worker",
    "kredit": "credit_risk",
}

COLUMN_DESCRIPTIONS = {
    "status": "Status of the debtor's checking account with the bank.",
    "duration": "Credit duration in months.",
    "credit_history": "History of compliance with previous or concurrent credit contracts.",
    "purpose": "Purpose for which the credit is needed.",
    "amount": "Credit amount in DM (monotonically transformed; original scale unknown).",
    "savings": "Debtor's savings.",
    "employment_duration": "Duration of employment with the current employer.",
    "installment_rate": "Installments as a percentage of disposable income.",
    "personal_status_sex": (
        "Combined sex and marital status. Sex cannot be recovered from every "
        "code: male singles and female non-singles share code 2, and female "
        "widows are not listed separately. Documented here and excluded from "
        "the default feature set."
    ),
    "other_debtors": "Whether another debtor or a guarantor is present.",
    "present_residence": "Years living in the present residence.",
    "property": "Debtor's most valuable property.",
    "age": "Age in years.",
    "other_installment_plans": "Installment plans with providers other than this bank.",
    "housing": "Type of housing.",
    "number_credits": "Number of credits at this bank, including the current one.",
    "job": "Quality of the debtor's job.",
    "people_liable": "Number of people who financially depend on the debtor.",
    "telephone": "Whether a landline is registered in the debtor's name (1970s data).",
    "foreign_worker": "Whether the debtor is a foreign worker.",
    "credit_risk": "Whether the credit contract was complied with (good) or not (bad).",
}

# Labels follow UCI 573 / Grömping (2019). Codes match SouthGermanCredit.asc.
CATEGORY_LABELS: dict[str, dict[int, str]] = {
    "status": {
        1: "no checking account",
        2: "... < 0 DM",
        3: "0<= ... < 200 DM",
        4: "... >= 200 DM / salary for at least 1 year",
    },
    "credit_history": {
        0: "delay in paying off in the past",
        1: "critical account/other credits elsewhere",
        2: "no credits taken/all credits paid back duly",
        3: "existing credits paid back duly till now",
        4: "all credits at this bank paid back duly",
    },
    "purpose": {
        0: "others",
        1: "car (new)",
        2: "car (used)",
        3: "furniture/equipment",
        4: "radio/television",
        5: "domestic appliances",
        6: "repairs",
        7: "education",
        8: "vacation",
        9: "retraining",
        10: "business",
    },
    "savings": {
        1: "unknown/no savings account",
        2: "... <  100 DM",
        3: "100 <= ... <  500 DM",
        4: "500 <= ... < 1000 DM",
        5: "... >= 1000 DM",
    },
    "employment_duration": {
        1: "unemployed",
        2: "< 1 yr",
        3: "1 <= ... < 4 yrs",
        4: "4 <= ... < 7 yrs",
        5: ">= 7 yrs",
    },
    "installment_rate": {
        1: ">= 35",
        2: "25 <= ... < 35",
        3: "20 <= ... < 25",
        4: "< 20",
    },
    "personal_status_sex": {
        1: "male : divorced/separated",
        2: "female : non-single or male : single",
        3: "male : married/widowed",
        4: "female : single",
    },
    "other_debtors": {
        1: "none",
        2: "co-applicant",
        3: "guarantor",
    },
    "present_residence": {
        1: "< 1 yr",
        2: "1 <= ... < 4 yrs",
        3: "4 <= ... < 7 yrs",
        4: ">= 7 yrs",
    },
    "property": {
        1: "unknown / no property",
        2: "car or other",
        3: "building soc. savings agr./life insurance",
        4: "real estate",
    },
    "other_installment_plans": {
        1: "bank",
        2: "stores",
        3: "none",
    },
    "housing": {
        1: "for free",
        2: "rent",
        3: "own",
    },
    "number_credits": {
        1: "1",
        2: "2-3",
        3: "4-5",
        4: ">= 6",
    },
    "job": {
        1: "unemployed/unskilled - non-resident",
        2: "unskilled - resident",
        3: "skilled employee/official",
        4: "manager/self-empl./highly qualif. employee",
    },
    "people_liable": {
        1: "3 or more",
        2: "0 to 2",
    },
    "telephone": {
        1: "no",
        2: "yes (under customer name)",
    },
    "foreign_worker": {
        1: "yes",
        2: "no",
    },
    "credit_risk": {
        0: "bad",
        1: "good",
    },
}

NUMERIC_COLUMNS = ("duration", "amount", "age")
TARGET_COLUMN = "credit_risk"
EXCLUDED_COLUMNS = ("personal_status_sex",)
DEFAULT_FEATURE_COLUMNS = tuple(
    name
    for name in COLUMN_NAMES.values()
    if name != TARGET_COLUMN and name not in EXCLUDED_COLUMNS
)

COST_APPROVE_BAD = 5
COST_DECLINE_GOOD = 1


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def raw_table_path() -> Path:
    return project_root() / "data" / "raw" / "SouthGermanCredit.asc"


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load the space-separated UCI table with original German column names."""
    table_path = path or raw_table_path()
    if not table_path.is_file():
        raise FileNotFoundError(
            f"Missing {table_path}. Run `uv run python data/download.py` first."
        )
    frame = pd.read_csv(table_path, sep=r"\s+")
    missing = [name for name in RAW_GERMAN_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError("Raw table is missing columns: " + ", ".join(missing))
    return frame.loc[:, list(RAW_GERMAN_COLUMNS)].copy()


def decode(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to English and map category codes to labels."""
    decoded = frame.rename(columns=COLUMN_NAMES).copy()
    for column, labels in CATEGORY_LABELS.items():
        unknown = sorted(set(decoded[column].unique()) - set(labels))
        if unknown:
            raise ValueError(f"{column} has unknown codes: {unknown}")
        decoded[column] = decoded[column].map(labels).astype("category")
    for column in NUMERIC_COLUMNS:
        decoded[column] = pd.to_numeric(decoded[column])
    return decoded


def load_decoded(path: Path | None = None) -> pd.DataFrame:
    """Load the raw table and return English names with decoded labels."""
    return decode(load_raw(path))


def default_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the default predictors, excluding personal_status_sex and the target."""
    return frame.loc[:, list(DEFAULT_FEATURE_COLUMNS)].copy()


def split_train_test(
    frame: pd.DataFrame,
    *,
    seed: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split with a fixed seed."""
    train, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=seed,
        stratify=frame[TARGET_COLUMN],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def class_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame[TARGET_COLUMN].value_counts()
    return {
        "good": int(counts.get("good", 0)),
        "bad": int(counts.get("bad", 0)),
        "n": int(len(frame)),
    }


def always_approve_cost(frame: pd.DataFrame) -> dict[str, float | int]:
    """Cost of approving every row: 5 per bad loan, 0 per good loan."""
    counts = class_counts(frame)
    total = COST_APPROVE_BAD * counts["bad"]
    n = counts["n"]
    return {
        "n": n,
        "approved_bad": counts["bad"],
        "approved_good": counts["good"],
        "total_cost": total,
        "mean_cost": (total / n) if n else 0.0,
        "approval_rate": 1.0 if n else 0.0,
        "default_rate_among_approvals": (counts["bad"] / n) if n else 0.0,
    }


def always_decline_cost(frame: pd.DataFrame) -> dict[str, float | int]:
    """Cost of declining every row: 1 per good loan, 0 per bad loan."""
    counts = class_counts(frame)
    total = COST_DECLINE_GOOD * counts["good"]
    n = counts["n"]
    return {
        "n": n,
        "declined_good": counts["good"],
        "declined_bad": counts["bad"],
        "total_cost": total,
        "mean_cost": (total / n) if n else 0.0,
        "approval_rate": 0.0,
    }
