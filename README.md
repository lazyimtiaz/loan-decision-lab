# Loan Decision Lab

A small, local learning lab around the public South German Credit dataset. You hide a historical loan outcome, decide approve or decline, then score that choice against what actually happened.

**This is a learning lab, not a tool for real lending.** The rows come from a 1970s German bank, bad loans are oversampled, and every applicant in the table was already approved. Do not use this project, its models, or its scores to make credit decisions about real people.

## What this scaffold includes

This repository currently holds the project skeleton:

- Python 3.12 managed with [uv](https://docs.astral.sh/uv/)
- Package layout under `src/decision_lab/`
- A download path for South German Credit (UCI id 573)

Data loading, model training, the Streamlit replay UI, the local LLM, and the fairness report come in later work.

## Setup

Python 3.12 is required.

```bash
uv sync
```

## Download the dataset

South German Credit is UCI Machine Learning Repository dataset 573. The download script fetches the public zip and writes the raw files under `data/raw/`:

```bash
uv run python data/download.py
```

That command saves:

- `data/raw/SouthGermanCredit.asc` — space-separated table, 1,000 rows
- `data/raw/codetable.txt` — category codes and labels
- `data/raw/read_SouthGermanCredit.R` — the donor's R reader

Re-run with `--force` to download again. Source page: [South German Credit](https://archive.ics.uci.edu/dataset/573/south+german+credit+update). Direct archive: `https://archive.ics.uci.edu/static/public/573/south+german+credit+update.zip`.

This is the corrected version of the older Statlog German Credit table, which has known coding errors.

## Dataset citation

South German Credit [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5QG88.

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Please also cite the correction note that documents the coding and background:

Grömping, U. (2019). South German Credit Data: Correcting a Widely Used Data Set. Report 4/2019, Reports in Mathematics, Physics and Chemistry, Department II, Beuth University of Applied Sciences Berlin. https://www1.beuth-hochschule.de/FB_II/reports/Report-2019-004.pdf

## Planned layout

- `README.md` — how to run the lab, dataset citation, and the “not for real lending” note
- `pyproject.toml` — pandas, scikit-learn, matplotlib, streamlit, llama-cpp-python
- `data/` — download script for UCI 573
- `src/decision_lab/` — package for later loading, training, evaluation, replay, and LLM helpers
- `app.py` — Streamlit replay UI (later)
- `notebooks/` — exploration notebook (later)
- `reports/` — saved metrics from a full eval run (later)
