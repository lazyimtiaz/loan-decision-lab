# Loan Decision Lab

A small, local learning lab around the public South German Credit dataset. You hide a historical loan outcome, decide approve or decline, then score that choice against what actually happened.

**This is a learning lab, not a tool for real lending.** The rows come from a 1970s German bank, bad loans are oversampled, and every applicant in the table was already approved. Do not use this project, its models, or its scores to make credit decisions about real people.

## What this repository includes

- Python 3.12 managed with [uv](https://docs.astral.sh/uv/)
- Package layout under `src/decision_lab/`
- A download path for South German Credit (UCI id 573)
- Data loading, label decoding, and a fixed-seed train/test split in `src/decision_lab/data.py`
- An exploration notebook at `notebooks/01_explore.ipynb`
- Tabular training in `src/decision_lab/train.py` and scoring in `src/decision_lab/evaluate.py`
- Local Qwen2.5-1.5B-Instruct decisions in `src/decision_lab/llm.py`
- A Streamlit replay UI in `app.py` and `src/decision_lab/replay.py`
- A test-set fairness slice in `reports/fairness_slice.md`

`personal_status_sex` is decoded and documented. It stays out of the default feature set.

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

## Load and explore

```bash
uv sync --group notebook
uv run python -c "from decision_lab.data import load_decoded, class_counts; print(class_counts(load_decoded()))"
uv run --group notebook jupyter notebook notebooks/01_explore.ipynb
```

The loader maps the German column codes to English labels. The train/test split uses seed `42` and keeps the 70/30 good/bad balance.

## Train tabular models

```bash
uv run python -m decision_lab.train
```

This fits a majority baseline, logistic regression, and a random forest on the default features. It writes fitted pipelines to `reports/models/` and metrics to `reports/tabular_metrics.json`. Scores include ROC-AUC, recall on bad loans, and cost at threshold 0.5, plus a threshold chosen on the training fold to minimize cost.

## Replay held-out cases

```bash
uv run streamlit run app.py
```

Pick a test-set case, read the applicant facts, and approve or decline. The outcome stays hidden until you decide. Then the app shows logistic and forest probabilities, the true outcome, and running scores for you versus the models.

## Run the local LLM

This machine uses CPU llama.cpp. No paid APIs.

```bash
uv run python -m decision_lab.llm
uv run python -m decision_lab.llm_eval
```

The first command downloads Qwen2.5-1.5B-Instruct Q4_K_M into `models/`. The weights stay gitignored. The second command scores a fixed sample of 40 test cases and writes `reports/llm_comparison.json`, including cost against the saved tabular models.

## Fairness slice

```bash
uv run python -m decision_lab.fairness
```

On the test set, this reports approval rate and cost by age band and by `foreign_worker`, using each model's saved cost-minimizing threshold. It is a check on the lab, not a production fairness audit.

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
- `src/decision_lab/data.py` — load, decode categoricals, train/test split with a fixed seed
- `src/decision_lab/train.py` — majority baseline, logistic regression, random forest
- `src/decision_lab/evaluate.py` — ROC-AUC, recall on bad loans, cost-matrix score, threshold sweep
- `src/decision_lab/llm.py` — case brief, local llama.cpp call, JSON `{decision, reason}`
- `src/decision_lab/replay.py` — one case: features, your choice, model choices, hidden outcome
- `app.py` — Streamlit replay UI
- `notebooks/01_explore.ipynb` — class balance, a few columns, cost of always-approve
- `reports/` — saved metrics, fitted tabular pipelines, the LLM comparison, and the fairness slice
