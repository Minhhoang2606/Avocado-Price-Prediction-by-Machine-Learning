## Kedro Project: Avocado Price Prediction

A production-ready machine learning pipeline for predicting avocado prices,
built with [Kedro](https://kedro.org/) and scikit-learn.

## Project Structure

```
├── conf/               # Configuration: data catalog and parameters
├── data/               # Kedro data layers (raw → models → reporting)
├── notebooks/          # EDA notebooks (Kedro kernel aware)
├── src/                # Pipeline source code (nodes + pipelines)
├── pyproject.toml      # Project metadata and dependencies
└── requirements.txt    # Python dependencies
```

## How to Run

### Install dependencies
```bash
pip install -r requirements.txt
pip install -e .   # Install the project as a package
```

### Run the full pipeline
```bash
kedro run
```

### Run a specific pipeline
```bash
kedro run --pipeline data_processing
kedro run --pipeline data_science
```

### Launch EDA notebook (with Kedro catalog access)
```bash
kedro jupyter notebook
```

## Data Layers

| Layer | Path | Description |
|---|---|---|
| Raw | `data/01_raw/` | Original avocado.csv |
| Primary | `data/03_primary/` | Cleaned & engineered feature table |
| Models | `data/06_models/` | Serialized trained pipeline |
| Reporting | `data/08_reporting/` | Evaluation plots |
