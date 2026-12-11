# Avocado Price Forecasting by Machine Learning

A leak-free, chronologically validated machine learning pipeline for next-week Hass avocado price forecasting across 45 non-overlapping U.S. city markets, built with [Kedro](https://kedro.org/) (`0.19.11`) and scikit-learn.

## Key Engineering Highlights

- **Market-Level Data Hygiene:** Filters out overlapping aggregate tiers (`TotalUS` and 8 macro-regions summing to 100% of `TotalUS`) to retain 45 independent city/metro markets (`15,207` clean weekly rows), preventing volume distortion and double-counting.
- **Gap-Safe Temporal Features:** Reindexes every `(region, type)` series onto a complete weekly Sunday (`W-SUN`) grid before computing backward-looking lags (`1w`, `2w`, `4w`), 4-week rolling statistics, lagged `log1p` volume & non-redundant mix ratios, and cyclical `sin`/`cos` calendar features—preventing shift misalignment on series with missing weeks (`WestTexNewMexico (organic)`).
- **Zero Data Leakage:** Uses a chronological split (`split_date: "2017-08-06"` — 131 training weeks / 34 held-out test weeks), date-grouped `TimeSeriesSplit` cross-validation (5 folds), and scikit-learn `ColumnTransformer` + `Pipeline` encapsulation.
- **Honest Benchmarking & Diagnostics:** Compares 7 models against a Naive Persistence baseline (`y_hat_t = price_lag_1w`), computes time-ordered Ridge Durbin-Watson diagnostics, slices test error by `type` / period / region, and ranks drivers via Permutation Importance.

## Verified Chronological Test Results (`split_date: 2017-08-06`)

| Model | 5-Fold CV RMSE | Train R² | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| Naive Persistence (`price_lag_1w`) | `$0.1883` | `0.8037` | `$0.1166` | `$0.1703` | `0.8206` |
| **Ridge Regression (`alpha=100.0`)** | **`$0.1723`** | `0.8419` | `$0.1166` | **`$0.1590`** | **`0.8436`** |
| Random Forest (Tuned) | `$0.1755` | `0.9049` | **`$0.1157`** | `$0.1609` | `0.8398` |
| HistGradientBoosting (Tuned) | `$0.1754` | `0.8718` | `$0.1167` | `$0.1624` | `0.8368` |
| Random Forest (Default) | `$0.1794` | `0.9786` | `$0.1190` | `$0.1643` | `0.8330` |
| HistGradientBoosting (Default) | `$0.1786` | `0.9053` | `$0.1195` | `$0.1673` | `0.8268` |
| Decision Tree (Default) | `$0.2473` | `1.0000` | `$0.1775` | `$0.2521` | `0.6067` |

- **Leakage Contrast:** Naive random splitting with contemporaneous same-week volumes yields an inflated `R² = 0.8978` (`RMSE = $0.1322`), demonstrating why chronological validation is essential.
- **Time-Ordered Ridge Diagnostics:** Chronological Durbin-Watson `1.6562` (median within-series `1.6560`).

## Project Structure

```text
├── conf/
│   └── base/
│       ├── catalog.yml                  # Kedro DataCatalog layers
│       └── parameters/data_science.yml  # Split date, features, CV & tuning grids
├── data/
│   ├── 01_raw/                          # Original avocado.csv
│   ├── 02_intermediate/                 # Chronological X/y splits & metadata
│   ├── 03_primary/                      # Gap-safe engineered feature table
│   ├── 06_models/                       # Versioned best pipeline & model bundle
│   └── 08_reporting/                    # evaluation_metrics.json & article/*.png
├── notebooks/
│   └── 01_article_walkthrough.ipynb     # Executed end-to-end article walkthrough notebook
├── scripts/
│   └── 01_audit_and_eda.py              # Reproducible dataset audit & EDA figures
├── src/avocado_price_prediction/
│   └── pipelines/
│       ├── data_processing/             # Cleaning, W-SUN reindexing, lag features, split
│       └── data_science/                # Date-grouped CV, tuning, diagnostics, plots
├── pyproject.toml
└── requirements.txt
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Generate Dataset Audit & EDA Figures
```bash
python scripts/01_audit_and_eda.py
```

### 3. Run the Full Kedro Forecasting Pipeline
```bash
kedro run
```

Run an individual pipeline:
```bash
kedro run --pipeline data_processing
kedro run --pipeline data_science
```
