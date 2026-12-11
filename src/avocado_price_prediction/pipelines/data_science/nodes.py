"""
Model training, hyperparameter tuning, and evaluation nodes for Avocado Price Forecasting.

All scaling and encoding steps are encapsulated inside scikit-learn Pipelines,
cross-validation uses date-grouped TimeSeriesSplit to prevent same-week leakage,
and evaluation outputs benchmark tables, time-ordered residual diagnostics,
error slicing, permutation importances, and publication-ready charts.
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    TimeSeriesSplit,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.stats.stattools import durbin_watson

logger = logging.getLogger(__name__)

WORKSPACE_FIG_DIR = Path("data/08_reporting/article")


def _save_fig_everywhere(fig: plt.Figure, filename: str, legacy_path: Path | None = None) -> None:
    """
    Save a matplotlib figure to the repository reporting directory and optionally
    to a legacy path for backward compatibility, then close the figure handle.
    """
    WORKSPACE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(WORKSPACE_FIG_DIR / filename, dpi=160, bbox_inches="tight")
    if legacy_path is not None:
        legacy_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(legacy_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_linear_preprocessor(
    numerical_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """
    Build a ColumnTransformer for linear models that standardizes numerical features
    and one-hot encodes categorical features with the first category dropped.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            (
                "cat",
                OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )


def build_tree_preprocessor(
    numerical_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """
    Build a ColumnTransformer for tree-based models that passes numerical features
    through unchanged and applies full one-hot encoding to categorical features.
    """
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", numerical_features),
            (
                "cat",
                OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )


def make_date_based_cv_splits(
    dates: pd.Series,
    n_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create TimeSeriesSplit folds over sorted unique weekly dates so that all
    markets observed in a given week always stay on the same side (train or val),
    eliminating cross-market same-week leakage during cross-validation.
    """
    date_series = pd.to_datetime(dates).reset_index(drop=True)
    unique_dates = np.sort(date_series.unique())
    tscv = TimeSeriesSplit(n_splits=n_splits)

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for tr_date_idx, val_date_idx in tscv.split(unique_dates):
        tr_dates = set(unique_dates[tr_date_idx])
        val_dates = set(unique_dates[val_date_idx])
        tr_rows = np.where(date_series.isin(tr_dates))[0]
        val_rows = np.where(date_series.isin(val_dates))[0]
        splits.append((tr_rows, val_rows))
    return splits


def _run_leakage_contrast_experiment(
    raw_data: pd.DataFrame,
    excluded_regions: List[str],
    random_state: int,
) -> Dict[str, float]:
    """
    Run a controlled contrast experiment measuring how a naive random 80/20 split
    with same-week volume features inflates apparent test accuracy compared with
    honest chronological forecasting.
    """
    df = raw_data.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[~df["region"].isin(excluded_regions)].drop(columns=["Unnamed: 0"], errors="ignore")
    df["month"] = df["Date"].dt.month
    df["day"] = df["Date"].dt.day

    num_cols = [
        "Total Volume", "4046", "4225", "4770",
        "Total Bags", "Small Bags", "Large Bags", "XLarge Bags",
        "year", "month", "day",
    ]
    cat_cols = ["type", "region"]
    X = df[num_cols + cat_cols]
    y = df["AveragePrice"]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=random_state)
    pipe = Pipeline(
        [
            ("preprocessor", build_tree_preprocessor(num_cols, cat_cols)),
            ("regressor", RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)),
        ]
    )
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)

    return {
        "random_split_mae": float(mean_absolute_error(y_te, y_pred)),
        "random_split_rmse": float(root_mean_squared_error(y_te, y_pred)),
        "random_split_r2": float(r2_score(y_te, y_pred)),
    }


def train_models(
    raw_data: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_meta: pd.DataFrame,
    excluded_regions: List[str],
    numerical_features: List[str],
    categorical_features: List[str],
    cv_splits: int,
    ridge_alphas: List[float],
    rf_param_grid: Dict[str, Any],
    rf_n_iter: int,
    hgb_param_grid: Dict[str, Any],
    hgb_n_iter: int,
    random_state: int,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Train and cross-validate 7 benchmark models (Naive Persistence, Ridge,
    Decision Tree, Random Forest Default/Tuned, HistGradientBoosting Default/Tuned)
    using date-grouped TimeSeriesSplit CV, and return the best pipeline by CV RMSE.
    """
    if isinstance(y_train, pd.DataFrame):
        y_train = y_train.squeeze()

    leakage_contrast = _run_leakage_contrast_experiment(raw_data, excluded_regions, random_state)
    logger.info(
        f"Leakage contrast experiment (random split + same-week volumes): "
        f"RMSE=${leakage_contrast['random_split_rmse']:.4f}, R2={leakage_contrast['random_split_r2']:.4f}"
    )

    cv_indices = make_date_based_cv_splits(train_meta["Date"], n_splits=cv_splits)
    linear_prep = build_linear_preprocessor(numerical_features, categorical_features)
    tree_prep = build_tree_preprocessor(numerical_features, categorical_features)
    scoring = {"rmse": "neg_root_mean_squared_error", "r2": "r2"}

    # 1. Naive Persistence Baseline (predicts next week's price equals this week's price)
    naive_cv_rmses, naive_cv_r2s = [], []
    for _, val_idx in cv_indices:
        y_val = y_train.iloc[val_idx]
        y_val_pred = X_train.iloc[val_idx]["price_lag_1w"]
        naive_cv_rmses.append(root_mean_squared_error(y_val, y_val_pred))
        naive_cv_r2s.append(r2_score(y_val, y_val_pred))

    cv_summary: Dict[str, Dict[str, Any]] = {
        "Naive Persistence": {
            "cv_rmse": float(np.mean(naive_cv_rmses)),
            "cv_r2": float(np.mean(naive_cv_r2s)),
            "best_params": {"rule": "y_hat_t = price_lag_1w"},
        }
    }
    models: Dict[str, Pipeline] = {}

    # 2. Ridge Regression (GridSearchCV over L2 alpha)
    ridge_pipe = Pipeline([("preprocessor", linear_prep), ("regressor", Ridge())])
    ridge_search = GridSearchCV(
        estimator=ridge_pipe,
        param_grid={"regressor__alpha": ridge_alphas},
        cv=cv_indices,
        scoring=scoring,
        refit="rmse",
        n_jobs=-1,
    )
    ridge_search.fit(X_train, y_train)
    models["Ridge Regression"] = ridge_search.best_estimator_
    cv_summary["Ridge Regression"] = {
        "cv_rmse": float(-ridge_search.cv_results_["mean_test_rmse"][ridge_search.best_index_]),
        "cv_r2": float(ridge_search.cv_results_["mean_test_r2"][ridge_search.best_index_]),
        "best_params": {k.replace("regressor__", ""): v for k, v in ridge_search.best_params_.items()},
    }

    # 3. Decision Tree Regressor (unconstrained depth to illustrate variance/overfitting)
    dt_pipe = Pipeline(
        [("preprocessor", tree_prep), ("regressor", DecisionTreeRegressor(random_state=random_state))]
    )
    dt_cv = cross_validate(dt_pipe, X_train, y_train, cv=cv_indices, scoring=scoring, n_jobs=-1)
    dt_pipe.fit(X_train, y_train)
    models["Decision Tree"] = dt_pipe
    cv_summary["Decision Tree"] = {
        "cv_rmse": float(-np.mean(dt_cv["test_rmse"])),
        "cv_r2": float(np.mean(dt_cv["test_r2"])),
        "best_params": {"max_depth": None, "min_samples_leaf": 1},
    }

    # 4. Random Forest (Default)
    rf_def_pipe = Pipeline(
        [
            ("preprocessor", tree_prep),
            ("regressor", RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)),
        ]
    )
    rf_def_cv = cross_validate(rf_def_pipe, X_train, y_train, cv=cv_indices, scoring=scoring, n_jobs=-1)
    rf_def_pipe.fit(X_train, y_train)
    models["Random Forest (Default)"] = rf_def_pipe
    cv_summary["Random Forest (Default)"] = {
        "cv_rmse": float(-np.mean(rf_def_cv["test_rmse"])),
        "cv_r2": float(np.mean(rf_def_cv["test_r2"])),
        "best_params": {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    }

    # 5. Random Forest (Tuned via RandomizedSearchCV)
    logger.info("Tuning Random Forest with Date-Grouped TimeSeriesSplit...")
    rf_search = RandomizedSearchCV(
        estimator=Pipeline(
            [
                ("preprocessor", tree_prep),
                ("regressor", RandomForestRegressor(random_state=random_state, n_jobs=-1)),
            ]
        ),
        param_distributions=rf_param_grid,
        n_iter=rf_n_iter,
        cv=cv_indices,
        scoring=scoring,
        refit="rmse",
        random_state=random_state,
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    models["Random Forest (Tuned)"] = rf_search.best_estimator_
    cv_summary["Random Forest (Tuned)"] = {
        "cv_rmse": float(-rf_search.cv_results_["mean_test_rmse"][rf_search.best_index_]),
        "cv_r2": float(rf_search.cv_results_["mean_test_r2"][rf_search.best_index_]),
        "best_params": {k.replace("regressor__", ""): v for k, v in rf_search.best_params_.items()},
    }

    # 6. HistGradientBoosting (Default)
    hgb_def_pipe = Pipeline(
        [
            ("preprocessor", tree_prep),
            ("regressor", HistGradientBoostingRegressor(random_state=random_state)),
        ]
    )
    hgb_def_cv = cross_validate(hgb_def_pipe, X_train, y_train, cv=cv_indices, scoring=scoring, n_jobs=-1)
    hgb_def_pipe.fit(X_train, y_train)
    models["HistGradientBoosting (Default)"] = hgb_def_pipe
    cv_summary["HistGradientBoosting (Default)"] = {
        "cv_rmse": float(-np.mean(hgb_def_cv["test_rmse"])),
        "cv_r2": float(np.mean(hgb_def_cv["test_r2"])),
        "best_params": {"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 20},
    }

    # 7. HistGradientBoosting (Tuned via RandomizedSearchCV)
    logger.info("Tuning HistGradientBoosting with Date-Grouped TimeSeriesSplit...")
    hgb_search = RandomizedSearchCV(
        estimator=Pipeline(
            [
                ("preprocessor", tree_prep),
                ("regressor", HistGradientBoostingRegressor(random_state=random_state)),
            ]
        ),
        param_distributions=hgb_param_grid,
        n_iter=hgb_n_iter,
        cv=cv_indices,
        scoring=scoring,
        refit="rmse",
        random_state=random_state,
        n_jobs=-1,
    )
    hgb_search.fit(X_train, y_train)
    models["HistGradientBoosting (Tuned)"] = hgb_search.best_estimator_
    cv_summary["HistGradientBoosting (Tuned)"] = {
        "cv_rmse": float(-hgb_search.cv_results_["mean_test_rmse"][hgb_search.best_index_]),
        "cv_r2": float(hgb_search.cv_results_["mean_test_r2"][hgb_search.best_index_]),
        "best_params": {k.replace("regressor__", ""): v for k, v in hgb_search.best_params_.items()},
    }

    # Select the winning model solely by lowest date-grouped CV RMSE
    winner_name = min(models.keys(), key=lambda m: cv_summary[m]["cv_rmse"])
    best_model_pipeline = models[winner_name]

    logger.info(
        f"Winning model by CV RMSE: {winner_name} "
        f"(CV RMSE=${cv_summary[winner_name]['cv_rmse']:.4f}, CV R2={cv_summary[winner_name]['cv_r2']:.4f})"
    )

    bundle = {
        "models": models,
        "cv_summary": cv_summary,
        "winner_name": winner_name,
        "leakage_contrast": leakage_contrast,
    }
    return best_model_pipeline, bundle


def _compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute standard regression metrics (MAE, RMSE, R2) for a prediction vector.
    """
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_model(
    trained_models_bundle: Dict[str, Any],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    random_state: int,
) -> Dict[str, Any]:
    """
    Evaluate all 7 models on Train and chronological Test sets, compute time-ordered
    Ridge residual diagnostics, slice test errors by type/period/region, run Permutation
    Importance on the winning pipeline, and save 3 diagnostic figures.
    """
    if isinstance(y_train, pd.DataFrame):
        y_train = y_train.squeeze()
    if isinstance(y_test, pd.DataFrame):
        y_test = y_test.squeeze()

    test_meta = test_meta.copy()
    test_meta["Date"] = pd.to_datetime(test_meta["Date"])

    models: Dict[str, Pipeline] = trained_models_bundle["models"]
    cv_summary: Dict[str, Dict[str, Any]] = trained_models_bundle["cv_summary"]
    winner_name: str = trained_models_bundle["winner_name"]
    leakage_contrast: Dict[str, float] = trained_models_bundle["leakage_contrast"]

    # --- 1. Train vs. Test Benchmark Across All 7 Models ---
    benchmark_results: Dict[str, Dict[str, Any]] = {}
    naive_tr_pred = X_train["price_lag_1w"].to_numpy()
    naive_te_pred = X_test["price_lag_1w"].to_numpy()
    benchmark_results["Naive Persistence"] = {
        "cv_rmse": cv_summary["Naive Persistence"]["cv_rmse"],
        "cv_r2": cv_summary["Naive Persistence"]["cv_r2"],
        "train": _compute_metrics(y_train, naive_tr_pred),
        "test": _compute_metrics(y_test, naive_te_pred),
        "best_params": cv_summary["Naive Persistence"]["best_params"],
    }

    test_predictions: Dict[str, np.ndarray] = {"Naive Persistence": naive_te_pred}
    for name, pipe in models.items():
        y_tr_pred = pipe.predict(X_train)
        y_te_pred = pipe.predict(X_test)
        test_predictions[name] = y_te_pred
        benchmark_results[name] = {
            "cv_rmse": cv_summary[name]["cv_rmse"],
            "cv_r2": cv_summary[name]["cv_r2"],
            "train": _compute_metrics(y_train, y_tr_pred),
            "test": _compute_metrics(y_test, y_te_pred),
            "best_params": cv_summary[name]["best_params"],
        }

    # --- 2. Time-Ordered Ridge Residual Diagnostics ---
    ridge_pred = test_predictions["Ridge Regression"]
    diag_df = test_meta.copy()
    diag_df["y_true"] = y_test.to_numpy()
    diag_df["y_pred"] = ridge_pred
    diag_df["residual"] = diag_df["y_true"] - diag_df["y_pred"]
    diag_df = diag_df.sort_values(["Date", "region", "type"]).reset_index(drop=True)

    overall_dw = float(durbin_watson(diag_df["residual"]))
    series_dws = [
        float(durbin_watson(grp.sort_values("Date")["residual"]))
        for _, grp in diag_df.groupby(["region", "type"])
        if len(grp) >= 5
    ]
    median_series_dw = float(np.median(series_dws))
    logger.info(
        f"Time-ordered Ridge diagnostics | Overall DW={overall_dw:.4f} | "
        f"Median within-series DW={median_series_dw:.4f}"
    )

    # --- 3. Error Slicing for the Winning Model ---
    winner_pred = test_predictions[winner_name]
    err_df = test_meta.copy()
    err_df["y_true"] = y_test.to_numpy()
    err_df["y_pred"] = winner_pred

    type_slices = {}
    for avo_type, grp in err_df.groupby("type"):
        type_slices[avo_type] = _compute_metrics(grp["y_true"], grp["y_pred"].to_numpy())

    reg_rows = []
    for reg, grp in err_df.groupby("region"):
        m = _compute_metrics(grp["y_true"], grp["y_pred"].to_numpy())
        m["region"] = reg
        reg_rows.append(m)
    reg_df = pd.DataFrame(reg_rows).sort_values("rmse")
    easiest_regions = reg_df.head(5).to_dict(orient="records")
    hardest_regions = reg_df.tail(5).sort_values("rmse", ascending=False).to_dict(orient="records")

    peak_mask = err_df["Date"] <= pd.Timestamp("2017-10-29")
    period_slices = {
        "Aug-Oct 2017 (Peak & Transition)": _compute_metrics(
            err_df.loc[peak_mask, "y_true"], err_df.loc[peak_mask, "y_pred"].to_numpy()
        ),
        "Nov 2017-Mar 2018 (Normalization)": _compute_metrics(
            err_df.loc[~peak_mask, "y_true"], err_df.loc[~peak_mask, "y_pred"].to_numpy()
        ),
    }

    # --- 4. Permutation Importance on the Held-Out Test Set ---
    winner_pipe = models[winner_name]
    perm = permutation_importance(
        winner_pipe,
        X_test,
        y_test,
        n_repeats=10,
        scoring="neg_root_mean_squared_error",
        random_state=random_state,
        n_jobs=-1,
    )
    perm_df = (
        pd.DataFrame(
            {
                "feature": list(X_test.columns),
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # --- 5. Generate and Save 3 Diagnostic & Explainability Figures ---
    sns.set_theme(style="whitegrid", context="notebook")

    # Figure 5: Random Split Leakage Contrast vs. Chronological Test Benchmarks
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    contrast_labels = ["Random Split\n(Same-Week Leakage)", f"Chronological Split\n({winner_name})"]
    contrast_r2 = [
        leakage_contrast["random_split_r2"],
        benchmark_results[winner_name]["test"]["r2"],
    ]
    contrast_rmse = [
        leakage_contrast["random_split_rmse"],
        benchmark_results[winner_name]["test"]["rmse"],
    ]
    bar_colors = ["#d95f02", "#1f77b4"]
    bars = axes[0].bar(contrast_labels, contrast_r2, color=bar_colors, width=0.52)
    for bar, r2_val, rmse_val in zip(bars, contrast_r2, contrast_rmse):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            r2_val + 0.02,
            f"R² = {r2_val:.3f}\n(RMSE: ${rmse_val:.3f})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Test R² Score", fontsize=11)
    axes[0].set_title("Random Split Leakage vs. Honest Chronological Split", fontsize=12, fontweight="bold")

    model_order = sorted(benchmark_results.keys(), key=lambda m: benchmark_results[m]["test"]["rmse"], reverse=True)
    rmses = [benchmark_results[m]["test"]["rmse"] for m in model_order]
    naive_rmse = benchmark_results["Naive Persistence"]["test"]["rmse"]
    m_colors = [
        "#2a9d8f" if m == winner_name else ("#d95f02" if m == "Naive Persistence" else "#64748b")
        for m in model_order
    ]
    hbars = axes[1].barh(model_order, rmses, color=m_colors, height=0.62)
    axes[1].axvline(naive_rmse, color="#d95f02", linestyle="--", linewidth=1.3, label=f"Naive Floor (${naive_rmse:.3f})")
    for bar, val in zip(hbars, rmses):
        axes[1].text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"${val:.3f}", va="center", fontsize=9.5)
    axes[1].set_xlim(0, max(rmses) + 0.032)
    axes[1].set_xlabel("Chronological Test RMSE (USD, lower is better)", fontsize=10.5)
    axes[1].set_title("Test RMSE Across All 7 Benchmarked Models", fontsize=12, fontweight="bold")
    axes[1].legend(loc="lower right", frameon=True)
    fig.tight_layout()
    _save_fig_everywhere(fig, "fig5_leakage_vs_chronological.png")

    # Figure 6: 2x2 Forecast Trajectories, Scatter Fit, Time-Ordered Residuals, and Q-Q Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for reg, avo_type, color, label in [
        ("SanFrancisco", "organic", "#e67e22", "San Francisco (Organic)"),
        ("Houston", "conventional", "#1f77b4", "Houston (Conventional)"),
    ]:
        sub = err_df[(err_df["region"] == reg) & (err_df["type"] == avo_type)].sort_values("Date")
        axes[0, 0].plot(sub["Date"], sub["y_true"], color=color, linewidth=2.0, label=f"{label} Actual")
        axes[0, 0].plot(sub["Date"], sub["y_pred"], color=color, linestyle="--", linewidth=1.8, alpha=0.85, label=f"{label} Forecast")
    axes[0, 0].set_title(f"Chronological Test Forecasts ({winner_name})", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Average Price (USD)")
    axes[0, 0].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[0, 0].legend(fontsize=8.5, ncol=2, loc="upper right", frameon=True)

    w_test = benchmark_results[winner_name]["test"]
    axes[0, 1].scatter(y_test, winner_pred, alpha=0.28, s=14, color="#2a9d8f")
    lims = [min(y_test.min(), winner_pred.min()), max(y_test.max(), winner_pred.max())]
    axes[0, 1].plot(lims, lims, color="#dc2626", linestyle="--", linewidth=1.6, label="Perfect Prediction (y = x)")
    axes[0, 1].text(
        0.04, 0.92,
        f"Test MAE:  ${w_test['mae']:.4f}\nTest RMSE: ${w_test['rmse']:.4f}\nTest R²:   {w_test['r2']:.4f}",
        transform=axes[0, 1].transAxes,
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#2a9d8f", alpha=0.92),
    )
    axes[0, 1].set_title(f"{winner_name}: Predicted vs. Actual (Test Set)", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Actual Average Price (USD)")
    axes[0, 1].set_ylabel("Predicted Average Price (USD)")
    axes[0, 1].legend(loc="lower right", frameon=True)

    axes[1, 0].scatter(diag_df["y_pred"], diag_df["residual"], alpha=0.25, s=14, color="#6d28d9")
    axes[1, 0].axhline(0, color="#dc2626", linestyle="--", linewidth=1.4)
    axes[1, 0].text(
        0.04, 0.92,
        f"Ordered Durbin-Watson: {overall_dw:.2f}\nMedian Series DW: {median_series_dw:.2f}",
        transform=axes[1, 0].transAxes,
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#6d28d9", alpha=0.9),
    )
    axes[1, 0].set_title("Ridge Regression: Time-Ordered Residuals vs. Predicted", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Predicted Price (USD)")
    axes[1, 0].set_ylabel("Residual (Actual − Predicted)")

    (osm, osr), (slope, intercept, _) = stats.probplot(diag_df["residual"], dist="norm")
    axes[1, 1].scatter(osm, osr, alpha=0.35, s=14, color="#334155")
    axes[1, 1].plot(osm, slope * osm + intercept, color="#dc2626", linestyle="--", linewidth=1.6)
    axes[1, 1].set_title("Ridge Regression: Normal Q-Q Plot of Test Residuals", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Theoretical Quantiles")
    axes[1, 1].set_ylabel("Ordered Residuals (USD)")
    fig.tight_layout()
    _save_fig_everywhere(
        fig,
        "fig6_forecast_and_diagnostics.png",
        legacy_path=Path("data/08_reporting/predictions_vs_actual.png"),
    )

    # Figure 7: Permutation Feature Importance & Test Error Slicing
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    top_perm = perm_df.head(12).iloc[::-1]
    axes[0].barh(
        top_perm["feature"],
        top_perm["importance_mean"],
        xerr=top_perm["importance_std"],
        color="#1f77b4",
        ecolor="#0f172a",
        capsize=3,
        height=0.68,
    )
    axes[0].set_title(f"Top 12 Drivers: Permutation Importance ({winner_name})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Mean Increase in Test RMSE when Permuted (USD)", fontsize=10.5)

    slice_labels = (
        [f"Type: {k.title()}" for k in ["conventional", "organic"]]
        + [f"Hardest: {r['region']}" for r in hardest_regions]
        + [f"Easiest: {r['region']}" for r in easiest_regions]
    )
    slice_vals = (
        [type_slices[k]["rmse"] for k in ["conventional", "organic"]]
        + [r["rmse"] for r in hardest_regions]
        + [r["rmse"] for r in easiest_regions]
    )
    slice_colors = ["#1f77b4", "#e67e22"] + ["#dc2626"] * 5 + ["#2a9d8f"] * 5
    y_pos = np.arange(len(slice_labels))[::-1]
    sbars = axes[1].barh(y_pos, slice_vals, color=slice_colors, height=0.68)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(slice_labels, fontsize=9.5)
    axes[1].axvline(w_test["rmse"], color="#1e293b", linestyle="--", linewidth=1.3, label=f"Overall Test RMSE (${w_test['rmse']:.3f})")
    for bar, val in zip(sbars, slice_vals):
        axes[1].text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"${val:.3f}", va="center", fontsize=9)
    axes[1].set_xlim(0, max(slice_vals) + 0.06)
    axes[1].set_xlabel("Test RMSE (USD)", fontsize=10.5)
    axes[1].set_title(f"Error Slicing by Type & Extreme Markets ({winner_name})", fontsize=12, fontweight="bold")
    axes[1].legend(loc="lower right", frameon=True)
    fig.tight_layout()
    _save_fig_everywhere(fig, "fig7_explainability_and_error_slicing.png")

    evaluation_report = {
        "winner_model": winner_name,
        "dataset_sizes": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_weeks": int(pd.to_datetime(train_meta["Date"]).nunique()),
            "test_weeks": int(test_meta["Date"].nunique()),
        },
        "leakage_contrast": leakage_contrast,
        "models": benchmark_results,
        "ridge_diagnostics": {
            "overall_chronological_durbin_watson": overall_dw,
            "median_within_series_durbin_watson": median_series_dw,
            "residual_mean": float(diag_df["residual"].mean()),
            "residual_std": float(diag_df["residual"].std()),
        },
        "error_slicing": {
            "by_type": type_slices,
            "by_period": period_slices,
            "easiest_5_regions": easiest_regions,
            "hardest_5_regions": hardest_regions,
        },
        "permutation_importance": perm_df.to_dict(orient="records"),
    }
    return evaluation_report
