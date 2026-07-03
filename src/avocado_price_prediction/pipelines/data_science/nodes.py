"""
Data science pipeline nodes for Avocado Price Prediction.

This module contains pure functions for model training, hyperparameter
tuning, and evaluation. All preprocessing is handled via scikit-learn
Pipelines to prevent data leakage.
"""
import logging
import os
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.stats.stattools import durbin_watson

logger = logging.getLogger(__name__)


def build_preprocessor(
    numerical_features: List[str], categorical_features: List[str]
) -> ColumnTransformer:
    """
    Build a ColumnTransformer that scales numerical features and
    one-hot encodes categorical features.

    Args:
        numerical_features: List of numerical column names to standardize.
        categorical_features: List of categorical column names to encode.

    Returns:
        A fitted-ready ColumnTransformer preprocessor.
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


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numerical_features: List[str],
    categorical_features: List[str],
    rf_param_grid: Dict[str, Any],
    cv_folds: int,
    random_state: int,
) -> Pipeline:
    """
    Train multiple regression models and return the best tuned Random Forest pipeline.

    The full scikit-learn Pipeline (preprocessor + estimator) is passed to
    GridSearchCV so that cross-validation folds are preprocessed independently,
    preventing any data leakage.

    Args:
        X_train: Training features.
        y_train: Training target values.
        numerical_features: Numerical column names for the preprocessor.
        categorical_features: Categorical column names for the preprocessor.
        rf_param_grid: Hyperparameter grid for RandomForestRegressor.
        cv_folds: Number of cross-validation folds.
        random_state: Random seed for reproducibility.

    Returns:
        The best fitted Pipeline (preprocessor + tuned RandomForestRegressor).
    """
    # Squeeze y to Series in case it was loaded back from CSVDataset as a DataFrame
    if isinstance(y_train, pd.DataFrame):
        y_train = y_train.squeeze()

    preprocessor = build_preprocessor(numerical_features, categorical_features)

    # --- Baseline Models ---
    for name, estimator in [
        ("Linear Regression", LinearRegression()),
        ("Decision Tree", DecisionTreeRegressor(random_state=random_state)),
    ]:
        pipe = Pipeline([("preprocessor", preprocessor), ("regressor", estimator)])
        pipe.fit(X_train, y_train)
        logger.info(f"Trained baseline model: {name}")

    # --- Random Forest with GridSearchCV ---
    logger.info("Starting GridSearchCV for Random Forest (this may take a moment)...")
    rf_pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(random_state=random_state, n_jobs=-1)),
        ]
    )

    grid_search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=rf_param_grid,
        scoring="r2",
        cv=cv_folds,
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)

    logger.info(f"Best parameters found: {grid_search.best_params_}")
    logger.info(f"Best CV R² score: {grid_search.best_score_:.4f}")

    # Dynamically use the best pipeline — no hardcoded parameters!
    best_pipeline = grid_search.best_estimator_
    return best_pipeline


def evaluate_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Dict[str, float]:
    """
    Evaluate the trained pipeline on the test set and save diagnostic plots
    to the data/08_reporting/ directory.

    Args:
        pipeline: The trained scikit-learn Pipeline.
        X_train: Training features (used for baseline comparison).
        X_test: Test features.
        y_train: Training target values.
        y_test: Test target values.

    Returns:
        A dictionary of evaluation metrics (MAE, MSE, R²).
    """
    reporting_dir = "data/08_reporting"
    os.makedirs(reporting_dir, exist_ok=True)

    # Squeeze y to Series in case it was loaded back from CSVDataset as a DataFrame
    if isinstance(y_test, pd.DataFrame):
        y_test = y_test.squeeze()

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    logger.info("=== Tuned Random Forest Evaluation ===")
    logger.info(f"MAE : {mae:.4f}")
    logger.info(f"MSE : {mse:.4f}")
    logger.info(f"R²  : {r2:.4f}")

    # --- Predictions vs Actual Plot ---
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.5, color="steelblue")
    ax.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        color="red",
        linestyle="--",
        linewidth=2,
    )
    ax.set_title("Tuned Random Forest: Predictions vs. Actual Prices")
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    fig.tight_layout()
    fig.savefig(os.path.join(reporting_dir, "predictions_vs_actual.png"))
    plt.close(fig)

    # --- Residuals Plot ---
    residuals = y_test - y_pred
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_pred, residuals, alpha=0.5, color="purple")
    ax.axhline(y=0, color="red", linestyle="--")
    ax.set_title("Residuals vs. Predicted Values")
    ax.set_xlabel("Predicted Values")
    ax.set_ylabel("Residuals")
    fig.tight_layout()
    fig.savefig(os.path.join(reporting_dir, "residuals_vs_predicted.png"))
    plt.close(fig)

    # --- Durbin-Watson Autocorrelation Test ---
    dw_stat = durbin_watson(residuals)
    logger.info(f"Durbin-Watson Statistic: {dw_stat:.4f}")

    return {"MAE": mae, "MSE": mse, "R2": r2, "Durbin-Watson": dw_stat}
