"""
Data processing pipeline nodes for Avocado Price Forecasting.

This module contains pure functions for market-level data cleaning, gap-safe
time-series feature engineering, and strict chronological train/test splitting.
"""
import logging
from typing import List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def clean_and_engineer_features(
    raw_data: pd.DataFrame,
    excluded_regions: List[str],
    rolling_window: int = 4,
) -> pd.DataFrame:
    """
    Clean the raw avocado dataset, filter out overlapping aggregate regions
    (TotalUS and macro-regions), and compute gap-safe lagged, rolling, and
    cyclical calendar features within each (region, type) time series.

    Args:
        raw_data: Raw avocado DataFrame loaded from CSV.
        excluded_regions: Aggregate region names to exclude to prevent double-counting.
        rolling_window: Number of trailing weeks for rolling statistics (default: 4).

    Returns:
        Cleaned DataFrame containing observed market rows and leak-free forecast features.
    """
    logger.info("Cleaning raw dataset and engineering leak-free time-series features...")
    df = raw_data.copy()
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    df["Date"] = pd.to_datetime(df["Date"])

    # Retain only the 45 independent city/metro markets
    df = df[~df["region"].isin(excluded_regions)].copy()
    full_dates = pd.date_range(df["Date"].min(), df["Date"].max(), freq="W-SUN")

    engineered_groups: List[pd.DataFrame] = []
    for (region, avo_type), grp in df.groupby(["region", "type"], sort=True):
        # Reindex onto a complete Sunday calendar grid so .shift() never skips across missing weeks
        g = grp.set_index("Date").reindex(full_dates)
        g.index.name = "Date"
        g["region"] = region
        g["type"] = avo_type
        g["is_observed"] = g["AveragePrice"].notna()

        # Backward-looking price momentum and volatility features (available at t - 1)
        g["price_lag_1w"] = g["AveragePrice"].shift(1)
        g["price_lag_2w"] = g["AveragePrice"].shift(2)
        g["price_lag_4w"] = g["AveragePrice"].shift(4)
        g["price_rolling_mean_4w"] = g["AveragePrice"].shift(1).rolling(rolling_window).mean()
        g["price_rolling_std_4w"] = g["AveragePrice"].shift(1).rolling(rolling_window).std()
        g["price_diff_1w"] = g["price_lag_1w"] - g["price_lag_2w"]

        # Lagged log1p supply volume and non-redundant bag/PLU composition shares at t - 1
        log_vol = np.log1p(g["Total Volume"])
        g["log_vol_lag_1w"] = log_vol.shift(1)
        g["log_vol_rolling_mean_4w"] = log_vol.shift(1).rolling(rolling_window).mean()

        safe_vol = g["Total Volume"] + 1e-6
        g["bag_ratio_lag_1w"] = (g["Total Bags"] / safe_vol).shift(1)
        g["plu4046_share_lag_1w"] = (g["4046"] / safe_vol).shift(1)
        g["plu4225_share_lag_1w"] = (g["4225"] / safe_vol).shift(1)

        engineered_groups.append(g.reset_index())

    featured_df = pd.concat(engineered_groups, ignore_index=True)

    # Encode smooth annual seasonality via cyclical sine/cosine calendar transforms
    iso_week = featured_df["Date"].dt.isocalendar().week.astype(int)
    month = featured_df["Date"].dt.month
    featured_df["week_sin"] = np.sin(2 * np.pi * iso_week / 52.0)
    featured_df["week_cos"] = np.cos(2 * np.pi * iso_week / 52.0)
    featured_df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    featured_df["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    # Keep only observed market weeks with complete lagged feature history
    required_feature_cols = [
        "price_lag_1w",
        "price_lag_2w",
        "price_lag_4w",
        "price_rolling_mean_4w",
        "price_rolling_std_4w",
        "price_diff_1w",
        "log_vol_lag_1w",
        "log_vol_rolling_mean_4w",
        "bag_ratio_lag_1w",
        "plu4046_share_lag_1w",
        "plu4225_share_lag_1w",
    ]
    featured_df = (
        featured_df[featured_df["is_observed"]]
        .dropna(subset=required_feature_cols)
        .drop(columns=["is_observed"])
        .sort_values(["Date", "region", "type"])
        .reset_index(drop=True)
    )

    logger.info(
        f"Feature engineering complete: {featured_df.shape[0]} rows across "
        f"{featured_df['region'].nunique()} city markets."
    )
    return featured_df


def split_data(
    data: pd.DataFrame,
    numerical_features: List[str],
    categorical_features: List[str],
    split_date: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    """
    Split the feature-engineered table chronologically into training and held-out test
    sets using a strict date cutoff so no future information leaks into training.

    Args:
        data: Cleaned and feature-engineered DataFrame (model_input_table).
        numerical_features: Ordered list of numerical feature column names.
        categorical_features: Ordered list of categorical feature column names.
        split_date: Chronological cutoff date (YYYY-MM-DD) starting the test set.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, train_meta, test_meta).
    """
    df = data.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "region", "type"]).reset_index(drop=True)

    cutoff = pd.Timestamp(split_date)
    train_mask = df["Date"] < cutoff
    test_mask = df["Date"] >= cutoff

    feature_cols = numerical_features + categorical_features
    meta_cols = ["Date", "region", "type"]

    X_train = df.loc[train_mask, feature_cols].reset_index(drop=True)
    X_test = df.loc[test_mask, feature_cols].reset_index(drop=True)
    y_train = df.loc[train_mask, "AveragePrice"].reset_index(drop=True)
    y_test = df.loc[test_mask, "AveragePrice"].reset_index(drop=True)
    train_meta = df.loc[train_mask, meta_cols].reset_index(drop=True)
    test_meta = df.loc[test_mask, meta_cols].reset_index(drop=True)

    logger.info(
        f"Chronological split at {cutoff.date()}: "
        f"Train={len(X_train)} rows ({train_meta['Date'].nunique()} weeks) | "
        f"Test={len(X_test)} rows ({test_meta['Date'].nunique()} weeks)"
    )
    return X_train, X_test, y_train, y_test, train_meta, test_meta
