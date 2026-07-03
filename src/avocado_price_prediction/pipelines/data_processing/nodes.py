"""
Data processing pipeline nodes for Avocado Price Prediction.

This module contains pure functions that perform data cleaning,
feature engineering, and train/test splitting.
"""
import logging
from typing import Tuple, List

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def clean_and_engineer_features(raw_data: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw avocado dataset and engineer date-based features.

    Args:
        raw_data: The raw avocado DataFrame loaded from CSV.

    Returns:
        A cleaned DataFrame with engineered month/day features.
    """
    logger.info("Cleaning data and engineering features...")
    df = raw_data.copy()

    # Drop the unnamed index column if present
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")

    # Parse the Date column and extract time-based features
    df["Date"] = pd.to_datetime(df["Date"])
    df["month"] = df["Date"].dt.month
    df["day"] = df["Date"].dt.day

    # Drop the original Date column (year already exists in dataset)
    df = df.drop(columns=["Date"])

    logger.info(f"Feature engineering complete. Dataset shape: {df.shape}")
    return df


def split_data(
    data: pd.DataFrame,
    numerical_features: List[str],
    categorical_features: List[str],
    test_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split the processed data into training and test sets.

    The split is performed before any preprocessing (scaling/encoding)
    to prevent data leakage.

    Args:
        data: The cleaned and feature-engineered DataFrame.
        numerical_features: List of numerical column names.
        categorical_features: List of categorical column names.
        test_size: Fraction of data to use for the test set.
        random_state: Random seed for reproducibility.

    Returns:
        A tuple of (X_train, X_test, y_train, y_test).
    """
    logger.info(
        f"Splitting data with test_size={test_size}, random_state={random_state}..."
    )

    feature_cols = numerical_features + categorical_features
    X = data[feature_cols]
    y = data["AveragePrice"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    logger.info(
        f"Train set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows"
    )
    return X_train, X_test, y_train, y_test
