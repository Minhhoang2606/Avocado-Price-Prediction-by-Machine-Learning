"""
Data science pipeline definition for Avocado Price Forecasting.
"""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import evaluate_model, train_models


def create_pipeline(**kwargs) -> Pipeline:
    """
    Build the data_science pipeline consisting of model training/tuning with
    date-grouped TimeSeriesSplit CV followed by comprehensive chronological evaluation.
    """
    return pipeline(
        [
            node(
                func=train_models,
                inputs=[
                    "raw_avocado_data",
                    "X_train",
                    "y_train",
                    "train_meta",
                    "params:excluded_regions",
                    "params:numerical_features",
                    "params:categorical_features",
                    "params:cv_splits",
                    "params:ridge_alphas",
                    "params:rf_param_grid",
                    "params:rf_n_iter",
                    "params:hgb_param_grid",
                    "params:hgb_n_iter",
                    "params:random_state",
                ],
                outputs=["best_model_pipeline", "trained_models_bundle"],
                name="train_models_node",
            ),
            node(
                func=evaluate_model,
                inputs=[
                    "trained_models_bundle",
                    "X_train",
                    "X_test",
                    "y_train",
                    "y_test",
                    "train_meta",
                    "test_meta",
                    "params:random_state",
                ],
                outputs="evaluation_metrics",
                name="evaluate_model_node",
            ),
        ]
    )
