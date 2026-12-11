"""
Data processing pipeline definition for Avocado Price Forecasting.
"""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import clean_and_engineer_features, split_data


def create_pipeline(**kwargs) -> Pipeline:
    """
    Build the data_processing pipeline consisting of gap-safe feature engineering
    followed by chronological train/test splitting.
    """
    return pipeline(
        [
            node(
                func=clean_and_engineer_features,
                inputs=[
                    "raw_avocado_data",
                    "params:excluded_regions",
                    "params:rolling_window",
                ],
                outputs="model_input_table",
                name="clean_and_engineer_features_node",
            ),
            node(
                func=split_data,
                inputs=[
                    "model_input_table",
                    "params:numerical_features",
                    "params:categorical_features",
                    "params:split_date",
                ],
                outputs=[
                    "X_train",
                    "X_test",
                    "y_train",
                    "y_test",
                    "train_meta",
                    "test_meta",
                ],
                name="split_data_node",
            ),
        ]
    )
