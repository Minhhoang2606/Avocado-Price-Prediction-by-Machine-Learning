"""
Data processing pipeline definition.
"""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import clean_and_engineer_features, split_data


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            node(
                func=clean_and_engineer_features,
                inputs="raw_avocado_data",
                outputs="model_input_table",
                name="clean_and_engineer_features_node",
            ),
            node(
                func=split_data,
                inputs=[
                    "model_input_table",
                    "params:numerical_features",
                    "params:categorical_features",
                    "params:test_size",
                    "params:random_state",
                ],
                outputs=["X_train", "X_test", "y_train", "y_test"],
                name="split_data_node",
            ),
        ]
    )
