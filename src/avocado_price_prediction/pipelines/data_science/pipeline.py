"""
Data science pipeline definition.
"""
from kedro.pipeline import Pipeline, node, pipeline

from .nodes import evaluate_model, train_model


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            node(
                func=train_model,
                inputs=[
                    "X_train",
                    "y_train",
                    "params:numerical_features",
                    "params:categorical_features",
                    "params:rf_param_grid",
                    "params:cv_folds",
                    "params:random_state",
                ],
                outputs="best_rf_pipeline",
                name="train_model_node",
            ),
            node(
                func=evaluate_model,
                inputs=[
                    "best_rf_pipeline",
                    "X_train",
                    "X_test",
                    "y_train",
                    "y_test",
                ],
                outputs="evaluation_metrics",
                name="evaluate_model_node",
            ),
        ]
    )
