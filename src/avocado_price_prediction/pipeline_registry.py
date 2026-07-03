"""
Pipeline registry for the Avocado Price Prediction Kedro project.
"""
from kedro.pipeline import Pipeline

from avocado_price_prediction.pipelines.data_processing.pipeline import (
    create_pipeline as create_data_processing_pipeline,
)
from avocado_price_prediction.pipelines.data_science.pipeline import (
    create_pipeline as create_data_science_pipeline,
)


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping of pipeline names to Pipeline objects.
    """
    data_processing_pipeline = create_data_processing_pipeline()
    data_science_pipeline = create_data_science_pipeline()

    return {
        "data_processing": data_processing_pipeline,
        "data_science": data_science_pipeline,
        "__default__": data_processing_pipeline + data_science_pipeline,
    }
