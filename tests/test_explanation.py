import math
import pandas as pd
import pytest

from src.schemas.prediction import CustomerInput


def test_shap_initialization(prediction_pipeline):

    assert prediction_pipeline.explain_pipeline is not None


def test_shap_explanation(prediction_pipeline, sample_customer):

    customer = CustomerInput(**sample_customer)

    input_df = customer.to_dataframe()

    explanation = prediction_pipeline.explain(input_df, top_n=5)

    assert explanation is not None

    assert "base_value" in explanation
    assert "total_contribution" in explanation
    assert "explanations" in explanation

    assert len(explanation["explanations"]) == 5

    for item in explanation["explanations"]:

        assert item["feature"] in sample_customer

        assert math.isfinite(item["contribution"])

        assert item["impact"] in [
            "increases_churn",
            "decreases_churn",
            "neutral"
        ]


def test_shap_invalid_input(prediction_pipeline, sample_customer):

    customer = CustomerInput(**sample_customer)

    input_df = customer.to_dataframe()

    multiple_customers = pd.concat(
        [input_df, input_df],
        ignore_index=True
    )

    with pytest.raises(ValueError, match="Expected exactly one customer."):
        prediction_pipeline.explain_pipeline.explain(multiple_customers)