import pytest

from src.schemas.prediction import CustomerInput


def test_model_loading(prediction_pipeline):

    model = prediction_pipeline.pipeline

    assert model is not None
    assert "preprocessor" in model.named_steps
    assert "classifier" in model.named_steps


def test_prediction_output(prediction_pipeline, sample_customer):

    customer = CustomerInput(**sample_customer)

    input_df = customer.to_dataframe()

    prediction, churn_probability, stay_probability = (
        prediction_pipeline.predict(input_df)
    )

    assert prediction in [0, 1]

    assert 0 <= churn_probability <= 100
    assert 0 <= stay_probability <= 100

    assert churn_probability + stay_probability == pytest.approx(
        100.0, abs=0.02
    )