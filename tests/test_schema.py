import pytest
from pydantic import ValidationError

from src.schemas.prediction import CustomerInput


def test_valid_customer(sample_customer):

    customer = CustomerInput(**sample_customer)

    assert customer.tenure == 12
    assert customer.gender == "Male"


@pytest.mark.parametrize("field, value", [
    ("gender", "Invalid"),
    ("SeniorCitizen", 2),
    ("tenure", -5),
    ("MonthlyCharges", -100),
    ("TotalCharges", -500),
    ("Contract", "Weekly")
])
def test_invalid_customer(sample_customer, field, value):

    sample_customer[field] = value

    with pytest.raises(ValidationError):
        CustomerInput(**sample_customer)


def test_missing_field(sample_customer):

    sample_customer.pop("tenure")

    with pytest.raises(ValidationError):
        CustomerInput(**sample_customer)


def test_dataframe_conversion(sample_customer):

    customer = CustomerInput(**sample_customer)

    df = customer.to_dataframe()

    assert df.shape == (1, 19)
    assert df.iloc[0]["tenure"] == 12
    assert df.iloc[0]["gender"] == "Male"