import pytest
from fastapi.testclient import TestClient

from app import app


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:
        yield test_client


def test_homepage(client):

    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_valid_prediction(client, sample_customer):

    response = client.post(
        "/predict",
        data=sample_customer
    )

    assert response.status_code == 200

    assert response.context["prediction"] in [0, 1]
    assert response.context["explanation"] is not None


def test_missing_field(client, sample_customer):

    sample_customer.pop("tenure")

    response = client.post(
        "/predict",
        data=sample_customer
    )

    assert response.status_code == 422


def test_invalid_customer(client, sample_customer):

    sample_customer["tenure"] = -5

    response = client.post(
        "/predict",
        data=sample_customer
    )

    assert response.context["error"] == "Prediction failed."