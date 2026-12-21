import pytest
from src.utils import load_object
from src.pipeline.predict_pipeline import PredictPipeline


@pytest.fixture
def sample_customer():
    
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 75.50,
        "TotalCharges": 906.00
    }
@pytest.fixture(scope="session")
def prediction_pipeline():

    model = load_object("artifacts/model.pkl")

    return PredictPipeline(pipeline=model)