from contextlib import asynccontextmanager

from src.logger import logging
import uvicorn
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.pipeline.predict_pipeline import PredictPipeline
from src.schemas.prediction import CustomerInput
from src.utils import load_object


@asynccontextmanager
async def lifespan(app: FastAPI):

        app.state.model = load_object("artifacts/model.pkl")

        app.state.pipeline = PredictPipeline(
        pipeline=app.state.model
    )

        logging.info("Model Pipeline loaded successfully.")

        yield

        logging.info("Application shutting down.")


app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0",
    lifespan=lifespan
)


# app.mount(
#     "/static",
#     StaticFiles(directory="static"),
#     name="static"
# )

templates = Jinja2Templates(directory="templates")


EMPTY_FORM_DATA = {
    "gender": None,
    "SeniorCitizen": None,
    "Partner": None,
    "Dependents": None,
    "tenure": None,
    "PhoneService": None,
    "MultipleLines": None,
    "InternetService": None,
    "OnlineSecurity": None,
    "OnlineBackup": None,
    "DeviceProtection": None,
    "TechSupport": None,
    "StreamingTV": None,
    "StreamingMovies": None,
    "Contract": None,
    "PaperlessBilling": None,
    "PaymentMethod": None,
    "MonthlyCharges": None,
    "TotalCharges": None,
}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
    request=request,
    name="index.html",
    context={
        "request": request,
        "form_data": EMPTY_FORM_DATA
    }
)


@app.post("/predict", response_class=HTMLResponse)
async def predict(

    request: Request,

    gender: str = Form(...),
    SeniorCitizen: int = Form(...),
    Partner: str = Form(...),
    Dependents: str = Form(...),
    tenure: int = Form(...),
    PhoneService: str = Form(...),
    MultipleLines: str = Form(...),
    InternetService: str = Form(...),
    OnlineSecurity: str = Form(...),
    OnlineBackup: str = Form(...),
    DeviceProtection: str = Form(...),
    TechSupport: str = Form(...),
    StreamingTV: str = Form(...),
    StreamingMovies: str = Form(...),
    Contract: str = Form(...),
    PaperlessBilling: str = Form(...),
    PaymentMethod: str = Form(...),
    MonthlyCharges: float = Form(...),
    TotalCharges: float = Form(...)

):

    # Keep hold of whatever was submitted so we can re-populate the form
    # on the response, regardless of whether prediction succeeds or fails.
    submitted_form_data = {
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges,
    }

    try:

        customer = CustomerInput(

            gender=gender,
            SeniorCitizen=SeniorCitizen,
            Partner=Partner,
            Dependents=Dependents,
            tenure=tenure,
            PhoneService=PhoneService,
            MultipleLines=MultipleLines,
            InternetService=InternetService,
            OnlineSecurity=OnlineSecurity,
            OnlineBackup=OnlineBackup,
            DeviceProtection=DeviceProtection,
            TechSupport=TechSupport,
            StreamingTV=StreamingTV,
            StreamingMovies=StreamingMovies,
            Contract=Contract,
            PaperlessBilling=PaperlessBilling,
            PaymentMethod=PaymentMethod,
            MonthlyCharges=MonthlyCharges,
            TotalCharges=TotalCharges

        )

        input_df = customer.to_dataframe()

        pipeline = request.app.state.pipeline

        prediction, churn_probability, stay_probability = (
        pipeline.predict(input_df)
        )

        explanation = pipeline.explain(input_df, top_n=5)

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "request": request,
                "prediction": prediction,
                "churn_probability": churn_probability,
                "stay_probability": stay_probability,
                "explanation": explanation,
                "form_data": submitted_form_data
            }
        )

    except Exception:

        logging.exception("Prediction failed.")

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "request": request,
                "error": "Prediction failed.",
                "form_data": submitted_form_data
            }
        )


if __name__ == "__main__":

    uvicorn.run(

        "app:app",

        host="127.0.0.1",

        port=8000,

        reload=True

    )