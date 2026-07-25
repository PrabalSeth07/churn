from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field


class CustomerInput(BaseModel):
    """
    Schema representing the customer information required
    for churn prediction.
    """

    gender: Literal["Male", "Female"] = Field(
        description="Customer gender"
    )

    SeniorCitizen: int = Field(
        ge=0,
        le=1,
        description="Whether the customer is a senior citizen (0 = No, 1 = Yes)"
    )

    Partner: Literal["Yes", "No"] = Field(
        description="Whether the customer has a partner"
    )

    Dependents: Literal["Yes", "No"] = Field(
        description="Whether the customer has dependents"
    )

    tenure: int = Field(
        ge=0,
        description="Customer tenure in months"
    )

    PhoneService: Literal["Yes", "No"] = Field(
        description="Phone service availability"
    )

    MultipleLines: Literal[
        "Yes",
        "No",
        "No phone service"
    ] = Field(
        description="Multiple phone lines subscription"
    )

    InternetService: Literal[
        "DSL",
        "Fiber optic",
        "No"
    ] = Field(
        description="Type of internet service"
    )

    OnlineSecurity: Literal[
        "Yes",
        "No",
        "No internet service"
    ] = Field(
        description="Online security subscription"
    )

    OnlineBackup: Literal[
        "Yes",
        "No",
        "No internet service"
    ] = Field(
        description="Online backup subscription"
    )

    DeviceProtection: Literal[
        "Yes",
        "No",
        "No internet service"
    ] = Field(
        description="Device protection subscription"
    )

    TechSupport: Literal[
        "Yes",
        "No",
        "No internet service"
    ] = Field(
        description="Technical support subscription"
    )

    StreamingTV: Literal[
        "Yes",
        "No",
        "No internet service"
    ] = Field(
        description="Streaming TV subscription"
    )

    StreamingMovies: Literal[
        "Yes",
        "No",
        "No internet service"
    ] = Field(
        description="Streaming Movies subscription"
    )

    Contract: Literal[
        "Month-to-month",
        "One year",
        "Two year"
    ] = Field(
        description="Contract type"
    )

    PaperlessBilling: Literal[
        "Yes",
        "No"
    ] = Field(
        description="Paperless billing preference"
    )

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ] = Field(
        description="Customer payment method"
    )

    MonthlyCharges: float = Field(
        ge=0,
        description="Monthly subscription charges"
    )

    TotalCharges: float = Field(
        ge=0,
        description="Total subscription charges"
    )

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert the validated customer input
        into a Pandas DataFrame.
        """
        return pd.DataFrame([self.model_dump()])