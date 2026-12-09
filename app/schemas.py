from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class FeatureVectorChurn(BaseModel):
    """Features used for customer churn prediction."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "monthly_fee": 49.99,
                    "usage_hours": 12.5,
                    "support_requests": 4,
                    "account_age_months": 3,
                    "failed_payments": 2,
                    "region": "america",
                    "device_type": "mobile",
                    "payment_method": "card",
                    "autopay_enabled": 0,
                }
            ]
        },
    )

    monthly_fee: float = Field(ge=0)
    usage_hours: float = Field(ge=0)
    support_requests: int = Field(ge=0)
    account_age_months: int = Field(ge=0)
    failed_payments: int = Field(ge=0)
    region: str = Field(min_length=1)
    device_type: str = Field(min_length=1)
    payment_method: str = Field(min_length=1)
    autopay_enabled: int = Field(ge=0, le=1)


class DatasetRowChurn(FeatureVectorChurn):
    """Training dataset row with churn target."""

    model_config = ConfigDict(extra="ignore")

    churn: int = Field(ge=0, le=1)


class PredictionResponseChurn(BaseModel):
    churn: int
    probability_no_churn: float
    probability_churn: float


ModelType = Literal["logreg", "random_forest"]
MetricName = Literal["accuracy", "f1", "precision", "recall", "roc_auc"]


class TrainingConfigChurn(BaseModel):
    """Training configuration: model type and its hyperparameters."""

    model_type: ModelType = "logreg"
    hyperparameters: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"model_type": "logreg", "hyperparameters": {"C": 0.5}},
                {
                    "model_type": "random_forest",
                    "hyperparameters": {"n_estimators": 300, "max_depth": 8},
                },
            ]
        },
    )


class ErrorResponse(BaseModel):
    """Common error format returned by every endpoint."""

    code: str
    message: str
    details: Any = None
