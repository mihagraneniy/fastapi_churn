
from pydantic import BaseModel, ConfigDict


class FeatureVectorChurn(BaseModel):
    """Features used for customer churn prediction."""

    model_config = ConfigDict(
        str_strip_whitespace=True
    )

    monthly_fee: float
    usage_hours: float
    support_requests: int
    account_age_months: int
    failed_payments: int
    region: str
    device_type: str
    payment_method: str
    autopay_enabled: int


class DatasetRowChurn(FeatureVectorChurn):
    """Training dataset row with churn target."""

    churn: int


class PredictionResponseChurn(BaseModel):
    churn: int
    probability_no_churn: float
    probability_churn: float