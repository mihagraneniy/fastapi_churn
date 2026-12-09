from typing import Union

from fastapi import APIRouter, Body

from app.api.docs import PREDICT_ERROR_RESPONSES, PREDICT_REQUEST_EXAMPLES, PREDICT_SUCCESS_RESPONSE
from app.core.errors import InvalidInputError
from app.ml.inference import predict_churn
from app.ml.storage import get_current_model
from app.schemas import FeatureVectorChurn, PredictionResponseChurn

router = APIRouter(tags=["predict"])


@router.post(
    "/predict",
    response_model=Union[PredictionResponseChurn, list[PredictionResponseChurn]],
    summary="Predict customer churn",
    description=(
        "Predicts churn for one customer or a list of customers. "
        "The model must be trained before making predictions."
    ),
    responses={**PREDICT_SUCCESS_RESPONSE, **PREDICT_ERROR_RESPONSES},
)
def predict(
    features: Union[FeatureVectorChurn, list[FeatureVectorChurn]] = Body(
        ..., openapi_examples=PREDICT_REQUEST_EXAMPLES
    ),
):
    model = get_current_model()

    is_batch = isinstance(features, list)
    customers = features if is_batch else [features]

    if not customers:
        raise InvalidInputError("Customer list cannot be empty")

    results = predict_churn(model, customers)
    return results if is_batch else results[0]
