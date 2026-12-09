"""Request/response examples shown in /docs."""

from app.core.errors import error_body


def _doc(description: str, examples: dict[str, dict]) -> dict:
    return {
        "description": description,
        "content": {
            "application/json": {
                "examples": {
                    name: {"summary": name.replace("_", " "), "value": value}
                    for name, value in examples.items()
                }
            }
        },
    }


TRAIN_ERROR_RESPONSES = {
    400: _doc(
        "Dataset is empty",
        {"empty_dataset": error_body("empty_dataset", "Dataset is empty")},
    ),
    404: _doc(
        "Dataset file not found",
        {"dataset_not_found": error_body("dataset_not_found", "Dataset not found: data/churn_dataset.csv")},
    ),
    422: _doc(
        "Invalid training config or dataset",
        {
            "unknown_model_type": error_body(
                "validation_error",
                "Request validation failed: 1 error(s)",
                [{"field": "model_type", "message": "Input should be 'logreg' or 'random_forest'", "type": "literal_error"}],
            ),
            "invalid_hyperparameter": error_body(
                "invalid_training_config",
                "Invalid parameter 'n_estimators' for estimator LogisticRegression()",
            ),
            "missing_columns": error_body(
                "invalid_dataset",
                "Dataset is missing required columns",
                {"missing_columns": ["churn"]},
            ),
        },
    ),
}

PREDICT_ERROR_RESPONSES = {
    422: _doc(
        "Invalid customer data",
        {
            "missing_feature": error_body(
                "validation_error",
                "Request validation failed: 1 error(s)",
                [{"field": "monthly_fee", "message": "Field required", "type": "missing"}],
            ),
            "extra_feature": error_body(
                "validation_error",
                "Request validation failed: 1 error(s)",
                [{"field": "age", "message": "Extra inputs are not permitted", "type": "extra_forbidden"}],
            ),
            "wrong_type": error_body(
                "validation_error",
                "Request validation failed: 1 error(s)",
                [{"field": "usage_hours", "message": "Input should be a valid number", "type": "float_parsing"}],
            ),
            "empty_list": error_body("invalid_input", "Customer list cannot be empty"),
        },
    ),
    503: _doc(
        "Model is not trained",
        {"model_not_trained": error_body("model_not_trained", "Churn model is not trained. Train the model first via POST /model/train.")},
    ),
}


CUSTOMER_EXAMPLES = [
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
    },
    {
        "monthly_fee": 9.99,
        "usage_hours": 27.92,
        "support_requests": 1,
        "account_age_months": 14,
        "failed_payments": 0,
        "region": "europe",
        "device_type": "desktop",
        "payment_method": "card",
        "autopay_enabled": 1,
    },
]

PREDICT_REQUEST_EXAMPLES = {
    "single_customer": {"summary": "One customer", "value": CUSTOMER_EXAMPLES[0]},
    "multiple_customers": {"summary": "Multiple customers", "value": CUSTOMER_EXAMPLES},
}

PREDICT_SUCCESS_RESPONSE = {
    200: {
        "description": "Predicted class and class probabilities",
        "content": {
            "application/json": {
                "examples": {
                    "single_customer": {
                        "summary": "One customer",
                        "value": {"churn": 1, "probability_no_churn": 0.21, "probability_churn": 0.79},
                    },
                    "multiple_customers": {
                        "summary": "Multiple customers",
                        "value": [
                            {"churn": 1, "probability_no_churn": 0.21, "probability_churn": 0.79},
                            {"churn": 0, "probability_no_churn": 0.88, "probability_churn": 0.12},
                        ],
                    },
                }
            }
        },
    }
}
