from fastapi import FastAPI, HTTPException, Query, Body
import pandas as pd
from typing import Union
from sklearn.metrics import accuracy_score, f1_score

from app.schemas import FeatureVectorChurn, PredictionResponseChurn
from app.dataset import load_dataset, load_dataset_rows, prepare_dataset, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from app.train import train_churn_model
from app.models import save_churn_model, load_churn_model

app = FastAPI(
    title="Churn Prediction API",
    description="API for customer churn prediction",
    version="1.0.0"
)

model_state = {
    "model": None,
    "trained_at": None,
    "metrics": None
}

@app.on_event("startup")
async def load_saved_model():
    saved_data = load_churn_model()

    if saved_data is not None:
        model_state.update(saved_data)
        print("Saved churn model loaded successfully")
    else:
        print("No saved churn model found")

@app.get("/")
async def root():
    return {
        "message": "ml churn service is running"
    }


@app.get("/health")
async def health():
    return {
        "status": "ok"
    }

@app.post(
    "/predict",
    response_model=Union[
        PredictionResponseChurn,
        list[PredictionResponseChurn]
    ],
    summary="Predict customer churn",
    description=(
        "Predicts churn for one customer or a list of customers. "
        "The model must be trained before making predictions."
    )
)
async def predict(
    features: Union[FeatureVectorChurn, list[FeatureVectorChurn]] = Body(
        ...,
        openapi_examples={
            "single_customer": {
                "summary": "One customer",
                "value": {
                    "monthly_fee": 49.99,
                    "usage_hours": 12.5,
                    "support_requests": 4,
                    "account_age_months": 3,
                    "failed_payments": 2,
                    "region": "america",
                    "device_type": "mobile",
                    "payment_method": "card",
                    "autopay_enabled": 0
                }
            },
            "multiple_customers": {
                "summary": "Multiple customers",
                "value": [
                    {
                        "monthly_fee": 49.99,
                        "usage_hours": 12.5,
                        "support_requests": 4,
                        "account_age_months": 3,
                        "failed_payments": 2,
                        "region": "america",
                        "device_type": "mobile",
                        "payment_method": "card",
                        "autopay_enabled": 0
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
                        "autopay_enabled": 1
                    }
                ]
            }
        }
    )
):
    # Проверяем, загружена ли модель
    model = model_state["model"]

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Churn model is not trained. Train the model first."
        )

    # Определяем: один клиент или список
    is_batch = isinstance(features, list)

    if is_batch:
        customers = features
    else:
        customers = [features]

    if not customers:
        raise HTTPException(
            status_code=422,
            detail="Customer list cannot be empty"
        )

    # Преобразуем Pydantic-объекты в DataFrame
    X = pd.DataFrame([
        customer.model_dump()
        for customer in customers
    ])

    # Получаем предсказания и вероятности
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    results = []

    for prediction, probability in zip(predictions, probabilities):
        # Связываем вероятности с номерами классов
        class_probabilities = {
            int(class_label): float(probability_value)
            for class_label, probability_value
            in zip(model.classes_, probability)
        }

        results.append(
            PredictionResponseChurn(
                churn=int(prediction),
                probability_no_churn=class_probabilities.get(0, 0.0),
                probability_churn=class_probabilities.get(1, 0.0)
            )
        )

    # Возвращаем объект или список в зависимости от запроса
    if is_batch:
        return results

    return results[0]


@app.get("/dataset/preview")
async def dataset_preview(
    n: int = Query(default=5, ge=1, le=100)
):
    """Return first N rows from churn dataset."""

    try:
        rows = load_dataset_rows()
        return {
            "rows_count": min(n, len(rows)),
            "data": [row.model_dump() for row in rows[:n]]
        }

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset loading error: {str(e)}"
        )


@app.get("/dataset/info")
async def dataset_info():
    """Return basic information about churn dataset."""

    try:
        df = load_dataset()

        if "churn" not in df.columns:
            raise HTTPException(
                status_code=422,
                detail="Dataset does not contain 'churn' column"
            )

        churn_distribution = df["churn"].value_counts(
            dropna=False
        ).sort_index()

        distribution = {
            str(label): int(count)
            for label, count in churn_distribution.items()
        }

        return {
            "rows_count": int(df.shape[0]),
            "columns_count": int(df.shape[1]),
            "columns": df.columns.tolist(),
            "churn_distribution": distribution
        }

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset loading error: {str(e)}"
        )
@app.get("/dataset/split-info")
async def dataset_split_info():
    try:
        X_train, X_test, y_train, y_test = prepare_dataset()

        def get_distribution(y):
            counts = y.value_counts().sort_index()
            total = len(y)

            return {
                str(label): {
                    "count": int(count),
                    "percentage": round(int(count) / total * 100, 2)
                }
                for label, count in counts.items()
            }

        return {
            "train": {
                "rows_count": len(X_train),
                "churn_distribution": get_distribution(y_train)
            },
            "test": {
                "rows_count": len(X_test),
                "churn_distribution": get_distribution(y_test)
            },
            "features": {
                "numeric": NUMERIC_FEATURES,
                "categorical": CATEGORICAL_FEATURES
            }
        }

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset split error: {str(e)}"
        )


@app.post("/model/train")
async def train_model():
    try:
        # Проверяем, что датасет существует и не пустой
        df = load_dataset()

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="Dataset is empty"
            )

        # Получаем тренировочную и тестовую выборки
        X_train, X_test, y_train, y_test = prepare_dataset()

        # Обучаем модель
        model = train_churn_model(X_train, y_train)

        # Получаем прогнозы на тестовой выборке
        y_pred = model.predict(X_test)

        # Рассчитываем метрики
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        metrics = {
            "accuracy": round(float(accuracy), 4),
            "f1": round(float(f1), 4)
        }

        saved_data = save_churn_model(model, metrics)
        model_state.update(saved_data)

        return {
            "status": "success",
            "model": "LogisticRegression",
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "metrics": metrics,
            "saved_to": "models/churn_model.joblib"
        }

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except pd.errors.EmptyDataError:
        raise HTTPException(
            status_code=400,
            detail="Dataset file is empty"
        )

    except HTTPException:
        raise

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Model training error: {str(e)}"
        )

@app.get("/model/status")
async def model_status():
    if model_state["model"] is None:
        return {
            "trained": False,
            "trained_at": None,
            "metrics": None
        }

    return {
        "trained": True,
        "trained_at": model_state["trained_at"],
        "metrics": model_state["metrics"]
    }