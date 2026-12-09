from datetime import datetime

from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

import app.main as main_module
from app.ml import storage
from app.core.config import settings
from app.ml.dataset import prepare_dataset
from app.ml.storage import load_churn_model, save_churn_model
from app.ml.pipeline import train_churn_model

HEADER = (
    "monthly_fee,usage_hours,support_requests,account_age_months,failed_payments,"
    "region,device_type,payment_method,autopay_enabled,churn\n"
)


# --- день 5: train_churn_model ------------------------------------------------

def test_train_churn_model_returns_fitted_pipeline():
    X_train, X_test, y_train, _ = prepare_dataset()
    model = train_churn_model(X_train, y_train)

    assert isinstance(model, Pipeline)
    assert set(model.named_steps) == {"preprocessor", "classifier"}
    assert list(model.classes_) == [0, 1]

    proba = model.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert ((proba >= 0) & (proba <= 1)).all()


# --- день 5: POST /model/train -------------------------------------------------

def test_train_endpoint_returns_metrics(client):
    response = client.post("/model/train")
    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "success"
    assert body["train_rows"] == 320
    assert body["test_rows"] == 80
    assert 0.5 < body["metrics"]["accuracy"] <= 1
    assert 0 < body["metrics"]["f1"] <= 1


def test_train_missing_dataset(client, use_dataset):
    use_dataset(None)
    assert client.post("/model/train").status_code == 404


def test_train_empty_file(client, use_dataset):
    use_dataset("")
    response = client.post("/model/train")
    assert response.status_code == 400
    assert response.json()["message"] == "Dataset file is empty"


def test_train_header_only(client, use_dataset):
    use_dataset(HEADER)
    response = client.post("/model/train")
    assert response.status_code == 400
    assert response.json()["message"] == "Dataset is empty"


def test_train_missing_columns(client, use_dataset):
    use_dataset("monthly_fee,churn\n1,0\n2,1\n3,0\n4,1\n")
    assert client.post("/model/train").status_code == 422


def test_failed_training_does_not_save_model(client, use_dataset, isolated_model_storage):
    use_dataset("")
    client.post("/model/train")
    assert not (isolated_model_storage / "churn_model.joblib").exists()
    assert client.get("/model/status").json()["trained"] is False


# --- день 6: сохранение / загрузка ---------------------------------------------

def test_save_and_load_roundtrip(isolated_model_storage):
    X_train, X_test, y_train, _ = prepare_dataset()
    model = train_churn_model(X_train, y_train)
    metrics = {"accuracy": 0.9, "f1": 0.8}

    saved = save_churn_model(model, metrics)
    assert settings.model_path.exists()
    datetime.fromisoformat(saved["trained_at"])

    loaded = load_churn_model()
    assert loaded["metrics"] == metrics
    assert loaded["trained_at"] == saved["trained_at"]
    assert (loaded["model"].predict(X_test) == model.predict(X_test)).all()


def test_load_model_when_file_missing():
    assert load_churn_model() is None


def test_status_before_training(client):
    assert client.get("/model/status").json() == {
        "trained": False,
        "trained_at": None,
        "model_type": None,
        "hyperparameters": None,
        "metrics": None,
    }


def test_status_after_training(trained_client):
    body = trained_client.get("/model/status").json()
    assert body["trained"] is True
    datetime.fromisoformat(body["trained_at"])
    assert set(body["metrics"]) == {"accuracy", "f1", "precision", "recall", "roc_auc"}


def test_train_saves_model_file(trained_client, isolated_model_storage):
    assert (isolated_model_storage / "churn_model.joblib").exists()


def test_model_is_loaded_after_restart(trained_client):
    status_before = trained_client.get("/model/status").json()

    # Имитируем перезапуск: память очищена, модель лежит только на диске
    storage.reset_current_model()

    with TestClient(main_module.app) as restarted:
        status_after = restarted.get("/model/status").json()

    assert status_after == status_before
    assert storage.model_state["model"] is not None


# --- день 14: модули ml без FastAPI --------------------------------------------------

def test_get_current_model_without_model():
    import pytest

    from app.core.errors import ModelNotTrainedError

    with pytest.raises(ModelNotTrainedError):
        storage.get_current_model()


def test_predict_churn_unit():
    from app.ml.inference import predict_churn
    from app.schemas import FeatureVectorChurn
    from tests.conftest import SAMPLE_CUSTOMER

    X_train, _, y_train, _ = prepare_dataset()
    model = train_churn_model(X_train, y_train)

    [result] = predict_churn(model, [FeatureVectorChurn(**SAMPLE_CUSTOMER)])
    assert result.churn in (0, 1)
    assert abs(result.probability_churn + result.probability_no_churn - 1) < 1e-9
