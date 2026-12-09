import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.api import dataset as dataset_api
from app.ml import storage
from app.ml.dataset import FEATURES
from tests.conftest import SAMPLE_CUSTOMER


def assert_error_format(response, status_code: int, code: str):
    assert response.status_code == status_code, response.text
    body = response.json()
    assert set(body) == {"code", "message", "details"}
    assert body["code"] == code
    assert isinstance(body["message"], str) and body["message"]
    assert "Traceback" not in response.text
    return body


# --- день 10: отсутствие обученной модели --------------------------------------------

def test_predict_without_model(client):
    body = assert_error_format(client.post("/predict", json=SAMPLE_CUSTOMER), 503, "model_not_trained")
    assert "/model/train" in body["message"]


# --- день 10: неверное количество признаков ------------------------------------------

def test_predict_missing_feature(trained_client):
    payload = {k: v for k, v in SAMPLE_CUSTOMER.items() if k != "usage_hours"}
    body = assert_error_format(trained_client.post("/predict", json=payload), 422, "validation_error")
    assert body["details"] == [{"field": "usage_hours", "message": "Field required", "type": "missing"}]


def test_predict_extra_feature(trained_client):
    payload = {**SAMPLE_CUSTOMER, "age": 30}
    body = assert_error_format(trained_client.post("/predict", json=payload), 422, "validation_error")
    assert body["details"][0]["field"] == "age"
    assert body["details"][0]["type"] == "extra_forbidden"


def test_predict_several_missing_features(trained_client):
    body = assert_error_format(
        trained_client.post("/predict", json={"monthly_fee": 10.0}), 422, "validation_error"
    )
    assert {d["field"] for d in body["details"]} == set(SAMPLE_CUSTOMER) - {"monthly_fee"}


def test_predict_batch_error_points_to_item(trained_client):
    bad = {k: v for k, v in SAMPLE_CUSTOMER.items() if k != "region"}
    body = assert_error_format(
        trained_client.post("/predict", json=[SAMPLE_CUSTOMER, bad]), 422, "validation_error"
    )
    assert body["details"][0]["field"] == "1.region"


# --- день 10: неверные типы значений --------------------------------------------------

@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("usage_hours", "a lot"),
        ("support_requests", 2.5),
        ("region", 123),
        ("autopay_enabled", 5),
        ("monthly_fee", -10),
    ],
)
def test_predict_wrong_values(trained_client, field, value):
    payload = {**SAMPLE_CUSTOMER, field: value}
    body = assert_error_format(trained_client.post("/predict", json=payload), 422, "validation_error")
    assert [d["field"] for d in body["details"]] == [field]


def test_predict_empty_list(trained_client):
    assert_error_format(trained_client.post("/predict", json=[]), 422, "invalid_input")


def test_predict_invalid_json(trained_client):
    response = trained_client.post(
        "/predict", content="{not json", headers={"Content-Type": "application/json"}
    )
    assert_error_format(response, 422, "validation_error")


# --- день 10: пустой датасет и ошибки обучения ----------------------------------------

def test_train_empty_dataset(client, use_dataset):
    use_dataset("")
    assert_error_format(client.post("/model/train"), 400, "empty_dataset")


def test_train_missing_dataset(client, use_dataset):
    use_dataset(None)
    assert_error_format(client.post("/model/train"), 404, "dataset_not_found")


def test_train_missing_columns(client, use_dataset):
    use_dataset("monthly_fee,churn\n1,0\n2,1\n")
    body = assert_error_format(client.post("/model/train"), 422, "invalid_dataset")
    assert "region" in body["details"]["missing_columns"]


def test_train_single_class_dataset(client, use_dataset):
    header = ",".join(FEATURES + ["churn"])
    rows = [f"9.99,{i},0,{i},0,europe,desktop,card,1,0" for i in range(1, 11)]
    use_dataset("\n".join([header, *rows]) + "\n")
    assert_error_format(client.post("/model/train"), 422, "invalid_dataset")


def test_train_invalid_hyperparameter(client):
    response = client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {"n_estimators": 5}})
    assert_error_format(response, 422, "invalid_training_config")


def test_train_unknown_model_type(client):
    body = assert_error_format(client.post("/model/train", json={"model_type": "svm"}), 422, "validation_error")
    assert body["details"][0]["field"] == "model_type"


def test_unknown_route(client):
    assert_error_format(client.get("/no/such/route"), 404, "not_found")


def test_method_not_allowed(client):
    assert_error_format(client.get("/model/train"), 405, "method_not_allowed")


# --- день 10: неожиданные ошибки без трассировки --------------------------------------

def test_unexpected_error_hides_traceback(monkeypatch, isolated_model_storage):
    def boom():
        raise RuntimeError("secret internal details")

    monkeypatch.setattr(dataset_api, "load_dataset", boom)

    with TestClient(main_module.app, raise_server_exceptions=False) as client:
        response = client.get("/dataset/info")

    body = assert_error_format(response, 500, "internal_error")
    assert "secret" not in response.text
    assert body["details"] is None


def test_prediction_failure_is_wrapped(trained_client, monkeypatch):
    class BrokenModel:
        def predict(self, X):
            raise RuntimeError("broken")

    monkeypatch.setitem(storage.model_state, "model", BrokenModel())
    assert_error_format(trained_client.post("/predict", json=SAMPLE_CUSTOMER), 500, "prediction_error")


# --- день 10: примеры ошибок в документации --------------------------------------------

def test_error_examples_in_openapi(client):
    paths = client.get("/openapi.json").json()["paths"]

    train_responses = paths["/model/train"]["post"]["responses"]
    assert {"400", "404", "422"} <= set(train_responses)

    predict_responses = paths["/predict"]["post"]["responses"]
    assert {"422", "503"} <= set(predict_responses)
    examples = predict_responses["422"]["content"]["application/json"]["examples"]
    assert {"missing_feature", "wrong_type", "empty_list"} <= set(examples)
