import logging

from tests.conftest import SAMPLE_CUSTOMER


# --- день 13: /health ---------------------------------------------------------------

def test_health_without_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "degraded",
        "model_loaded": False,
        "model_type": None,
        "trained_at": None,
        "dataset_available": True,
    }


def test_health_with_model(trained_client):
    body = trained_client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_type"] == "logreg"
    assert body["trained_at"] is not None


def test_health_without_dataset(trained_client, use_dataset):
    use_dataset(None)
    body = trained_client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["dataset_available"] is False
    assert body["model_loaded"] is True


# --- день 13: логирование ключевых событий -------------------------------------------

def messages(caplog):
    return [r.getMessage() for r in caplog.records if r.name.startswith("churn")]


def test_logs_dataset_loading_and_training(client, caplog):
    with caplog.at_level(logging.INFO, logger="churn"):
        client.post("/model/train", json={"model_type": "logreg"})

    assert any("Dataset loaded" in m for m in messages(caplog))
    api_logs = messages(caplog)
    assert any("Training started: model_type=logreg" in m for m in api_logs)
    assert any("Training finished" in m and "run_id=1" in m for m in api_logs)


def test_logs_predict_calls(trained_client, caplog):
    with caplog.at_level(logging.INFO, logger="churn"):
        trained_client.post("/predict", json=[SAMPLE_CUSTOMER, SAMPLE_CUSTOMER])

    assert any("Predict: 2 customer(s)" in m for m in messages(caplog))


def test_logs_errors(client, caplog):
    with caplog.at_level(logging.WARNING, logger="churn"):
        client.post("/predict", json=SAMPLE_CUSTOMER)
        client.post("/predict", json={"monthly_fee": "x"})

    error_logs = messages(caplog)
    assert any("model_not_trained" in m for m in error_logs)
    assert any("validation_error" in m for m in error_logs)


def test_logs_model_loading_on_startup(trained_client, caplog):
    from fastapi.testclient import TestClient

    import app.main as main_module
    from app.ml import storage

    storage.reset_current_model()
    with caplog.at_level(logging.INFO, logger="churn"):
        with TestClient(main_module.app):
            pass

    assert any("Saved churn model loaded" in m for m in messages(caplog))
