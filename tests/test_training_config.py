import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from app.core.errors import InvalidTrainingConfigError
from app.ml.dataset import prepare_dataset
from app.schemas import TrainingConfigChurn
from app.ml.pipeline import build_classifier, resolve_hyperparameters, train_churn_model
from tests.conftest import SAMPLE_CUSTOMER


# --- день 8: выбор модели ---------------------------------------------------------

def test_training_config_defaults():
    config = TrainingConfigChurn()
    assert config.model_type == "logreg"
    assert config.hyperparameters == {}


def test_training_config_rejects_unknown_model_type():
    with pytest.raises(ValueError):
        TrainingConfigChurn(model_type="xgboost")


@pytest.mark.parametrize(
    ("model_type", "expected_class"),
    [("logreg", LogisticRegression), ("random_forest", RandomForestClassifier)],
)
def test_build_classifier_by_type(model_type, expected_class):
    assert isinstance(build_classifier(model_type), expected_class)


def test_user_hyperparameters_override_defaults():
    params = resolve_hyperparameters("random_forest", {"n_estimators": 10, "max_depth": 3})
    assert params["n_estimators"] == 10
    assert params["max_depth"] == 3
    assert params["random_state"] == 42  # значение по умолчанию сохранилось

    classifier = build_classifier("random_forest", {"n_estimators": 10, "max_depth": 3})
    assert classifier.n_estimators == 10
    assert classifier.max_depth == 3


def test_unknown_hyperparameter_raises():
    with pytest.raises(InvalidTrainingConfigError):
        build_classifier("logreg", {"n_estimators": 10})


def test_unknown_model_type_raises():
    with pytest.raises(InvalidTrainingConfigError, match="Unknown model_type"):
        resolve_hyperparameters("svm")


def test_train_random_forest_pipeline():
    X_train, X_test, y_train, _ = prepare_dataset()
    model = train_churn_model(X_train, y_train, "random_forest", {"n_estimators": 20})
    assert isinstance(model.named_steps["classifier"], RandomForestClassifier)
    assert model.predict_proba(X_test).shape == (len(X_test), 2)


# --- день 8: API ----------------------------------------------------------------------

def test_train_without_body_uses_logreg(client):
    body = client.post("/model/train").json()
    assert body["model_type"] == "logreg"
    assert body["hyperparameters"]["max_iter"] == 1000


def test_train_random_forest_via_api(client):
    response = client.post(
        "/model/train",
        json={"model_type": "random_forest", "hyperparameters": {"n_estimators": 30, "max_depth": 5}},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_type"] == "random_forest"
    assert body["hyperparameters"]["n_estimators"] == 30

    status = client.get("/model/status").json()
    assert status["model_type"] == "random_forest"
    assert status["hyperparameters"]["max_depth"] == 5

    prediction = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert prediction.status_code == 200


def test_train_with_custom_logreg_params(client):
    response = client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {"C": 0.1}})
    assert response.status_code == 200
    assert client.get("/model/status").json()["hyperparameters"]["C"] == 0.1


@pytest.mark.parametrize(
    "payload",
    [
        {"model_type": "xgboost"},
        {"model_type": "logreg", "hyperparameters": {"n_estimators": 10}},
        {"model_type": "random_forest", "hyperparameters": {"n_estimators": -5}},
        {"model_type": "logreg", "hyperparameters": "C=1"},
    ],
    ids=["unknown_model", "unknown_param", "invalid_value", "params_not_dict"],
)
def test_train_invalid_config(client, payload):
    assert client.post("/model/train", json=payload).status_code == 422
    assert client.get("/model/status").json()["trained"] is False


def test_model_type_survives_restart(client, isolated_model_storage):
    import app.main as main_module
    from app.ml import storage
    from fastapi.testclient import TestClient

    client.post("/model/train", json={"model_type": "random_forest", "hyperparameters": {"n_estimators": 15}})
    storage.reset_current_model()

    with TestClient(main_module.app) as restarted:
        status = restarted.get("/model/status").json()

    assert status["model_type"] == "random_forest"
    assert status["hyperparameters"]["n_estimators"] == 15
