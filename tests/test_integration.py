import pytest

from app.ml.dataset import prepare_dataset
from app.ml.pipeline import evaluate_model, train_churn_model
from tests.conftest import LOYAL_CUSTOMER, SAMPLE_CUSTOMER
from tests.synthetic import SYNTHETIC_ROWS, make_synthetic_dataset


# --- день 12: полный сценарий на настоящем churn_dataset.csv ---------------------------

@pytest.mark.real_dataset
def test_full_scenario_on_real_dataset(client):
    # 1. Чтение датасета
    info = client.get("/dataset/info").json()
    assert info["rows_count"] == 2000

    # 2. До обучения предсказание недоступно
    assert client.post("/predict", json=SAMPLE_CUSTOMER).json()["code"] == "model_not_trained"

    # 3. Обучение
    train = client.post("/model/train", json={"model_type": "logreg"})
    assert train.status_code == 200
    assert train.json()["metrics"]["roc_auc"] > 0.5

    # 4. Статус
    status = client.get("/model/status").json()
    assert status["trained"] is True
    assert status["model_type"] == "logreg"
    assert status["metrics"] == train.json()["metrics"]

    # 5. Предсказание
    predictions = client.post("/predict", json=[SAMPLE_CUSTOMER, LOYAL_CUSTOMER]).json()
    assert len(predictions) == 2
    assert predictions[0]["probability_churn"] > predictions[1]["probability_churn"]

    # 6. История
    assert client.get("/model/metrics").json()["latest"]["id"] == train.json()["run_id"]


def test_full_scenario_on_synthetic_dataset(client):
    train = client.post("/model/train", json={"model_type": "random_forest", "hyperparameters": {"n_estimators": 50}})
    assert train.status_code == 200
    assert train.json()["train_rows"] + train.json()["test_rows"] == SYNTHETIC_ROWS

    assert client.get("/model/status").json()["model_type"] == "random_forest"

    prediction = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert prediction.status_code == 200
    assert prediction.json()["churn"] in (0, 1)


# --- день 12: повторяемость ------------------------------------------------------------

def test_synthetic_dataset_is_deterministic():
    assert make_synthetic_dataset().equals(make_synthetic_dataset())
    assert not make_synthetic_dataset(seed=1).equals(make_synthetic_dataset(seed=0))


def test_synthetic_dataset_has_both_classes():
    churn_rate = make_synthetic_dataset()["churn"].mean()
    assert 0.2 <= churn_rate <= 0.3


@pytest.mark.parametrize("model_type", ["logreg", "random_forest"])
def test_training_is_reproducible(model_type):
    X_train, X_test, y_train, y_test = prepare_dataset()

    first = train_churn_model(X_train, y_train, model_type)
    second = train_churn_model(X_train, y_train, model_type)

    assert evaluate_model(first, X_test, y_test) == evaluate_model(second, X_test, y_test)
    assert (first.predict_proba(X_test) == second.predict_proba(X_test)).all()


def test_api_training_is_reproducible(client):
    first = client.post("/model/train").json()["metrics"]
    second = client.post("/model/train").json()["metrics"]
    assert first == second


def test_model_learns_signal_from_synthetic_data():
    X_train, X_test, y_train, y_test = prepare_dataset()
    metrics = evaluate_model(train_churn_model(X_train, y_train), X_test, y_test)
    assert metrics["roc_auc"] > 0.8
