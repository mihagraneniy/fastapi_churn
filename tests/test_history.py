from app.core.config import settings
from app.ml.history import append_history, best_record, get_history, load_history


# --- день 11: хранение истории ----------------------------------------------------------

def test_history_empty_when_no_file():
    assert load_history() == []


def test_append_history_assigns_ids_and_timestamp():
    first = append_history({"model_type": "logreg", "metrics": {"f1": 0.5}})
    second = append_history({"model_type": "random_forest", "metrics": {"f1": 0.7}})

    assert (first["id"], second["id"]) == (1, 2)
    assert "timestamp" in first
    assert settings.history_path.exists()
    assert [r["id"] for r in load_history()] == [1, 2]


def test_get_history_newest_first_with_filter_and_limit():
    for model_type in ["logreg", "random_forest", "logreg", "logreg"]:
        append_history({"model_type": model_type, "metrics": {"f1": 0.5}})

    assert [r["id"] for r in get_history()] == [4, 3, 2, 1]
    assert [r["id"] for r in get_history(model_type="logreg")] == [4, 3, 1]
    assert [r["id"] for r in get_history(limit=2)] == [4, 3]


def test_corrupted_history_file_is_ignored():
    settings.history_path.parent.mkdir(parents=True, exist_ok=True)
    settings.history_path.write_text("{ not json", encoding="utf-8")
    assert load_history() == []
    assert append_history({"model_type": "logreg"})["id"] == 1


def test_best_record():
    records = [
        {"id": 1, "metrics": {"f1": 0.4, "roc_auc": 0.9}},
        {"id": 2, "metrics": {"f1": 0.6, "roc_auc": 0.8}},
    ]
    assert best_record(records, "f1")["id"] == 2
    assert best_record(records, "roc_auc")["id"] == 1
    assert best_record([], "f1") is None


# --- день 11: GET /model/metrics -----------------------------------------------------------

def test_metrics_before_any_training(client):
    body = client.get("/model/metrics").json()
    assert body["latest"] is None
    assert body["best"] is None
    assert body["total_runs"] == 0
    assert body["history"] == []


def test_each_training_is_recorded(client):
    client.post("/model/train", json={"model_type": "logreg"})
    client.post("/model/train", json={"model_type": "random_forest", "hyperparameters": {"n_estimators": 20}})

    body = client.get("/model/metrics").json()
    assert body["total_runs"] == 2

    latest = body["latest"]
    assert latest["model_type"] == "random_forest"
    assert latest["hyperparameters"]["n_estimators"] == 20
    assert set(latest["metrics"]) == {"accuracy", "f1", "precision", "recall", "roc_auc"}
    assert 0.5 <= latest["metrics"]["roc_auc"] <= 1
    assert [r["model_type"] for r in body["history"]] == ["random_forest", "logreg"]


def test_train_response_contains_run_id(client):
    assert client.post("/model/train").json()["run_id"] == 1
    assert client.post("/model/train").json()["run_id"] == 2


def test_metrics_filter_limit_and_best(client):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {"C": 0.01}})
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {"C": 1.0}})
    client.post("/model/train", json={"model_type": "random_forest", "hyperparameters": {"n_estimators": 20}})

    body = client.get("/model/metrics", params={"model_type": "logreg", "limit": 1}).json()
    assert body["total_runs"] == 2
    assert len(body["history"]) == 1
    assert body["latest"]["hyperparameters"]["C"] == 1.0

    best = body["best"]
    assert best["model_type"] == "logreg"
    assert best["metrics"]["f1"] == max(
        r["metrics"]["f1"] for r in client.get("/model/metrics", params={"model_type": "logreg"}).json()["history"]
    )

    by_auc = client.get("/model/metrics", params={"best_by": "roc_auc"}).json()
    assert by_auc["best_by"] == "roc_auc"


def test_failed_training_is_not_recorded(client):
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {"n_estimators": 5}})
    assert client.get("/model/metrics").json()["total_runs"] == 0


def test_metrics_invalid_query(client):
    assert client.get("/model/metrics", params={"model_type": "svm"}).status_code == 422
    assert client.get("/model/metrics", params={"best_by": "loss"}).status_code == 422
    assert client.get("/model/metrics", params={"limit": 0}).status_code == 422
