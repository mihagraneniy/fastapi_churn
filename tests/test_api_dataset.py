import pytest

from app.ml.dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES

pytestmark = pytest.mark.real_dataset  # проверки на настоящем churn_dataset.csv


# --- день 1 ----------------------------------------------------------------

def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "ml churn service is running"}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "degraded"  # модель ещё не обучена
    assert body["dataset_available"] is True
    assert body["model_loaded"] is False


def test_openapi_docs_available(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "FeatureVectorChurn" in schema["components"]["schemas"]
    assert "PredictionResponseChurn" in schema["components"]["schemas"]


# --- день 3: /dataset/preview, /dataset/info --------------------------------

def test_dataset_preview_default(client):
    response = client.get("/dataset/preview")
    assert response.status_code == 200
    body = response.json()
    assert body["rows_count"] == 5
    assert len(body["data"]) == 5
    assert set(body["data"][0]) == set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["churn"])


def test_dataset_preview_custom_n(client):
    body = client.get("/dataset/preview", params={"n": 10}).json()
    assert body["rows_count"] == 10
    assert len(body["data"]) == 10


def test_dataset_preview_n_bigger_than_dataset(client, use_dataset):
    use_dataset(
        "monthly_fee,usage_hours,support_requests,account_age_months,failed_payments,"
        "region,device_type,payment_method,autopay_enabled,churn\n"
        "9.99,27.92,1,14,1,america,desktop,card,1,1\n"
    )
    body = client.get("/dataset/preview", params={"n": 50}).json()
    assert body["rows_count"] == 1


def test_dataset_preview_validates_n(client):
    assert client.get("/dataset/preview", params={"n": 0}).status_code == 422
    assert client.get("/dataset/preview", params={"n": 101}).status_code == 422


def test_dataset_preview_missing_file(client, use_dataset):
    use_dataset(None)
    assert client.get("/dataset/preview").status_code == 404


def test_dataset_preview_bad_row(client, use_dataset):
    use_dataset("monthly_fee,churn\nnot_a_number,0\n")
    assert client.get("/dataset/preview").status_code == 422


def test_dataset_info(client):
    response = client.get("/dataset/info")
    assert response.status_code == 200
    body = response.json()
    assert body["rows_count"] == 2000
    assert body["columns_count"] == 10
    assert "churn" in body["columns"]
    assert body["churn_distribution"] == {"0": 1597, "1": 403}


def test_dataset_info_missing_file(client, use_dataset):
    use_dataset(None)
    assert client.get("/dataset/info").status_code == 404


def test_dataset_info_without_churn_column(client, use_dataset):
    use_dataset("monthly_fee,region\n9.99,europe\n")
    assert client.get("/dataset/info").status_code == 422


def test_dataset_info_empty_file(client, use_dataset):
    use_dataset("")
    assert client.get("/dataset/info").status_code == 400


# --- день 4: /dataset/split-info ---------------------------------------------

def test_dataset_split_info(client):
    response = client.get("/dataset/split-info")
    assert response.status_code == 200
    body = response.json()

    assert body["train"]["rows_count"] == 1600
    assert body["test"]["rows_count"] == 400
    assert body["features"] == {
        "numeric": NUMERIC_FEATURES,
        "categorical": CATEGORICAL_FEATURES,
    }

    for part in ("train", "test"):
        distribution = body[part]["churn_distribution"]
        assert set(distribution) == {"0", "1"}
        total = sum(item["count"] for item in distribution.values())
        assert total == body[part]["rows_count"]
        assert abs(distribution["1"]["percentage"] - 20.15) < 1


def test_dataset_split_info_missing_file(client, use_dataset):
    use_dataset(None)
    assert client.get("/dataset/split-info").status_code == 404


def test_dataset_split_info_missing_columns(client, use_dataset):
    use_dataset("monthly_fee,churn\n1,0\n2,1\n")
    assert client.get("/dataset/split-info").status_code == 422


def test_dataset_split_info_empty_file(client, use_dataset):
    use_dataset("")
    assert client.get("/dataset/split-info").status_code == 400
