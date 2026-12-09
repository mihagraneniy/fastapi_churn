import joblib

from app.ml.dataset import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    features_to_frame,
    prepare_dataset,
)
from app.schemas import FeatureVectorChurn
from app.ml.pipeline import train_churn_model
from tests.conftest import LOYAL_CUSTOMER, SAMPLE_CUSTOMER


# --- день 9: признаки -------------------------------------------------------------

def test_feature_lists_match_pydantic_model():
    assert set(FEATURES) == set(FeatureVectorChurn.model_fields)
    assert not set(NUMERIC_FEATURES) & set(CATEGORICAL_FEATURES)


def test_features_to_frame_keeps_training_order():
    # Ключи в обратном порядке — колонки всё равно должны идти как при обучении
    reversed_customer = dict(reversed(list(SAMPLE_CUSTOMER.items())))
    frame = features_to_frame([FeatureVectorChurn(**reversed_customer)])
    assert list(frame.columns) == FEATURES
    assert frame.iloc[0]["monthly_fee"] == SAMPLE_CUSTOMER["monthly_fee"]


def test_pipeline_saved_and_loaded_as_single_object(tmp_path):
    X_train, X_test, y_train, _ = prepare_dataset()
    model = train_churn_model(X_train, y_train)

    path = tmp_path / "pipeline.joblib"
    joblib.dump(model, path)
    loaded = joblib.load(path)

    # Загруженный объект сам делает и масштабирование, и one-hot кодирование
    raw = features_to_frame([FeatureVectorChurn(**SAMPLE_CUSTOMER), FeatureVectorChurn(**LOYAL_CUSTOMER)])
    assert (loaded.predict_proba(raw) == model.predict_proba(raw)).all()
    assert set(loaded.named_steps) == {"preprocessor", "classifier"}


# --- день 9: GET /model/schema ----------------------------------------------------

def test_model_schema_without_model(client):
    response = client.get("/model/schema")
    assert response.status_code == 200
    body = response.json()

    assert body["target"] == "churn"
    assert body["features_count"] == 9
    assert [f["name"] for f in body["features"]] == FEATURES

    types = {f["name"]: f["type"] for f in body["features"]}
    assert types["monthly_fee"] == "float"
    assert types["support_requests"] == "int"
    assert types["region"] == "str"

    kinds = {f["name"]: f["kind"] for f in body["features"]}
    assert kinds["usage_hours"] == "numeric"
    assert kinds["device_type"] == "categorical"
    assert all("known_values" not in f for f in body["features"])


def test_model_schema_with_trained_model_lists_categories(trained_client):
    features = {f["name"]: f for f in trained_client.get("/model/schema").json()["features"]}
    assert set(features["region"]["known_values"]) == {"africa", "america", "asia", "europe"}
    assert features["autopay_enabled"]["known_values"] == [0, 1]
    assert "known_values" not in features["monthly_fee"]
