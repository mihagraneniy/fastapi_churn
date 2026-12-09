import pytest

from tests.conftest import LOYAL_CUSTOMER, SAMPLE_CUSTOMER


def assert_valid_prediction(item: dict):
    assert set(item) == {"churn", "probability_no_churn", "probability_churn"}
    assert item["churn"] in (0, 1)
    assert item["probability_no_churn"] + item["probability_churn"] == pytest.approx(1.0)
    # Предсказанный класс согласован с вероятностями (порог 0.5)
    assert item["churn"] == int(item["probability_churn"] > 0.5)


def test_predict_without_model_returns_503(client):
    response = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert response.status_code == 503
    assert "not trained" in response.json()["message"]


def test_predict_single_customer(trained_client):
    response = trained_client.post("/predict", json=SAMPLE_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, dict)
    assert_valid_prediction(body)


def test_predict_batch(trained_client):
    response = trained_client.post("/predict", json=[SAMPLE_CUSTOMER, LOYAL_CUSTOMER])
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, list)
    assert len(body) == 2
    for item in body:
        assert_valid_prediction(item)


def test_predict_batch_with_one_item_returns_list(trained_client):
    body = trained_client.post("/predict", json=[SAMPLE_CUSTOMER]).json()
    assert isinstance(body, list) and len(body) == 1


def test_predict_empty_list(trained_client):
    response = trained_client.post("/predict", json=[])
    assert response.status_code == 422
    assert response.json()["message"] == "Customer list cannot be empty"


def test_risky_customer_more_likely_to_churn_than_loyal(trained_client):
    risky, loyal = trained_client.post("/predict", json=[SAMPLE_CUSTOMER, LOYAL_CUSTOMER]).json()
    assert risky["probability_churn"] > loyal["probability_churn"]


def test_predict_unknown_category_is_handled(trained_client):
    customer = {**SAMPLE_CUSTOMER, "region": "antarctica", "device_type": "smart_tv"}
    response = trained_client.post("/predict", json=customer)
    assert response.status_code == 200
    assert_valid_prediction(response.json())


def test_predict_strips_whitespace_in_strings(trained_client):
    spaced = {**SAMPLE_CUSTOMER, "region": "  america  "}
    a = trained_client.post("/predict", json=spaced).json()
    b = trained_client.post("/predict", json=SAMPLE_CUSTOMER).json()
    assert a == b


@pytest.mark.parametrize(
    "payload",
    [
        {k: v for k, v in SAMPLE_CUSTOMER.items() if k != "monthly_fee"},
        {**SAMPLE_CUSTOMER, "monthly_fee": "expensive"},
        {**SAMPLE_CUSTOMER, "support_requests": 1.5},
        "not a json object",
    ],
    ids=["missing_field", "wrong_type_float", "wrong_type_int", "string_body"],
)
def test_predict_invalid_payload(trained_client, payload):
    assert trained_client.post("/predict", json=payload).status_code == 422


def test_predict_docs_have_examples(client):
    schema = client.get("/openapi.json").json()
    examples = schema["paths"]["/predict"]["post"]["requestBody"]["content"]["application/json"]["examples"]
    assert {"single_customer", "multiple_customers"} <= set(examples)
