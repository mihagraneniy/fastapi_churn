import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.ml import storage
from app.core.config import settings
from tests.synthetic import make_synthetic_dataset


SAMPLE_CUSTOMER = {
    "monthly_fee": 49.99,
    "usage_hours": 12.5,
    "support_requests": 4,
    "account_age_months": 3,
    "failed_payments": 2,
    "region": "america",
    "device_type": "mobile",
    "payment_method": "card",
    "autopay_enabled": 0,
}

LOYAL_CUSTOMER = {
    "monthly_fee": 9.99,
    "usage_hours": 40.0,
    "support_requests": 0,
    "account_age_months": 36,
    "failed_payments": 0,
    "region": "europe",
    "device_type": "desktop",
    "payment_method": "card",
    "autopay_enabled": 1,
}


@pytest.fixture(autouse=True)
def synthetic_dataset(request, tmp_path, monkeypatch):
    """По умолчанию тесты работают на маленьком синтетическом датасете.

    Тесты с маркером real_dataset используют data/churn_dataset.csv.
    """
    if request.node.get_closest_marker("real_dataset"):
        return settings.dataset_path

    path = tmp_path / "synthetic_churn.csv"
    make_synthetic_dataset().to_csv(path, index=False)
    monkeypatch.setattr(settings, "dataset_path", path)
    return path


@pytest.fixture(autouse=True)
def isolated_model_storage(tmp_path, monkeypatch):
    """Каждый тест сохраняет модель во временную папку и стартует без модели."""
    model_dir = tmp_path / "models"
    monkeypatch.setattr(settings, "model_dir", model_dir)

    storage.reset_current_model()
    yield model_dir
    storage.reset_current_model()


@pytest.fixture
def client():
    # Контекстный менеджер запускает startup-событие (загрузку модели с диска)
    with TestClient(main_module.app) as test_client:
        yield test_client


@pytest.fixture
def trained_client(client):
    response = client.post("/model/train")
    assert response.status_code == 200, response.text
    return client


@pytest.fixture
def use_dataset(tmp_path, monkeypatch):
    """Подменяет путь к датасету на временный CSV с переданным содержимым."""

    def _use(content: str | None):
        path = tmp_path / "churn_dataset.csv"
        if content is not None:
            path.write_text(content, encoding="utf-8")
        monkeypatch.setattr(settings, "dataset_path", path)
        return path

    return _use
