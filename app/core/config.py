import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings:
    """Пути и настройки сервиса. Можно переопределить через переменные окружения."""

    def __init__(self) -> None:
        self.dataset_path = Path(
            os.getenv("CHURN_DATASET_PATH", BASE_DIR / "data" / "churn_dataset.csv")
        )
        self.model_dir = Path(os.getenv("CHURN_MODEL_DIR", BASE_DIR / "models"))

    @property
    def model_path(self) -> Path:
        return self.model_dir / "churn_model.joblib"

    @property
    def history_path(self) -> Path:
        return self.model_dir / "training_history.json"


settings = Settings()
