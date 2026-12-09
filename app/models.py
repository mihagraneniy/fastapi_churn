from pathlib import Path
from datetime import datetime, timezone

import joblib


MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"


def save_churn_model(model, metrics):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_data = {
        "model": model,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics
    }

    joblib.dump(model_data, MODEL_PATH)

    return model_data


def load_churn_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)