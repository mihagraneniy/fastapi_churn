"""Saving/loading the churn pipeline and the in-memory state of the current model."""

import logging
from datetime import datetime, timezone

import joblib

from app.core.config import settings
from app.core.errors import ModelNotTrainedError

logger = logging.getLogger("churn.storage")

EMPTY_MODEL_STATE = {
    "model": None,
    "trained_at": None,
    "metrics": None,
    "model_type": None,
    "hyperparameters": None,
}

# Текущая модель сервиса: заполняется при старте и после каждого обучения
model_state = dict(EMPTY_MODEL_STATE)


def save_churn_model(model, metrics, model_type="logreg", hyperparameters=None) -> dict:
    settings.model_dir.mkdir(parents=True, exist_ok=True)

    model_data = {
        "model": model,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "model_type": model_type,
        "hyperparameters": hyperparameters or {},
    }
    joblib.dump(model_data, settings.model_path)

    return model_data


def load_churn_model() -> dict | None:
    if not settings.model_path.exists():
        return None

    return joblib.load(settings.model_path)


def set_current_model(model_data: dict) -> None:
    model_state.update(EMPTY_MODEL_STATE)
    model_state.update(model_data)


def reset_current_model() -> None:
    model_state.update(EMPTY_MODEL_STATE)


def load_current_model() -> bool:
    """Load the saved model from disk into model_state (called on startup)."""
    saved_data = load_churn_model()

    if saved_data is None:
        logger.info("No saved churn model found at %s", settings.model_path)
        return False

    set_current_model(saved_data)
    logger.info(
        "Saved churn model loaded: type=%s, trained_at=%s",
        model_state["model_type"],
        model_state["trained_at"],
    )
    return True


def get_current_model():
    model = model_state["model"]
    if model is None:
        raise ModelNotTrainedError(
            "Churn model is not trained. Train the model first via POST /model/train."
        )
    return model
