"""Full training run: data preparation, fit, evaluation, saving and history."""

import logging
import time

from app.core.config import settings
from app.ml.dataset import prepare_dataset
from app.ml.history import append_history
from app.ml.pipeline import evaluate_model, resolve_hyperparameters, train_churn_model
from app.ml.storage import save_churn_model, set_current_model
from app.schemas import TrainingConfigChurn

logger = logging.getLogger("churn.training")


def run_training(config: TrainingConfigChurn) -> dict:
    hyperparameters = resolve_hyperparameters(config.model_type, config.hyperparameters)

    logger.info("Training started: model_type=%s, hyperparameters=%s", config.model_type, hyperparameters)
    started = time.perf_counter()

    X_train, X_test, y_train, y_test = prepare_dataset()
    model = train_churn_model(X_train, y_train, config.model_type, config.hyperparameters)
    metrics = evaluate_model(model, X_test, y_test)

    set_current_model(save_churn_model(model, metrics, config.model_type, hyperparameters))

    record = append_history(
        {
            "model_type": config.model_type,
            "hyperparameters": hyperparameters,
            "metrics": metrics,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        }
    )
    logger.info(
        "Training finished in %.2f s: run_id=%d, metrics=%s",
        time.perf_counter() - started,
        record["id"],
        metrics,
    )

    return {
        "status": "success",
        "run_id": record["id"],
        "model_type": config.model_type,
        "hyperparameters": hyperparameters,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "metrics": metrics,
        "saved_to": str(settings.model_path),
    }
