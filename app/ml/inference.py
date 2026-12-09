import logging
import time

from app.core.errors import PredictionError
from app.ml.dataset import features_to_frame
from app.schemas import FeatureVectorChurn, PredictionResponseChurn

logger = logging.getLogger("churn.inference")


def predict_churn(model, customers: list[FeatureVectorChurn]) -> list[PredictionResponseChurn]:
    started = time.perf_counter()

    # Набор и порядок колонок совпадают с обучением
    X = features_to_frame(customers)

    try:
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)
    except Exception as exc:
        raise PredictionError("Model failed to make a prediction", str(exc))

    results = []
    for prediction, probability in zip(predictions, probabilities):
        class_probabilities = dict(zip(model.classes_.tolist(), probability.tolist()))
        results.append(
            PredictionResponseChurn(
                churn=int(prediction),
                probability_no_churn=class_probabilities.get(0, 0.0),
                probability_churn=class_probabilities.get(1, 0.0),
            )
        )

    logger.info(
        "Predict: %d customer(s), %d predicted to churn, %.1f ms",
        len(results),
        sum(r.churn for r in results),
        (time.perf_counter() - started) * 1000,
    )
    return results
