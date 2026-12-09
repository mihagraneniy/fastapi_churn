from fastapi import APIRouter, Body, Query

from app.api.docs import TRAIN_ERROR_RESPONSES
from app.ml.dataset import FEATURES, NUMERIC_FEATURES, TARGET
from app.ml.history import best_record, get_history
from app.ml.pipeline import get_known_categories
from app.ml.storage import model_state
from app.ml.training import run_training
from app.schemas import FeatureVectorChurn, MetricName, ModelType, TrainingConfigChurn

router = APIRouter(prefix="/model", tags=["model"])


@router.post("/train", responses=TRAIN_ERROR_RESPONSES)
def train_model(config: TrainingConfigChurn | None = Body(default=None)):
    """Train a model on churn_dataset.csv; empty body means logreg with defaults."""
    return run_training(config or TrainingConfigChurn())


@router.get("/status")
def model_status():
    return {
        "trained": model_state["model"] is not None,
        "trained_at": model_state["trained_at"],
        "model_type": model_state["model_type"],
        "hyperparameters": model_state["hyperparameters"],
        "metrics": model_state["metrics"],
    }


@router.get("/metrics")
def model_metrics(
    limit: int = Query(default=10, ge=1, le=100, description="How many recent runs to return"),
    model_type: ModelType | None = Query(default=None, description="Show only runs of this model type"),
    best_by: MetricName = Query(default="f1", description="Metric used to pick the best run"),
):
    """Metrics of the latest training run and history of recent runs."""
    all_runs = get_history(model_type=model_type)

    return {
        "latest": all_runs[0] if all_runs else None,
        "best": best_record(all_runs, best_by),
        "best_by": best_by,
        "total_runs": len(all_runs),
        "history": all_runs[:limit],
    }


@router.get("/schema")
def model_schema():
    """Features expected by /predict: names, types and order."""
    fields = FeatureVectorChurn.model_fields
    known_categories = get_known_categories(model_state["model"])

    features = []
    for name in FEATURES:
        item = {
            "name": name,
            "type": fields[name].annotation.__name__,
            "kind": "numeric" if name in NUMERIC_FEATURES else "categorical",
            "required": fields[name].is_required(),
        }
        if name in known_categories:
            item["known_values"] = known_categories[name]
        features.append(item)

    return {
        "target": TARGET,
        "target_values": [0, 1],
        "features_count": len(features),
        "features": features,
    }
