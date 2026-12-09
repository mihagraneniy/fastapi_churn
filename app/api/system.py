from fastapi import APIRouter

from app.core.config import settings
from app.ml.storage import model_state

router = APIRouter(tags=["system"])


@router.get("/")
def root():
    return {"message": "ml churn service is running"}


@router.get("/health")
def health():
    """Service state: is the model available and is the dataset in place."""
    model_loaded = model_state["model"] is not None
    dataset_available = settings.dataset_path.is_file()

    return {
        "status": "ok" if model_loaded and dataset_available else "degraded",
        "model_loaded": model_loaded,
        "model_type": model_state["model_type"],
        "trained_at": model_state["trained_at"],
        "dataset_available": dataset_available,
    }
