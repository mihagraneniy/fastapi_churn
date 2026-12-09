from fastapi import APIRouter, Query

from app.core.errors import InvalidDatasetError
from app.ml.dataset import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    class_distribution,
    load_dataset,
    load_dataset_rows,
    prepare_dataset,
)

router = APIRouter(prefix="/dataset", tags=["dataset"])


@router.get("/preview")
def dataset_preview(n: int = Query(default=5, ge=1, le=100)):
    """First N rows of the churn dataset."""
    rows = load_dataset_rows()
    return {
        "rows_count": min(n, len(rows)),
        "data": [row.model_dump() for row in rows[:n]],
    }


@router.get("/info")
def dataset_info():
    """Size, columns and churn class distribution."""
    df = load_dataset()

    if TARGET not in df.columns:
        raise InvalidDatasetError(
            "Dataset does not contain 'churn' column",
            {"missing_columns": [TARGET]},
        )

    churn_distribution = df[TARGET].value_counts(dropna=False).sort_index()

    return {
        "rows_count": int(df.shape[0]),
        "columns_count": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "churn_distribution": {
            str(label): int(count) for label, count in churn_distribution.items()
        },
    }


@router.get("/split-info")
def dataset_split_info():
    """Train/test sizes and churn distribution in each part."""
    X_train, X_test, y_train, y_test = prepare_dataset()

    return {
        "train": {
            "rows_count": len(X_train),
            "churn_distribution": class_distribution(y_train),
        },
        "test": {
            "rows_count": len(X_test),
            "churn_distribution": class_distribution(y_test),
        },
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
    }
