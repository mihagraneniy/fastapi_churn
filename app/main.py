from fastapi import FastAPI, HTTPException, Query

from app.models import FeatureVectorChurn
from app.dataset import load_dataset, load_dataset_rows

app = FastAPI(
    title="ML Churn Service",
    description="Customer Churn Prediction API",
    version="0.1.0"
)


@app.get("/")
async def root():
    return {
        "message": "ml churn service is running"
    }


@app.get("/health")
async def health():
    return {
        "status": "ok"
    }

@app.post("/predict", response_model=FeatureVectorChurn)
async def predict(features: FeatureVectorChurn):
    """
    Temporary prediction endpoint.
    Returns the received features without modification.
    """
    return features


@app.get("/dataset/preview")
async def dataset_preview(
    n: int = Query(default=5, ge=1, le=100)
):
    """Return first N rows from churn dataset."""

    try:
        rows = load_dataset_rows()
        return {
            "rows_count": min(n, len(rows)),
            "data": [row.model_dump() for row in rows[:n]]
        }

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset loading error: {str(e)}"
        )


@app.get("/dataset/info")
async def dataset_info():
    """Return basic information about churn dataset."""

    try:
        df = load_dataset()

        if "churn" not in df.columns:
            raise HTTPException(
                status_code=422,
                detail="Dataset does not contain 'churn' column"
            )

        churn_distribution = df["churn"].value_counts(
            dropna=False
        ).sort_index()

        distribution = {
            str(label): int(count)
            for label, count in churn_distribution.items()
        }

        return {
            "rows_count": int(df.shape[0]),
            "columns_count": int(df.shape[1]),
            "columns": df.columns.tolist(),
            "churn_distribution": distribution
        }

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset loading error: {str(e)}"
        )
