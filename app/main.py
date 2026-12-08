
from fastapi import FastAPI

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
