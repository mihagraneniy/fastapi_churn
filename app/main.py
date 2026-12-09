from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import dataset, model, predict, system
from app.core.errors import register_error_handlers
from app.core.logging import setup_logging
from app.ml.storage import load_current_model
from app.schemas import ErrorResponse

setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # При старте подхватываем сохранённую модель, если она есть
    load_current_model()
    yield


app = FastAPI(
    title="Churn Prediction API",
    description="Training and serving a customer churn classification model",
    version="1.0.0",
    lifespan=lifespan,
    responses={500: {"model": ErrorResponse, "description": "Internal error"}},
)

register_error_handlers(app)

app.include_router(system.router)
app.include_router(dataset.router)
app.include_router(model.router)
app.include_router(predict.router)
