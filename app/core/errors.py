import logging
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("churn.errors")


# --- Исключения предметной области -------------------------------------------------

class ChurnServiceError(Exception):
    """Base error: carries HTTP status, machine-readable code and details."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class DatasetNotFoundError(ChurnServiceError):
    status_code = 404
    code = "dataset_not_found"


class EmptyDatasetError(ChurnServiceError):
    status_code = 400
    code = "empty_dataset"


class InvalidDatasetError(ChurnServiceError):
    status_code = 422
    code = "invalid_dataset"


class InvalidTrainingConfigError(ChurnServiceError):
    status_code = 422
    code = "invalid_training_config"


class InvalidInputError(ChurnServiceError):
    status_code = 422
    code = "invalid_input"


class ModelNotTrainedError(ChurnServiceError):
    status_code = 503
    code = "model_not_trained"


class PredictionError(ChurnServiceError):
    status_code = 500
    code = "prediction_error"


# --- Формат ответа ---------------------------------------------------------------------

def error_body(code: str, message: str, details: Any = None) -> dict:
    return {"code": code, "message": message, "details": details}


def error_response(status_code: int, code: str, message: str, details: Any = None) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=error_body(code, message, details))


HTTP_ERROR_CODES = {
    400: "bad_request",
    404: "not_found",
    405: "method_not_allowed",
    422: "validation_error",
    503: "service_unavailable",
}

UNION_TAG_MARKER = "FeatureVectorChurn"


def _simplify_validation_errors(errors: list[dict], body: Any) -> list[dict]:
    """Turn pydantic errors into {field, message, type}.

    /predict accepts an object or a list, so pydantic reports errors for both
    variants of the union. Keep only the errors for the variant the client sent.
    """
    if isinstance(body, dict):
        errors = [e for e in errors if not any(str(p).startswith("list[") for p in e["loc"])] or errors
    elif isinstance(body, list):
        errors = [e for e in errors if not (len(e["loc"]) > 1 and e["loc"][1] == UNION_TAG_MARKER)] or errors

    simplified = []
    for error in errors:
        path = [
            str(part)
            for part in error["loc"]
            if part != "body" and UNION_TAG_MARKER not in str(part)
        ]
        simplified.append(
            {
                "field": ".".join(path) or "body",
                "message": error["msg"],
                "type": error["type"],
            }
        )
    return simplified


# --- Обработчики ----------------------------------------------------------------------

async def churn_error_handler(request: Request, exc: ChurnServiceError) -> JSONResponse:
    log = logger.error if exc.status_code >= 500 else logger.warning
    log("%s %s -> %s %s: %s", request.method, request.url.path, exc.status_code, exc.code, exc.message)
    return error_response(exc.status_code, exc.code, exc.message, exc.details)


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    if isinstance(exc.detail, str):
        message, details = exc.detail, None
    else:
        message, details = HTTPStatus(exc.status_code).phrase, exc.detail

    code = HTTP_ERROR_CODES.get(exc.status_code, "http_error")
    return error_response(exc.status_code, code, message, details)


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = _simplify_validation_errors(list(exc.errors()), getattr(exc, "body", None))
    logger.warning("%s %s -> 422 validation_error: %s", request.method, request.url.path, details)
    return error_response(
        422,
        "validation_error",
        f"Request validation failed: {len(details)} error(s)",
        details,
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return error_response(500, "internal_error", "Internal server error")


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ChurnServiceError, churn_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
