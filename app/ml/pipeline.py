from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.errors import InvalidTrainingConfigError
from app.ml.dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES

# Доступные модели и их гиперпараметры по умолчанию
MODEL_REGISTRY = {
    "logreg": (
        LogisticRegression,
        {"max_iter": 1000, "class_weight": "balanced"},
    ),
    "random_forest": (
        RandomForestClassifier,
        {"n_estimators": 200, "class_weight": "balanced", "random_state": 42},
    ),
}


def resolve_hyperparameters(model_type: str, hyperparameters: dict | None = None) -> dict:
    """Гиперпараметры по умолчанию, перекрытые пользовательскими."""
    if model_type not in MODEL_REGISTRY:
        raise InvalidTrainingConfigError(
            f"Unknown model_type '{model_type}'. Available: {sorted(MODEL_REGISTRY)}"
        )
    _, defaults = MODEL_REGISTRY[model_type]
    return {**defaults, **(hyperparameters or {})}


def build_classifier(model_type: str, hyperparameters: dict | None = None):
    params = resolve_hyperparameters(model_type, hyperparameters)
    model_class, _ = MODEL_REGISTRY[model_type]

    try:
        return model_class().set_params(**params)
    except ValueError as exc:
        # неизвестный гиперпараметр
        raise InvalidTrainingConfigError(str(exc), {"model_type": model_type})


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def train_churn_model(X_train, y_train, model_type: str = "logreg", hyperparameters: dict | None = None):
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", build_classifier(model_type, hyperparameters)),
        ]
    )
    try:
        pipeline.fit(X_train, y_train)
    except (ValueError, TypeError) as exc:
        # sklearn проверяет значения гиперпараметров при fit
        raise InvalidTrainingConfigError(str(exc), {"model_type": model_type})
    return pipeline


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    return {name: round(float(value), 4) for name, value in metrics.items()}


def get_known_categories(model) -> dict[str, list]:
    """Categories seen by the OneHotEncoder during training."""
    if model is None:
        return {}

    encoder = model.named_steps["preprocessor"].named_transformers_["cat"]
    return {
        feature: categories.tolist()
        for feature, categories in zip(CATEGORICAL_FEATURES, encoder.categories_)
    }
