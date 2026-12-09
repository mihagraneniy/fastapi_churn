import logging

import pandas as pd
from pydantic import ValidationError
from sklearn.model_selection import train_test_split

from app.core.config import settings
from app.core.errors import DatasetNotFoundError, EmptyDatasetError, InvalidDatasetError
from app.schemas import DatasetRowChurn

logger = logging.getLogger("churn.dataset")

# Числовые признаки
NUMERIC_FEATURES = [
    "monthly_fee",
    "usage_hours",
    "support_requests",
    "account_age_months",
    "failed_payments",
]

# Категориальные признаки
CATEGORICAL_FEATURES = [
    "region",
    "device_type",
    "payment_method",
    "autopay_enabled",
]

# Целевая переменная
TARGET = "churn"

# Порядок признаков, в котором модель их получает при обучении и предсказании
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_dataset() -> pd.DataFrame:
    """Read churn dataset from CSV into pandas DataFrame."""
    path = settings.dataset_path

    if not path.exists():
        raise DatasetNotFoundError(f"Dataset not found: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise EmptyDatasetError("Dataset file is empty")
    except pd.errors.ParserError as exc:
        raise InvalidDatasetError("Dataset file cannot be parsed as CSV", str(exc))

    if df.empty:
        raise EmptyDatasetError("Dataset is empty")

    logger.info("Dataset loaded from %s: %d rows, %d columns", path, df.shape[0], df.shape[1])
    return df


def load_dataset_rows() -> list[DatasetRowChurn]:
    """Convert CSV rows into Pydantic DatasetRowChurn objects."""
    rows = []
    for index, record in enumerate(load_dataset().to_dict(orient="records")):
        try:
            rows.append(DatasetRowChurn.model_validate(record))
        except ValidationError as exc:
            raise InvalidDatasetError(
                f"Dataset row {index} is invalid",
                [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()],
            )
    return rows


def features_to_frame(customers) -> pd.DataFrame:
    """Convert FeatureVectorChurn objects into a DataFrame with training column order."""
    return pd.DataFrame(
        [customer.model_dump() for customer in customers],
        columns=FEATURES,
    )


def check_required_columns(df: pd.DataFrame) -> None:
    missing_columns = [column for column in FEATURES + [TARGET] if column not in df.columns]
    if missing_columns:
        raise InvalidDatasetError(
            "Dataset is missing required columns",
            {"missing_columns": missing_columns},
        )


def prepare_dataset(test_size: float = 0.2, random_state: int = 42):
    """Split dataset into X/y train/test and fill missing feature values."""
    df = load_dataset()
    check_required_columns(df)

    # Строки без целевой переменной для обучения бесполезны
    dropped = int(df[TARGET].isna().sum())
    if dropped:
        logger.warning("Dropped %d rows without churn value", dropped)
    df = df.dropna(subset=[TARGET])

    if df[TARGET].nunique() < 2:
        raise InvalidDatasetError(
            "Dataset must contain both churn classes",
            {"classes": sorted(df[TARGET].unique().tolist())},
        )

    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError as exc:
        raise InvalidDatasetError("Dataset is too small to split into train and test", str(exc))

    # Пропуски заполняем статистиками только обучающей выборки:
    # медиана для числовых признаков, самое частое значение для категориальных
    for column in NUMERIC_FEATURES:
        median_value = X_train[column].median()
        X_train[column] = X_train[column].fillna(median_value)
        X_test[column] = X_test[column].fillna(median_value)

    for column in CATEGORICAL_FEATURES:
        mode_values = X_train[column].mode()
        if not mode_values.empty:
            X_train[column] = X_train[column].fillna(mode_values.iloc[0])
            X_test[column] = X_test[column].fillna(mode_values.iloc[0])

    return X_train, X_test, y_train, y_test


def class_distribution(y) -> dict:
    counts = y.value_counts().sort_index()
    total = len(y)
    return {
        str(label): {
            "count": int(count),
            "percentage": round(int(count) / total * 100, 2),
        }
        for label, count in counts.items()
    }
