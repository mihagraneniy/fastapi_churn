
from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd

from app.schemas import DatasetRowChurn


# Путь к датасету относительно корня проекта
DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "churn_dataset.csv"


def load_dataset() -> pd.DataFrame:
    """Read churn dataset from CSV into pandas DataFrame."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    return pd.read_csv(DATASET_PATH)


def load_dataset_rows() -> list[DatasetRowChurn]:
    """Convert CSV rows into Pydantic DatasetRowChurn objects."""

    df = load_dataset()

    records = df.to_dict(orient="records")

    return [
        DatasetRowChurn.model_validate(row)
        for row in records
    ]


#Числовые признаки
NUMERIC_FEATURES = [
    "monthly_fee",
    "usage_hours",
    "support_requests",
    "account_age_months",
    "failed_payments"
]

#Категориальные признаки
CATEGORICAL_FEATURES = [
    "region",
    "device_type",
    "payment_method",
    "autopay_enabled"
]

#Таргет
TARGET = "churn"


def prepare_dataset(test_size: float = 0.2, random_state: int = 42):
    df = load_dataset()

    # Проверяем наличие необходимых столбцов
    required_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns in dataset: {missing_columns}")

    # Разделяем признаки X и целевую переменную y
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df[TARGET].copy()

    # Разделяем данные на train и test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Заполняем пропуски на основе только обучающей выборки
    # Для числовых признаков используем медиану
    # Для категориальных — самое частое значение
    for column in NUMERIC_FEATURES:
        median_value = X_train[column].median()
        X_train[column] = X_train[column].fillna(median_value)
        X_test[column] = X_test[column].fillna(median_value)

    for column in CATEGORICAL_FEATURES:
        mode_values = X_train[column].mode()

        if not mode_values.empty:
            mode_value = mode_values.iloc[0]
            X_train[column] = X_train[column].fillna(mode_value)
            X_test[column] = X_test[column].fillna(mode_value)

    return X_train, X_test, y_train, y_test