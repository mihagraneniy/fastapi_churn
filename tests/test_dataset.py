import pytest

from app.ml.dataset import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    load_dataset,
    load_dataset_rows,
    prepare_dataset,
)
from app.core.errors import DatasetNotFoundError, InvalidDatasetError
from app.schemas import DatasetRowChurn

HEADER = ",".join(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET])

pytestmark = pytest.mark.real_dataset  # проверки на настоящем churn_dataset.csv


def make_csv(rows: list[str]) -> str:
    return "\n".join([HEADER, *rows]) + "\n"


def balanced_rows(n_per_class: int = 10) -> list[str]:
    rows = []
    for i in range(n_per_class):
        rows.append(f"9.99,{20 + i},0,{12 + i},0,europe,desktop,card,1,0")
        rows.append(f"49.99,{2 + i},5,{1 + i},2,america,mobile,paypal,0,1")
    return rows


# --- день 3: загрузка датасета ---------------------------------------------

def test_load_real_dataset():
    df = load_dataset()
    assert len(df) == 2000
    assert list(df.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]


def test_load_dataset_rows_returns_pydantic_objects():
    rows = load_dataset_rows()
    assert len(rows) == 2000
    assert all(isinstance(row, DatasetRowChurn) for row in rows)
    assert rows[0].churn in (0, 1)


def test_load_dataset_missing_file(use_dataset):
    use_dataset(None)
    with pytest.raises(DatasetNotFoundError):
        load_dataset()


# --- день 4: подготовка и разбиение -----------------------------------------

def test_prepare_dataset_split_sizes_and_columns():
    X_train, X_test, y_train, y_test = prepare_dataset()

    assert len(X_train) == 1600
    assert len(X_test) == 400
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)
    assert TARGET not in X_train.columns
    assert list(X_train.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES


def test_prepare_dataset_is_stratified():
    _, _, y_train, y_test = prepare_dataset()
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.01)


def test_prepare_dataset_is_reproducible():
    first = prepare_dataset(random_state=7)
    second = prepare_dataset(random_state=7)
    assert first[0].index.equals(second[0].index)


def test_prepare_dataset_custom_test_size():
    X_train, X_test, _, _ = prepare_dataset(test_size=0.5)
    assert len(X_train) == len(X_test) == 1000


def test_prepare_dataset_fills_missing_values(use_dataset):
    rows = balanced_rows()
    rows[0] = ",27.92,1,14,1,,desktop,card,1,0"  # пропуски monthly_fee и region
    rows[3] = "49.99,,5,1,2,america,,paypal,0,1"  # пропуски usage_hours и device_type
    use_dataset(make_csv(rows))

    X_train, X_test, _, _ = prepare_dataset()

    assert not X_train.isna().any().any()
    assert not X_test.isna().any().any()


def test_prepare_dataset_missing_columns(use_dataset):
    use_dataset("monthly_fee,churn\n1.0,0\n2.0,1\n")
    with pytest.raises(InvalidDatasetError, match="missing required columns"):
        prepare_dataset()
