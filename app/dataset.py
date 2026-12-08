
from pathlib import Path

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
