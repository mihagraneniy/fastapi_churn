from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from app.dataset import NUMERIC_FEATURES, CATEGORICAL_FEATURES


def train_churn_model(X_train, y_train):
    # Предобработка числовых признаков
    numeric_transformer = StandardScaler()

    # Предобработка категориальных признаков
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore"
    )

    # Объединяем обработчики признаков
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES)
        ]
    )

    # Создаём единый pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
        ]
    )

    # Обучаем pipeline
    pipeline.fit(X_train, y_train)

    return pipeline