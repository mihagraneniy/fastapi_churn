# Churn Prediction API

Сервис на FastAPI, который обучает модель оттока клиентов (churn) и выдаёт по ней предсказания.

Что умеет сервис:

- показывать датасет `data/churn_dataset.csv` и разбивать его на train и test;
- обучать модель LogisticRegression или RandomForest с выбранными гиперпараметрами;
- сохранять модель на диск и подхватывать её после перезапуска;
- предсказывать класс churn и вероятности для одного клиента или для списка клиентов;
- хранить историю обучений с метриками, чтобы сравнивать настройки;
- возвращать понятные JSON-ошибки, писать логи, проверять своё состояние через `/health`.

## Структура проекта

```
app/
  main.py            # создание приложения, подключение роутеров, загрузка модели при старте
  schemas.py         # Pydantic модели запросов и ответов
  api/               # HTTP-слой
    system.py        #   GET /, GET /health
    dataset.py       #   GET /dataset/preview, /dataset/info, /dataset/split-info
    model.py         #   POST /model/train, GET /model/status, /model/metrics, /model/schema
    predict.py       #   POST /predict
    docs.py          #   примеры запросов и ошибок для /docs
  ml/                # churn pipeline, без FastAPI
    dataset.py       #   чтение CSV, признаки, подготовка и разбиение train/test
    pipeline.py      #   выбор модели, ColumnTransformer + Pipeline, метрики
    training.py      #   полный цикл обучения: данные -> fit -> метрики -> сохранение -> история
    inference.py     #   предсказание по FeatureVectorChurn
    storage.py       #   сохранение и загрузка модели (joblib), текущая модель в памяти
    history.py       #   история обучений в JSON
  core/
    config.py        #   пути к датасету и моделям (переопределяются переменными окружения)
    errors.py        #   исключения, единый формат ошибок, глобальные обработчики
    logging.py       #   настройка логов
data/churn_dataset.csv
models/              # создаётся автоматически: churn_model.joblib, training_history.json
tests/               # pytest
```

## Датасет `churn_dataset.csv`

CSV-файл с заголовком, одна строка описывает одного клиента, 2000 строк.

| Колонка | Тип | Вид | Описание |
|---|---|---|---|
| `monthly_fee` | float | числовой | ежемесячная плата |
| `usage_hours` | float | числовой | часы использования сервиса |
| `support_requests` | int | числовой | обращения в поддержку |
| `account_age_months` | int | числовой | возраст аккаунта в месяцах |
| `failed_payments` | int | числовой | неуспешные платежи |
| `region` | str | категориальный | `europe`, `america`, `asia`, `africa` |
| `device_type` | str | категориальный | `mobile`, `desktop`, `tablet` |
| `payment_method` | str | категориальный | `card`, `paypal`, `crypto` |
| `autopay_enabled` | int (0/1) | категориальный | включён ли автоплатёж |
| `churn` | int (0/1) | целевая | ушёл ли клиент |

Классы несбалансированы: 1597 строк с `churn=0` и 403 строки с `churn=1`. Поэтому модели по умолчанию обучаются с `class_weight="balanced"`, а разбиение на train и test стратифицировано.

Числовые признаки масштабируются через `StandardScaler`, категориальные кодируются через `OneHotEncoder(handle_unknown="ignore")`. Предобработка и модель собраны в один `Pipeline` и сохраняются одним файлом.

## Запуск локально

Нужен Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Документация открывается по адресу http://127.0.0.1:8000/docs.

Переменные окружения (необязательные):

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `CHURN_DATASET_PATH` | `data/churn_dataset.csv` | путь к датасету |
| `CHURN_MODEL_DIR` | `models` | куда сохранять модель и историю обучений |
| `LOG_LEVEL` | `INFO` | уровень логов |

## Запуск в Docker

```bash
docker build -t churn-service .
docker run -d --name churn -p 8000:8000 -v churn-models:/app/models churn-service
curl http://127.0.0.1:8000/health
```

Том `churn-models` нужен, чтобы обученная модель и история обучений сохранялись между перезапусками контейнера. В образ встроен `HEALTHCHECK` на `/health`.

Для разработки есть `docker-compose.yml` и `.devcontainer`. Они используют `Dockerfile.dev`: код монтируется в контейнер, uvicorn запускается с `--reload`.

```bash
docker compose up --build
```

## Эндпоинты

| Метод | Путь | Что делает |
|---|---|---|
| GET | `/` | проверка, что сервис запущен |
| GET | `/health` | загружена ли модель, есть ли датасет (`ok` или `degraded`) |
| GET | `/dataset/preview?n=5` | первые N строк датасета |
| GET | `/dataset/info` | размер, колонки, распределение churn |
| GET | `/dataset/split-info` | размеры train и test, распределение churn в каждой части |
| POST | `/model/train` | обучить модель, вернуть метрики на test |
| GET | `/model/status` | обучена ли модель, когда, тип, гиперпараметры, метрики |
| GET | `/model/metrics` | последнее обучение, лучшее обучение, история (`limit`, `model_type`, `best_by`) |
| GET | `/model/schema` | список признаков, их типы и порядок, известные категории |
| POST | `/predict` | предсказание для одного клиента или списка клиентов |

### Обучение: `POST /model/train`

Если тело запроса пустое, обучается `logreg` с параметрами по умолчанию.

```bash
curl -X POST http://127.0.0.1:8000/model/train \
  -H "Content-Type: application/json" \
  -d '{"model_type": "random_forest", "hyperparameters": {"n_estimators": 300, "max_depth": 8}}'
```

Пример ответа (значения метрик зависят от данных и параметров):

```json
{
  "status": "success",
  "run_id": 3,
  "model_type": "random_forest",
  "hyperparameters": {"n_estimators": 300, "class_weight": "balanced", "random_state": 42, "max_depth": 8},
  "train_rows": 1600,
  "test_rows": 400,
  "metrics": {"accuracy": 0.81, "f1": 0.55, "precision": 0.53, "recall": 0.58, "roc_auc": 0.84},
  "saved_to": "/app/models/churn_model.joblib"
}
```

Доступные `model_type`: `logreg` (LogisticRegression) и `random_forest` (RandomForestClassifier). В `hyperparameters` передаются любые параметры конструктора соответствующего класса из scikit-learn.

### Предсказание: `POST /predict`

Один клиент:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"monthly_fee": 49.99, "usage_hours": 12.5, "support_requests": 4, "account_age_months": 3,
       "failed_payments": 2, "region": "america", "device_type": "mobile",
       "payment_method": "card", "autopay_enabled": 0}'
```

```json
{"churn": 1, "probability_no_churn": 0.21, "probability_churn": 0.79}
```

Если передать список клиентов, ответ тоже будет списком, в том же порядке.

### Формат ошибок

Все ошибки возвращаются в одном формате:

```json
{"code": "model_not_trained", "message": "Churn model is not trained. Train the model first via POST /model/train.", "details": null}
```

| HTTP | `code` | Когда |
|---|---|---|
| 400 | `empty_dataset` | файл датасета пустой или в нём нет строк |
| 404 | `dataset_not_found` | файла датасета нет |
| 404 | `not_found` | неизвестный путь |
| 422 | `validation_error` | неверный набор признаков (лишний или недостающий) или неверный тип значения; в `details` указаны поле и причина |
| 422 | `invalid_input` | пустой список клиентов |
| 422 | `invalid_dataset` | в датасете нет нужных колонок, есть только один класс или строка не проходит проверку |
| 422 | `invalid_training_config` | неизвестный или недопустимый гиперпараметр |
| 503 | `model_not_trained` | `/predict` вызван до обучения модели |
| 500 | `prediction_error` / `internal_error` | непредвиденная ошибка; трассировка в ответ не попадает, только в лог |

## Тесты

```bash
pip install -r requirements-dev.txt
pytest --cov=app --cov-report=term-missing
```

Большинство тестов работает на небольшом синтетическом датасете с фиксированным seed (`tests/synthetic.py`), поэтому результаты повторяемы. Тесты с маркером `real_dataset` проверяют настоящий `data/churn_dataset.csv`. Модели и история обучений в тестах пишутся во временную папку.

## CI

[`.github/workflows/tests.yml`](.github/workflows/tests.yml) запускается при push в main и на каждый pull request. В нём две задачи:

- **test**: pytest с покрытием (порог 80%), таблица покрытия в сводке запуска, артефакт `test-reports` с junit.xml, coverage.xml и HTML-отчётом;
- **docker**: сборка образа, запуск контейнера, проверка `/health`, `/docs`, `/model/train` и `/predict` внутри него.
