# Образ для запуска churn сервиса (для разработки см. Dockerfile.dev и docker-compose.yml)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Зависимости ставим отдельным слоем, чтобы он кешировался при изменении кода
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY data ./data

# Сервис работает не от root; модели и история обучений пишутся в /app/models
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/models \
    && chown appuser:appuser /app/models
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
