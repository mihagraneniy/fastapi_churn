import json
import logging
from datetime import datetime, timezone

from app.core.config import settings

logger = logging.getLogger("churn.history")


def load_history() -> list[dict]:
    """All training records, oldest first. A broken file is treated as empty."""
    path = settings.history_path
    if not path.exists():
        return []

    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.warning("Training history file %s is corrupted, starting a new one", path)
        return []

    return records if isinstance(records, list) else []


def append_history(record: dict) -> dict:
    history = load_history()
    record = {
        "id": len(history) + 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **record,
    }
    history.append(record)

    path = settings.history_path
    path.parent.mkdir(parents=True, exist_ok=True)

    # Пишем во временный файл и подменяем, чтобы не оставить файл наполовину записанным
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)

    return record


def get_history(model_type: str | None = None, limit: int | None = None) -> list[dict]:
    """Training records, newest first, optionally filtered by model type."""
    records = list(reversed(load_history()))
    if model_type is not None:
        records = [r for r in records if r.get("model_type") == model_type]
    if limit is not None:
        records = records[:limit]
    return records


def best_record(records: list[dict], metric: str) -> dict | None:
    scored = [r for r in records if r.get("metrics", {}).get(metric) is not None]
    return max(scored, key=lambda r: r["metrics"][metric], default=None)
