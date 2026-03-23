"""
AgriSarthi AI — Structured Logging
Console (JSON) + Rotating file (backend/logs/app.log, 10MB x 5)
"""
import logging
import logging.handlers
import sys
import json
import os
from datetime import datetime, timezone
from app.core.config import settings

_LOG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "logs"
)
os.makedirs(_LOG_DIR, exist_ok=True)
_LOG_FILE = os.path.join(_LOG_DIR, "app.log")

_handlers = None


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        if hasattr(record, "request_id"):
            log_obj["request_id"] = record.request_id
        if hasattr(record, "latency_ms"):
            log_obj["latency_ms"] = record.latency_ms
        return json.dumps(log_obj, ensure_ascii=False)


def _build_handlers():
    global _handlers
    if _handlers:
        return _handlers
    fmt = JSONFormatter()

    # Console
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    console.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)

    # Rotating file — always JSON
    try:
        file_h = logging.handlers.RotatingFileHandler(
            _LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_h.setFormatter(fmt)
        file_h.setLevel(logging.DEBUG)
        _handlers = [console, file_h]
    except Exception:
        _handlers = [console]

    return _handlers


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        for h in _build_handlers():
            logger.addHandler(h)
        logger.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)
        logger.propagate = False
    return logger


def configure_root_logging():
    """Suppress noisy third-party loggers. Call once at startup."""
    for lib in ["httpx", "httpcore", "PIL", "transformers",
                "sentence_transformers", "torch", "faiss", "urllib3"]:
        logging.getLogger(lib).setLevel(logging.WARNING)