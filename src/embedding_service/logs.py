"""Structured logs: JSON lines on stdout, a request ID per request, and one log line each."""

import json
import logging
import sys
import time
import uuid
from datetime import UTC, datetime
from logging import ERROR, INFO, WARNING

from fastapi import FastAPI, Request

request_logger = logging.getLogger("embedding_service.requests")


class JsonFormatter(logging.Formatter):
    """Format a record as one JSON object, including any `fields` passed in `extra`."""

    def format(self, record: logging.LogRecord) -> str:
        """Return the record as a JSON string, with the traceback if there is one."""
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging() -> None:
    """Write the service's INFO logs and other libraries' warnings to stdout, as JSON."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=WARNING, handlers=[handler])
    logging.getLogger("embedding_service").setLevel(INFO)


def add_request_logging(app: FastAPI) -> None:
    """Give every request an ID, return it in `X-Request-ID`, and log one line per request."""

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        """Run the request, then log its outcome with the fields the endpoint recorded."""
        request.state.request_id = uuid.uuid4().hex
        request.state.log_fields = {}
        started = time.perf_counter()
        response = None
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        finally:
            status = response.status_code if response else 500
            fields = {
                "request_id": request.state.request_id,
                "method": request.method,
                "path": request.url.path,
                "status": status,
                "duration_ms": ms_since(started),
                **request.state.log_fields,
            }
            level = WARNING if status == 503 else ERROR if status >= 500 else INFO
            request_logger.log(level, "request", extra={"fields": fields}, exc_info=not response)


def ms_since(started: float) -> float:
    """Milliseconds since a `time.perf_counter()` reading, to one decimal."""
    return round((time.perf_counter() - started) * 1000, 1)
