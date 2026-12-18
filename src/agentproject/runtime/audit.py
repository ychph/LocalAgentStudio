"""Local JSON Lines events for model traffic and Agent runs."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
import json
import logging
import os
import re
from threading import Lock

from agentproject.config import Settings


_context: ContextVar[dict] = ContextVar("audit_context", default={})
_lock = Lock()
_logger = logging.getLogger(__name__)
_sensitive_fields = {"authorization", "api_key", "apikey", "access_token", "password", "secret",
                     "permission_token", "permission_admin_token", "x_agent_permission_token",
                     "x_agent_permission_admin"}
_bearer = re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]+")


@contextmanager
def audit_scope(**fields):
    token = _context.set({**_context.get(), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def redact(value, secret: str):
    if isinstance(value, dict):
        return {
            key: "[REDACTED]" if key.lower().replace("-", "_") in _sensitive_fields
            else redact(item, secret)
            for key, item in value.items()
            if key not in {"reasoning_content", "reasoning"}
        }
    if isinstance(value, (list, tuple)):
        return [redact(item, secret) for item in value]
    if isinstance(value, str):
        if value.startswith("data:image/") and ";base64," in value:
            return "[IMAGE DATA OMITTED]"
        if secret:
            value = value.replace(secret, "[REDACTED]")
        return _bearer.sub(r"\1[REDACTED]", value)
    return value


def credential_values(settings: Settings) -> tuple[str, ...]:
    secrets = [settings.api_key, *[secret.get_secret_value() for secret in (
        settings.glm_api_key, settings.deepseek_api_key, settings.tavily_api_key,
        settings.memory_llm_key, settings.memory_embedding_key, settings.permission_admin_token,
    )]]
    return tuple(sorted(set(filter(None, secrets)), key=lambda value: (-len(value), value)))


def record(settings: Settings, event: str, **fields):
    if not settings.log_enabled:
        return
    stamp = datetime.now().astimezone()
    path = settings.log_dir / f"{stamp:%Y-%m-%d-%H}.log"
    entry = redact({
        "timestamp": stamp.isoformat(timespec="milliseconds"),
        "event": event, **_context.get(), **fields,
    }, "")
    for secret in credential_values(settings):
        entry = redact(entry, secret)
    line = (json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    try:
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
            fd = os.open(path, flags, 0o600)
            with os.fdopen(fd, "ab", buffering=0) as output:
                output.write(line)
    except OSError:
        _logger.warning("Could not write Agent audit log")
