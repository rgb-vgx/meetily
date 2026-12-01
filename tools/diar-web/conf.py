"""Single-file configuration loader for the meeting-note services.

All deployment configuration lives in ``conf/conf.json`` and is mounted into
each container at ``/etc/meetily/conf.json`` (GitOps overrides it by editing
that one file). The file is optional: when it is absent every service keeps
using environment variables and built-in defaults.

Precedence is **env > conf.json > defaults**, so ``running.sh`` and
one-off ``docker run -e ...`` keep working and can always override a value.

Schema::

    {
      "common": { "HF_HOME": "/hf" },
      "web":    { "LIVE_DIAR_MODE": "http", ... },
      "asr":    { "OFFLINE_MODEL": "...", ... },
      "embed":  { "EMBEDDING_DEVICE": "cpu", ... },
      "diar":   { "DIAR_DEVICE": "cpu", ... }
    }

Each service calls ``apply_conf("<section>")`` before reading its own
environment. Values may be strings, numbers or booleans; everything is
converted to the environment-variable form the services already parse.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_CONF_PATH = "/etc/meetily/conf.json"


def conf_path(path: str | os.PathLike | None = None) -> Path | None:
    """Resolve the configuration file: explicit path, env var, then default."""
    candidate = path or os.environ.get("MEETILY_CONF") or DEFAULT_CONF_PATH
    file_path = Path(candidate)
    return file_path if file_path.is_file() else None


def load(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Read conf.json; a missing or malformed file yields an empty config."""
    file_path = conf_path(path)
    if file_path is None:
        return {}
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _env_value(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if value is None:
        return ""
    return str(value)


def apply_conf(
    section: str | None = None,
    path: str | os.PathLike | None = None,
) -> dict[str, str]:
    """Export a conf.json section into ``os.environ`` without overriding it.

    ``common`` is applied first, then the requested section. Returns the
    values that were actually set (for logging and tests).
    """
    payload = load(path)
    if not payload:
        return {}
    applied: dict[str, str] = {}
    for part in ("common", section):
        if not part:
            continue
        values = payload.get(part)
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            name = str(key)
            if name in os.environ:
                continue
            os.environ[name] = _env_value(value)
            applied[name] = os.environ[name]
    return applied
