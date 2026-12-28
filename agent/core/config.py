"""Atomic JSON configuration persistence with backward-compatible defaults."""

from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any


class ConfigError(RuntimeError):
    """Raised when configuration cannot be safely loaded or saved."""


def merge_defaults(data: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """Recursively fill missing keys from defaults without overwriting user values."""
    merged: dict[str, Any] = deepcopy(defaults)
    for key, value in data.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_defaults(value, merged[key])
        else:
            merged[key] = deepcopy(value)
    return merged


def load_json_config(path: Path, defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a JSON object from disk, applying defaults for missing fields."""
    base_defaults = deepcopy(defaults) if defaults is not None else {}
    if not path.exists():
        return base_defaults

    try:
        raw_text = path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"读取配置文件失败 ({path.name}): {exc}") from exc

    if not isinstance(parsed, dict):
        raise ConfigError(f"配置文件根节点必须为 JSON 对象 ({path.name})")

    return merge_defaults(parsed, base_defaults)


def save_json_config_atomic(path: Path, data: dict[str, Any]) -> None:
    """Atomically write a JSON object via a temp file in the same directory + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=4) + "\n"

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ConfigError(f"保存配置文件失败 ({path.name}): {exc}") from exc
