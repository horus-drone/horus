"""Lightweight rotating JSONL event logger for Gemini Autonomous Vision skills and safety events."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping

from horus.paths import detect_project_root
from horus.autonomy.key_manager import redact_gemini_key


def default_autonomy_log_dir(log_dir: Path | str | None = None) -> Path:
    if log_dir is not None:
        return Path(log_dir).expanduser().resolve()
    env_override = os.environ.get("HORUS_AUTONOMY_LOG_DIR", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    root = detect_project_root()
    if root is not None:
        return (root / "logs" / "autonomy").resolve()
    return (Path.cwd() / "logs" / "autonomy").resolve()


class AutonomyEventLogger:
    """Appends structured Autonomous Vision events to rotating `./logs/autonomy/events.jsonl` and EventBus."""

    def __init__(
        self,
        *,
        log_dir: Path | str | None = None,
        event_bus: Any | None = None,
        max_bytes: int = 5 * 1024 * 1024,
        backup_count: int = 3,
    ) -> None:
        self.log_dir = default_autonomy_log_dir(log_dir)
        self.log_path = self.log_dir / "events.jsonl"
        self.event_bus = event_bus
        self.max_bytes = max(65536, int(max_bytes))
        self.backup_count = max(1, int(backup_count))
        self._lock = threading.Lock()
        self._secrets: tuple[str, ...] = ()

    def set_redacted_secrets(self, *secrets: str | None) -> None:
        with self._lock:
            self._secrets = tuple(s.strip() for s in secrets if s and str(s).strip())

    def emit(self, kind: str, summary: str, data: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            secrets = self._secrets
        safe_summary = str(redact_gemini_key(str(summary), *secrets))
        safe_data = redact_gemini_key(dict(data or {}), *secrets)
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "kind": str(kind),
            "summary": safe_summary,
            "data": safe_data,
        }

        if self.event_bus is not None:
            try:
                self.event_bus.publish(str(kind), safe_summary, **safe_data)
            except Exception:
                pass

        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
        with self._lock:
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                if self.log_path.is_file() and self.log_path.stat().st_size + len(line) > self.max_bytes:
                    self._rotate_locked()
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
            except OSError:
                pass
        return record

    def _rotate_locked(self) -> None:
        for idx in range(self.backup_count, 0, -1):
            src = self.log_path if idx == 1 else self.log_dir / f"events.jsonl.{idx - 1}"
            dst = self.log_dir / f"events.jsonl.{idx}"
            if src.is_file():
                try:
                    os.replace(src, dst)
                except OSError:
                    pass
