"""Local daily checkpoint progress store isolated by server, preset, and reset cycle.

Independent implementation for MAA-SP with atomic JSON persistence.
Renewable tasks (e.g. RealEstate income, stamina/schedule activities) are never
auto-skipped based solely on calendar date.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from agent.core.config import load_json_config, save_json_config_atomic
from agent.core.logging_utils import redact_sensitive_text

TaskStatus = Literal["verified", "failed", "pending_verify"]
VALID_STATUSES: tuple[TaskStatus, ...] = ("verified", "failed", "pending_verify")

# Default game daily reset hour (04:00 local server time).
DEFAULT_RESET_HOUR = 4

# Tasks whose resources regenerate or can legitimately run multiple times in one day.
RENEWABLE_TASKS: frozenset[str] = frozenset(
    {
        "RealEstate",
        "CoffeeShop",
        "CardGame",
        "TrainingRun",
        "TrainingCombat",
    }
)


def game_cycle_id(now: datetime | None = None, *, reset_hour: int = DEFAULT_RESET_HOUR) -> str:
    """Return YYYY-MM-DD for the current game reset cycle."""
    if type(reset_hour) is not int or not 0 <= reset_hour <= 23:
        raise ValueError(f"每日重置小时必须为 0~23 的整数，当前为 {reset_hour!r}")
    current = now if now is not None else datetime.now()
    if current.hour < reset_hour:
        current = current - timedelta(days=1)
    return current.strftime("%Y-%m-%d")


@dataclass(frozen=True, slots=True)
class TaskCheckpoint:
    """Recorded status for one task within a specific reset cycle."""

    status: TaskStatus
    updated_at: str
    note: str = ""


@dataclass(slots=True)
class CycleProgress:
    """Checkpoint snapshot scoped to (server, preset, cycle_id)."""

    server: str
    preset: str
    cycle_id: str
    tasks: dict[str, TaskCheckpoint] = field(default_factory=dict)
    last_failed_task: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "server": self.server,
            "preset": self.preset,
            "cycle_id": self.cycle_id,
            "last_failed_task": self.last_failed_task,
            "tasks": {
                task_id: {
                    "status": cp.status,
                    "updated_at": cp.updated_at,
                    "note": cp.note,
                }
                for task_id, cp in self.tasks.items()
            },
        }


class DailyProgressStore:
    """Atomic, scope-isolated checkpoint store for daily task execution."""

    SCHEMA_VERSION = 1

    def __init__(self, path: Path, *, reset_hour: int = DEFAULT_RESET_HOUR) -> None:
        if type(reset_hour) is not int or not 0 <= reset_hour <= 23:
            raise ValueError(f"每日重置小时必须为 0~23 的整数，当前为 {reset_hour!r}")
        self.path = path
        self.reset_hour = reset_hour

    @staticmethod
    def _scope_key(server: str, preset: str) -> str:
        clean_server = server.strip().upper()
        clean_preset = preset.strip()
        if not clean_server or not clean_preset:
            raise ValueError("区服与预设名称不能为空")
        return f"{clean_server}:{clean_preset}"

    def _load_raw(self) -> tuple[dict[str, object], dict[str, object]]:
        defaults: dict[str, object] = {"version": self.SCHEMA_VERSION, "scopes": {}}
        data = load_json_config(self.path, defaults=defaults)
        scopes = data.get("scopes")
        if not isinstance(scopes, dict):
            scopes = {}
            data["scopes"] = scopes
        return data, scopes

    def load(
        self,
        *,
        server: str,
        preset: str,
        now: datetime | None = None,
    ) -> CycleProgress:
        """Load progress for the current reset cycle; stale cycles start fresh."""
        cycle = game_cycle_id(now, reset_hour=self.reset_hour)
        key = self._scope_key(server, preset)
        _, scopes = self._load_raw()
        entry = scopes.get(key)
        if not isinstance(entry, dict) or entry.get("cycle_id") != cycle:
            return CycleProgress(
                server=server.strip().upper(), preset=preset.strip(), cycle_id=cycle
            )

        tasks_raw = entry.get("tasks")
        tasks: dict[str, TaskCheckpoint] = {}
        if isinstance(tasks_raw, dict):
            for task_id, item in tasks_raw.items():
                if not isinstance(item, dict):
                    continue
                status = item.get("status")
                if status not in VALID_STATUSES:
                    continue
                tasks[str(task_id)] = TaskCheckpoint(
                    status=status,
                    updated_at=str(item.get("updated_at") or ""),
                    note=redact_sensitive_text(str(item.get("note") or ""))[:120],
                )

        return CycleProgress(
            server=server.strip().upper(),
            preset=preset.strip(),
            cycle_id=cycle,
            tasks=tasks,
            last_failed_task=str(entry.get("last_failed_task") or ""),
        )

    def record(
        self,
        *,
        server: str,
        preset: str,
        task_id: str,
        status: TaskStatus,
        note: str = "",
        now: datetime | None = None,
    ) -> CycleProgress:
        """Record one task status and persist atomically."""
        clean_task = task_id.strip()
        if not clean_task:
            raise ValueError("任务标识不能为空")
        if status not in VALID_STATUSES:
            raise ValueError(f"无效的任务状态: {status!r}")

        current_time = now if now is not None else datetime.now()
        progress = self.load(server=server, preset=preset, now=current_time)
        progress.tasks[clean_task] = TaskCheckpoint(
            status=status,
            updated_at=current_time.isoformat(timespec="seconds"),
            note=redact_sensitive_text(note.strip())[:120],
        )
        if status == "failed":
            progress.last_failed_task = clean_task
        elif progress.last_failed_task == clean_task:
            progress.last_failed_task = ""

        raw, scopes = self._load_raw()
        scopes[self._scope_key(server, preset)] = progress.to_dict()
        raw["version"] = self.SCHEMA_VERSION
        save_json_config_atomic(self.path, raw)
        return progress

    def reset_scope(
        self,
        *,
        server: str,
        preset: str,
        now: datetime | None = None,
    ) -> CycleProgress:
        """Clear saved progress for one (server, preset) scope."""
        cycle = game_cycle_id(now, reset_hour=self.reset_hour)
        key = self._scope_key(server, preset)
        raw, scopes = self._load_raw()
        scopes.pop(key, None)
        save_json_config_atomic(self.path, raw)
        return CycleProgress(server=server.strip().upper(), preset=preset.strip(), cycle_id=cycle)


def should_skip_task(
    progress: CycleProgress,
    task_id: str,
    *,
    renewable_tasks: frozenset[str] = RENEWABLE_TASKS,
) -> bool:
    """Return True only for non-renewable tasks explicitly verified in this cycle.

    Pending verification and failed tasks are never auto-skipped.
    """
    if task_id in renewable_tasks:
        return False
    checkpoint = progress.tasks.get(task_id)
    return checkpoint is not None and checkpoint.status == "verified"
