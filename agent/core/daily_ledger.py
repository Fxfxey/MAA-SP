"""Local privacy-safe JSONL execution ledger and stamina recovery estimator.

Independent implementation for MAA-SP. Never writes UIDs, account credentials,
or user filesystem paths. Zero telemetry.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from agent.core.logging_utils import create_logger, redact_sensitive_text

LOG = create_logger("maa_sp.daily_ledger")

STAMINA_CAP_DEFAULT = 240
STAMINA_RECOVERY_SECONDS = 360  # 1 stamina per 6 minutes (24h for 240)
_MAX_SUMMARY_LEN = 120
_UID_LIKE_RE = re.compile(r"\b\d{8,12}\b")


def sanitize_ledger_summary(text: str) -> str:
    """Redact local paths, UID-like numbers, and newlines from ledger summaries."""
    cleaned = redact_sensitive_text(text.replace("\r", " ").replace("\n", " ").strip())
    cleaned = _UID_LIKE_RE.sub("<ID>", cleaned)
    return cleaned[:_MAX_SUMMARY_LEN]


def _parse_non_negative_int(value: Any, *, default: int | None = None) -> int | None:
    if type(value) is int and value >= 0:
        return value
    return default


def _parse_non_negative_float(value: Any, *, default: float | None = None) -> float | None:
    if type(value) in (int, float) and math.isfinite(float(value)) and float(value) >= 0.0:
        return float(value)
    return default


def _sanitize_metrics(raw: dict[str, Any]) -> dict[str, int | float | str]:
    cleaned: dict[str, int | float | str] = {}
    for k, v in raw.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, int) or (isinstance(v, float) and math.isfinite(v)):
            cleaned[str(k)] = v
        elif isinstance(v, str):
            cleaned[str(k)] = sanitize_ledger_summary(v)
    return cleaned


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """One privacy-safe task execution record."""

    date: str
    timestamp: str
    task_id: str
    status: str
    duration_s: float = 0.0
    stamina_spent: int = 0
    stamina_remaining: int | None = None
    rounds: int = 0
    summary: str = ""
    metrics: dict[str, int | float | str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        duration = float(self.duration_s)
        safe_duration = round(max(0.0, duration), 1) if math.isfinite(duration) else 0.0
        payload: dict[str, Any] = {
            "date": self.date,
            "timestamp": self.timestamp,
            "task_id": self.task_id,
            "status": self.status,
            "duration_s": safe_duration,
            "stamina_spent": max(0, int(self.stamina_spent)),
            "rounds": max(0, int(self.rounds)),
            "summary": sanitize_ledger_summary(self.summary),
            "metrics": _sanitize_metrics(self.metrics),
        }
        if type(self.stamina_remaining) is int and self.stamina_remaining >= 0:
            payload["stamina_remaining"] = self.stamina_remaining
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LedgerEntry | None:
        if not isinstance(data, dict):
            return None
        entry_date = str(data.get("date") or "").strip()
        timestamp = str(data.get("timestamp") or "").strip()
        task_id = str(data.get("task_id") or "").strip()
        status = str(data.get("status") or "").strip()
        if not entry_date or not timestamp or not task_id or not status:
            return None

        duration_s = _parse_non_negative_float(data.get("duration_s", 0.0))
        stamina_spent = _parse_non_negative_int(data.get("stamina_spent", 0))
        rounds = _parse_non_negative_int(data.get("rounds", 0))
        if duration_s is None or stamina_spent is None or rounds is None:
            return None

        raw_rem = data.get("stamina_remaining")
        rem: int | None = None
        if raw_rem is not None:
            rem = _parse_non_negative_int(raw_rem)
            if rem is None:
                return None

        raw_metrics = data.get("metrics")
        metrics = _sanitize_metrics(raw_metrics) if isinstance(raw_metrics, dict) else {}
        return cls(
            date=entry_date,
            timestamp=timestamp,
            task_id=task_id,
            status=status,
            duration_s=duration_s,
            stamina_spent=stamina_spent,
            stamina_remaining=rem,
            rounds=rounds,
            summary=sanitize_ledger_summary(str(data.get("summary") or "")),
            metrics=metrics,
        )


@dataclass(frozen=True, slots=True)
class LedgerSummary:
    """Today and rolling 7-day summary metrics."""

    today_date: str
    today_duration_s: float = 0.0
    today_stamina: int = 0
    today_runs: int = 0
    today_tasks: int = 0
    today_failures: int = 0
    week_duration_s: float = 0.0
    week_stamina: int = 0
    week_days_active: int = 0
    streak_days: int = 0


@dataclass(frozen=True, slots=True)
class StaminaRecoveryStatus:
    """Estimated current stamina and full-recovery countdown."""

    has_record: bool
    recorded_at: datetime | None = None
    recorded_remaining: int = 0
    cap: int = STAMINA_CAP_DEFAULT
    estimated_now: int = 0
    seconds_to_full: int = 0
    full_at: datetime | None = None
    is_full: bool = False

    def format_text(self) -> str:
        if not self.has_record:
            return "尚无精力读数记录。"
        if self.is_full:
            return f"预计当前精力已满（{self.estimated_now}/{self.cap}）。"
        total_minutes = (self.seconds_to_full + 59) // 60
        hours, minutes = divmod(total_minutes, 60)
        full_str = self.full_at.strftime("%H:%M") if self.full_at is not None else "--:--"
        return (
            f"预计当前精力 {self.estimated_now}/{self.cap}，"
            f"约 {hours} 小时 {minutes} 分钟后回满（预计 {full_str}）。"
        )


def estimate_stamina_recovery(
    recorded_remaining: int,
    recorded_at: datetime,
    *,
    now: datetime | None = None,
    cap: int = STAMINA_CAP_DEFAULT,
    recovery_seconds: int = STAMINA_RECOVERY_SECONDS,
) -> StaminaRecoveryStatus:
    """Estimate current stamina and time to cap based on a past reading."""
    if type(cap) is not int or cap <= 0:
        raise ValueError("精力上限必须为正整数")
    if type(recovery_seconds) is not int or recovery_seconds <= 0:
        raise ValueError("精力恢复间隔必须为正整数")
    if type(recorded_remaining) is not int or recorded_remaining < 0:
        raise ValueError("记录的精力必须为非负整数")

    current = now if now is not None else datetime.now(tz=recorded_at.tzinfo)
    if (current.tzinfo is None) != (recorded_at.tzinfo is None):
        current = current.replace(tzinfo=recorded_at.tzinfo)

    if recorded_remaining >= cap:
        return StaminaRecoveryStatus(
            has_record=True,
            recorded_at=recorded_at,
            recorded_remaining=recorded_remaining,
            cap=cap,
            estimated_now=recorded_remaining,
            seconds_to_full=0,
            full_at=current,
            is_full=True,
        )

    elapsed_s = max(0.0, (current - recorded_at).total_seconds())
    gained = int(elapsed_s // recovery_seconds)
    estimated_now = min(cap, recorded_remaining + gained)

    if estimated_now >= cap:
        return StaminaRecoveryStatus(
            has_record=True,
            recorded_at=recorded_at,
            recorded_remaining=recorded_remaining,
            cap=cap,
            estimated_now=cap,
            seconds_to_full=0,
            full_at=current,
            is_full=True,
        )

    missing_from_recorded = cap - recorded_remaining
    total_needed_s = missing_from_recorded * recovery_seconds
    seconds_to_full = max(0, int(total_needed_s - elapsed_s))
    return StaminaRecoveryStatus(
        has_record=True,
        recorded_at=recorded_at,
        recorded_remaining=recorded_remaining,
        cap=cap,
        estimated_now=estimated_now,
        seconds_to_full=seconds_to_full,
        full_at=current + timedelta(seconds=seconds_to_full),
        is_full=False,
    )


def summarize_entries(
    entries: Sequence[LedgerEntry],
    *,
    today: date | None = None,
) -> LedgerSummary:
    """Aggregate today and trailing 7-day execution metrics."""
    ref_day = today if today is not None else date.today()
    today_str = ref_day.isoformat()
    week_start = ref_day - timedelta(days=6)

    today_duration = 0.0
    today_stamina = 0
    today_runs = 0
    today_tasks = 0
    today_failures = 0
    week_duration = 0.0
    week_stamina = 0
    week_dates: set[date] = set()
    all_dates: set[date] = set()
    skipped_dates = 0

    for entry in entries:
        try:
            entry_day = date.fromisoformat(entry.date)
        except ValueError:
            skipped_dates += 1
            continue
        all_dates.add(entry_day)
        if entry_day == ref_day:
            today_duration += entry.duration_s
            today_stamina += entry.stamina_spent
            today_runs += entry.rounds
            today_tasks += 1
            if entry.status == "failed":
                today_failures += 1
        if week_start <= entry_day <= ref_day:
            week_duration += entry.duration_s
            week_stamina += entry.stamina_spent
            week_dates.add(entry_day)

    if skipped_dates:
        LOG.warning("账本汇总跳过了 %d 条日期格式无效的记录。", skipped_dates)

    streak = 0
    cursor = ref_day
    while cursor in all_dates:
        streak += 1
        cursor -= timedelta(days=1)

    return LedgerSummary(
        today_date=today_str,
        today_duration_s=round(today_duration, 1),
        today_stamina=today_stamina,
        today_runs=today_runs,
        today_tasks=today_tasks,
        today_failures=today_failures,
        week_duration_s=round(week_duration, 1),
        week_stamina=week_stamina,
        week_days_active=len(week_dates),
        streak_days=streak,
    )


class DailyLedgerStore:
    """Append-only local JSONL store for daily execution records."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, entry: LedgerEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry.to_dict(), ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def load_entries(self) -> list[LedgerEntry]:
        if not self.path.exists():
            return []
        entries: list[LedgerEntry] = []
        skipped = 0
        for raw_line in self.path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                skipped += 1
                continue
            entry = LedgerEntry.from_dict(parsed)
            if entry is None:
                skipped += 1
                continue
            entries.append(entry)
        if skipped:
            LOG.warning("读取账本 %s 时跳过了 %d 条损坏记录。", self.path.name, skipped)
        return entries

    def latest_stamina_recovery(
        self,
        *,
        now: datetime | None = None,
        cap: int = STAMINA_CAP_DEFAULT,
    ) -> StaminaRecoveryStatus:
        """Estimate stamina recovery from the most recent entry carrying stamina_remaining."""
        for entry in reversed(self.load_entries()):
            if entry.stamina_remaining is None:
                continue
            try:
                recorded_at = datetime.fromisoformat(entry.timestamp)
            except ValueError:
                LOG.warning("账本记录时间戳无效，跳过该条精力推算。")
                continue
            return estimate_stamina_recovery(
                entry.stamina_remaining,
                recorded_at,
                now=now,
                cap=cap,
            )
        return StaminaRecoveryStatus(has_record=False, cap=cap)
