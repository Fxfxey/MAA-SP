"""Pure-logic 1-to-1 verification for Real Estate one-key assist reports vs overview rows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import permutations
from unicodedata import normalize

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class AssistReportRow:
    """One completed property entry parsed from the 协助报告 popup."""

    name: str
    reward_patch: np.ndarray | None = field(default=None, compare=False, repr=False)
    face_patches: tuple[np.ndarray, ...] = field(default=(), compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class AssistOverviewRow:
    """One property row parsed from the 协助总览 screen."""

    name: str
    active: bool
    reward_patch: np.ndarray | None = field(default=None, compare=False, repr=False)
    face_patches: tuple[np.ndarray, ...] = field(default=(), compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class AssistVerifyResult:
    """Outcome of 1-to-1 report-to-overview matching after clicking 一键协助."""

    ok: bool
    assignments: tuple[int, ...] | None
    by_reward: int
    by_name: int
    detail: str


def _norm_place_name(text: str) -> str:
    return "".join(normalize("NFKC", text).split())


def has_icon_texture(patch: np.ndarray | None, *, lit: bool = True) -> bool:
    """Require 2D texture variance on 3-channel BGR patches to reject dividers/blank rows."""
    if patch is None or patch.ndim != 3 or patch.shape[2] != 3 or patch.size == 0:
        return False
    if lit and (patch.max() <= 170 or float(patch.std(axis=(0, 1)).max()) <= 10.0):
        return False
    for axis in (0, 1):
        varied = patch.std(axis=axis).max(axis=1) > (6.0 if lit else 1.0)
        if lit:
            varied &= (patch.max(axis=2) > 170).any(axis=axis)
        if int(varied.sum()) < 4:
            return False
    return True


def _patches_similar(
    first: np.ndarray | None,
    second: np.ndarray | None,
    *,
    min_corr: float = 0.72,
) -> bool:
    if first is None or second is None or first.size == 0 or second.size == 0:
        return False
    if first.ndim != second.ndim or (first.ndim == 3 and first.shape[2] != second.shape[2]):
        return False
    if first.shape[:2] != second.shape[:2]:
        second = cv2.resize(
            second,
            (first.shape[1], first.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    a = first.astype(np.float32)
    b = second.astype(np.float32)
    a_std = float(a.std())
    b_std = float(b.std())
    if a_std < 1e-3 or b_std < 1e-3:
        return False
    corr = float(np.mean(((a - a.mean()) / a_std) * ((b - b.mean()) / b_std)))
    return corr >= min_corr


def same_assist_team(
    overview_faces: Sequence[np.ndarray],
    report_faces: Sequence[np.ndarray],
    *,
    min_corr: float = 0.72,
) -> bool:
    """Return True if the character portraits in overview match the report team 1-to-1."""
    if not report_faces or len(overview_faces) != len(report_faces):
        return False
    return any(
        all(
            _patches_similar(overview_faces[i], report_faces[j], min_corr=min_corr)
            for i, j in enumerate(order)
        )
        for order in permutations(range(len(report_faces)))
    )


def verify_one_key_assist(
    reports: Sequence[AssistReportRow],
    overview_rows: Sequence[AssistOverviewRow],
    *,
    min_corr: float = 0.72,
) -> AssistVerifyResult:
    """Verify every completed report row maps uniquely 1-to-1 to an active timing overview row.

    Primary rule: reward icon + team portraits both match.
    Fallback rule: unique property name + team portraits match (when reward icon differs/occluded).
    """
    if not reports:
        return AssistVerifyResult(False, None, 0, 0, "协助报告为空，无法核验")
    if any(not _norm_place_name(item.name) for item in reports):
        return AssistVerifyResult(False, None, 0, 0, "协助报告存在未读全的占位行，停止核验")

    active_indices = [idx for idx, row in enumerate(overview_rows) if row.active]
    if len(active_indices) < len(reports):
        return AssistVerifyResult(
            False,
            None,
            0,
            0,
            f"协助总览仅 {len(active_indices)} 处计时，少于报告 {len(reports)} 处",
        )

    # Count normalized names among active overview rows to enforce uniqueness for name fallback.
    active_name_to_indices: dict[str, list[int]] = {}
    for idx in active_indices:
        norm = _norm_place_name(overview_rows[idx].name)
        if norm:
            active_name_to_indices.setdefault(norm, []).append(idx)

    by_reward = 0
    by_name = 0
    choices: list[list[int]] = []
    problems: list[str] = []

    for number, item in enumerate(reports, 1):
        reward_hits = [
            idx
            for idx in active_indices
            if _patches_similar(
                overview_rows[idx].reward_patch, item.reward_patch, min_corr=min_corr
            )
        ]
        both_hits = [
            idx
            for idx in reward_hits
            if same_assist_team(
                overview_rows[idx].face_patches, item.face_patches, min_corr=min_corr
            )
        ]
        if both_hits:
            by_reward += 1
            choices.append(both_hits)
            continue

        norm_name = _norm_place_name(item.name)
        named_hits = active_name_to_indices.get(norm_name, [])
        if len(named_hits) == 1:
            idx = named_hits[0]
            if same_assist_team(
                overview_rows[idx].face_patches, item.face_patches, min_corr=min_corr
            ):
                by_name += 1
                choices.append([idx])
                continue
            reason = "同名行头像不符" if reward_hits else "奖励不符且同名行头像不符"
        elif len(named_hits) > 1:
            reason = "同名行不唯一，无法地名补核"
        else:
            reason = "奖励吻合但头像不符" if reward_hits else "未匹配到对应计时行"
        problems.append(f"报告第{number}处{reason}")

    detail = f"奖励和头像均吻合 {by_reward} 处，地名和头像补核 {by_name} 处"
    if problems:
        return AssistVerifyResult(False, None, by_reward, by_name, "；".join([detail, *problems]))

    # Backtracking search over choices (ordered by fewest candidates, stopping at 2 solutions)
    # avoids factorial blowup when many active rows exist.
    order_indices = sorted(range(len(choices)), key=lambda i: len(choices[i]))
    solutions: list[tuple[int, ...]] = []
    current = [-1] * len(choices)
    used: set[int] = set()

    def _search(depth: int) -> None:
        if len(solutions) >= 2:
            return
        if depth == len(order_indices):
            solutions.append(tuple(current))
            return
        slot = order_indices[depth]
        for candidate in choices[slot]:
            if candidate in used:
                continue
            used.add(candidate)
            current[slot] = candidate
            _search(depth + 1)
            used.remove(candidate)
            if len(solutions) >= 2:
                return

    _search(0)
    if not solutions:
        return AssistVerifyResult(
            False, None, by_reward, by_name, f"{detail}；报告与计时行无法一一对应"
        )
    if len(solutions) > 1:
        return AssistVerifyResult(
            False, None, by_reward, by_name, f"{detail}；报告与计时行对应不唯一"
        )
    return AssistVerifyResult(True, solutions[0], by_reward, by_name, detail)
