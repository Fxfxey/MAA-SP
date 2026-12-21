# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""State-machine runner for Silver Palace coffee shop automation (`fast`, `daily`, `peak`)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from agent.coffee import matcher as m
from agent.core.controller_io import FrameController
from agent.core.logging_utils import create_logger

CoffeeMode = Literal["fast", "daily", "peak"]
VK_ESCAPE, VK_SPACE = 27, 32
MAX_OPS_PER_ROUND, MAX_RETRIES = 3500, 2
MAX_RESETS_PER_STEP, MAX_CLICK_ATTEMPTS, MAX_QUIT_ATTEMPTS = 3, 9, 4
_XY = m.UI_COORDS_1080P


def _has(frame: np.ndarray, key: str, threshold: float) -> bool:
    return m.match_template(frame, key) > threshold


@dataclass(frozen=True, slots=True)
class CoffeeRunSummary:
    """Outcome summary returned when `CoffeeShopRunner.run()` stops."""

    mode: CoffeeMode
    claims: int
    rounds: int
    stop_reason: str
    debug_frame: Path | None = None


StepOutcome = bool | CoffeeRunSummary


@dataclass(slots=True)
class _State:
    stage: Literal["menu", "play", "after", "claim"] = "menu"
    target: int | None = None
    cups: int = 0
    quitting: bool = False
    quits: int = 0
    quit_at: float | None = None
    ending: bool = False
    rounds: int = 0
    claims: int = 0
    finished: int = 0
    fails: int = 0
    retries: int = 0
    resets: int = 0
    clicks: int = 0
    ops: int = 0
    started_at: float | None = None
    claim_at: float | None = None
    last_progress: float = 0.0
    claimed: set[int] = field(default_factory=set)
    planned: dict[int, list[int]] = field(default_factory=dict)

    def reset_play(self) -> None:
        self.cups, self.quitting, self.quits, self.quit_at, self.ending = 0, False, 0, None, False


class CoffeeShopRunner:
    """MaaFramework controller-backed automation loop for the coffee shop mini-game."""

    def __init__(
        self,
        controller: FrameController,
        *,
        mode: CoffeeMode = "fast",
        max_claims: int | None = None,
        stall_timeout_sec: float = 25.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if mode not in ("fast", "daily", "peak"):
            raise ValueError(f"不支持的咖啡工坊运行模式: {mode!r}（仅支持 fast/daily/peak）")
        if max_claims is not None and max_claims < 1:
            raise ValueError(f"max_claims 必须为正整数或 None，实际为 {max_claims}")
        if stall_timeout_sec <= 0:
            raise ValueError(f"stall_timeout_sec 必须大于 0，实际为 {stall_timeout_sec}")
        self._ctrl = controller
        self._mode: CoffeeMode = mode
        self._max_claims = max_claims
        self._stall_timeout = stall_timeout_sec
        self._sleep = sleep_fn
        self._now = monotonic_fn
        self._log = create_logger("maa_sp.coffee")

    def _stop(
        self, st: _State, reason: str, frame: np.ndarray | None = None, tag: str | None = None
    ) -> CoffeeRunSummary:
        dbg = self._ctrl.save_debug_frame(frame, tag) if frame is not None and tag else None
        self._log.warning("%s（调试截图: %s）", reason, dbg.name) if dbg else self._log.info(reason)
        return CoffeeRunSummary(self._mode, st.claims, st.rounds, reason, dbg)

    def _stop_red(self, st: _State, frame: np.ndarray) -> CoffeeRunSummary:
        msg = "体力不足（领奖消耗数字为红色），已停止且未领取"
        return self._stop(st, msg, frame, "coffee_stamina_red")

    def _confirm(self, delay: float) -> np.ndarray:
        self._sleep(delay)
        return self._ctrl.screencap_1080p()

    def _tap(self, coord: tuple[int, int], delay: float, st: _State | None = None) -> None:
        self._ctrl.click_1080p(*coord)
        if st is not None:
            st.last_progress = self._now()
        self._sleep(delay)

    def _confirmed_exit_again(self, frame: np.ndarray, *, reject_claim3: bool) -> bool:
        if not (_has(frame, "exit", 0.8) and _has(frame, "again", 0.78)):
            return False
        confirm = self._confirm(0.45)
        if not (_has(confirm, "exit", 0.8) and _has(confirm, "again", 0.78)):
            return False
        return not (reject_claim3 and _has(confirm, "claim3", 0.75))

    def run(self) -> CoffeeRunSummary:
        """Execute the coffee shop automation loop until completion or safety stop."""
        st = _State(last_progress=self._now())
        self._log.info("咖啡工坊任务启动: mode=%s, max_claims=%s", self._mode, self._max_claims)
        menu_step = self._step_peak if self._mode == "peak" else self._step_non_peak_menu

        while True:
            st.ops += 1
            if st.ops > MAX_OPS_PER_ROUND:
                frame = self._ctrl.screencap_1080p()
                return self._stop(st, "单局操作次数达到上限，已安全停止", frame, "coffee_max_ops")

            self._sleep(0.055)
            frame = self._ctrl.screencap_1080p()
            if self._now() - st.last_progress > self._stall_timeout:
                msg = f"等待界面超时（>{self._stall_timeout:.1f}s），已保存截图并停止"
                return self._stop(st, msg, frame, "coffee_unrecognized")

            # Safety red line #2: supplement popup -> click ONLY Cancel and stop immediately!
            if m.is_supplement_popup(frame):
                confirm = self._confirm(0.4)
                if m.is_supplement_popup(confirm):
                    self._ctrl.click_1080p(*m.REFILL_CANCEL_COORD_1080P)
                    msg = "检测到空闲行程补充弹窗，已仅点击取消并立即停止"
                    return self._stop(st, msg, confirm, "coffee_supplement_popup")
                continue

            for step_fn in (menu_step, self._step_rewards, self._step_play):
                outcome = step_fn(frame, st)
                if isinstance(outcome, CoffeeRunSummary):
                    return outcome
                if outcome:
                    break

    def _step_peak(self, frame: np.ndarray, st: _State) -> StepOutcome:
        on_menu = _has(frame, "peak", 0.85) and _has(frame, "peakstart", 0.85)
        if _has(frame, "done", 0.8) and _has(frame, "rating", 0.8):
            if not _has(self._confirm(0.6), "done", 0.8):
                return True
            if st.stage != "after":
                st.finished += 1
                self._log.info("峰值营业完成，第 %d 局", st.rounds)
            st.stage = "after"
            st.planned.clear()
            self._tap(_XY["peak_continue"], 1.5, st)
            return True
        if st.stage == "after":
            if on_menu:
                st.stage = "menu"
                return True
            if _has(frame, "daily", 0.79):
                self._tap(_XY["peak_tab"], 1.5, st)
                return True
        if st.stage == "menu":
            if not on_menu:
                if st.rounds == 0:
                    if _has(frame, "beans", 0.78) or _has(frame, "mix", 0.78):
                        st.rounds, st.stage, st.target = 1, "play", 7
                        st.started_at = st.last_progress = self._now()
                    elif _has(frame, "claim3", 0.75):
                        st.rounds, st.stage, st.target = 1, "after", 7
                        st.last_progress = self._now()
                    elif _has(frame, "daily", 0.79):
                        self._tap(_XY["peak_tab"], 1.5, st)
                return True
            confirm = self._confirm(0.6)
            if not (_has(confirm, "peak", 0.85) and _has(confirm, "peakstart", 0.85)):
                return True
            if not _has(confirm, "two", 0.9):
                return self._stop(st, "峰值营业界面不符，已停止", confirm, "coffee_peak_mismatch")
            st.rounds, st.target, st.stage, st.ops = st.rounds + 1, 7, "play", 0
            st.started_at = self._now()
            self._log.info("开始峰值营业，第 %d 局", st.rounds)
            self._tap(_XY["peak_start"], 3.0, st)
            return True
        if on_menu and st.stage == "play":
            if st.started_at is not None and self._now() - st.started_at > 6.0:
                msg = "点击开始后仍停留在峰值营业页面，可能资源不足"
                return self._stop(st, msg, frame, "coffee_peak_start_stuck")
            return True
        if (
            st.stage in ("play", "after")
            and (_has(frame, "failed", 0.84) or _has(frame, "again", 0.78))
            and not _has(frame, "claim3", 0.75)
        ):
            confirm = self._confirm(1.2)
            if _has(confirm, "claim3", 0.75):
                return True
            if (
                _has(confirm, "failed", 0.84)
                and _has(confirm, "exit", 0.8)
                and st.fails < MAX_RETRIES
            ):
                st.fails, st.stage = st.fails + 1, "menu"
                st.planned.clear()
                self._log.warning("峰值营业失败，退出后重开（第 %d 次）", st.fails)
                self._tap(_XY["exit"], 1.8, st)
                return True
            return self._stop(st, "结算页无可领取奖励，已停止", confirm, "coffee_peak_no_reward")
        return False

    def _step_non_peak_menu(self, frame: np.ndarray, st: _State) -> StepOutcome:
        fast = self._mode == "fast"
        if _has(frame, "daily", 0.79):
            if st.stage == "play":
                if fast and st.quitting:
                    return self._stop(
                        st, "速刷退出后未进入领奖页，已停止", frame, "coffee_fast_no_reward"
                    )
                msg = "仍在关卡列表，可能体力不足" if fast else "已返回关卡列表，未确认领奖"
                return self._stop(st, msg, frame, "coffee_back_to_list")

            levels = m.detect_levels(frame)
            if not levels:
                return True
            if st.target is None:
                confirm = self._confirm(0.65)
                levels = m.detect_levels(confirm)
                if not _has(confirm, "daily", 0.79) or not levels:
                    return True
                self._log.info("识别到日常营业关卡星数: %s", levels)
                if fast:
                    if len(levels) <= m.FAST_LEVEL_INDEX:
                        return self._stop(
                            st, "「理论与实践」尚未解锁", confirm, "coffee_fast_locked"
                        )
                    st.target = m.FAST_LEVEL_INDEX
                else:
                    if levels == [3] * 7:
                        return self._stop(st, "全部七关已满星，完成日常营业")
                    cands = [i for i, v in enumerate(levels) if v == 0 and i not in st.claimed]
                    if not cands:
                        return self._stop(st, "无可继续的未通关关卡，已停止")
                    st.target = cands[0]
                self._tap((230, round(248 + st.target * 106.67)), 0.85, st)
                return True

            if (
                _has(frame, "start", 0.78)
                and len(levels) > st.target
                and (fast or levels[st.target] == 0)
                and m.is_level_highlighted(frame, st.target)
            ):
                st.rounds, st.stage = st.rounds + 1, "play"
                st.reset_play()
                self._log.info("开始%s，第 %d 局", "速刷" if fast else "日常营业", st.rounds)
                self._tap(_XY["daily_start"], 2.0, st)
            return True

        if fast and st.stage == "menu" and st.rounds == 0:
            if _has(frame, "beans", 0.78) or _has(frame, "mix", 0.78):
                st.rounds, st.target, st.stage = 1, m.FAST_LEVEL_INDEX, "play"
                st.last_progress = self._now()
            elif _has(frame, "claim3", 0.75):
                st.rounds, st.target, st.stage = 1, m.FAST_LEVEL_INDEX, "after"
                st.last_progress = self._now()
        return False

    def _step_rewards(self, frame: np.ndarray, st: _State) -> StepOutcome:
        fast, peak = self._mode == "fast", self._mode == "peak"
        if (
            not peak
            and st.stage == "play"
            and _has(frame, "failed", 0.84)
            and (not fast or not _has(frame, "claim3", 0.75))
            and _has(frame, "again", 0.84)
        ):
            if st.retries >= MAX_RETRIES:
                return self._stop(st, "重试次数达到上限，已停止", frame, "coffee_max_retries")
            st.retries += 1
            st.planned.clear()
            if fast:
                st.reset_play()
                st.ops = 0
            self._log.warning("挑战失败，点击重新挑战（第 %d 次）", st.retries)
            self._tap(_XY["retry_fail"], 2.0, st)
            return True
        return (
            self._step_loop_rewards(frame, st)
            if (fast or peak)
            else self._step_daily_rewards(frame, st)
        )

    def _step_loop_rewards(self, frame: np.ndarray, st: _State) -> StepOutcome:
        if st.stage in ("play", "after") and _has(frame, "claim3", 0.75):
            confirm = self._confirm(0.6)
            if not _has(confirm, "claim3", 0.75):
                return True
            # Safety red line #1: red stamina cost digits -> STOP WITHOUT clicking claim!
            if m.is_claim_cost_red(confirm):
                return self._stop_red(st, confirm)
            self._log.info("领取奖励，第 %d 局", st.rounds)
            st.stage, st.claim_at = "claim", self._now()
            self._tap(_XY["claim3"], 1.5, st)
            return True
        if st.stage in ("play", "after") and _has(frame, "claim", 0.75):
            return self._stop(st, "无法核对行程消耗，已停止", frame, "coffee_claim_unverified")
        if st.stage == "claim" and _has(frame, "claim3", 0.75):
            if st.claim_at is not None and self._now() - st.claim_at > 5.0:
                return self._stop(st, "领奖无响应，可能体力不足", frame, "coffee_claim_no_response")
            return True
        if st.stage == "claim" and self._confirmed_exit_again(frame, reject_claim3=True):
            st.claims += 1
            st.fails = st.retries = st.ops = 0
            self._log.info("已领取奖励，累计 %d 次", st.claims)
            if self._max_claims is not None and st.claims >= self._max_claims:
                return self._stop(st, f"已达到领奖上限 ({st.claims}/{self._max_claims})，停止运行")
            st.target = 7 if self._mode == "peak" else m.FAST_LEVEL_INDEX
            st.rounds, st.stage = st.rounds + 1, "play"
            st.reset_play()
            st.planned.clear()
            if self._mode == "peak":
                st.started_at = self._now()
            self._log.info("重新挑战，第 %d 局", st.rounds)
            self._tap(_XY["retry_claim"], 2.0, st)
            return True
        return False

    def _step_daily_rewards(self, frame: np.ndarray, st: _State) -> StepOutcome:
        if st.stage == "play" and _has(frame, "claim", 0.75):
            if m.is_claim_cost_red(frame):
                return self._stop_red(st, frame)
            if _has(frame, "cost", 0.72):
                confirm = self._confirm(0.85)
                if not (_has(confirm, "claim", 0.75) and _has(confirm, "cost", 0.72)):
                    return True
                if m.is_claim_cost_red(confirm):
                    return self._stop_red(st, confirm)
                st.planned.clear()
                if st.target is not None:
                    st.claimed.add(st.target)
                st.stage = "claim"
                self._log.info("领取日常营业第 %d 关奖励", (st.target or 0) + 1)
                self._tap(_XY["claim_daily"], 1.0, st)
                return True
        if st.stage == "claim" and self._confirmed_exit_again(frame, reject_claim3=False):
            st.claims += 1
            self._log.info("已领取日常营业奖励，退出结算（累计 %d 次）", st.claims)
            self._tap(_XY["exit"], 1.8, st)
            if self._max_claims is not None and st.claims >= self._max_claims:
                return self._stop(st, f"已达到领奖上限 ({st.claims}/{self._max_claims})，停止运行")
            st.target, st.stage = None, "menu"
            return True
        return False

    def _step_play(self, frame: np.ndarray, st: _State) -> StepOutcome:
        if st.stage != "play":
            return False
        if _has(frame, "reset", 0.84):
            st.planned.clear()
            self._tap(_XY["reset_ok"], 0.7, st)
            return True
        if st.quitting:
            return self._step_fast_quit(frame, st)

        step = 0 if _has(frame, "beans", 0.78) else (1 if _has(frame, "mix", 0.78) else -1)
        if step < 0:
            if _has(frame, "heat", 0.75):
                if self._run_heat(frame):
                    st.last_progress = self._now()
            elif _has(frame, "foam", 0.69) and self._run_foam(frame):
                st.last_progress = self._now()
            return True

        if self._mode == "fast" and st.cups >= m.FAST_CUPS:
            st.quitting = True
            return True

        if (
            step not in st.planned
            and (order_items := m.detect_order_items(frame, step)) is not None
        ):
            st.planned[step] = order_items
        if (items := st.planned.get(step)) is None:
            return True
        selected = m.detect_selected_tiles(frame, step)
        if any(idx not in items for idx in selected):
            if st.resets >= MAX_RESETS_PER_STEP:
                return self._stop(st, "连续重置次数达到上限，已停止", frame, "coffee_reset_limit")
            self._log.warning("误选材料，点击重置: step=%d got=%s want=%s", step, selected, items)
            st.resets += 1
            self._tap((m.detect_redo_x_1080p(frame), 967), 0.36)
            return True
        if missing := [idx for idx in items if idx not in selected]:
            st.clicks += 1
            if st.clicks > MAX_CLICK_ATTEMPTS:
                return self._stop(st, "无法确认材料选择，已停止", frame, "coffee_select_stuck")
            self._ctrl.click_1080p(*m.tile_center_1080p(missing[0]))
            self._ctrl.move_1080p(*_XY["idle"])
            self._sleep(0.115)
            return True
        if m.is_next_button_ready(frame):
            st.clicks = st.resets = 0
            st.planned.clear()
            if step == 1:
                st.cups += 1
                self._log.info("完成第 %d 杯制作", st.cups)
            delay = 0.36 if step == 0 else (0.44 if (st.target or 0) >= 4 else 1.5)
            self._tap(_XY["next"], delay, st)
        return True

    def _step_fast_quit(self, frame: np.ndarray, st: _State) -> StepOutcome:
        now = self._now()
        if _has(frame, "endrun", 0.8):
            st.ending = True
            self._log.info("速刷：确认结束经营")
            self._tap(_XY["endrun_ok"], 1.5, st)
            return True
        if st.ending:
            return True
        if _has(frame, "paused", 0.75):
            st.quit_at = now
            self._log.info("速刷：点击退出经营")
            self._tap(_XY["pause_quit"], 1.2, st)
            return True
        if st.quit_at is None or now - st.quit_at > 2.5:
            if st.quits >= MAX_QUIT_ATTEMPTS:
                return self._stop(st, "速刷未找到退出按钮", frame, "coffee_fast_quit_failed")
            st.quits, st.quit_at = st.quits + 1, now
            self._log.info("速刷：已完成 %d 杯，按 ESC 暂停", st.cups)
            self._ctrl.click_key(VK_ESCAPE)
        return True

    def _run_heat(self, frame: np.ndarray) -> bool:
        if (goal_y := m.find_heat_goal_y(frame)) is None:
            return False
        start, dt = self._now(), 0.0
        kd, ku = getattr(self._ctrl, "key_down", None), getattr(self._ctrl, "key_up", None)
        if callable(kd) and callable(ku):
            kd(VK_SPACE)
            try:
                while self._now() - start < 2.8:
                    cur = self._ctrl.screencap_1080p()
                    dt = self._now() - start
                    if m.is_heat_indicator_reached(cur, goal_y):
                        break
            finally:
                ku(VK_SPACE)
        else:
            duration_ms = max(150, min(2500, round((790 - goal_y) * 4.5)))
            self._ctrl.long_press_key(VK_SPACE, duration_ms)
            dt = duration_ms / 1000.0
        self._log.info("控制火候: goal_y=%d, dt=%.2fs", goal_y, dt)
        if (dev := m.detect_heat_deviation(self._confirm(0.32), goal_y)) is not None:
            self._log.info("火候偏差: %d px", dev)
        self._sleep(1.53)
        return True

    def _run_foam(self, frame: np.ndarray) -> bool:
        start, prev_y, cur = self._now(), None, frame
        while self._now() - start < 4.0 and _has(cur, "foam", 0.56):
            if (detected := m.detect_foam_target_and_arrow(cur)) is not None:
                goal_y, arrow_y = detected
                speed = 0.0 if prev_y is None else float(np.clip(arrow_y - prev_y, -26, 26))
                prev_y = arrow_y
                if abs(arrow_y + speed * 0.8 - goal_y) < 18.0:
                    self._ctrl.click_key(VK_SPACE)
                    self._log.info("牛奶打发: arrow_y=%d, goal_y=%.1f", arrow_y, goal_y)
                    self._sleep(0.82)
                    return True
            cur = self._ctrl.screencap_1080p()
        return False
