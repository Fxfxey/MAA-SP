# SilverRoutine, MIT, Copyright (c) 2026 SVHP contributors. See THIRD_PARTY_LICENSES.md.
# Adapted 2026-12-31 / 2027-01-02: stamina.py full-catalog training loop via MaaFramework.
"""End-to-end training run: navigate -> category -> stage -> travel -> enter -> fight -> claim."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import cv2
from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction

from agent.coffee.claim_guard import ClaimGuard
from agent.core.controller_io import ControlStopped, MaaControllerAdapter
from agent.core.focus_guard import FocusGuard
from agent.core.logging_utils import create_logger
from agent.core.safety_guard import RiskCategory, SafetyRedlineError, assert_no_risk_signal
from agent.core.training_combat import TrainingCombat
from agent.core.training_plan import TARGETS, max_rounds, resolve_target
from agent.core.training_reward import find_reward_glow, read_levels, single_selected
from agent.lifecycle.training_combat import fight, option

LOG = create_logger("maa_sp.training_run")
TIERS = "一二三四五六"
MAX_AUTO_ROUNDS = 8
RECHECK_TIMEOUT_SEC = 2.0
GLOW_SCAN_FAST_STEPS = 9
GLOW_SCAN_FAST_TURN = 220
GLOW_SCAN_SLOW_STEPS = 12
GLOW_SCAN_SLOW_TURN = 160
GLOW_FORM_PAUSE_SEC = 0.65


class TrainingStopped(RuntimeError):
    """Safe, user-facing reason to stop."""


def _box_center_1080p(box: tuple[int, int, int, int]) -> tuple[int, int]:
    """Convert a 720p (x, y, w, h) recognition box to a 1080p click coordinate."""
    x, y, w, h = box
    cx = int(round((x + w / 2.0) * 1.5))
    cy = int(round((y + h / 2.0) * 1.5))
    return cx, cy


class Exercise:
    def __init__(self, context):
        self.context = context
        target_name = option(context, "__RunCard", "TargetName", "实战锻炼")
        self.target = resolve_target(str(target_name))
        self.mode = option(context, "__TrainingCombatObjective", "CombatMode", "Current")
        lock = option(context, "__TrainingCombatTimer", "CombatLock", "Off")
        if lock not in ("On", "Off"):
            raise TrainingStopped("锁敌配置无效")
        self.lock = lock == "On"
        self.io = MaaControllerAdapter.from_tasker(context.tasker)
        self.frame = None
        self.guard = ClaimGuard(Path(os.environ.get("PI_USER_DATA_DIR") or "."), training=True)
        self.focus_guard = FocusGuard(sleep_fn=self.io.sleep)

    def capture(self):
        self.captured_at = time.monotonic()
        self.frame = self.io.screencap_1080p()
        return cv2.resize(self.frame, (1280, 720), interpolation=cv2.INTER_AREA)

    def read(self, image, name: str, override: dict | None = None) -> str:
        node = name if name.startswith("__") else "__Run" + name
        result = (
            self.context.run_recognition(node, image, override)
            if override is not None
            else self.context.run_recognition(node, image)
        )
        if (
            result
            and result.hit
            and result.best_result
            and result.best_result.score >= 0.90
            and len(result.filtered_results) == 1
        ):
            return result.best_result.text
        return ""

    def find_ocr(
        self,
        image,
        node: str,
        expected: str,
        roi: list[int],
        *,
        min_score: float = 0.85,
    ) -> tuple[str, tuple[int, int, int, int]] | None:
        """Run OCR recognition with dynamic expected regex and ROI on a 720p frame."""
        override = {node: {"recognition": "OCR", "roi": roi, "expected": [expected]}}
        result = self.context.run_recognition(node, image, override)
        if result and result.hit and result.best_result and result.best_result.score >= min_score:
            box = tuple(int(v) for v in result.best_result.box)
            return result.best_result.text, box
        return None

    def matches(self, image, *names: str) -> bool:
        return all(self.read(image, name) for name in names)

    def wait(self, label: str, check, timeout: float = 8):
        deadline = time.monotonic() + timeout
        previous = None
        while time.monotonic() < deadline:
            image = self.capture()
            value = check(image)
            if value and value == previous and time.monotonic() < deadline:
                return value
            previous = value
            self.io.sleep(0.08)
        raise TrainingStopped(label + "未连续确认")

    def verify_fresh(
        self,
        regions,
        *,
        recheck=None,
        recheck_timeout: float = RECHECK_TIMEOUT_SEC,
    ):
        """Reject stale decisions; tolerate transient animation frames via bounded recheck."""
        previous = cv2.resize(self.frame, (1280, 720), interpolation=cv2.INTER_AREA)
        started = self.captured_at
        latest = self.capture()
        if time.monotonic() - started > 1.5:
            raise TrainingStopped("操作依据已过期")
        if self._regions_stable(previous, latest, regions) and (recheck is None or recheck(latest)):
            return latest
        # Single transient/fade-in frame mismatch: wait for two consecutive stable frames
        # that still satisfy recheck instead of aborting immediately.
        if recheck_timeout <= 0:
            raise TrainingStopped("操作前页面已变化")
        deadline = time.monotonic() + recheck_timeout
        prev = latest
        while time.monotonic() < deadline:
            self.io.sleep(0.10)
            curr = self.capture()
            if self._regions_stable(prev, curr, regions) and (
                recheck is None or (recheck(prev) and recheck(curr))
            ):
                return curr
            prev = curr
        raise TrainingStopped("操作前页面已变化")

    @staticmethod
    def _regions_stable(first, second, regions) -> bool:
        for x, y, right, bottom in regions:
            difference = cv2.absdiff(first[y:bottom, x:right], second[y:bottom, x:right])
            if difference.mean() > 4:
                return False
        return True

    def _is_in_target_stage_page(self, image) -> bool:
        if self.target.name == "实战锻炼":
            return bool(self.read(image, "__TrainingExerciseTitle"))
        return (
            self.find_ocr(
                image,
                "__TrainingExerciseTitle",
                f"^{re.escape(self.target.name)}$",
                [45, 15, 220, 55],
            )
            is not None
        )

    def _navigate_default_exercise(self) -> None:
        """Fast verified path for 日常筹备 · 实战锻炼 (preserves exact replay compatibility)."""

        def daily(im):
            if not self.matches(im, "__CityRoamingTrainingTitle", "Daily"):
                return None
            blue, _, red = im[280:305, 295:325].mean(axis=(0, 1))
            if blue - red > 45:
                return "selected" if self.matches(im, "Card", "Go") else None
            if blue - red < 30:
                return "inactive"
            return None

        if self.wait("日常筹备", daily) == "inactive":
            self.io.click_1080p(350, 425)
            self.wait("实战锻炼卡片", lambda im: daily(im) == "selected")
        self.verify_fresh([(365, 200, 605, 325)], recheck=lambda im: daily(im) == "selected")
        self.io.click_1080p(871, 460)
        self.wait("同名地图与费用", lambda im: self.matches(im, "Map", "Fee", "Travel"))
        self.verify_fresh(
            [(920, 15, 1070, 65), (995, 600, 1195, 685)],
            recheck=lambda im: self.matches(im, "Map", "Fee", "Travel"),
        )
        self.io.click_1080p(1626, 988)
        self.approach(False)
        self.io.click_key(ord("F"))

    def _swipe_cards(self, *, reverse: bool = False) -> None:
        """Scroll the right-side training card list along the category's real scroll axis."""
        if self.target.scroll_axis == "horizontal":
            if reverse:
                self.io.swipe_1080p(780, 560, 1480, 560, duration_ms=380)
            else:
                self.io.swipe_1080p(1480, 560, 880, 560, duration_ms=380)
        elif reverse:
            self.io.swipe_1080p(1080, 420, 1080, 820, duration_ms=360)
        else:
            self.io.swipe_1080p(1080, 760, 1080, 480, duration_ms=360)
        self.io.sleep(0.35)

    def _find_card_with_scroll(self, stage_regex: str) -> tuple[str, tuple[int, int, int, int]]:
        """Find target card on current screen first, then scroll gently forward and reverse."""
        roi = [365, 195, 900, 515]
        # 1. Check current view first without any scrolling.
        hit = self.find_ocr(self.capture(), "__RunCard", stage_regex, roi)
        if hit is not None:
            return hit
        # 2. Gentle forward scroll (down for vertical, right for horizontal).
        forward_steps = 4 if self.target.scroll_axis == "horizontal" else 3
        for _ in range(forward_steps):
            self._swipe_cards(reverse=False)
            hit = self.find_ocr(self.capture(), "__RunCard", stage_regex, roi)
            if hit is not None:
                return hit
        # 3. Reverse scroll back toward the beginning in case list started scrolled past target.
        for _ in range(forward_steps + 1):
            self._swipe_cards(reverse=True)
            hit = self.find_ocr(self.capture(), "__RunCard", stage_regex, roi)
            if hit is not None:
                return hit
        raise TrainingStopped(f"未在「{self.target.category}」找到关卡「{self.target.name}」")

    def _navigate_any_target(self) -> None:
        """General end-to-end navigation for all 5 training categories and 26 stages."""
        cat_regex = f"^{re.escape(self.target.category)}$"
        stage_regex = re.escape(self.target.name)
        category_stages_regex = "|".join(
            re.escape(t.name) for t in TARGETS if t.category == self.target.category
        )

        cat_hit = self.wait(
            f"分类「{self.target.category}」",
            lambda im: self.find_ocr(im, "__RunDaily", cat_regex, [165, 255, 195, 335]),
            timeout=10,
        )
        cx, cy = _box_center_1080p(cat_hit[1])
        self.io.click_1080p(cx, cy)
        # Wait until right-side cards actually switch to this category before searching/scrolling.
        self.wait(
            f"「{self.target.category}」卡片列表",
            lambda im: self.find_ocr(im, "__RunCard", category_stages_regex, [365, 195, 900, 515]),
            timeout=8,
        )

        card_hit = self._find_card_with_scroll(stage_regex)
        tx, ty, _tw, _th = card_hit[1]
        if self.target.tall_card:
            go_x = max(365, tx - 25)
            go_y = 515
            go_w = min(200, 1270 - go_x)
            go_h = 75
        else:
            go_x = max(365, tx - 80)
            go_y = max(195, ty)
            go_w = min(280, 1270 - go_x)
            go_h = 140
        go_roi = [go_x, go_y, go_w, go_h]
        latest_card = self.verify_fresh([(go_x, go_y, go_x + go_w, min(715, go_y + go_h))])
        go_hit = self.find_ocr(latest_card, "__RunGo", "^前往$", go_roi)
        if go_hit is None:
            raise TrainingStopped(f"未在「{self.target.name}」卡片内确认「前往」按钮")
        gx, gy = _box_center_1080p(go_hit[1])
        self.io.click_1080p(gx, gy)

        def post_go(im):
            if self._is_in_target_stage_page(im) and self.read(im, "__TrainingExerciseEnter"):
                return "stage"
            if self.find_ocr(im, "__RunMap", stage_regex, [860, 15, 280, 55]) and self.read(
                im, "Travel"
            ):
                return "map"
            return None

        dest = self.wait("地图快速移动或选阶页", post_go, timeout=12)
        if dest == "stage":
            return

        self.verify_fresh([(860, 15, 1140, 70), (995, 600, 1195, 685)])
        self.io.click_1080p(1626, 988)
        self.approach(False)
        self.io.click_key(ord("F"))

    def navigate(self):
        image = self.capture()
        if self._is_in_target_stage_page(image):
            return
        detail = self.context.run_task(
            "TrainingEntry",
            {
                "TrainingRead": {"action": {"type": "DoNothing", "param": {}}, "next": []},
                "TrainingEntry": {"timeout": 6000},
                "TrainingOpen": {"timeout": 6000},
                "TrainingSwitch": {"timeout": 6000},
            },
        )
        if not detail or not detail.status.succeeded:
            raise TrainingStopped("无法进入历练列表")

        if self.target.name == "实战锻炼":
            self._navigate_default_exercise()
        else:
            self._navigate_any_target()

    def _scan_reward_glow(
        self, *, steps: int, turn_units: int, pause: float, deadline: float
    ) -> bool:
        """Sweep camera 360° looking for the reward glow or interact prompt."""
        for _ in range(steps):
            if time.monotonic() >= deadline:
                return False
            self.io.turn_camera(turn_units)
            if pause > 0:
                self.io.sleep(min(pause, max(0.0, deadline - time.monotonic())))
            for _ in range(2):
                if time.monotonic() >= deadline:
                    return False
                image = self.capture()
                if self.read(image, "__SceneWorldHud") and (
                    find_reward_glow(image) is not None or self.read(image, "Reward")
                ):
                    return True
                self.io.sleep(0.08)
        return False

    def approach(self, reward: bool):
        prompt = "Reward" if reward else "Open"
        gate_regex = re.escape(self.target.name)
        cat_regex = re.escape(self.target.category)
        deadline = time.monotonic() + (50 if reward else 35)
        previous = None
        last_scene = None
        moves = 0
        miss_streak = 0
        scan_stage = 0
        while time.monotonic() < deadline:
            image = self.capture()
            state = None
            in_world = bool(self.read(image, "__SceneWorldHud"))
            if in_world:
                glow = find_reward_glow(image) if reward else None
                if reward:
                    target_visible = bool(glow)
                elif self.target.name == "实战锻炼":
                    target_visible = self.matches(image, "Gate", "Category")
                else:
                    target_visible = bool(
                        self.find_ocr(image, "__RunGate", gate_regex, [380, 90, 360, 200])
                        or self.find_ocr(image, "__RunCategory", cat_regex, [380, 90, 360, 200])
                    )
                if target_visible and self.read(image, prompt):
                    state = "interact"
                elif reward:
                    if glow:
                        offset = glow[1] - 640
                        state = (
                            "forward" if abs(offset) < 90 else ("left" if offset < 0 else "right")
                        )
                    elif self.read(image, prompt):
                        state = "interact"
                elif target_visible:
                    state = "forward"
            if state is None:
                miss_streak += 1
                # Single transient miss: re-observe once before dropping state or scanning.
                if miss_streak == 1 and previous is not None:
                    self.io.sleep(0.08)
                    continue
                previous = None
                if reward and in_world and miss_streak >= 2 and scan_stage < 2:
                    if scan_stage == 0:
                        LOG.info("未见奖励光团，开始原地快速环扫")
                        found = self._scan_reward_glow(
                            steps=GLOW_SCAN_FAST_STEPS,
                            turn_units=GLOW_SCAN_FAST_TURN,
                            pause=0.0,
                            deadline=deadline,
                        )
                    else:
                        LOG.info("首圈未见奖励光团，放慢转速等待光团成形后补扫")
                        found = self._scan_reward_glow(
                            steps=GLOW_SCAN_SLOW_STEPS,
                            turn_units=GLOW_SCAN_SLOW_TURN,
                            pause=GLOW_FORM_PAUSE_SEC,
                            deadline=deadline,
                        )
                    scan_stage += 1
                    miss_streak = 0
                    if found:
                        continue
                self.io.sleep(0.10)
                continue
            miss_streak = 0
            if state == previous:
                if time.monotonic() - self.captured_at > 1.5:
                    raise TrainingStopped("交互画面已过期")
                if state == "interact":
                    return
                scene = cv2.resize(image[170:570, 310:970], (80, 45))
                if last_scene is not None and cv2.absdiff(scene, last_scene).mean() < 3:
                    raise TrainingStopped("移动后视野未变化")
                if moves >= 18:
                    raise TrainingStopped("未到达交互位置")
                last_scene = scene
                moves += 1
                if state == "forward":
                    self.io.long_press_key(ord("W"), 300)
                else:
                    self.io.turn_camera(100 if state == "right" else -100)
                previous = None
            else:
                previous = state
                self.io.sleep(0.10)
        raise TrainingStopped("未确认领取奖励交互" if reward else "未确认开启历练交互")

    def stage(self, image):
        if not self._is_in_target_stage_page(image):
            return None
        if not self.read(image, "__TrainingExerciseEnter"):
            return None
        if self.target.cost == 30:
            if not self.read(image, "__TrainingExerciseCost"):
                return None
        elif not self.find_ocr(
            image, "__TrainingExerciseCost", f"^{self.target.cost}$", [1120, 595, 55, 48]
        ):
            return None

        levels = read_levels(image)
        if self.target.name == "实战锻炼":
            title = self.read(image, "Tier")
        else:
            tier_hit = self.find_ocr(
                image,
                "__RunTier",
                f"^{re.escape(self.target.name)}[·•.・]?[一二三四五六]阶$",
                [920, 55, 240, 48],
            )
            title = tier_hit[0] if tier_hit else ""
        points = self.read(image, "__TrainingExerciseBalance")
        if not levels or len(title) < 2 or not points or title[-2] != TIERS[levels[0] - 1]:
            return None
        return *levels, int(points.replace("／", "/").split("/")[0])

    def select(self, tier: int) -> int:
        selected, highest, balance = self.wait(f"{self.target.name}选阶", self.stage, 15)
        target = tier or highest
        if target > highest:
            raise TrainingStopped("目标阶级尚未解锁")
        if selected != target:
            self.io.click_1080p(165, 144 + 81 * (target - 1))
            self.wait("目标阶级", lambda im: self.stage(im) == (target, highest, balance))
        latest = self.verify_fresh(
            [(15, 75, 240, 390), (952, 60, 1122, 100), (1093, 20, 1153, 57), (975, 601, 1255, 682)]
        )
        if read_levels(latest) != (target, highest):
            raise TrainingStopped("选阶状态已变化")
        return balance

    def _check_popup_redline(self, image) -> None:
        """Scan dialog text with unrestricted OCR so refill/payment prompts always veto."""
        override = {
            "__RunBody": {"recognition": "OCR", "roi": [260, 140, 760, 420], "expected": [".+"]}
        }
        result = self.context.run_recognition("__RunBody", image, override)
        if not result or not result.hit:
            return
        texts = [item.text for item in result.all_results if getattr(item, "text", "")]
        try:
            assert_no_risk_signal(
                texts,
                categories=(
                    RiskCategory.STAMINA_REFILL,
                    RiskCategory.SCHEDULE_REFILL,
                    RiskCategory.PAYMENT_OR_RENEWAL,
                ),
            )
        except SafetyRedlineError as exc:
            raise TrainingStopped(str(exc)) from exc

    def popup(self, image):
        self._check_popup_redline(image)
        if self.target.cost == 30:
            if not self.matches(
                image, "__TrainingCombatRewardTitle", "Body", "Single", "Double", "Claim"
            ):
                return None
            if not single_selected(image):
                return None
        else:
            if not self.matches(image, "__TrainingCombatRewardTitle", "Body", "Claim"):
                return None
            if not self.find_ocr(
                image, "__RunSingle", f"消耗[xX×]?{self.target.cost}", [360, 270, 520, 180]
            ):
                return None
        points = self.read(image, "Balance")
        return int(points.replace("／", "/").split("/")[0]) if points else None

    def result(self, image):
        if self.target.cost == 60:
            has_title = bool(
                self.find_ocr(image, "__RunSuccess", "^(历练成功|历练完成)$", [520, 125, 240, 60])
            )
            has_btn = bool(
                self.find_ocr(image, "__RunExit", "^(确认|退出历练)$", [380, 620, 520, 75])
            )
            return has_title and has_btn
        badge = self.context.run_recognition("__RunDoubleBadge", image)
        if badge is None or badge.hit:
            raise TrainingStopped("结算倍率异常或无法核验，停止续战")
        return self.matches(image, "Success", "Got", "Exit", "Again", "AgainCost")

    def _confirm_popup_and_claim(self, expected_balance: int | None) -> int:
        """Wait for the reward popup to fade in and stabilize, verify balance/rate, then claim."""
        popup_balance = self.wait("领奖弹窗与余额", self.popup)
        if expected_balance is not None and popup_balance != expected_balance:
            raise TrainingStopped("领奖精力与预计余额不符")
        latest = self.verify_fresh(
            [
                (865, 307, 888, 330),
                (865, 397, 888, 420),
                (1150, 18, 1230, 60),
                (688, 484, 813, 532),
                (355, 230, 935, 275),
            ],
            recheck=lambda im: self.popup(im) == popup_balance,
            recheck_timeout=2.5,
        )
        if self.target.cost == 30 and not single_selected(latest):
            raise TrainingStopped("单倍选中状态已变化")
        self.guard.submit()
        self.io.click_1080p(1131, 763)
        self.wait("历练结算页", self.result, 15)
        self.guard.clear()
        return popup_balance

    def claim(self, balance: int):
        self.approach(True)
        self.io.click_key(ord("F"))
        self._confirm_popup_and_claim(balance)

    def _detect_leftover_reward(self) -> bool:
        """Confirm on two consecutive frames that we are already standing at a reward prompt."""
        first = self.capture()
        if not (self.read(first, "__SceneWorldHud") and self.read(first, "Reward")):
            return False
        self.io.sleep(0.08)
        second = self.capture()
        return bool(self.read(second, "__SceneWorldHud") and self.read(second, "Reward"))

    def _claim_leftover_reward(self, *, reserve: int, limit: int) -> int | None:
        """Directly claim an unclaimed training reward after restart without re-fighting."""
        LOG.info("检测到上次未领的历练奖励提示，尝试直接补领")
        self.io.click_key(ord("F"))
        popup_balance = self.wait("补领弹窗与余额", self.popup)
        if not 0 <= popup_balance <= 240:
            raise TrainingStopped("补领弹窗精力读数异常")
        allowed = max_rounds(
            target=self.target,
            stamina=popup_balance,
            reserve=reserve,
            budget=limit * self.target.cost,
            round_limit=1,
        )
        if not allowed:
            LOG.info(
                "当前精力 %d/240（预留 %d 点），不足以补领「%s」（消耗 %d 点），关闭弹窗并结束。",
                popup_balance,
                reserve,
                self.target.name,
                self.target.cost,
            )
            self.io.click_key(27)
            self.io.sleep(0.25)
            return None
        self._confirm_popup_and_claim(popup_balance)
        remaining = popup_balance - self.target.cost
        LOG.info("已补领上次未领历练奖励，预计剩余 %d 精力", remaining)
        return remaining

    def run(self):
        tier_map = {"Highest": 0, **{f"Tier{i}": i for i in range(1, 7)}}
        raw_tier = option(self.context, "TrainingRunEntry", "RunTier", "Highest")
        if raw_tier not in tier_map:
            raise TrainingStopped("目标难度配置无效")
        tier = tier_map[raw_tier]
        claim_mode = option(self.context, "__RunClaim", "RunClaims", "Off")
        limit_map = {"Off": 0, "Once": 1, "Twice": 2, "Three": 3, "All": MAX_AUTO_ROUNDS}
        if claim_mode not in limit_map:
            raise TrainingStopped("领奖上限配置无效")
        limit = (
            1 if (self.target.cost == 60 and limit_map[claim_mode] > 1) else limit_map[claim_mode]
        )
        reserve_map = {f"Keep{i}": i for i in (0, 30, 60, 120)}
        raw_reserve = option(self.context, "__RunBalance", "RunReserve", "Keep0")
        if raw_reserve not in reserve_map:
            raise TrainingStopped("预留精力配置无效")
        reserve = reserve_map[raw_reserve]
        if self.guard.pending():
            raise TrainingStopped(
                "上次领奖结果未明，请人工核账后清除 config/training-claim.pending"
            )
        if limit > 0 and self._detect_leftover_reward():
            # Only claim the single leftover reward without clicking "再来一次",
            # preventing accidental farming if the previous dungeon differs from self.target.
            self._claim_leftover_reward(reserve=reserve, limit=limit)
            return
        combat = TrainingCombat(self.mode, self.lock)
        while True:
            try:
                self.navigate()
                balance = self.select(tier)
                break
            except TrainingStopped as exc:
                recovery = self.focus_guard.handle_interruption(str(exc))
                if recovery.resumable:
                    LOG.info("任务失焦恢复：%s", recovery.message)
                    continue
                if recovery.focus_lost:
                    raise TrainingStopped(recovery.message) from exc
                raise
        if not 0 <= balance <= 240:
            raise TrainingStopped("精力读数异常")
        if limit == 0:
            rounds = 1
        else:
            rounds = max_rounds(
                target=self.target,
                stamina=balance,
                reserve=reserve,
                budget=limit * self.target.cost,
                round_limit=limit,
            )
            if not rounds:
                LOG.info(
                    "当前精力 %d/240（预留 %d 点），不足「%s」单次消耗 %d 点，正常结束。",
                    balance,
                    reserve,
                    self.target.name,
                    self.target.cost,
                )
                return
        LOG.info(
            "开始一条龙历练：%s·%s，预计 %d 场，当前精力 %d，预留 %d",
            self.target.category,
            self.target.name,
            rounds,
            balance,
            reserve,
        )
        try:
            for index in range(rounds):
                if index == 0:
                    self.focus_guard.mark_committed()
                    self.io.click_1080p(1668, 987)
                else:
                    combat = TrainingCombat(self.mode, self.lock)
                    self.wait("续战结算页", self.result)
                    self.verify_fresh(
                        [(555, 133, 725, 180), (753, 605, 881, 686)],
                        recheck=self.result,
                    )
                    self.focus_guard.mark_committed()
                    self.io.click_1080p(1214, 989)
                if not fight(self.context, self.io, combat, LOG):
                    self.capture()
                    raise TrainingStopped("战斗未完成")
                if limit:
                    self.claim(balance)
                    balance -= self.target.cost
                    LOG.info("单倍结算已确认 %d/%d，预计剩余 %d 精力", index + 1, rounds, balance)
        except TrainingStopped as exc:
            if self.focus_guard.committed:
                post = self.focus_guard.handle_interruption(str(exc))
                raise TrainingStopped(post.message) from exc
            raise


@AgentServer.custom_action("RunTraining")
class RunTraining(CustomAction):
    def run(self, context, argv):
        exercise = None
        try:
            exercise = Exercise(context)
            with exercise.guard.session():
                exercise.run()
            return True
        except TrainingStopped as exc:
            LOG.warning("自动历练停止：%s", exc)
        except (
            ControlStopped,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            OSError,
            cv2.error,
        ) as exc:
            LOG.warning("自动历练配置或控制器异常：%s", type(exc).__name__)
        if exercise and exercise.frame is not None:
            try:
                exercise.io.save_debug_frame(exercise.frame, "training_run")
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                LOG.warning("保存历练调试图失败：%s", type(exc).__name__)
        return False
