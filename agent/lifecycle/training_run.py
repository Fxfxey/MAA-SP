# SilverRoutine, MIT, Copyright (c) 2026 SVHP contributors. See THIRD_PARTY_LICENSES.md.
# Adapted 2026-12-31: stamina.py stage selection and single-cost rounds through MaaFramework.
"""Ordinary exercise from the training catalog through verified single-cost settlement."""

import os
import time
from pathlib import Path

import cv2
from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction

from agent.coffee.claim_guard import ClaimGuard
from agent.core.controller_io import ControlStopped, MaaControllerAdapter
from agent.core.logging_utils import create_logger
from agent.core.training_combat import TrainingCombat
from agent.core.training_plan import max_rounds, resolve_target
from agent.core.training_reward import find_reward_glow, read_levels, single_selected
from agent.lifecycle.training_combat import fight, option

LOG = create_logger("maa_sp.training_run")
TIERS = "一二三四五六"


class TrainingStopped(RuntimeError):
    """Safe, user-facing reason to stop."""


class Exercise:
    def __init__(self, context):
        self.context = context
        self.mode = option(context, "__TrainingCombatObjective", "CombatMode", "Current")
        lock = option(context, "__TrainingCombatTimer", "CombatLock", "Off")
        if lock not in ("On", "Off"):
            raise TrainingStopped("锁敌配置无效")
        self.lock = lock == "On"
        self.io = MaaControllerAdapter.from_tasker(context.tasker)
        self.frame = None
        self.guard = ClaimGuard(Path(os.environ.get("PI_USER_DATA_DIR") or "."), training=True)

    def capture(self):
        self.captured_at = time.monotonic()
        self.frame = self.io.screencap_1080p()
        return cv2.resize(self.frame, (1280, 720), interpolation=cv2.INTER_AREA)

    def read(self, image, name):
        node = name if name.startswith("__") else "__Run" + name
        result = self.context.run_recognition(node, image)
        if (
            result
            and result.hit
            and result.best_result
            and result.best_result.score >= 0.90
            and len(result.filtered_results) == 1
        ):
            return result.best_result.text
        return ""

    def matches(self, image, *names):
        return all(self.read(image, name) for name in names)

    def wait(self, label, check, timeout=8):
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

    def verify_fresh(self, regions):
        """Reject stale decisions if the relevant controls changed during OCR."""
        previous = cv2.resize(self.frame, (1280, 720), interpolation=cv2.INTER_AREA)
        started = self.captured_at
        latest = self.capture()
        if time.monotonic() - started > 1.5:
            raise TrainingStopped("操作依据已过期")
        for x, y, right, bottom in regions:
            difference = cv2.absdiff(previous[y:bottom, x:right], latest[y:bottom, x:right])
            if difference.mean() > 4:
                raise TrainingStopped("操作前页面已变化")
        return latest

    def navigate(self):
        image = self.capture()
        if self.read(image, "__TrainingExerciseTitle"):
            return
        # Reuse the inspection route, ending before its report and return-home action.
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
        self.verify_fresh([(365, 200, 605, 325)])
        self.io.click_1080p(871, 460)
        self.wait("同名地图与费用", lambda im: self.matches(im, "Map", "Fee", "Travel"))
        self.verify_fresh([(920, 15, 1070, 65), (995, 600, 1195, 685)])
        self.io.click_1080p(1626, 988)
        self.approach(False)
        self.io.click_key(ord("F"))

    def approach(self, reward):
        prompt = "Reward" if reward else "Open"
        deadline = time.monotonic() + 35
        previous = None
        last_scene = None
        moves = 0
        while time.monotonic() < deadline:
            image = self.capture()
            state = None
            if self.read(image, "__SceneWorldHud"):
                glow = find_reward_glow(image) if reward else None
                target_visible = bool(glow) if reward else self.matches(image, "Gate", "Category")
                if target_visible and self.read(image, prompt):
                    state = "interact"
                elif reward:
                    if glow:
                        offset = glow[1] - 640
                        state = (
                            "forward" if abs(offset) < 90 else ("left" if offset < 0 else "right")
                        )
                elif target_visible:
                    state = "forward"
            if state and state == previous:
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
        if not self.matches(
            image, "__TrainingExerciseTitle", "__TrainingExerciseCost", "__TrainingExerciseEnter"
        ):
            return None
        levels = read_levels(image)
        title = self.read(image, "Tier")
        points = self.read(image, "__TrainingExerciseBalance")
        if not levels or not title or not points or title[-2] != TIERS[levels[0] - 1]:
            return None
        return *levels, int(points.replace("／", "/").split("/")[0])

    def select(self, tier):
        selected, highest, balance = self.wait("实战锻炼选阶", self.stage, 15)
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

    def popup(self, image):
        if not self.matches(
            image, "__TrainingCombatRewardTitle", "Body", "Single", "Double", "Claim"
        ):
            return None
        points = self.read(image, "Balance")
        if not points or not single_selected(image):
            return None
        return int(points.replace("／", "/").split("/")[0])

    def result(self, image):
        badge = self.context.run_recognition("__RunDoubleBadge", image)
        if badge is None or badge.hit:
            raise TrainingStopped("结算倍率异常或无法核验，停止续战")
        return self.matches(image, "Success", "Got", "Exit", "Again", "AgainCost")

    def claim(self, balance):
        self.approach(True)
        self.io.click_key(ord("F"))
        if self.wait("单倍奖励与余额", self.popup) != balance:
            raise TrainingStopped("领奖精力与预计余额不符")
        latest = self.verify_fresh(
            [
                (865, 307, 888, 330),
                (865, 397, 888, 420),
                (1150, 18, 1230, 60),
                (688, 484, 813, 532),
                (355, 230, 935, 275),
            ]
        )
        if not single_selected(latest):
            raise TrainingStopped("单倍选中状态已变化")
        self.guard.submit()
        self.io.click_1080p(1131, 763)
        self.wait("历练成功及再来一次", self.result, 15)
        self.guard.clear()

    def run(self):
        tier = {"Highest": 0, **{f"Tier{i}": i for i in range(1, 7)}}[
            option(self.context, "TrainingRunEntry", "RunTier", "Highest")
        ]
        limit = {"Off": 0, "Once": 1, "Twice": 2, "Three": 3}[
            option(self.context, "__RunClaim", "RunClaims", "Off")
        ]
        reserve = {f"Keep{i}": i for i in (0, 30, 60, 120)}[
            option(self.context, "__RunBalance", "RunReserve", "Keep0")
        ]
        if self.guard.pending():
            raise TrainingStopped(
                "上次领奖结果未明，请人工核账后清除 config/training-claim.pending"
            )
        combat = TrainingCombat(self.mode, self.lock)
        self.navigate()
        balance = self.select(tier)
        target = resolve_target("实战锻炼")
        if not 30 <= balance <= 240:
            raise TrainingStopped("精力不足或读数异常")
        rounds = max_rounds(
            target=target,
            stamina=balance,
            reserve=reserve,
            budget=limit * target.cost,
            round_limit=max(1, limit),
        )
        if not rounds:
            raise TrainingStopped("可用精力不足，已保留预留值")
        for index in range(rounds):
            if index == 0:
                self.io.click_1080p(1668, 987)
            else:
                combat = TrainingCombat(self.mode, self.lock)
                self.wait("续战结算页", self.result)
                self.verify_fresh([(555, 133, 725, 180), (753, 605, 881, 686)])
                self.io.click_1080p(1214, 989)
            if not fight(self.context, self.io, combat, LOG):
                self.capture()
                raise TrainingStopped("战斗未完成")
            if limit:
                self.claim(balance)
                balance -= target.cost
                LOG.info("单倍结算已确认 %d/%d，预计剩余 %d 精力", index + 1, rounds, balance)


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
