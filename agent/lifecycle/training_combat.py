# SilverRoutine, MIT, Copyright (c) 2026 SVHP contributors. See THIRD_PARTY_LICENSES.md.
# ok-sp, AGPL-3.0, commit 1ca0b56106d534730f532a860d946abcbc365ef4. See THIRD_PARTY_LICENSES.md.
# Adapted 2027-01-02: SilverRoutine burst combo & Q-grace + ok-sp any_ultimate/any_skill.
"""Run one training battle through the MaaFramework controller."""

from __future__ import annotations

import time

import cv2
import numpy as np
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.core.combat_vision import any_skill, any_ultimate
from agent.core.controller_io import ControlStopped, MaaControllerAdapter
from agent.core.logging_utils import create_logger
from agent.core.training_combat import (
    BattleAction,
    BattleObservation,
    BattlePhase,
    TrainingCombat,
    parse_combat_progress,
)

# Grace window after casting Q ultimate when HUD is temporarily hidden by cutscene.
Q_GRACE_SECONDS = 6.0
# Minimum cooldown before recasting Q/E if icon stays bright.
SKILL_RECAST_SECONDS = 2.8
# Attack burst cadence (seconds between left clicks).
ATTACK_BURST_INTERVAL = 0.12


def observe_battle(context, image: np.ndarray, frame_1080p: np.ndarray | None = None):
    def recognize(name: str):
        detail = context.run_recognition(name, image)
        return detail if detail and detail.hit else None

    if recognize("__TrainingCombatRewardTitle") or recognize("__SceneWorldHud"):
        return BattleObservation(BattlePhase.CANCELLED)
    objective = recognize("__TrainingCombatObjective")
    if not objective or not objective.best_result or objective.best_result.score < 0.9:
        return BattleObservation(BattlePhase.UNKNOWN)
    progress = parse_combat_progress(objective.best_result.text)
    if not progress:
        return BattleObservation(BattlePhase.UNKNOWN)
    defeated, total = progress
    if defeated == total:
        return BattleObservation(BattlePhase.WON, progress=progress)
    if not (recognize("__TrainingCombatTimer") and recognize("__TrainingCombatSkillKey")):
        return BattleObservation(BattlePhase.UNKNOWN)

    q_tpl = bool(recognize("__TrainingCombatUltimateReady"))
    q_pix = False
    e_pix = False
    if frame_1080p is not None:
        q_pix, _ = any_ultimate(frame_1080p)
        e_pix, _ = any_skill(frame_1080p)
    return BattleObservation(
        BattlePhase.ACTIVE,
        q_ready=q_tpl or q_pix,
        e_ready=e_pix,
        progress=progress,
    )


def exercise_entry(context, image: np.ndarray):
    """cap_092: verify the selected row, matching detail, cost and available energy."""
    if image[242:275, 175:230].mean() < 150 or image[246:270, 209:230].min() < 150:
        return None
    fields = {}
    for field in ("Title", "Tier", "Cost", "Balance", "Enter"):
        result = context.run_recognition("__TrainingExercise" + field, image)
        if not result or not result.hit or len(result.all_results) != 1:
            return None
        if not result.best_result or result.best_result.score < 0.9:
            return None
        fields[field] = result.best_result.text
    balance = int(fields["Balance"].replace("／", "/").split("/")[0])
    return balance if 30 <= balance <= 240 else None


def option(context, node: str, name: str, default):
    data = context.get_node_data(node) or {}
    return data.get("attach", {}).get(name, default)


def _attack_burst(adapter: MaaControllerAdapter, tasker, count: int) -> None:
    """Issue a smooth left-click attack burst while respecting tasker cancellation."""
    for idx in range(count):
        if tasker.stopping:
            return
        adapter.click_1080p(960, 540)
        if idx + 1 < count:
            adapter.sleep(ATTACK_BURST_INTERVAL)


def fight(context, adapter: MaaControllerAdapter, combat: TrainingCombat, log) -> bool:
    """Run one battle using SilverRoutine combo pacing + ok-sp character-agnostic Q/E detection."""
    tasker = context.tasker
    deadline = time.monotonic() + 180.0
    last_active = time.monotonic()
    last_q_at: float | None = None
    last_e_at: float | None = None
    engaged = False
    total = None
    completed = False
    cancelled_streak = 0
    timer = None

    while time.monotonic() < deadline:
        now = time.monotonic()
        in_q_grace = last_q_at is not None and (now - last_q_at) < Q_GRACE_SECONDS
        timeout_limit = last_active + (12.0 if in_q_grace else 8.0)
        if now >= timeout_limit or tasker.stopping:
            break

        captured = time.monotonic()
        frame = adapter.screencap_1080p()
        image = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
        observation = observe_battle(context, image, frame_1080p=frame)
        now = time.monotonic()

        if tasker.stopping or now >= deadline:
            break
        if observation.phase in (BattlePhase.CANCELLED, BattlePhase.LOST):
            if engaged and observation.phase is BattlePhase.CANCELLED and not in_q_grace:
                cancelled_streak += 1
                if cancelled_streak >= 2:
                    log.info("连续确认已离开战斗界面进入战后阶段，结束战斗循环")
                    return True
                adapter.sleep(0.15)
                continue
            break
        cancelled_streak = 0
        if observation.phase is BattlePhase.UNKNOWN or now - captured > 0.8:
            combat.interrupt()
            if completed:
                break
            adapter.sleep(0.08 if not in_q_grace else 0.25)
            continue

        assert observation.progress is not None
        if total is None:
            total = observation.progress[1]
        if observation.progress[1] != total:
            break
        if observation.phase is BattlePhase.WON:
            if not engaged:
                break
            if completed:
                log.info("历练目标已完成，停止出招")
                return True
            completed = True
            combat.interrupt()
            continue
        if completed:
            break

        # A frozen timer cannot authorise another input.
        digits = image[111:126, 622:678]
        if timer is not None and cv2.absdiff(digits, timer).mean() < 1:
            combat.interrupt()
            adapter.sleep(0.04)
            continue
        timer = digits.copy()
        last_active = now

        # Allow Q/E recast in Current mode once cooldown has elapsed.
        if last_q_at is not None and (now - last_q_at) >= SKILL_RECAST_SECONDS:
            combat.rearm_skill(BattleAction.ULTIMATE)
        if last_e_at is not None and (now - last_e_at) >= SKILL_RECAST_SECONDS:
            combat.rearm_skill(BattleAction.SKILL)

        # Suppress immediate duplicate Q/E recast while cooldown animation settles.
        q_ready = observation.q_ready and (
            last_q_at is None or (now - last_q_at) >= SKILL_RECAST_SECONDS
        )
        e_ready = observation.e_ready and (
            last_e_at is None or (now - last_e_at) >= SKILL_RECAST_SECONDS
        )
        filtered_obs = BattleObservation(
            phase=observation.phase,
            parry=observation.parry,
            dodge=observation.dodge,
            q_ready=q_ready,
            e_ready=e_ready,
            progress=observation.progress,
        )
        action = combat.observe(filtered_obs)
        if action is BattleAction.STOP:
            break
        if action is BattleAction.WAIT:
            continue

        if action is BattleAction.SWITCH:
            adapter.click_key(ord(str(combat.slot)))
            adapter.sleep(0.14)
        elif action is BattleAction.LOCK:
            adapter.middle_click_center()
            adapter.sleep(0.08)
        elif action is BattleAction.ULTIMATE:
            adapter.click_key(ord("Q"))
            last_q_at = time.monotonic()
            adapter.sleep(0.16)
        elif action is BattleAction.SKILL:
            adapter.click_key(ord("E"))
            last_e_at = time.monotonic()
            adapter.sleep(0.14)
        elif action is BattleAction.ATTACK:
            # Smooth 3-hit burst per confirmed HUD cycle (SilverRoutine pacing).
            _attack_burst(adapter, tasker, 3)
            adapter.sleep(0.06)
        else:
            break

        engaged = True
        if action is not BattleAction.ATTACK:
            combat.interrupt()
    return False


@AgentServer.custom_action("RunTrainingCombat")
class RunTrainingCombat(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        log = create_logger("maa_sp.training_combat")
        frame = None
        adapter = None
        try:
            tasker = context.tasker
            if tasker is None:
                raise ValueError("任务器不可用")
            adapter = MaaControllerAdapter.from_tasker(tasker)
            start = option(context, argv.node_name, "CombatStart", "Live")
            mode = option(context, "__TrainingCombatObjective", "CombatMode", "Current")
            lock = option(context, "__TrainingCombatTimer", "CombatLock", "Off")
            if start not in ("Live", "ExerciseIV") or lock not in ("On", "Off"):
                raise ValueError("无效的历练配置")
            combat = TrainingCombat(mode, lock == "On")
            if start == "ExerciseIV":
                balance = None
                for _ in range(2):
                    frame = adapter.screencap_1080p()
                    image = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
                    checked = time.monotonic()
                    current = exercise_entry(context, image)
                    if current is None or (balance is not None and current != balance):
                        raise ValueError("实战锻炼四阶或精力未确认")
                    balance = current
                frame = adapter.screencap_1080p()
                latest = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
                if time.monotonic() - checked > 1.5 or any(
                    cv2.absdiff(latest[y:b, x:r], image[y:b, x:r]).mean() > 3
                    for x, y, r, b in [
                        (15, 237, 240, 280),
                        (952, 60, 1122, 100),
                        (1093, 20, 1153, 57),
                        (975, 601, 1255, 682),
                    ]
                ):
                    raise ValueError("入场界面已变化")
                adapter.click_1080p(1668, 987)
            log.info("等待限时历练，策略=%s，开场锁敌=%s", mode, lock)
            if fight(context, adapter, combat, log):
                return True
            frame = adapter.screencap_1080p()
            log.warning("历练战斗画面未确认或观察超时，已停止")
        except ControlStopped:
            log.warning("历练战斗已停止，控制器取消或操作失败")
        except (ValueError, RuntimeError, OSError, cv2.error) as exc:
            log.error("历练战斗已停止（%s）", type(exc).__name__)
        if adapter is not None and frame is not None:
            try:
                adapter.save_debug_frame(frame, "training_combat_stop")
            except (ValueError, RuntimeError, OSError, cv2.error) as exc:
                log.warning("历练战斗调试帧保存失败（%s）", type(exc).__name__)
        return False
