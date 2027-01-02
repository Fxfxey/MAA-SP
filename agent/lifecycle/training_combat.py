# SilverRoutine, MIT, Copyright (c) 2026 SVHP contributors. See THIRD_PARTY_LICENSES.md.
# ok-sp, AGPL-3.0, commit 1ca0b56106d534730f532a860d946abcbc365ef4. See THIRD_PARTY_LICENSES.md.
# Adapted 2027-01-02: SilverRoutine live combat detection/burst loop + ok-sp any_ultimate/any_skill.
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
from agent.core.defend_templates import match_defend_prompt_fast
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
Q_RECAST_SECONDS = 8.0
SKILL_RECAST_SECONDS = 3.0
# Attack burst cadence (seconds between left clicks).
ATTACK_BURST_INTERVAL = 0.12
# Win32 Shift virtual key for red-flash dodge and cooldown to suppress fade-out double triggers.
VK_SHIFT = 0x10
DEFEND_COOLDOWN_SECONDS = 0.45


def observe_battle(context, image: np.ndarray, frame_1080p: np.ndarray | None = None):
    """Inspect a 720p (+ optional 1080p) frame using SilverRoutine-aligned live combat signals."""

    def recognize(name: str):
        detail = context.run_recognition(name, image)
        return detail if detail and detail.hit else None

    if recognize("__TrainingCombatRewardTitle") or recognize("__SceneWorldHud"):
        return BattleObservation(BattlePhase.CANCELLED)

    objective = recognize("__TrainingCombatObjective")
    progress = None
    if objective and objective.best_result and objective.best_result.score >= 0.70:
        progress = parse_combat_progress(objective.best_result.text)
        if progress is not None:
            defeated, total = progress
            if defeated == total:
                return BattleObservation(BattlePhase.WON, progress=progress)

    has_timer = bool(recognize("__TrainingCombatTimer"))
    has_hints = bool(recognize("__TrainingCombatHints"))
    has_skill_key = bool(recognize("__TrainingCombatSkillKey"))

    # Confirm active combat if:
    # 1) Objective progress + (timer / right-side hints / skill key), OR
    # 2) Both timer and right-side combat hints (covers boss stages without X/Y counter).
    in_combat = (progress is not None and (has_timer or has_hints or has_skill_key)) or (
        has_timer and has_hints
    )
    if not in_combat:
        return BattleObservation(BattlePhase.UNKNOWN)

    q_tpl = bool(recognize("__TrainingCombatUltimateReady"))
    q_pix = False
    e_pix = False
    parry = False
    dodge = False
    if frame_1080p is not None:
        q_pix, _ = any_ultimate(frame_1080p)
        e_pix, _ = any_skill(frame_1080p)
        defend_hit, _ = match_defend_prompt_fast(frame_1080p)
        parry = defend_hit == "parry"
        dodge = defend_hit == "dodge"
    return BattleObservation(
        BattlePhase.ACTIVE,
        parry=parry,
        dodge=dodge,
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


def _try_defend_fast(
    adapter: MaaControllerAdapter,
    frame_1080p: np.ndarray,
    last_defend_at: float | None,
    log,
) -> tuple[bool, float | None]:
    """Sub-millisecond bullet-time yellow-flash parry / red-flash dodge response."""
    now = time.monotonic()
    if last_defend_at is not None and (now - last_defend_at) < DEFEND_COOLDOWN_SECONDS:
        return False, last_defend_at
    # Note: gray-zone `need_ocr_verify` is intentionally not dispatched to OCR here
    # to preserve sub-millisecond zero-OCR polling overhead; high-confidence templates only.
    hit, _need_ocr = match_defend_prompt_fast(frame_1080p)
    if hit == "dodge":
        adapter.click_key(VK_SHIFT)
        log.info("触发红光闪避（Shift）")
        return True, time.monotonic()
    if hit == "parry":
        adapter.right_click_center()
        log.info("触发黄光化解（鼠标右键）")
        return True, time.monotonic()
    return False, last_defend_at


def _attack_burst(
    adapter: MaaControllerAdapter,
    tasker,
    count: int,
    *,
    poll_defend=None,
) -> bool:
    """Issue an interruptible left-click burst; returns True if interrupted by parry/dodge."""
    for idx in range(count):
        if tasker.stopping:
            return False
        adapter.click_1080p(960, 540)
        if idx + 1 < count:
            adapter.sleep(ATTACK_BURST_INTERVAL)
            if poll_defend is not None and poll_defend():
                return True
    return False


def fight(context, adapter: MaaControllerAdapter, combat: TrainingCombat, log) -> bool:
    """Run one battle using SilverRoutine combo pacing + ok-sp character-agnostic Q/E detection."""
    tasker = context.tasker
    deadline = time.monotonic() + 180.0
    last_active = time.monotonic()
    last_q_at: float | None = None
    last_e_at: float | None = None
    last_defend_at: float | None = None
    engaged = False
    total = None
    completed = False
    cancelled_streak = 0
    burst_count = 0
    prev_image = None

    while time.monotonic() < deadline:
        now = time.monotonic()
        in_q_grace = last_q_at is not None and (now - last_q_at) < Q_GRACE_SECONDS
        timeout_limit = last_active + (12.0 if in_q_grace else 10.0)
        if now >= timeout_limit or tasker.stopping:
            break

        captured = time.monotonic()
        frame = adapter.screencap_1080p()
        # Low-latency bullet-time parry/dodge check before running full OCR.
        if engaged:
            defended, last_defend_at = _try_defend_fast(adapter, frame, last_defend_at, log)
            if defended:
                last_active = time.monotonic()
                combat.interrupt()
                adapter.sleep(0.06)
                continue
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

        if observation.phase is BattlePhase.UNKNOWN or now - captured > 1.2:
            combat.interrupt()
            if completed:
                break
            adapter.sleep(0.08 if not in_q_grace else 0.25)
            continue

        if observation.progress is not None:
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

        # Reject completely frozen/identical frames (e.g. stalled capture or pause screen).
        if prev_image is not None and cv2.absdiff(image, prev_image).mean() < 0.2:
            combat.interrupt()
            adapter.sleep(0.05)
            continue
        prev_image = image

        last_active = now

        # Allow Q/E recast in Current mode once cooldown has elapsed.
        if last_q_at is not None and (now - last_q_at) >= Q_RECAST_SECONDS:
            combat.rearm_skill(BattleAction.ULTIMATE)
        if last_e_at is not None and (now - last_e_at) >= SKILL_RECAST_SECONDS:
            combat.rearm_skill(BattleAction.SKILL)

        # Suppress immediate duplicate Q/E recast while cooldown animation settles.
        q_ready = observation.q_ready and (
            last_q_at is None or (now - last_q_at) >= Q_RECAST_SECONDS
        )
        e_ready = observation.e_ready and (
            last_e_at is None or (now - last_e_at) >= SKILL_RECAST_SECONDS
        )
        # Suppress duplicate defend triggers during cooldown across both fast and observe paths.
        in_defend_cooldown = (
            last_defend_at is not None and (now - last_defend_at) < DEFEND_COOLDOWN_SECONDS
        )
        filtered_obs = BattleObservation(
            phase=observation.phase,
            parry=False if in_defend_cooldown else observation.parry,
            dodge=False if in_defend_cooldown else observation.dodge,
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
        elif action is BattleAction.PARRY:
            adapter.right_click_center()
            last_defend_at = time.monotonic()
            log.info("触发黄光化解（鼠标右键）")
            adapter.sleep(0.08)
        elif action is BattleAction.DODGE:
            adapter.click_key(VK_SHIFT)
            last_defend_at = time.monotonic()
            log.info("触发红光闪避（Shift）")
            adapter.sleep(0.08)
        elif action is BattleAction.ATTACK:
            # Short 2-click burst (~0.15s) keeps bullet-time parry/dodge polling responsive
            # without discarding frames that may contain the battle-end (WON) transition.
            _attack_burst(adapter, tasker, 2)
            burst_count += 1
            # SilverRoutine periodic skill fallback for Current mode across all characters.
            if combat.slot == 0 and not tasker.stopping:
                if burst_count % 4 == 0 and (
                    last_e_at is None or (time.monotonic() - last_e_at) >= SKILL_RECAST_SECONDS
                ):
                    adapter.click_key(ord("E"))
                    last_e_at = time.monotonic()
                elif burst_count % 10 == 0 and (
                    last_q_at is None or (time.monotonic() - last_q_at) >= Q_RECAST_SECONDS
                ):
                    adapter.click_key(ord("Q"))
                    last_q_at = time.monotonic()
            adapter.sleep(0.03)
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
