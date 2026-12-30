"""Run one manually entered training battle through the MaaFramework controller."""

import re
import time

import cv2
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.core.controller_io import ControlStopped, MaaControllerAdapter
from agent.core.logging_utils import create_logger
from agent.core.training_combat import BattleAction, BattleObservation, BattlePhase, TrainingCombat


def observe_battle(context, image):
    def recognize(name):
        detail = context.run_recognition(name, image)
        return detail if detail and detail.hit else None

    if recognize("__TrainingCombatRewardTitle"):
        return BattleObservation(BattlePhase.WON)
    objective = recognize("__TrainingCombatObjective")
    if objective is None or objective.best_result is None:
        return BattleObservation(BattlePhase.UNKNOWN)
    count = re.search(r"([0-9]+)\s*[/／]\s*([0-9]+)$", objective.best_result.text.strip())
    if not count:
        return BattleObservation(BattlePhase.UNKNOWN)
    defeated, total = map(int, count.groups())
    if total > 0 and defeated == total:
        return BattleObservation(BattlePhase.WON)
    if not 0 <= defeated < total or not (
        recognize("__TrainingCombatTimer") and recognize("__TrainingCombatSkillKey")
    ):
        return BattleObservation(BattlePhase.UNKNOWN)
    return BattleObservation(
        BattlePhase.ACTIVE,
        q_ready=bool(recognize("__TrainingCombatUltimateReady")),
        # 当前录像只能证明 E 键位存在，不能证明技能已就绪。未知时不发送 E。
        e_ready=False,
    )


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
            combat = TrainingCombat()
            deadline = time.monotonic() + 180
            last_active = time.monotonic()
            engaged = False
            previous = BattleObservation(BattlePhase.UNKNOWN)
            while time.monotonic() < deadline and time.monotonic() - last_active < 8:
                frame = adapter.screencap_1080p()
                image = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
                observation = observe_battle(context, image)
                if observation.phase is BattlePhase.UNKNOWN:
                    combat.interrupt()
                    world = context.run_recognition("__SceneWorldHud", image)
                    if world and world.hit:
                        if engaged:
                            log.info("已离开历练战斗，任务结束，请在游戏内核对结果")
                            return True
                        break
                    previous = observation
                    adapter.sleep(0.15)
                    continue

                if observation.phase is BattlePhase.WON:
                    if previous.phase is BattlePhase.WON:
                        log.info("已确认历练结束，停留在当前界面")
                        return True
                    combat.interrupt()
                    previous = observation
                    adapter.sleep(0.15)
                    continue
                previous = observation
                action = combat.observe(observation)
                engaged = True
                last_active = time.monotonic()
                if action is BattleAction.ULTIMATE:
                    adapter.click_key(ord("Q"))
                    combat.interrupt()
                elif action is BattleAction.SKILL:
                    adapter.click_key(ord("E"))
                    combat.interrupt()
                elif action is BattleAction.ATTACK:
                    # The game receives one left click at the aim point, with no held input.
                    adapter.click_1080p(960, 540)
                adapter.sleep(0.15)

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
