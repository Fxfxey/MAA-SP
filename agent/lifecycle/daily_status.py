"""Read two fresh controller frames and report matching observations to MXU."""

import os
from datetime import datetime
from pathlib import Path

import cv2
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.core.controller_io import ControlStopped, MaaControllerAdapter
from agent.core.daily_ledger import DailyLedgerStore, LedgerEntry
from agent.core.daily_status import (
    parse_training_points,
    pass_report,
    reputation_report,
    training_report,
    weekly_report,
)
from agent.core.logging_utils import create_logger


@AgentServer.custom_action("ReadDailyStatus")
class ReadDailyStatus(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        log = create_logger("maa_sp.daily_status")
        tasker = context.tasker
        reports = {
            "TrainingRead": "TrainingReport",
            "ReputationRead": "ReputationReport",
            "WeeklyRead": "WeeklyReport",
            "DetectivePassRead": "DetectivePassReport",
        }
        if tasker is None or argv.node_name not in reports:
            log.error("无法确定巡查任务")
            return False
        adapter = MaaControllerAdapter.from_tasker(tasker)
        report_node = reports[argv.node_name]
        frame = None

        def observe():
            nonlocal frame
            frame = adapter.screencap_1080p()
            image = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)

            def read(name: str) -> str:
                detail = context.run_recognition(name, image)
                if detail and detail.hit and len(detail.all_results) == 1:
                    item = detail.best_result
                    if item and item.score >= 0.9:
                        return item.text
                return ""

            if argv.node_name == "DetectivePassRead":
                page = read("DetectivePassInRecord") or read("DetectivePassInChronicle")
                record = page == "行录"
                return (
                    pass_report(
                        page,
                        read("__PassLevel"),
                        read("__PassXP"),
                        read("__PassWeeklyRecord" if record else "__PassWeeklyChronicle"),
                        read("__PassFirstReward") if record else "",
                    ),
                    None,
                )
            if argv.node_name in ("TrainingRead", "WeeklyRead"):
                node = context.get_node_data("TrainingRead") or {}
                reserve = node.get("attach", {}).get("Reserve", 0)
                if argv.node_name == "WeeklyRead":
                    if not read("__TrainingExerciseEnter"):
                        raise ValueError("未确认周本详情页")
                    energy = read("__TrainingExerciseBalance")
                    return (
                        weekly_report(
                            read("__WeeklyTitle"),
                            read("__WeeklyTier"),
                            read("__WeeklyCounter"),
                            energy,
                            read("__WeeklyCost"),
                            reserve,
                        ),
                        parse_training_points(energy),
                    )
                if not read("__CityRoamingTrainingTitle"):
                    raise ValueError("历练页面未确认")
                report = context.get_node_data("TrainingReport") or {}
                entry = context.get_node_data("TrainingEntry") or {}
                energy = read("__TrainingPoints")
                return (
                    training_report(
                        energy,
                        reserve,
                        report.get("attach", {}).get("TrainingPlanBudget", 240),
                        entry.get("attach", {}).get("TrainingPlanRounds", 8),
                    ),
                    parse_training_points(energy),
                )
            if not read("__RewardInspectReputationTitle") or not read(
                "__RewardInspectReputationLevel"
            ):
                raise ValueError("履迹页面未确认")
            return (
                reputation_report(
                    read("__ReputationLevel"),
                    read("__ReputationProgress"),
                    read("__ReputationStatus"),
                ),
                None,
            )

        try:
            first, stamina_val = observe()
            second, _ = observe()
            if first != second:
                raise ValueError("两帧读数不一致")
            override = {report_node: {"focus": {"Node.Recognition.Succeeded": first}}}
            if not context.override_pipeline(override):
                log.error("无法显示巡查结果")
                return False
            log.info(first)
            if stamina_val is not None:
                try:
                    now = datetime.now()
                    ledger = DailyLedgerStore(
                        Path(os.environ.get("PI_USER_DATA_DIR", "."))
                        / "config"
                        / "daily_ledger.jsonl"
                    )
                    ledger.append(
                        LedgerEntry(
                            date=now.strftime("%Y-%m-%d"),
                            timestamp=now.isoformat(timespec="seconds"),
                            task_id=argv.node_name,
                            status="verified",
                            stamina_remaining=stamina_val,
                            summary=first,
                        )
                    )
                except OSError as exc:
                    log.warning("写入本地巡查账本失败（已跳过）：%s", type(exc).__name__)
            return True
        except (ValueError, RuntimeError, ControlStopped, cv2.error, OSError) as exc:
            if argv.node_name in ("WeeklyRead", "DetectivePassRead") and frame is not None:
                try:
                    adapter.save_debug_frame(frame, argv.node_name + "_unknown")
                except (OSError, ValueError, RuntimeError, cv2.error) as error:
                    log.warning("巡查调试截图保存失败（%s）", type(error).__name__)
            log.warning("巡查读数未确认，请检查当前页面，已停止（%s）", type(exc).__name__)
            return False
