"""Read two fresh controller frames and report matching observations to MXU."""

import cv2
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.core.controller_io import ControlStopped, MaaControllerAdapter
from agent.core.daily_status import reputation_report, training_report
from agent.core.logging_utils import create_logger


@AgentServer.custom_action("ReadDailyStatus")
class ReadDailyStatus(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        log = create_logger("maa_sp.daily_status")
        tasker = context.tasker
        if tasker is None or argv.node_name not in {"TrainingRead", "ReputationRead"}:
            log.error("无法确定巡查任务")
            return False
        adapter = MaaControllerAdapter.from_tasker(tasker)
        training = argv.node_name == "TrainingRead"
        report_node = "TrainingReport" if training else "ReputationReport"

        def observe():
            frame = adapter.screencap_1080p()
            image = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)

            def read(name: str) -> str:
                detail = context.run_recognition(name, image)
                if detail and detail.hit and len(detail.all_results) == 1:
                    item = detail.best_result
                    if item and item.score >= 0.9:
                        return item.text
                return ""

            if training:
                if not read("__CityRoamingTrainingTitle"):
                    raise ValueError("历练页面未确认")
                node = context.get_node_data("TrainingRead") or {}
                reserve = node.get("attach", {}).get("Reserve", 0)
                return training_report(read("__TrainingPoints"), reserve)
            if not read("__RewardInspectReputationTitle") or not read(
                "__RewardInspectReputationLevel"
            ):
                raise ValueError("履迹页面未确认")
            return reputation_report(
                read("__ReputationLevel"),
                read("__ReputationProgress"),
                read("__ReputationStatus"),
            )

        try:
            first = observe()
            if first != observe():
                raise ValueError("两帧读数不一致")
            override = {report_node: {"focus": {"Node.Recognition.Succeeded": first}}}
            if not context.override_pipeline(override):
                log.error("无法显示巡查结果")
                return False
            log.info(first)
            return True
        except (ValueError, RuntimeError, ControlStopped, cv2.error, OSError) as exc:
            log.warning("巡查读数未确认，请检查当前页面，已停止（%s）", type(exc).__name__)
            return False
