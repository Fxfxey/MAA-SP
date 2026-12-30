"""Read-only diagnostics for entering the game and claiming daily rewards."""

from maa.event_sink import NotificationType
from maa.tasker import Tasker, TaskerEventSink

from agent.core.controller_io import MaaControllerAdapter
from agent.core.logging_utils import create_logger

_TASKS = {
    "LoginEnterWorld": ("login", "进入大世界"),
    "RealEstateEntry": ("estate", "地产领取"),
    "CityRoamingEntry": ("roaming", "城中漫游"),
    "DetectivePassEntry": ("pass", "侦探行令"),
    "RewardClaimEntry": ("claim", "当前页领奖"),
    "MailRewardsEntry": ("mail", "邮件附件"),
    "AchievementRewardsEntry": ("achievement", "成就奖励"),
    "TrainingEntry": ("training", "历练精力规划"),
    "ReputationEntry": ("reputation", "声望巡查"),
}


class DailyFailureSink(TaskerEventSink):
    """Save the controller's last frame without issuing any new operation."""

    def on_tasker_task(
        self,
        tasker: Tasker,
        noti_type: NotificationType,
        detail: TaskerEventSink.TaskerTaskDetail,
    ) -> None:
        if detail.entry not in _TASKS or noti_type != NotificationType.Failed:
            return
        tag, label = _TASKS[detail.entry]
        logger = create_logger(f"maa_sp.{tag}")
        last = "unknown"
        try:
            task = tasker.get_task_detail(detail.task_id)
            if task:
                for node_id in reversed(task.node_id_list):
                    node = tasker.get_node_detail(node_id)
                    if node and node.name.lstrip("_").startswith(
                        (
                            "Login",
                            "Scene",
                            "RealEstate",
                            "CityRoaming",
                            "DetectivePass",
                            "RewardClaim",
                            "MailRewards",
                            "AchievementRewards",
                            "Training",
                            "Reputation",
                        )
                    ):
                        last = node.name
                        break
        except RuntimeError:
            logger.warning("无法获取任务的最后节点。")
        logger.error("%s失败，已停止。task_id=%d last_node=%s", label, detail.task_id, last)
        try:
            controller = tasker.controller
            frame = controller.cached_image
            if tag in {"mail", "claim"} and frame is not None:
                frame = frame.copy()
                height = frame.shape[0]
                frame[height // 10 : height * 88 // 100] = 0
            MaaControllerAdapter(controller).save_debug_frame(frame, f"{tag}_failed")
        except Exception as exc:
            logger.error("无法保存任务失败截图，错误类型为 %s。", type(exc).__name__)


# The standalone F1 acceptance entry still imports the original name.
LoginFailureSink = DailyFailureSink
