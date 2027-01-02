"""Read-only diagnostics and local ledger observer for daily tasks."""

import os
from datetime import datetime
from pathlib import Path

from maa.event_sink import NotificationType
from maa.tasker import Tasker, TaskerEventSink

from agent.core.controller_io import MaaControllerAdapter
from agent.core.daily_ledger import DailyLedgerStore, LedgerEntry
from agent.core.logging_utils import create_logger

_TASKS = {
    "LoginEnterWorld": ("login", "启动游戏"),
    "DailyRewardsEntry": ("daily_rewards", "日常奖励领取"),
    "RealEstateEntry": ("estate", "地产领取"),
    "CityRoamingEntry": ("roaming", "城中漫游"),
    "DetectivePassEntry": ("pass", "侦探行令"),
    "RewardClaimEntry": ("claim", "当前页领奖"),
    "MailRewardsEntry": ("mail", "邮件附件"),
    "AchievementRewardsEntry": ("achievement", "成就奖励"),
    "TrainingHubEntry": ("training", "历练培养"),
    "TrainingEntry": ("training", "历练精力规划"),
    "TrainingRunEntry": ("training", "自动历练"),
    "TrainingCombatEntry": ("training", "历练单场战斗"),
    "TrainingSelectEntry": ("training", "历练选关"),
    "ReputationEntry": ("reputation", "声望巡查"),
    "CardGameHubEntry": ("card_game", "竞秘红藤秘弈"),
    "CardGameEntry": ("card_game", "竞秘红藤秘弈"),
    "CoffeeShopEntry": ("coffee", "咖啡工坊"),
}


_SELF_LEDGER_NODES = frozenset({"TrainingRead", "WeeklyRead"})


class DailyFailureSink(TaskerEventSink):
    """Save the controller's last frame without issuing any new operation."""

    @staticmethod
    def _last_tracked_node(tasker: Tasker, task_id: int, logger) -> str:
        last = "unknown"
        try:
            task = tasker.get_task_detail(task_id)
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
                            "Weekly",
                            "Reputation",
                            "CardGame",
                            "CardAdvice",
                            "CoffeeShop",
                        )
                    ):
                        return node.name
        except RuntimeError:
            logger.warning("无法获取任务的最后节点。")
        return last

    @staticmethod
    def _ran_any_node(tasker: Tasker, task_id: int, names: frozenset[str], logger) -> bool:
        try:
            task = tasker.get_task_detail(task_id)
            if task:
                for node_id in task.node_id_list:
                    node = tasker.get_node_detail(node_id)
                    if node and node.name in names:
                        return True
        except RuntimeError:
            logger.warning("无法检查任务执行节点列表。")
        return False

    def on_tasker_task(
        self,
        tasker: Tasker,
        noti_type: NotificationType,
        detail: TaskerEventSink.TaskerTaskDetail,
    ) -> None:
        if detail.entry not in _TASKS:
            return
        tag, label = _TASKS[detail.entry]
        logger = create_logger(f"maa_sp.{tag}")
        if noti_type == NotificationType.Succeeded:
            if detail.entry not in ("TrainingEntry", "WeeklyRead") and not self._ran_any_node(
                tasker, detail.task_id, _SELF_LEDGER_NODES, logger
            ):
                self._append_ledger(detail.entry, "verified", f"{label}完成", logger)
            return
        if noti_type != NotificationType.Failed:
            return
        last = self._last_tracked_node(tasker, detail.task_id, logger)
        logger.error("%s失败，已停止。task_id=%d last_node=%s", label, detail.task_id, last)
        self._append_ledger(detail.entry, "failed", f"{label}失败({last})", logger)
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

    @staticmethod
    def _append_ledger(task_id: str, status: str, summary: str, logger) -> None:
        try:
            now = datetime.now()
            store = DailyLedgerStore(
                Path(os.environ.get("PI_USER_DATA_DIR", ".")) / "config" / "daily_ledger.jsonl"
            )
            store.append(
                LedgerEntry(
                    date=now.strftime("%Y-%m-%d"),
                    timestamp=now.isoformat(timespec="seconds"),
                    task_id=task_id,
                    status=status,
                    summary=summary,
                )
            )
        except OSError as exc:
            logger.warning("写入本地任务账本失败（已跳过）：%s", type(exc).__name__)


# The standalone F1 acceptance entry still imports the original name.
LoginFailureSink = DailyFailureSink
