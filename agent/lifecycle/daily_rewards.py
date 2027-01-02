"""Unified daily rewards orchestrator reusing verified per-module pipelines."""

from __future__ import annotations

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.core.logging_utils import create_logger

LOG = create_logger("maa_sp.daily_rewards")

# Ordered list of (option_node, label, entry_node, default_enabled).
DAILY_REWARD_STEPS: tuple[tuple[str, str, str, bool], ...] = (
    ("__DailyOptRealEstate", "地产领取", "RealEstateEntry", True),
    ("__DailyOptGift", "同谋快速赠礼", "GiftCharacterEntry", False),
    ("__DailyOptRoaming", "城中漫游", "CityRoamingEntry", True),
    ("__DailyOptPass", "侦探行令", "DetectivePassEntry", True),
    ("__DailyOptMail", "邮件附件", "MailRewardsEntry", True),
    ("__DailyOptAchievement", "成就奖励", "AchievementRewardsEntry", True),
    ("__DailyOptReputation", "声望巡查", "ReputationEntry", False),
)


def _is_enabled(context: Context, node_name: str, default: bool) -> bool:
    data = context.get_node_data(node_name) or {}
    attach = data.get("attach")
    if isinstance(attach, dict) and "Enabled" in attach:
        val = attach["Enabled"]
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ("yes", "true", "1")
    return default


@AgentServer.custom_action("RunDailyRewards")
class RunDailyRewards(CustomAction):
    """Run user-selected daily reward pipelines in sequence, stopping on failure or cancel."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        tasker = context.tasker
        if tasker is None:
            LOG.error("任务器不可用，无法执行日常奖励领取。")
            return False

        selected = [
            (label, entry)
            for opt_node, label, entry, default in DAILY_REWARD_STEPS
            if _is_enabled(context, opt_node, default)
        ]
        if not selected:
            LOG.info("未勾选任何日常奖励项，直接结束。")
            return True

        LOG.info(
            "开始日常奖励领取，共 %d 项：%s", len(selected), " → ".join(x[0] for x in selected)
        )
        for label, entry in selected:
            if tasker.stopping:
                LOG.warning("收到停止信号，在「%s」前中止日常奖励领取。", label)
                return False
            LOG.info("正在执行：%s (%s)", label, entry)
            detail = context.run_task(entry)
            if not detail or not detail.status.succeeded:
                LOG.error("「%s」执行失败，按安全规则中止后续日常奖励领取。", label)
                return False
            LOG.info("「%s」已完成。", label)

        LOG.info("全部已勾选的日常奖励领取完成。")
        return True
