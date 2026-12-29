"""MaaFramework CustomAction implementations for Silver Palace lifecycle control."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.core.logging_utils import create_logger
from agent.lifecycle.login_debug import DailyFailureSink
from agent.lifecycle.process_manager import GameLifecycleManager, LifecycleError
from agent.lifecycle.server_profile import DEFAULT_PROFILES, ServerRegion, parse_server_region
from agent.lifecycle.window_filter import GAME_WINDOW_TITLES

_DEFAULT_ENTRY_NODE = "CloseGamePCEntry"

AgentServer.add_tasker_sink(DailyFailureSink())


def _parse_bool_flag(raw: Any, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return bool(raw)
    if isinstance(raw, str):
        normalized = raw.strip().lower()
        if normalized in ("true", "yes", "1", "on"):
            return True
        if normalized in ("false", "no", "0", "off", ""):
            return False
    return default


def resolve_close_game_params(
    context: Context | Any,
    argv: CustomAction.RunArg | Any,
) -> tuple[ServerRegion, bool]:
    """Extract (ServerRegion, close_launcher) from custom_action_param and node attach."""
    logger = create_logger("maa_sp.lifecycle.actions")
    merged: dict[str, Any] = {}

    raw_param = getattr(argv, "custom_action_param", "") or ""
    if isinstance(raw_param, str) and raw_param.strip():
        try:
            parsed = json.loads(raw_param)
            if isinstance(parsed, dict):
                merged.update(parsed)
            else:
                logger.warning("CloseGamePCAction custom_action_param 非对象，已忽略。")
        except json.JSONDecodeError as exc:
            logger.warning("CloseGamePCAction custom_action_param JSON 解析失败: %s", exc)

    node_names: list[str] = []
    node_name = getattr(argv, "node_name", "") or ""
    if node_name:
        node_names.append(node_name)
    if _DEFAULT_ENTRY_NODE not in node_names:
        node_names.append(_DEFAULT_ENTRY_NODE)

    get_node_data = getattr(context, "get_node_data", None)
    if callable(get_node_data):
        for candidate in node_names:
            node_data = get_node_data(candidate)
            if isinstance(node_data, dict):
                attach = node_data.get("attach")
                if isinstance(attach, dict) and attach:
                    merged.update(attach)
                    break

    raw_server = merged.get("Server", ServerRegion.CN.value)
    region = parse_server_region(str(raw_server))
    close_launcher = _parse_bool_flag(merged.get("CloseLauncher", False), default=False)
    return region, close_launcher


@AgentServer.custom_action("CloseGamePCAction")
class CloseGamePCAction(CustomAction):
    """MaaFramework CustomAction that closes Silver Palace (and optionally its launcher)."""

    def __init__(
        self,
        manager_factory: Callable[[], GameLifecycleManager] = GameLifecycleManager,
    ) -> None:
        super().__init__()
        self._manager_factory = manager_factory
        self._logger = create_logger("maa_sp.lifecycle.actions")

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> CustomAction.RunResult:
        """Close the game client according to Server and CloseLauncher options."""
        try:
            region, close_launcher = resolve_close_game_params(context, argv)
        except ValueError as exc:
            self._logger.error("CloseGamePCAction 参数解析失败: %s", exc)
            return CustomAction.RunResult(success=False)

        profile = DEFAULT_PROFILES[region]
        self._logger.info(
            "开始关闭游戏 [%s]，同时关闭启动器=%s。",
            profile.display_name,
            close_launcher,
        )
        try:
            manager = self._manager_factory()
            result = manager.close_game(
                game_process_name=profile.game_process_name,
                launcher_process_name=profile.launcher_process_name,
                close_launcher=close_launcher,
                expected_title=GAME_WINDOW_TITLES,
                expected_class=profile.window_class,
            )
        except LifecycleError as exc:
            self._logger.error("关闭游戏失败: %s", exc)
            return CustomAction.RunResult(success=False)

        self._logger.info(
            "关闭游戏完成 [%s]: graceful=%s, terminated=%s, launcher_closed=%s。",
            profile.display_name,
            result.graceful_closed,
            result.terminated_pids,
            result.closed_launcher_pids,
        )
        return CustomAction.RunResult(success=True)
