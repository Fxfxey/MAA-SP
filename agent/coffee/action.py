# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""MaaFramework CustomAction bridge for the coffee shop automation runner."""

from __future__ import annotations

import json
from typing import Any, cast

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.coffee.runner import CoffeeMode, CoffeeShopRunner
from agent.core.controller_io import ControlStopped, MaaControllerAdapter
from agent.core.logging_utils import create_logger

_VALID_MODES: frozenset[str] = frozenset({"fast", "daily", "peak"})
_ENTRY_NODE_NAME: str = "CoffeeShopEntry"


def _parse_json_param(raw_param: object) -> dict[str, Any]:
    if isinstance(raw_param, dict):
        return raw_param
    if not isinstance(raw_param, str) or not raw_param.strip():
        return {}
    logger = create_logger("maa_sp.coffee")
    try:
        parsed = json.loads(raw_param)
    except json.JSONDecodeError as exc:
        logger.warning("CoffeeShopRunLoop 参数 JSON 解析失败，将回退到默认配置: %s", exc)
        return {}
    if not isinstance(parsed, dict):
        logger.warning("CoffeeShopRunLoop 参数非 JSON 对象，将回退到默认配置")
        return {}
    return parsed


def _resolve_options(
    context: Context,
    argv: CustomAction.RunArg,
) -> tuple[CoffeeMode, int | None, float]:
    params = _parse_json_param(getattr(argv, "custom_action_param", ""))
    attach: dict[str, Any] = {}
    node_data = context.get_node_data(_ENTRY_NODE_NAME)
    if isinstance(node_data, dict):
        raw_attach = node_data.get("attach")
        if isinstance(raw_attach, dict):
            attach = raw_attach

    raw_mode = params.get(
        "Mode", params.get("mode", attach.get("Mode", attach.get("mode", "fast")))
    )
    mode_str = str(raw_mode).strip().lower()
    if mode_str not in _VALID_MODES:
        raise ValueError(f"无效的咖啡工坊模式 {raw_mode!r}，仅支持 {sorted(_VALID_MODES)}")

    raw_max_claims = params.get(
        "MaxClaims",
        params.get("max_claims", attach.get("MaxClaims", attach.get("max_claims"))),
    )
    max_claims: int | None = None
    if raw_max_claims is not None:
        max_claims = int(raw_max_claims)

    raw_timeout = params.get(
        "StallTimeoutSec",
        params.get(
            "stall_timeout_sec", attach.get("StallTimeoutSec", attach.get("stall_timeout_sec"))
        ),
    )
    stall_timeout_sec = 25.0 if raw_timeout is None else float(raw_timeout)

    return (cast(CoffeeMode, mode_str), max_claims, stall_timeout_sec)


@AgentServer.custom_action("CoffeeShopRunLoop")
class CoffeeShopRunLoopAction(CustomAction):
    """Run the Silver Palace coffee shop automation loop inside a MaaFramework task."""

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        logger = create_logger("maa_sp.coffee")
        tasker = context.tasker
        if tasker is None:
            logger.error("无法获取 MaaFramework Tasker 实例，咖啡工坊任务中止")
            return False

        controller = tasker.controller
        if controller is None:
            logger.error("无法获取 MaaFramework Controller 实例，咖啡工坊任务中止")
            return False

        try:
            mode, max_claims, stall_timeout_sec = _resolve_options(context, argv)
        except (TypeError, ValueError) as exc:
            logger.error("咖啡工坊任务参数校验失败: %s", exc)
            return False

        adapter = MaaControllerAdapter.from_tasker(tasker)
        runner = CoffeeShopRunner(
            adapter,
            sleep_fn=adapter.sleep,
            mode=mode,
            max_claims=max_claims,
            stall_timeout_sec=stall_timeout_sec,
        )
        try:
            summary = runner.run()
        except ControlStopped as exc:
            logger.warning("咖啡工坊已中止：%s", exc)
            return False
        except Exception as exc:
            logger.error("咖啡工坊自动化循环异常，已停止：%s", type(exc).__name__)
            return False

        logger.info(
            "咖啡工坊任务结束: mode=%s, rounds=%d, claims=%d, stop_reason=%s, debug_frame=%s",
            summary.mode,
            summary.rounds,
            summary.claims,
            summary.stop_reason,
            summary.debug_frame.name if summary.debug_frame is not None else "none",
        )
        return True
