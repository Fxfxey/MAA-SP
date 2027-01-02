# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""MaaFramework CustomAction bridge for the coffee shop automation runner."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import cv2
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from agent.coffee.budget import integer_option
from agent.coffee.claim_guard import ClaimGuard
from agent.coffee.matcher import FAST_CUPS
from agent.coffee.recovery import live_scene
from agent.coffee.runner import CoffeeMode, CoffeeShopRunner
from agent.coffee.schedule_ocr import make_balance_reader
from agent.core.controller_io import ControlStopped, MaaControllerAdapter
from agent.core.logging_utils import create_logger

_VALID_MODES: frozenset[str] = frozenset({"fast", "daily", "peak"})
_ENTRY_NODE_NAME: str = "CoffeeShopEntry"


@AgentServer.custom_recognition("CoffeeShopActive")
class CoffeeShopActiveRecognition(CustomRecognition):
    """Gate the normal task entry on a known coffee gameplay or settlement screen."""

    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg):
        image = argv.image
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            return None
        height, width = image.shape[:2]
        if width < 1280 or width * 9 != height * 16:
            return None
        frame = cv2.resize(image, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        scene = live_scene(frame)
        if scene is None:
            return None
        return self.AnalyzeResult((0, 0, width, height), {"scene": scene})


def _parse_json_param(raw_param: object) -> dict[str, Any]:
    if isinstance(raw_param, dict):
        return raw_param
    if raw_param is None or (isinstance(raw_param, str) and not raw_param.strip()):
        return {}
    if not isinstance(raw_param, str):
        raise ValueError("咖啡工坊参数必须为 JSON 对象")
    try:
        parsed = json.loads(raw_param)
    except json.JSONDecodeError as exc:
        raise ValueError("咖啡工坊参数 JSON 解析失败，未执行领奖") from exc
    # MaaFramework serializes an omitted custom_action_param as JSON null over IPC.
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError("咖啡工坊参数必须为 JSON 对象")
    return parsed


def _resolve_options(
    context: Context,
    argv: CustomAction.RunArg,
) -> tuple[CoffeeMode, int | None, int, float, int]:
    params = _parse_json_param(getattr(argv, "custom_action_param", ""))
    attach: dict[str, Any] = {}
    for name in (_ENTRY_NODE_NAME, "CoffeeShopInvokeAgent", "CoffeeShopInMenu", "CoffeeShopResume"):
        node = context.get_node_data(name)
        if isinstance(node, dict) and isinstance(node.get("attach"), dict):
            attach.update(node["attach"])

    raw_mode = params.get(
        "Mode", params.get("mode", attach.get("Mode", attach.get("mode", "fast")))
    )
    mode_str = str(raw_mode).strip().lower()
    if mode_str not in _VALID_MODES:
        raise ValueError(f"无效的咖啡工坊模式 {raw_mode!r}，仅支持 {sorted(_VALID_MODES)}")

    raw_max_claims = params.get(
        "MaxClaims",
        params.get("max_claims", attach.get("MaxClaims", attach.get("max_claims", 1))),
    )
    max_claims = (
        None
        if raw_max_claims == "Unlimited"
        else integer_option(raw_max_claims, "MaxClaims", minimum=1)
    )
    reserve = integer_option(
        params.get("Reserve", params.get("reserve", attach.get("Reserve", 0))), "Reserve"
    )

    raw_timeout = params.get(
        "StallTimeoutSec",
        params.get(
            "stall_timeout_sec", attach.get("StallTimeoutSec", attach.get("stall_timeout_sec"))
        ),
    )
    stall_timeout_sec = 25.0 if raw_timeout is None else float(raw_timeout)

    cups = integer_option(
        params.get("FastCups", params.get("fast_cups", attach.get("FastCups", FAST_CUPS))),
        "FastCups",
        minimum=1,
    )
    return (cast(CoffeeMode, mode_str), max_claims, reserve, stall_timeout_sec, cups)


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
            mode, max_claims, reserve, stall_timeout_sec, cups = _resolve_options(context, argv)
            adapter = MaaControllerAdapter.from_tasker(tasker)
            runner = CoffeeShopRunner(
                adapter,
                sleep_fn=adapter.sleep,
                mode=mode,
                max_claims=max_claims,
                reserve=reserve,
                fast_cups=cups,
                read_balance=make_balance_reader(context) if mode == "fast" else None,
                stall_timeout_sec=stall_timeout_sec,
                claim_guard=ClaimGuard(Path(os.environ.get("PI_USER_DATA_DIR") or ".")),
            )
        except (TypeError, ValueError) as exc:
            logger.error("咖啡工坊任务参数校验失败: %s", exc)
            return False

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
        return summary.success
