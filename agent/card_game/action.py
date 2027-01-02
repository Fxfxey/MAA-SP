# Derived from Gloaming02/silverpalace-auto (MIT License, Copyright (c) 2026 Gloaming02)
"""MaaFramework CustomAction wrapper for 竞秘·红藤秘弈 (`CardGameRunLoop`)."""

from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction
from maa.pipeline import JOCR, JRecognitionType

from agent.card_game.advise import SUPPORTED_STRATEGIES
from agent.card_game.hand_advice import format_advice, read_hand
from agent.card_game.runner import CardGameRunner, OcrFunc
from agent.core.controller_io import ControlStopped, MaaControllerAdapter
from agent.core.coords import LEGACY_BASE_SIZE, PIPELINE_BASE_SIZE, Rect, scale_rect
from agent.core.logging_utils import create_logger

_INLINE_OCR_NODE = "__CardGameInlineOCR"


def _parse_bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "1", "on"):
            return True
        if lowered in ("false", "no", "0", "off"):
            return False
    return default


def resolve_card_action_options(context: Any, argv: Any) -> tuple[bool, str]:
    """Read `AutoClaim` and `Strategy` from node attach metadata and custom action params."""
    logger = create_logger("maa_sp.card_game.action")
    auto_claim = True
    strategy = "standard"

    candidate_nodes: list[str] = ["CardGameEntry"]
    node_name = getattr(argv, "node_name", "")
    if isinstance(node_name, str) and node_name and node_name not in candidate_nodes:
        candidate_nodes.append(node_name)

    get_node_data = getattr(context, "get_node_data", None)
    if callable(get_node_data):
        for name in candidate_nodes:
            data = get_node_data(name)
            if not isinstance(data, dict):
                continue
            attach = data.get("attach")
            if not isinstance(attach, dict):
                continue
            if "AutoClaim" in attach:
                auto_claim = _parse_bool(attach["AutoClaim"], default=auto_claim)
            if isinstance(attach.get("Strategy"), str):
                strategy = attach["Strategy"].strip()

    raw_param = getattr(argv, "custom_action_param", "")
    if isinstance(raw_param, str) and raw_param.strip():
        try:
            parsed = json.loads(raw_param)
        except json.JSONDecodeError as exc:
            logger.warning("CardGameRunLoop 参数 JSON 解析失败，使用默认配置: %s", exc)
        else:
            if isinstance(parsed, dict):
                for key in ("AutoClaim", "auto_claim"):
                    if key in parsed:
                        auto_claim = _parse_bool(parsed[key], default=auto_claim)
                for key in ("Strategy", "strategy"):
                    if isinstance(parsed.get(key), str):
                        strategy = parsed[key].strip()

    if strategy not in SUPPORTED_STRATEGIES:
        logger.warning("未知竞秘策略 '%s'，已安全回退至 standard", strategy)
        strategy = "standard"
    return auto_claim, strategy


def _extract_ocr_texts(detail: Any) -> list[str]:
    if detail is None:
        return []
    texts: list[str] = []
    results = (
        getattr(detail, "all_results", None) or getattr(detail, "filtered_results", None) or ()
    )
    for item in results:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    if not texts:
        best = getattr(detail, "best_result", None)
        text = getattr(best, "text", None)
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    return texts


def build_context_ocr_fn(context: Any) -> OcrFunc:
    """Create a per-callback OCR function backed solely by `context.run_recognition`."""

    def _ocr(frame_1080p: np.ndarray, roi_1080p: tuple[int, int, int, int]) -> list[str]:
        x1, y1, x2, y2 = roi_1080p
        roi_720p = scale_rect(
            Rect(x=max(0, x1), y=max(0, y1), width=max(1, x2 - x1), height=max(1, y2 - y1)),
            src_size=LEGACY_BASE_SIZE,
            dst_size=PIPELINE_BASE_SIZE,
        )
        image_720p = cv2.resize(frame_1080p, PIPELINE_BASE_SIZE, interpolation=cv2.INTER_AREA)
        override = {
            _INLINE_OCR_NODE: {
                "recognition": {
                    "type": "OCR",
                    "param": {
                        "roi": [roi_720p.x, roi_720p.y, roi_720p.width, roi_720p.height],
                    },
                }
            }
        }
        detail = context.run_recognition(_INLINE_OCR_NODE, image_720p, override)
        return _extract_ocr_texts(detail)

    return _ocr


@AgentServer.custom_action("CardGameRunLoop")
class CardGameRunLoopAction(CustomAction):
    """MaaFramework CustomAction executing the safe 竞秘·红藤秘弈 loop."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        logger = create_logger("maa_sp.card_game.action")
        tasker = getattr(context, "tasker", None)
        controller = getattr(tasker, "controller", None)
        if controller is None:
            logger.error("CardGameRunLoop 无法获取当前 MaaFramework Controller 句柄")
            return CustomAction.RunResult(success=False)

        auto_claim, strategy = resolve_card_action_options(context, argv)
        logger.info("启动竞秘·红藤秘弈循环（auto_claim=%s, strategy=%s）", auto_claim, strategy)

        adapter = MaaControllerAdapter.from_tasker(tasker)
        ocr_fn = build_context_ocr_fn(context)
        runner = CardGameRunner(
            adapter,
            ocr_fn,
            auto_claim=auto_claim,
            strategy=strategy,
            sleep_fn=adapter.sleep,
        )
        try:
            result = runner.run()
        except ControlStopped as exc:
            logger.warning("竞秘已中止：%s", exc)
            return CustomAction.RunResult(success=False)
        except Exception as exc:
            logger.error("竞秘·红藤秘弈循环异常，已停止：%s", type(exc).__name__)
            return CustomAction.RunResult(success=False)

        logger.info(
            "竞秘循环结束: ok=%s reason=%s wins=%d losses=%d msg=%s",
            result.ok,
            result.stop_reason,
            result.wins,
            result.losses,
            result.message,
        )
        return CustomAction.RunResult(success=result.ok)


@AgentServer.custom_action("CardAdvice")
class CardAdviceAction(CustomAction):
    """Read two snapshots and publish an estimate in the MXU task log."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        logger = create_logger("maa_sp.card_game.advice")

        def ocr(image: np.ndarray, box: tuple[int, int, int, int]) -> list[str]:
            x1, y1, x2, y2 = box
            crop = cv2.resize(image[y1:y2, x1:x2], None, fx=2, fy=2)
            height, width = crop.shape[:2]
            return _extract_ocr_texts(
                context.run_recognition_direct(
                    JRecognitionType.OCR, JOCR(roi=(0, 0, width, height)), crop
                )
            )

        try:
            tasker = context.tasker
            if tasker is None:
                logger.warning("算牌无法获取任务器")
                return CustomAction.RunResult(success=False)
            adapter = MaaControllerAdapter.from_tasker(tasker)
            first = read_hand(adapter.screencap_1080p(), ocr)
            frame = adapter.screencap_1080p()
            cards = read_hand(frame, ocr)
            if cards is None or cards != first:
                adapter.save_debug_frame(frame, "redvine_advice_unknown")
                logger.warning("未确认两帧手牌一致，停止算牌")
                return CustomAction.RunResult(success=False)
            entry = context.get_node_data("CardAdviceEntry") or {}
            report = context.get_node_data("__CardAdviceShow") or {}
            display = entry.get("attach", {}).get("Display", "slot")
            count = report.get("attach", {}).get("Count", 1)
            message = format_advice(cards, display, count)
            override = {"__CardAdviceShow": {"focus": {"Node.Recognition.Succeeded": message}}}
            if not context.override_pipeline(override):
                logger.error("算牌结果无法传给 MXU")
                return CustomAction.RunResult(success=False)
            logger.info("%s", message)
        except ControlStopped as exc:
            logger.warning("算牌已中止：%s", exc)
            return CustomAction.RunResult(success=False)
        except (ValueError, RuntimeError, OSError, cv2.error) as exc:
            logger.error("读取算牌画面失败：%s", type(exc).__name__)
            return CustomAction.RunResult(success=False)
        return CustomAction.RunResult(success=True)
