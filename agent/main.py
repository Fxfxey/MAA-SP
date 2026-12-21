"""Entry point for MAA-SP Python Custom Agent."""

from __future__ import annotations

import argparse
import sys

from agent.core.logging_utils import create_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="maa-sp-agent", description="MAA-SP Python Custom Agent")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run a lightweight self-check and exit.",
    )
    parser.add_argument(
        "--pretask",
        choices=["LaunchGamePC"],
        default=None,
        help="Run a ProjectInterface v2 pretask.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logger = create_logger("maa_sp.main")
    args = build_parser().parse_args(argv)

    if args.check:
        logger.info("MAA-SP Agent 自检通过。")
        return 0

    if args.pretask == "LaunchGamePC":
        logger.error("LaunchGamePC 尚未完成实机窗口类名与启动流程接入，请先完成实机采集。")
        return 2

    logger.error("MaaFramework Agent Server 尚未接入实机运行时（等待 Phase 1 联调）。")
    return 2


if __name__ == "__main__":
    sys.exit(main())
