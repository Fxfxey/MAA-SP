"""Entry point for MAA-SP Python Custom Agent and ProjectInterface v2 pretasks."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agent.core.config import ConfigError
from agent.core.logging_utils import create_logger
from agent.lifecycle.process_manager import GameLifecycleManager, LifecycleError
from agent.lifecycle.server_profile import (
    DEFAULT_PROFILES,
    ServerConfigStore,
    ServerRegion,
    discover_server_executables,
    parse_server_region,
    resolve_launcher_exe_path,
)
from agent.lifecycle.window_filter import GAME_WINDOW_TITLES, validate_executable_path

CORE_ACTION_MODULE = "agent.lifecycle.actions"
ALL_ACTION_MODULES: tuple[str, ...] = (
    "agent.lifecycle.actions",
    "agent.lifecycle.daily_rewards",
    "agent.lifecycle.daily_status",
    "agent.lifecycle.training_combat",
    "agent.lifecycle.training_run",
    "agent.coffee.action",
    "agent.card_game.action",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="maa-sp-agent",
        description="MAA-SP Python Custom Agent",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify custom action modules import cleanly and exit.",
    )
    parser.add_argument(
        "--pretask",
        choices=["LaunchGamePC"],
        default=None,
        help="Run a ProjectInterface v2 pretask.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Socket identifier for MXU AgentServer, or trailing option JSON for --pretask.",
    )
    return parser


def _module_exists(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


def load_action_modules(
    modules: Sequence[str] = ALL_ACTION_MODULES,
    *,
    require_all: bool = False,
    import_fn: Callable[[str], Any] = importlib.import_module,
) -> list[str]:
    """Import custom action modules so their AgentServer decorators register cleanly."""
    logger = create_logger("maa_sp.main")
    loaded: list[str] = []
    for mod_name in modules:
        is_required = require_all or mod_name == CORE_ACTION_MODULE
        if not is_required and not _module_exists(mod_name):
            logger.info("可选动作模块尚未就绪，跳过预检: %s", mod_name)
            continue
        import_fn(mod_name)
        loaded.append(mod_name)
    return loaded


def _extract_option_exe_path(options: dict[str, Any], region: ServerRegion) -> str:
    option_key = (
        "LaunchGamePCCNExePath" if region == ServerRegion.CN else "LaunchGamePCGlobalExePath"
    )
    raw_entry = options.get(option_key)
    if isinstance(raw_entry, dict):
        exe_val = str(raw_entry.get("ExePath", "")).strip()
        if exe_val:
            return exe_val
    elif isinstance(raw_entry, str) and raw_entry.strip():
        return raw_entry.strip()

    generic = options.get("ExePath")
    if isinstance(generic, str) and generic.strip():
        return generic.strip()
    return ""


def _resolve_pretask_exe_path(
    options: dict[str, Any],
    region: ServerRegion,
    launch_mode: str,
    *,
    config_path: Path,
    discover_fn: Callable[[ServerRegion], dict[str, Path]] = discover_server_executables,
) -> Path:
    logger = create_logger("maa_sp.main")

    if launch_mode == "directexe":
        logger.warning("旧版直启配置已转为官方启动器模式。")

    # 1. Explicit UI option input
    option_exe = _extract_option_exe_path(options, region)
    if option_exe:
        return resolve_launcher_exe_path(validate_executable_path(option_exe), region)

    # 2. Saved ServerConfigStore profile
    store = ServerConfigStore(config_path)
    _, profiles = store.load_all()
    stored_exe = profiles[region].exe_path.strip()
    if stored_exe:
        return resolve_launcher_exe_path(validate_executable_path(stored_exe), region)

    # 3. Auto-discovery across standard install locations (always prefer official launcher)
    discovered = discover_fn(region)
    if "launcher" in discovered:
        logger.info("自动发现 %s 官方启动器路径。", region.value)
        return resolve_launcher_exe_path(discovered["launcher"], region)
    if "direct_exe" in discovered:
        return resolve_launcher_exe_path(discovered["direct_exe"], region)

    raise LifecycleError(
        f"未找到 {DEFAULT_PROFILES[region].display_name}({region.value}) 的启动器或游戏可执行文件，"
        "请在任务选项中手动选择 .exe 路径。"
    )


def _default_launcher_tick_for_region(region: ServerRegion, exe_path: Path) -> Callable[[], bool]:
    from functools import partial

    from agent.lifecycle.launcher_helper import LauncherAutoStarter, find_launcher_window

    name = DEFAULT_PROFILES[region].launcher_process_name
    if not name:
        raise LifecycleError("未配置对应服务器的启动器进程名")
    find_window = partial(find_launcher_window, install_root=exe_path.parent.resolve())
    return LauncherAutoStarter(process_names=(name,), find_window_fn=find_window).tick


def run_pretask_launch_game(
    option_json: str | None,
    *,
    config_path: Path | None = None,
    manager_factory: Callable[[], GameLifecycleManager] = GameLifecycleManager,
    discover_fn: Callable[[ServerRegion], dict[str, Path]] = discover_server_executables,
    launcher_tick_factory: Callable[[ServerRegion, Path], Callable[[], bool]] | None = (
        _default_launcher_tick_for_region
    ),
) -> int:
    """Execute ProjectInterface v2 LaunchGamePC pretask."""
    logger = create_logger("maa_sp.main")
    options: dict[str, Any] = {}
    if option_json is not None and option_json.strip():
        try:
            parsed = json.loads(option_json)
        except json.JSONDecodeError as exc:
            logger.error("LaunchGamePC 选项 JSON 解析失败: %s", exc)
            return 2
        if not isinstance(parsed, dict):
            logger.error("LaunchGamePC 选项 JSON 必须为对象。")
            return 2
        options = parsed

    try:
        region = parse_server_region(str(options.get("LaunchGamePCServer", ServerRegion.CN.value)))
        raw_mode = str(options.get("LaunchGamePCMode", "Launcher")).strip().lower()
        if raw_mode not in ("launcher", "directexe"):
            raise ValueError(f"不支持的启动模式: {raw_mode!r}（仅支持 Launcher / DirectExe）")

        resolved_config = (
            config_path
            if config_path is not None
            else Path(os.environ.get("PI_USER_DATA_DIR", ".")) / "config" / "servers.json"
        )
        exe_path = _resolve_pretask_exe_path(
            options,
            region,
            raw_mode,
            config_path=resolved_config,
            discover_fn=discover_fn,
        )
        profile = DEFAULT_PROFILES[region]
        tick_fn = launcher_tick_factory(region, exe_path) if launcher_tick_factory else None
        manager = manager_factory()
        result = manager.launch_and_wait(
            str(exe_path),
            expected_title=GAME_WINDOW_TITLES,
            expected_class=profile.window_class,
            launcher_tick=tick_fn,
        )
    except OSError as exc:
        logger.error("LaunchGamePC 无法核对安装路径，系统错误码 %s。", exc.errno)
        return 2
    except (ValueError, ConfigError, LifecycleError) as exc:
        logger.error("LaunchGamePC 执行失败: %s", exc)
        return 2

    logger.info(
        "LaunchGamePC 完成 [%s]: hwnd=%d, launched_new=%s。",
        region.value,
        result.window.hwnd,
        result.launched_new_process,
    )
    return 0


def run_agent_server(
    socket_id: str,
    *,
    action_modules: Sequence[str] = ALL_ACTION_MODULES,
    toolkit_cls: Any | None = None,
    agent_server_cls: Any | None = None,
    import_fn: Callable[[str], Any] = importlib.import_module,
) -> int:
    """Start MaaFramework AgentServer for MXU integration."""
    logger = create_logger("maa_sp.main")
    cleaned_socket = socket_id.strip()
    if not cleaned_socket:
        logger.error("缺少有效的 AgentServer socket_id 参数。")
        return 2

    if toolkit_cls is None:
        from maa.toolkit import Toolkit as _Toolkit

        toolkit_cls = _Toolkit
    if agent_server_cls is None:
        from maa.agent.agent_server import AgentServer as _AgentServer

        agent_server_cls = _AgentServer

    user_data_dir = os.environ.get("PI_USER_DATA_DIR", "./")
    toolkit_cls.init_option(user_data_dir)
    loaded = load_action_modules(action_modules, require_all=True, import_fn=import_fn)
    logger.info("已加载自定义动作模块: %s", ", ".join(loaded))

    if not agent_server_cls.start_up(cleaned_socket):
        logger.error("AgentServer 启动失败 (socket_id=%s)。", cleaned_socket)
        return 2

    try:
        agent_server_cls.join()
    finally:
        agent_server_cls.shut_down()
    return 0


def main(argv: list[str] | None = None) -> int:
    logger = create_logger("maa_sp.main")
    args = build_parser().parse_args(argv)

    if args.check:
        try:
            loaded = load_action_modules(require_all=False)
        except Exception as exc:
            logger.error("MAA-SP Agent 自检失败，无法加载自定义动作模块: %s", exc)
            return 1
        logger.info("MAA-SP Agent 自检通过，已验证模块: %s。", ", ".join(loaded))
        return 0

    if args.pretask == "LaunchGamePC":
        return run_pretask_launch_game(args.target)

    if args.target:
        return run_agent_server(args.target)

    logger.error("用法错误：请传入 --check、--pretask LaunchGamePC [option_json] 或 <socket_id>。")
    return 2


if __name__ == "__main__":
    sys.exit(main())
