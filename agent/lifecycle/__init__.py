"""Game lifecycle management (launch, window matching, server profiles, close)."""

from agent.lifecycle.process_manager import (
    CloseResult,
    GameLifecycleManager,
    LaunchResult,
    LifecycleError,
    ProcessBackend,
    Win32ProcessBackend,
)
from agent.lifecycle.server_profile import (
    DEFAULT_PROFILES,
    SERVER_FOLDER_NAMES,
    ServerConfigStore,
    ServerProfile,
    ServerRegion,
    discover_server_executables,
    parse_server_region,
)
from agent.lifecycle.window_filter import (
    EXCLUDED_WINDOW_CLASSES,
    GAME_WINDOW_TITLE,
    GAME_WINDOW_TITLES,
    WindowCandidate,
    select_game_window,
    validate_executable_path,
)

__all__ = [
    "CloseResult",
    "DEFAULT_PROFILES",
    "EXCLUDED_WINDOW_CLASSES",
    "GAME_WINDOW_TITLE",
    "GAME_WINDOW_TITLES",
    "GameLifecycleManager",
    "LaunchResult",
    "LifecycleError",
    "ProcessBackend",
    "SERVER_FOLDER_NAMES",
    "ServerConfigStore",
    "ServerProfile",
    "ServerRegion",
    "Win32ProcessBackend",
    "WindowCandidate",
    "discover_server_executables",
    "parse_server_region",
    "select_game_window",
    "validate_executable_path",
]
