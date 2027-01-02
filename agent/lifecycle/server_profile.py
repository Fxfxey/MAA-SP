"""Multi-server profile management (CN / Global) with atomic persistence and auto-discovery."""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from agent.core.config import load_json_config, save_json_config_atomic
from agent.core.logging_utils import create_logger
from agent.lifecycle.window_filter import GAME_WINDOW_TITLE, validate_executable_path

ROOT_LAUNCHER_EXE = "Launcher.exe"
DIRECT_CLIENT_EXE_NAMES: frozenset[str] = frozenset(
    {
        "silverpalaceclient.exe",
        "silverpalaceclient-win64-shipping.exe",
    }
)
DIRECT_BOOTSTRAP_REL = Path("Silver Palace") / "SilverPalaceClient.exe"
DIRECT_SHIPPING_REL = (
    Path("Silver Palace")
    / "SilverPalace"
    / "Binaries"
    / "Win64"
    / "SilverPalaceClient-Win64-Shipping.exe"
)
DIRECT_SHIPPING_SHORT_REL = (
    Path("SilverPalace") / "Binaries" / "Win64" / "SilverPalaceClient-Win64-Shipping.exe"
)
GLOBAL_SEPARATE_GAME_DIRS: tuple[str, ...] = (
    "SilverPalaceGamesGlobal",
    "Silver Palace Epic",
    "SilverPalaceLauncherEpic",
)


class ServerRegion(StrEnum):
    """Supported Silver Palace server regions."""

    CN = "CN"
    GLOBAL = "Global"


SERVER_FOLDER_NAMES: dict[ServerRegion, str] = {
    ServerRegion.CN: "SilverPalaceLauncherCN",
    ServerRegion.GLOBAL: "SilverPalaceLauncherGlobal",
}


def is_global_install_path(path: Path) -> bool:
    """Return True if path belongs to a Global or Epic launcher/separate game directory."""
    parts = {part.casefold() for part in path.parts}
    markers = {
        SERVER_FOLDER_NAMES[ServerRegion.GLOBAL].casefold(),
        f"{SERVER_FOLDER_NAMES[ServerRegion.GLOBAL]}.exe".casefold(),
        *(d.casefold() for d in GLOBAL_SEPARATE_GAME_DIRS),
    }
    return bool(parts & markers)


def is_cn_install_path(path: Path) -> bool:
    """Return True if path belongs to a CN launcher/client installation directory."""
    parts = {part.casefold() for part in path.parts}
    cn_name = SERVER_FOLDER_NAMES[ServerRegion.CN].casefold()
    return cn_name in parts or f"{cn_name}.exe" in parts


def _has_client_suffix(path: Path) -> bool:
    """Return True if path ends with one of the known Silver Palace client relative layouts."""
    if path.name.casefold() not in DIRECT_CLIENT_EXE_NAMES:
        return False
    for layout in (DIRECT_BOOTSTRAP_REL, DIRECT_SHIPPING_REL, DIRECT_SHIPPING_SHORT_REL):
        if len(path.parts) >= len(layout.parts):
            suffix = tuple(p.casefold() for p in path.parts[-len(layout.parts) :])
            if suffix == tuple(p.casefold() for p in layout.parts):
                return True
    return False


def is_matching_game_executable(window_exe: Path, launcher_exe: Path) -> bool:
    """Return True if window_exe belongs to the same server installation as launcher_exe.

    Supports both standard co-located installs and Global installs where the game client
    lives in a separate directory (e.g. ``SilverPalaceGamesGlobal`` or ``Silver Palace Epic``)
    outside ``SilverPalaceLauncherGlobal``. Never cross-matches CN and Global.
    """
    resolved_win = window_exe.resolve()
    resolved_launcher = launcher_exe.resolve()
    same_root_targets = {
        (resolved_launcher.parent / layout).resolve()
        for layout in (DIRECT_BOOTSTRAP_REL, DIRECT_SHIPPING_REL, DIRECT_SHIPPING_SHORT_REL)
    }
    if resolved_win in same_root_targets:
        return True
    if is_global_install_path(resolved_launcher):
        if is_cn_install_path(resolved_win):
            return False
        return is_global_install_path(resolved_win) and _has_client_suffix(resolved_win)
    return False


@dataclass(frozen=True, slots=True)
class ServerProfile:
    """Client metadata and executable configuration for one server region."""

    region: ServerRegion
    display_name: str
    exe_path: str = ""
    window_title: str = GAME_WINDOW_TITLE
    window_class: str | None = "UnrealWindow"
    game_process_name: str = "SilverPalaceClient-Win64-Shipping.exe"
    launcher_process_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "display_name": self.display_name,
            "exe_path": self.exe_path,
            "window_title": self.window_title,
            "window_class": self.window_class,
            "game_process_name": self.game_process_name,
            "launcher_process_name": self.launcher_process_name,
        }


DEFAULT_PROFILES: dict[ServerRegion, ServerProfile] = {
    ServerRegion.CN: ServerProfile(
        region=ServerRegion.CN,
        display_name="国服",
        launcher_process_name="SilverPalaceLauncherCN.exe",
    ),
    ServerRegion.GLOBAL: ServerProfile(
        region=ServerRegion.GLOBAL,
        display_name="国际服",
        launcher_process_name="SilverPalaceLauncherGlobal.exe",
    ),
}


def parse_server_region(raw: str) -> ServerRegion:
    """Parse a server identifier (case-insensitive) into ServerRegion."""
    normalized = raw.strip().lower()
    if normalized in ("cn", "china", "国服"):
        return ServerRegion.CN
    if normalized in ("global", "intl", "overseas", "国际服"):
        return ServerRegion.GLOBAL
    raise ValueError(f"不支持的服务器标识: {raw!r}（仅支持 CN / Global）")


def _list_logical_drive_roots() -> list[Path]:
    """Return mounted Windows drive roots (C:\\ .. Z:\\) without probing offline drives."""
    if sys.platform != "win32":
        return []
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    bitmask = int(kernel32.GetLogicalDrives())
    roots: list[Path] = []
    for index in range(2, 26):
        if bitmask & (1 << index):
            letter = chr(ord("A") + index)
            roots.append(Path(f"{letter}:\\"))
    return roots


def _default_search_roots() -> list[Path]:
    """Collect standard, non-personal Windows install root candidates."""
    roots: list[Path] = []
    for env_key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        val = os.environ.get(env_key, "").strip()
        if val:
            roots.append(Path(val))
    for drive_root in _list_logical_drive_roots():
        roots.append(drive_root)
        roots.append(drive_root / "Games")
        roots.append(drive_root / "Game")
    return roots


def _probe_install_dir(install_dir: Path, profile: ServerProfile) -> dict[str, Path]:
    """Inspect one server installation directory for launcher and direct executables."""
    if not install_dir.is_dir():
        return {}

    found: dict[str, Path] = {}
    launcher_candidates = [install_dir / ROOT_LAUNCHER_EXE]
    if profile.launcher_process_name:
        launcher_candidates.append(install_dir / profile.launcher_process_name)
    for candidate in launcher_candidates:
        if candidate.is_file():
            found["launcher"] = candidate
            break

    for rel_path in (DIRECT_BOOTSTRAP_REL, DIRECT_SHIPPING_REL, DIRECT_SHIPPING_SHORT_REL):
        candidate = install_dir / rel_path
        if candidate.is_file():
            found["direct_exe"] = candidate
            break

    return found


def discover_server_executables(
    region: ServerRegion,
    extra_roots: Sequence[Path] = (),
    *,
    include_default_roots: bool = True,
) -> dict[str, Path]:
    """Discover launcher and/or direct_exe paths for CN or Global across candidate roots.

    Inspects ``extra_roots`` first before falling back to standard Windows install roots.
    Returns a dictionary containing ``"launcher"`` and/or ``"direct_exe"`` when found.
    """
    folder_names = (
        (SERVER_FOLDER_NAMES[region], "SilverPalaceLauncherEpic")
        if region is ServerRegion.GLOBAL
        else (SERVER_FOLDER_NAMES[region],)
    )
    profile = DEFAULT_PROFILES[region]

    candidate_dirs: list[Path] = []
    for raw_root in extra_roots:
        root = Path(raw_root)
        for folder_name in folder_names:
            candidate_dirs.append(root / folder_name)
        candidate_dirs.append(root)

    if include_default_roots:
        for root in _default_search_roots():
            for folder_name in folder_names:
                candidate_dirs.append(root / folder_name)

    seen: set[Path] = set()
    for install_dir in candidate_dirs:
        if install_dir in seen:
            continue
        seen.add(install_dir)
        matched = _probe_install_dir(install_dir, profile)
        if matched:
            return matched
    return {}


def resolve_launcher_exe_path(
    exe_path: Path,
    region: ServerRegion,
    *,
    extra_roots: Sequence[Path] = (),
    include_default_roots: bool = True,
) -> Path:
    """Resolve a legacy/separate client path within its known installation layout."""
    if region is ServerRegion.CN and is_global_install_path(exe_path):
        raise ValueError("程序路径与所选服务器不一致，请检查启动器配置")
    if region is ServerRegion.GLOBAL and is_cn_install_path(exe_path):
        raise ValueError("程序路径与所选服务器不一致，请检查启动器配置")
    if exe_path.name.lower() not in DIRECT_CLIENT_EXE_NAMES:
        return exe_path

    for layout in (DIRECT_BOOTSTRAP_REL, DIRECT_SHIPPING_REL, DIRECT_SHIPPING_SHORT_REL):
        suffix = exe_path.parts[-len(layout.parts) :]
        if tuple(p.casefold() for p in suffix) == tuple(p.casefold() for p in layout.parts):
            root = exe_path.parents[len(layout.parts) - 1]
            break
    else:
        raise ValueError("无法从非标准客户端目录确定启动器，请手动配置官方启动器")
    launcher = _probe_install_dir(root, DEFAULT_PROFILES[region]).get("launcher")
    if launcher is None and region is ServerRegion.GLOBAL and is_global_install_path(exe_path):
        # Global clients may live in a separate directory (e.g. SilverPalaceGamesGlobal)
        # while the official launcher is installed in a sibling or standard Global folder.
        search_roots = [root.parent, *extra_roots]
        launcher = discover_server_executables(
            ServerRegion.GLOBAL,
            extra_roots=search_roots,
            include_default_roots=include_default_roots,
        ).get("launcher")
    if launcher is None:
        raise ValueError("未在客户端安装目录找到对应服务器的启动器，请手动配置官方启动器")
    create_logger("maa_sp.server_profile").info("已将旧版客户端路径切换为对应服的官方启动器。")
    return launcher


def _default_config_dict() -> dict[str, Any]:
    return {
        "active_server": ServerRegion.CN.value,
        "servers": {
            region.value: profile.to_dict() for region, profile in DEFAULT_PROFILES.items()
        },
    }


class ServerConfigStore:
    """Atomic store for managing CN and Global server profiles."""

    def __init__(self, config_path: Path) -> None:
        self._path = config_path

    def load_all(self) -> tuple[ServerRegion, dict[ServerRegion, ServerProfile]]:
        """Load active server and all server profiles, applying safe defaults."""
        raw = load_json_config(self._path, defaults=_default_config_dict())
        active = parse_server_region(str(raw.get("active_server", ServerRegion.CN.value)))
        servers_raw = raw.get("servers", {})
        if not isinstance(servers_raw, dict):
            raise ValueError("服务器配置节点 'servers' 必须为对象")

        profiles: dict[ServerRegion, ServerProfile] = {}
        for region, default_profile in DEFAULT_PROFILES.items():
            entry = servers_raw.get(region.value, {})
            if not isinstance(entry, dict):
                entry = {}
            profiles[region] = ServerProfile(
                region=region,
                display_name=str(entry.get("display_name", default_profile.display_name)),
                exe_path=str(entry.get("exe_path", default_profile.exe_path)),
                window_title=str(entry.get("window_title", default_profile.window_title)),
                window_class=entry.get("window_class", default_profile.window_class),
                game_process_name=str(
                    entry.get("game_process_name", default_profile.game_process_name)
                ),
                launcher_process_name=entry.get(
                    "launcher_process_name", default_profile.launcher_process_name
                ),
            )
        return active, profiles

    def get_active_profile(self) -> ServerProfile:
        active, profiles = self.load_all()
        return profiles[active]

    def switch_server(self, target: ServerRegion | str) -> ServerProfile:
        """Switch active server region and persist atomically."""
        region = target if isinstance(target, ServerRegion) else parse_server_region(target)
        _, profiles = self.load_all()
        self._save(region, profiles)
        return profiles[region]

    def update_exe_path(self, target: ServerRegion | str, raw_exe_path: str) -> ServerProfile:
        """Validate and save the launcher/game .exe path for a specific server."""
        region = target if isinstance(target, ServerRegion) else parse_server_region(target)
        validated = str(validate_executable_path(raw_exe_path))
        active, profiles = self.load_all()
        current = profiles[region]
        updated = ServerProfile(
            region=current.region,
            display_name=current.display_name,
            exe_path=validated,
            window_title=current.window_title,
            window_class=current.window_class,
            game_process_name=current.game_process_name,
            launcher_process_name=current.launcher_process_name,
        )
        profiles[region] = updated
        self._save(active, profiles)
        return updated

    def _save(
        self,
        active: ServerRegion,
        profiles: dict[ServerRegion, ServerProfile],
    ) -> None:
        payload = {
            "active_server": active.value,
            "servers": {region.value: profile.to_dict() for region, profile in profiles.items()},
        }
        save_json_config_atomic(self._path, payload)
