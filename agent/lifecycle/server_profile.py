"""Multi-server profile management (CN / Global) with atomic persistence."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from agent.core.config import load_json_config, save_json_config_atomic
from agent.lifecycle.window_filter import GAME_WINDOW_TITLE, validate_executable_path


class ServerRegion(StrEnum):
    """Supported Silver Palace server regions."""

    CN = "CN"
    GLOBAL = "Global"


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
    ServerRegion.CN: ServerProfile(region=ServerRegion.CN, display_name="国服"),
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
