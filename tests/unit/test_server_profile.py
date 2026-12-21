"""Unit tests for multi-server profile management (CN / Global)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.lifecycle.server_profile import (
    ServerConfigStore,
    ServerRegion,
    parse_server_region,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("CN", ServerRegion.CN),
        ("cn", ServerRegion.CN),
        ("国服", ServerRegion.CN),
        ("Global", ServerRegion.GLOBAL),
        ("global", ServerRegion.GLOBAL),
        ("国际服", ServerRegion.GLOBAL),
    ],
)
def test_parse_server_region_valid(raw: str, expected: ServerRegion) -> None:
    assert parse_server_region(raw) == expected


def test_parse_server_region_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="不支持的服务器标识"):
        parse_server_region("JP")


def test_server_config_store_switch_and_independent_paths(tmp_path: Path) -> None:
    store = ServerConfigStore(tmp_path / "servers.json")

    # Default active server is CN
    assert store.get_active_profile().region == ServerRegion.CN

    store.update_exe_path(ServerRegion.CN, r"D:\Games\SilverPalace_CN\launcher.exe")
    store.update_exe_path(ServerRegion.GLOBAL, r"D:\Games\SilverPalace_Global\launcher.exe")

    global_profile = store.switch_server("Global")
    assert global_profile.region == ServerRegion.GLOBAL
    assert global_profile.exe_path == r"D:\Games\SilverPalace_Global\launcher.exe"

    # CN path remains intact after switching to Global
    active, profiles = store.load_all()
    assert active == ServerRegion.GLOBAL
    assert profiles[ServerRegion.CN].exe_path == r"D:\Games\SilverPalace_CN\launcher.exe"
    assert profiles[ServerRegion.GLOBAL].exe_path == r"D:\Games\SilverPalace_Global\launcher.exe"


def test_server_config_store_rejects_non_exe_path(tmp_path: Path) -> None:
    store = ServerConfigStore(tmp_path / "servers.json")
    with pytest.raises(ValueError, match=r"\.exe"):
        store.update_exe_path(ServerRegion.GLOBAL, r"D:\Games\SilverPalace_Global\readme.txt")
