"""Unit tests for multi-server profile management (CN / Global) and auto-discovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.lifecycle.server_profile import (
    DEFAULT_PROFILES,
    ServerConfigStore,
    ServerRegion,
    discover_server_executables,
    is_matching_game_executable,
    parse_server_region,
    resolve_launcher_exe_path,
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


def test_default_profiles_match_probed_cn_and_global_clients() -> None:
    cn = DEFAULT_PROFILES[ServerRegion.CN]
    global_profile = DEFAULT_PROFILES[ServerRegion.GLOBAL]

    assert cn.window_class == "UnrealWindow"
    assert global_profile.window_class == "UnrealWindow"
    assert cn.game_process_name == "SilverPalaceClient-Win64-Shipping.exe"
    assert global_profile.game_process_name == "SilverPalaceClient-Win64-Shipping.exe"
    assert cn.launcher_process_name == "SilverPalaceLauncherCN.exe"
    assert global_profile.launcher_process_name == "SilverPalaceLauncherGlobal.exe"


def test_discover_server_executables_cn_and_global(tmp_path: Path) -> None:
    cn_root = tmp_path / "SilverPalaceLauncherCN"
    (cn_root / "Silver Palace").mkdir(parents=True)
    cn_launcher = cn_root / "Launcher.exe"
    cn_direct = cn_root / "Silver Palace" / "SilverPalaceClient.exe"
    cn_launcher.write_bytes(b"MZ")
    cn_direct.write_bytes(b"MZ")

    global_root = tmp_path / "SilverPalaceLauncherGlobal"
    (global_root / "Silver Palace" / "SilverPalace" / "Binaries" / "Win64").mkdir(parents=True)
    global_launcher = global_root / "SilverPalaceLauncherGlobal.exe"
    global_shipping = (
        global_root
        / "Silver Palace"
        / "SilverPalace"
        / "Binaries"
        / "Win64"
        / "SilverPalaceClient-Win64-Shipping.exe"
    )
    global_launcher.write_bytes(b"MZ")
    global_shipping.write_bytes(b"MZ")

    cn_found = discover_server_executables(
        ServerRegion.CN,
        extra_roots=[tmp_path],
        include_default_roots=False,
    )
    assert cn_found == {"launcher": cn_launcher, "direct_exe": cn_direct}

    global_found = discover_server_executables(
        ServerRegion.GLOBAL,
        extra_roots=[tmp_path],
        include_default_roots=False,
    )
    assert global_found == {"launcher": global_launcher, "direct_exe": global_shipping}


def test_discover_server_executables_accepts_direct_server_dir_and_empty(tmp_path: Path) -> None:
    empty = discover_server_executables(
        ServerRegion.CN,
        extra_roots=[tmp_path],
        include_default_roots=False,
    )
    assert empty == {}

    direct_dir = tmp_path / "custom_install"
    direct_dir.mkdir()
    launcher = direct_dir / "Launcher.exe"
    launcher.write_bytes(b"MZ")
    found = discover_server_executables(
        ServerRegion.CN,
        extra_roots=[direct_dir],
        include_default_roots=False,
    )
    assert found == {"launcher": launcher}


def test_launcher_redirect_is_limited_to_selected_installation(tmp_path: Path) -> None:
    root = tmp_path / "SilverPalaceLauncherCN"
    client = root / "Silver Palace" / "SilverPalaceClient.exe"
    client.parent.mkdir(parents=True)
    other = root / "SilverPalaceLauncherGlobal.exe"
    other.touch()
    (tmp_path / "Launcher.exe").touch()
    with pytest.raises(ValueError, match="启动器"):
        resolve_launcher_exe_path(client, ServerRegion.CN)
    launcher = root / "Launcher.exe"
    launcher.touch()
    assert resolve_launcher_exe_path(client, ServerRegion.CN) == launcher
    with pytest.raises(ValueError, match="服务器"):
        resolve_launcher_exe_path(launcher, ServerRegion.GLOBAL)
    with pytest.raises(ValueError, match="服务器"):
        resolve_launcher_exe_path(other, ServerRegion.CN)


def test_nonstandard_client_never_falls_back_to_unrelated_launcher(tmp_path: Path) -> None:
    (tmp_path / "Launcher.exe").touch()
    with pytest.raises(ValueError, match="非标准"):
        resolve_launcher_exe_path(tmp_path / "SilverPalaceClient.exe", ServerRegion.CN)


def test_launcher_redirect_from_shipping_path(tmp_path: Path) -> None:
    launcher = tmp_path / "SilverPalaceLauncherGlobal.exe"
    launcher.touch()
    shipping = (
        tmp_path / "Silver Palace/SilverPalace/Binaries/Win64/SilverPalaceClient-Win64-Shipping.exe"
    )
    assert resolve_launcher_exe_path(shipping, ServerRegion.GLOBAL) == launcher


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


def test_global_separate_game_directory_resolution_and_window_match(tmp_path: Path) -> None:
    launcher_dir = tmp_path / "SilverPalaceLauncherGlobal"
    launcher_dir.mkdir(parents=True)
    launcher = launcher_dir / "Launcher.exe"
    launcher.write_bytes(b"MZ")

    separate_game = (
        tmp_path
        / "SilverPalaceGamesGlobal"
        / "Silver Palace"
        / "SilverPalace"
        / "Binaries"
        / "Win64"
        / "SilverPalaceClient-Win64-Shipping.exe"
    )
    separate_game.parent.mkdir(parents=True)
    separate_game.write_bytes(b"MZ")

    # Resolving a Global separate game path discovers the sibling Global launcher
    resolved = resolve_launcher_exe_path(
        separate_game, ServerRegion.GLOBAL, include_default_roots=False
    )
    assert resolved == launcher

    # Selecting CN with a SilverPalaceGamesGlobal path is strictly rejected
    with pytest.raises(ValueError, match="服务器"):
        resolve_launcher_exe_path(separate_game, ServerRegion.CN, include_default_roots=False)

    # Global launcher accepts game window running from SilverPalaceGamesGlobal
    assert is_matching_game_executable(separate_game, launcher) is True

    # Global launcher NEVER accepts a CN game window
    cn_game = (
        tmp_path
        / "SilverPalaceLauncherCN"
        / "Silver Palace"
        / "SilverPalace"
        / "Binaries"
        / "Win64"
        / "SilverPalaceClient-Win64-Shipping.exe"
    )
    assert is_matching_game_executable(cn_game, launcher) is False
