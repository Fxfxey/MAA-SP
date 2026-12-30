"""Unit tests for static asset, pipeline graph, and governance validator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tools.validate_assets import validate_repo


def _create_minimal_repo(
    tmp_path: Path,
    *,
    pipeline_nodes: dict[str, Any] | None = None,
    task_payload: dict[str, Any] | None = None,
) -> Path:
    (tmp_path / "assets" / "locales" / "interface").mkdir(parents=True)
    (tmp_path / "assets" / "tasks" / "pretasks").mkdir(parents=True)
    (tmp_path / "assets" / "resource" / "pipeline").mkdir(parents=True)
    (tmp_path / "agent").mkdir(parents=True)

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "maa-sp"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (tmp_path / "agent" / "main.py").write_text("def main(): return 0\n", encoding="utf-8")
    (tmp_path / "assets" / "interface.json").write_text(
        json.dumps(
            {
                "interface_version": 2,
                "version": "0.1.0",
                "languages": {"zh_cn": "locales/interface/zh_cn.json"},
                "agent": [
                    {
                        "child_exec": "uv",
                        "child_args": ["run", "--project", "..", "python", "-m", "agent.main"],
                    }
                ],
                "import": ["tasks/pretasks/LaunchGamePC.json", "tasks/Sample.json"],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "assets" / "tasks" / "pretasks" / "LaunchGamePC.json").write_text(
        json.dumps(
            {
                "pretask": {
                    "exec": "uv",
                    "args": [
                        "run",
                        "--project",
                        "..",
                        "python",
                        "-m",
                        "agent.main",
                        "--pretask",
                        "LaunchGamePC",
                    ],
                    "name": "LaunchGamePC",
                }
            }
        ),
        encoding="utf-8",
    )
    default_task = {"task": [{"name": "Sample", "entry": "SampleEntry"}]}
    (tmp_path / "assets" / "tasks" / "Sample.json").write_text(
        json.dumps(task_payload if task_payload is not None else default_task),
        encoding="utf-8",
    )
    (tmp_path / "assets" / "locales" / "interface" / "zh_cn.json").write_text(
        "{}", encoding="utf-8"
    )
    (tmp_path / "assets" / "resource" / "default_pipeline.json").write_text("{}", encoding="utf-8")
    nodes = (
        pipeline_nodes
        if pipeline_nodes is not None
        else {"SampleEntry": {"action": {"type": "DoNothing"}}}
    )
    (tmp_path / "assets" / "resource" / "pipeline" / "sample.json").write_text(
        json.dumps(nodes),
        encoding="utf-8",
    )
    (tmp_path / ".gitignore").write_text("AGENTS.md\nROADMAP.md\ndocs/\n", encoding="utf-8")
    return tmp_path


def test_current_repo_passes_validation() -> None:
    assert validate_repo() == []


def test_front_controller_uses_native_foreground_capture() -> None:
    root = Path(__file__).resolve().parents[2]
    interface = json.loads((root / "assets/interface.json").read_text(encoding="utf-8"))
    controller = next(item for item in interface["controller"] if item["name"] == "Win32-Front")
    assert controller["type"] == "Win32"
    assert controller["win32"]["screencap"] == "ScreenDC"
    assert controller["win32"]["mouse"] == controller["win32"]["keyboard"] == "Seize"


def _repo_with_preset(root: Path, entries: list[dict[str, Any]]) -> Path:
    repo = _create_minimal_repo(
        root,
        task_payload={
            "task": [{"name": "Sample", "entry": "SampleEntry", "option": ["Assist", "Mode"]}],
            "option": {
                "Assist": {"type": "switch", "cases": [{"name": "No"}, {"name": "Yes"}]},
                "Mode": {"type": "select", "cases": [{"name": "Quick", "option": ["Count"]}]},
                "Count": {"type": "input"},
                "OtherTaskOnly": {"type": "input"},
            },
        },
    )
    tasks = repo / "assets/tasks"
    (tasks / "Preset.json").write_text(
        json.dumps({"preset": [{"name": "Rewards", "task": entries}]}), encoding="utf-8"
    )
    (tasks / "NotImported.json").write_text(
        json.dumps({"task": [{"name": "Hidden", "entry": "SampleEntry"}]}), encoding="utf-8"
    )
    iface_path = repo / "assets/interface.json"
    iface = json.loads(iface_path.read_text(encoding="utf-8"))
    iface["import"].insert(0, "tasks/Preset.json")
    iface_path.write_text(json.dumps(iface), encoding="utf-8")
    return repo


def test_preset_can_use_later_imports_and_nested_options(tmp_path: Path) -> None:
    options = {"Assist": "No", "Mode": "Quick", "Count": {"Count": "2"}}
    repo = _repo_with_preset(tmp_path, [{"name": "Sample", "option": options}])
    assert validate_repo(repo) == []


def test_invalid_preset_container_is_rejected(tmp_path: Path) -> None:
    repo = _create_minimal_repo(tmp_path, task_payload={"preset": {"task": []}})
    assert any("preset" in err for err in validate_repo(repo))


@pytest.mark.parametrize(
    ("entries", "reason"),
    [
        ([{"name": "Hidden"}], "Hidden"),
        ([{"name": "Sample", "enabled": 1}], "enabled"),
        ([{"name": "Sample", "enabled": "false"}], "enabled"),
        ([{"name": "Sample"}, {"name": "Sample", "enabled": False}], "重复"),
        ([{"name": "Sample", "option": {"Missing": "No"}}], "Missing"),
        ([{"name": "Sample", "option": {"OtherTaskOnly": {}}}], "OtherTaskOnly"),
        ([{"name": "Sample", "option": {"Mode": "Yes"}}], "Mode"),
        ([{"name": "Sample", "option": {"Assist": False}}], "Assist"),
        ([{"name": "Sample", "option": {"Assist": ["No"]}}], "Assist"),
    ],
)
def test_validator_rejects_invalid_preset_entries(
    tmp_path: Path, entries: list[dict[str, Any]], reason: str
) -> None:
    errors = validate_repo(_repo_with_preset(tmp_path, entries))
    assert any("Rewards" in e and reason in e for e in errors), errors


def test_validator_catches_telemetry_and_version_mismatch(tmp_path: Path) -> None:
    (tmp_path / "assets" / "locales" / "interface").mkdir(parents=True)
    (tmp_path / "assets" / "resource").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "maa-sp"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (tmp_path / "assets" / "interface.json").write_text(
        json.dumps(
            {
                "interface_version": 2,
                "version": "0.2.0",
                "telemetry": {"sentry": {"dsn": "https://example.invalid"}},
                "languages": {"zh_cn": "locales/interface/zh_cn.json"},
                "import": [],
            }
        ),
        encoding="utf-8",
    )
    locale_file = tmp_path / "assets" / "locales" / "interface" / "zh_cn.json"
    locale_file.write_text("{}", encoding="utf-8")
    (tmp_path / "assets" / "resource" / "default_pipeline.json").write_text("{}", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("AGENTS.md\nROADMAP.md\ndocs/\n", encoding="utf-8")

    errors = validate_repo(tmp_path)
    assert any("telemetry" in e for e in errors)
    assert any("版本号不一致" in e for e in errors)


def test_validator_catches_missing_i18n_corrupt_json_and_underscore_image_dir(
    tmp_path: Path,
) -> None:
    (tmp_path / "assets" / "locales" / "interface").mkdir(parents=True)
    (tmp_path / "assets" / "resource" / "image" / "_bad_dir").mkdir(parents=True)
    (tmp_path / "assets" / "resource" / "pipeline").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "maa-sp"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (tmp_path / "assets" / "interface.json").write_text(
        json.dumps(
            {
                "interface_version": 2,
                "version": "0.1.0",
                "languages": {"zh_cn": "locales/interface/zh_cn.json"},
                "group": [{"name": "g", "label": "$missing.label"}],
                "import": [],
            }
        ),
        encoding="utf-8",
    )
    locale_file = tmp_path / "assets" / "locales" / "interface" / "zh_cn.json"
    locale_file.write_text("{}", encoding="utf-8")
    (tmp_path / "assets" / "resource" / "default_pipeline.json").write_text("{}", encoding="utf-8")
    (tmp_path / "assets" / "resource" / "pipeline" / "broken.json").write_text(
        "{invalid", encoding="utf-8"
    )
    (tmp_path / ".gitignore").write_text("AGENTS.md\nROADMAP.md\ndocs/\n", encoding="utf-8")

    errors = validate_repo(tmp_path)
    assert any("missing.label" in e for e in errors)
    assert any("JSON 解析失败" in e for e in errors)
    assert any("_bad_dir" in e for e in errors)


def test_validator_checks_task_entries_exist_in_pipeline(tmp_path: Path) -> None:
    repo = _create_minimal_repo(tmp_path / "ok")
    assert validate_repo(repo) == []

    bad_repo = _create_minimal_repo(tmp_path / "missing", pipeline_nodes={})
    errors = validate_repo(bad_repo)
    assert any("SampleEntry" in e for e in errors)


def test_validator_catches_dangling_next_and_on_error(tmp_path: Path) -> None:
    nodes = {
        "SampleEntry": {
            "action": {"type": "Click"},
            "next": [
                "MissingPlainNode",
                "[JumpBack]MissingJumpBackNode",
                {"name": "MissingDictNode", "jump_back": True},
                "[Anchor]MissingAnchorName",
            ],
            "on_error": ["MissingErrorNode"],
        }
    }
    repo = _create_minimal_repo(tmp_path / "dangling_next", pipeline_nodes=nodes)
    errors = validate_repo(repo)
    assert any("MissingPlainNode" in e for e in errors)
    assert any("MissingJumpBackNode" in e for e in errors)
    assert any("MissingDictNode" in e for e in errors)
    assert any("MissingAnchorName" in e for e in errors)
    assert any("MissingErrorNode" in e for e in errors)


def test_validator_accepts_valid_jumpback_and_anchor_targets(tmp_path: Path) -> None:
    nodes = {
        "SampleEntry": {
            "anchor": "SavedAnchor",
            "action": {"type": "Click"},
            "next": [
                "[JumpBack]HelperNode",
                "[Anchor]SavedAnchor",
                {"name": "HelperNode", "jump_back": True},
            ],
            "on_error": ["HelperNode"],
            "pre_wait_freezes": {"time": 300, "target": [0, 0, 1280, 720]},
        },
        "HelperNode": {"action": {"type": "DoNothing"}},
    }
    repo = _create_minimal_repo(tmp_path / "valid_graph", pipeline_nodes=nodes)
    assert validate_repo(repo) == []


def test_validator_catches_dangling_pipeline_override(tmp_path: Path) -> None:
    task_payload = {
        "task": [{"name": "Sample", "entry": "SampleEntry"}],
        "option": {
            "Toggle": {
                "type": "switch",
                "cases": [
                    {
                        "name": "No",
                        "pipeline_override": {"NonExistentOverrideNode": {"next": []}},
                    }
                ],
                "default_case": "No",
            }
        },
    }
    repo = _create_minimal_repo(tmp_path / "bad_override", task_payload=task_payload)
    errors = validate_repo(repo)
    assert any("NonExistentOverrideNode" in e for e in errors)


def test_validator_enforces_do_nothing_and_pre_wait_freezes_rules(tmp_path: Path) -> None:
    nodes = {
        "SampleEntry": {
            "action": {"type": "DoNothing"},
            "post_wait_freezes": 500,
        },
        "StringDoNothing": {
            "action": "DoNothing",
            "post_wait_freezes": {"time": 300},
        },
        "MissingPreTarget": {
            "action": {"type": "Click"},
            "pre_wait_freezes": {"time": 400},
        },
    }
    repo = _create_minimal_repo(tmp_path / "bad_wait_freezes", pipeline_nodes=nodes)
    errors = validate_repo(repo)
    assert any("SampleEntry" in e and "post_wait_freezes" in e for e in errors)
    assert any("StringDoNothing" in e and "post_wait_freezes" in e for e in errors)
    assert any("MissingPreTarget" in e and "target" in e for e in errors)


def test_validator_checks_resource_paths_contain_pipeline_json(tmp_path: Path) -> None:
    repo = _create_minimal_repo(tmp_path / "res_check")
    iface_path = repo / "assets" / "interface.json"
    iface = json.loads(iface_path.read_text(encoding="utf-8"))
    iface["resource"] = [
        {"name": "CN", "path": ["./resource"]},
        {"name": "Global", "path": ["./resource", "./resource_global"]},
    ]
    iface_path.write_text(json.dumps(iface), encoding="utf-8")

    # Missing ./resource_global directory
    errors = validate_repo(repo)
    assert any("resource_global" in e and "不存在" in e for e in errors)

    # Empty ./resource_global directory (no pipeline/*.json)
    (repo / "assets" / "resource_global").mkdir()
    errors = validate_repo(repo)
    assert any("resource_global" in e and "pipeline/*.json" in e for e in errors)

    # Valid overlay with empty JSON object
    overlay = repo / "assets" / "resource_global" / "pipeline" / "global_overrides.json"
    overlay.parent.mkdir(parents=True)
    overlay.write_text("{}\n", encoding="utf-8")
    assert validate_repo(repo) == []
