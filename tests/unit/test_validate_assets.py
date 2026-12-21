"""Unit tests for static asset validator and MXU install bundle builder."""

from __future__ import annotations

import json
from pathlib import Path

from tools.build_install import assemble_bundle, verify_bundle
from tools.build_install import main as build_install_main
from tools.validate_assets import validate_repo


def _create_minimal_repo(tmp_path: Path, *, include_entry_node: bool = True) -> Path:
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
    (tmp_path / "assets" / "tasks" / "Sample.json").write_text(
        json.dumps({"task": [{"name": "Sample", "entry": "SampleEntry"}]}),
        encoding="utf-8",
    )
    (tmp_path / "assets" / "locales" / "interface" / "zh_cn.json").write_text(
        "{}", encoding="utf-8"
    )
    (tmp_path / "assets" / "resource" / "default_pipeline.json").write_text("{}", encoding="utf-8")
    pipeline_nodes = (
        {"SampleEntry": {"action": {"type": "DoNothing"}}} if include_entry_node else {}
    )
    (tmp_path / "assets" / "resource" / "pipeline" / "sample.json").write_text(
        json.dumps(pipeline_nodes),
        encoding="utf-8",
    )
    (tmp_path / ".gitignore").write_text("AGENTS.md\nROADMAP.md\ndocs/\n", encoding="utf-8")
    return tmp_path


def test_current_repo_passes_validation() -> None:
    assert validate_repo() == []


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
    repo = _create_minimal_repo(tmp_path / "ok", include_entry_node=True)
    assert validate_repo(repo) == []

    bad_repo = _create_minimal_repo(tmp_path / "missing", include_entry_node=False)
    errors = validate_repo(bad_repo)
    assert any("SampleEntry" in e for e in errors)


def test_build_install_rewrites_project_root_and_excludes_internal_docs(tmp_path: Path) -> None:
    repo = _create_minimal_repo(tmp_path / "repo", include_entry_node=True)
    (repo / "AGENTS.md").write_text("internal", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "ARCHITECTURE.md").write_text("internal", encoding="utf-8")

    out_dir = tmp_path / "install_out"
    assemble_bundle(repo, out_dir)
    assert verify_bundle(out_dir) == []
    assert not (out_dir / "AGENTS.md").exists()
    assert not (out_dir / "docs").exists()

    iface = json.loads((out_dir / "interface.json").read_text(encoding="utf-8"))
    assert iface["agent"][0]["child_args"] == [
        "run",
        "--project",
        ".",
        "python",
        "-m",
        "agent.main",
    ]

    pretask = json.loads(
        (out_dir / "tasks" / "pretasks" / "LaunchGamePC.json").read_text(encoding="utf-8")
    )
    assert pretask["pretask"]["args"] == [
        "run",
        "--project",
        ".",
        "python",
        "-m",
        "agent.main",
        "--pretask",
        "LaunchGamePC",
    ]
    assert build_install_main(["--check"], repo_root=repo) == 0
