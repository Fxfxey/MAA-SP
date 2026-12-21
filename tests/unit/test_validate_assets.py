"""Unit tests for static asset and governance validator."""

from __future__ import annotations

import json
from pathlib import Path

from tools.validate_assets import validate_repo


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
