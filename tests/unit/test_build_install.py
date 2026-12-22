"""Unit tests for tools/build_install.py MXU bundle assembly and local OCR copying."""

from __future__ import annotations

import json
from pathlib import Path

from tools.build_install import OCR_REQUIRED_FILES, assemble_bundle, verify_bundle
from tools.build_install import main as build_install_main


def _create_bundle_repo(tmp_path: Path) -> Path:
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
    (tmp_path / "assets" / "resource" / "pipeline" / "sample.json").write_text(
        json.dumps({"SampleEntry": {"action": {"type": "DoNothing"}}}),
        encoding="utf-8",
    )
    (tmp_path / ".gitignore").write_text("AGENTS.md\nROADMAP.md\ndocs/\n", encoding="utf-8")
    return tmp_path


def _populate_ocr_dir(directory: Path, *, include_extra: bool = True) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for filename in OCR_REQUIRED_FILES:
        (directory / filename).write_bytes(f"mock-{filename}".encode())
    if include_extra:
        (directory / "README.md").write_text("do not copy", encoding="utf-8")
    return directory


def test_build_install_check_and_output_rewrite_project_root(tmp_path: Path) -> None:
    repo = _create_bundle_repo(tmp_path / "repo")
    (repo / "AGENTS.md").write_text("internal", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "ARCHITECTURE.md").write_text("internal", encoding="utf-8")

    assert build_install_main(["--check"], repo_root=repo) == 0

    out_dir = tmp_path / "install_out"
    assert build_install_main(["--output", str(out_dir)], repo_root=repo) == 0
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


def test_build_install_ocr_dir_copies_only_three_ppocr_files_and_keeps_assets_clean(
    tmp_path: Path,
) -> None:
    repo = _create_bundle_repo(tmp_path / "repo")
    ocr_src = _populate_ocr_dir(tmp_path / "external_ocr", include_extra=True)
    out_dir = tmp_path / "bundle_with_ocr"

    rc = build_install_main(
        ["--output", str(out_dir), "--ocr-dir", str(ocr_src)],
        repo_root=repo,
    )
    assert rc == 0
    assert verify_bundle(out_dir, expect_ocr=True) == []

    copied_ocr_dir = out_dir / "resource" / "model" / "ocr"
    assert sorted(p.name for p in copied_ocr_dir.iterdir()) == sorted(OCR_REQUIRED_FILES)
    assert not (copied_ocr_dir / "README.md").exists()
    assert not (repo / "assets" / "resource" / "model").exists()


def test_build_install_with_local_ocr_discovers_workspace_fallback(tmp_path: Path) -> None:
    repo = _create_bundle_repo(tmp_path / "repo")
    _populate_ocr_dir(repo / "MaaEnd" / "resource" / "model" / "ocr", include_extra=True)
    out_dir = tmp_path / "bundle_local_ocr"

    assert build_install_main(["--check", "--with-local-ocr"], repo_root=repo) == 0
    assert build_install_main(["--output", str(out_dir), "--with-local-ocr"], repo_root=repo) == 0
    assert verify_bundle(out_dir, expect_ocr=True) == []
    assert not (out_dir / "MaaEnd").exists()
    assert not (repo / "assets" / "resource" / "model").exists()


def test_build_install_fails_clearly_when_ocr_missing(tmp_path: Path) -> None:
    repo = _create_bundle_repo(tmp_path / "repo")
    incomplete_dir = tmp_path / "partial_ocr"
    incomplete_dir.mkdir()
    (incomplete_dir / "det.onnx").write_bytes(b"only-det")

    assert build_install_main(["--check", "--ocr-dir", str(incomplete_dir)], repo_root=repo) == 1
    assert build_install_main(["--check", "--with-local-ocr"], repo_root=repo) == 1

    out_dir = tmp_path / "no_ocr_out"
    assemble_bundle(repo, out_dir)
    assert any("det.onnx" in err for err in verify_bundle(out_dir, expect_ocr=True))
