"""Offline unit tests for tools/package_release.py standalone release packager."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from tools.build_install import OCR_REQUIRED_FILES
from tools.package_release import build_release, verify_release_dir


def _create_fake_repo(tmp_path: Path) -> Path:
    (tmp_path / "assets" / "locales" / "interface").mkdir(parents=True)
    (tmp_path / "assets" / "tasks" / "pretasks").mkdir(parents=True)
    (tmp_path / "assets" / "resource" / "pipeline").mkdir(parents=True)
    (tmp_path / "assets" / "resource_global" / "pipeline").mkdir(parents=True)
    (tmp_path / "agent").mkdir(parents=True)

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "maa-sp"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (tmp_path / "LICENSE").write_text("AGPL-3.0\n", encoding="utf-8")
    (tmp_path / "THIRD_PARTY_LICENSES.md").write_text("MIT / LGPL / AGPL\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# MAA-SP\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("internal only\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "ARCHITECTURE.md").write_text("internal doc\n", encoding="utf-8")
    (tmp_path / "agent" / "main.py").write_text("def main(): return 0\n", encoding="utf-8")
    (tmp_path / "assets" / "interface.json").write_text(
        json.dumps(
            {
                "interface_version": 2,
                "version": "0.1.0",
                "languages": {"zh_cn": "locales/interface/zh_cn.json"},
                "resource": [
                    {"name": "CN", "path": ["./resource"]},
                    {"name": "Global", "path": ["./resource", "./resource_global"]},
                ],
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
    (tmp_path / "assets" / "resource_global" / "pipeline" / "global_overrides.json").write_text(
        "{}\n", encoding="utf-8"
    )
    (tmp_path / ".gitignore").write_text("AGENTS.md\nROADMAP.md\ndocs/\n", encoding="utf-8")
    return tmp_path


def _create_fake_mxu_zip(zip_path: Path, *, wrapped: bool = True) -> Path:
    prefix = "MXU-win-x86_64/" if wrapped else ""
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(f"{prefix}MXU.exe", b"MZ-FAKE-MXU")
        zf.writestr(f"{prefix}mxu.pdb", b"HUGE-DEBUG-SYMBOLS")
        zf.writestr(f"{prefix}agent/WebView2Loader.dll", b"FAKE-WEBVIEW2")
        zf.writestr(f"{prefix}maafw/MaaFramework.dll", b"FAKE-MAAFW")
        zf.writestr(f"{prefix}interface.json", '{"demo": true}')
        zf.writestr(f"{prefix}resource/demo.json", "{}")
    return zip_path


def _create_fake_python_env(tmp_path: Path) -> tuple[Path, Path]:
    py_base = tmp_path / "fake_cpython"
    (py_base / "DLLs").mkdir(parents=True)
    (py_base / "Lib" / "tkinter").mkdir(parents=True)
    (py_base / "Lib" / "json").mkdir(parents=True)
    (py_base / "python.exe").write_bytes(b"MZ-PY")
    (py_base / "python312.dll").write_bytes(b"MZ-DLL")
    (py_base / "DLLs" / "_ssl.pyd").write_bytes(b"SSL")
    (py_base / "DLLs" / "_tkinter.pyd").write_bytes(b"SKIP-TK")
    (py_base / "Lib" / "json" / "__init__.py").write_text("", encoding="utf-8")
    (py_base / "Lib" / "tkinter" / "__init__.py").write_text("", encoding="utf-8")

    sp = tmp_path / "fake_site_packages"
    for pkg in ("maa", "strenum", "numpy", "cv2", "pytest"):
        (sp / pkg).mkdir(parents=True)
        (sp / pkg / "__init__.py").write_text("", encoding="utf-8")
    (sp / "maa" / "bin").mkdir(parents=True)
    (sp / "maa" / "bin" / "MaaFramework.dll").write_bytes(b"FAKE-MAAFW-FROM-WHEEL")
    return py_base, sp


def _create_fake_ocr_dir(ocr_dir: Path) -> Path:
    ocr_dir.mkdir(parents=True, exist_ok=True)
    for name in OCR_REQUIRED_FILES:
        (ocr_dir / name).write_bytes(f"mock-{name}".encode())
    (ocr_dir / "README.md").write_text("should not be copied", encoding="utf-8")
    return ocr_dir


def test_package_release_flattens_preserves_mxu_dlls_rewrites_and_hashes(tmp_path: Path) -> None:
    repo = _create_fake_repo(tmp_path / "repo")
    mxu_zip = _create_fake_mxu_zip(tmp_path / "mxu.zip", wrapped=True)
    py_base, sp = _create_fake_python_env(tmp_path)
    ocr_dir = _create_fake_ocr_dir(tmp_path / "ocr")
    dist_dir = tmp_path / "dist"

    release_dir, zip_path, checksum_path, sha256_hex = build_release(
        repo_root=repo,
        dist_dir=dist_dir,
        mxu_zip=mxu_zip,
        ocr_dir=ocr_dir,
        python_base=py_base,
        site_packages=sp,
        run_smoke_tests=False,
    )

    assert release_dir == dist_dir / "MAA-SP-v0.1.0-win-x86_64"
    assert verify_release_dir(release_dir) == []
    assert (release_dir / "MAA-SP.exe").read_bytes() == b"MZ-FAKE-MXU"
    assert not (release_dir / "MXU.exe").exists()
    assert not (release_dir / "mxu.pdb").exists()

    # MXU agent/WebView2Loader.dll & maafw/MaaFramework.dll preserved alongside MAA-SP agent/main.py
    assert (release_dir / "agent" / "WebView2Loader.dll").read_bytes() == b"FAKE-WEBVIEW2"
    assert (release_dir / "agent" / "main.py").is_file()
    assert (release_dir / "maafw" / "MaaFramework.dll").read_bytes() == b"FAKE-MAAFW"

    # Demo resource cleaned; MAA-SP resource + Global overlay + OCR present
    assert not (release_dir / "resource" / "demo.json").exists()
    assert (release_dir / "resource_global" / "pipeline" / "global_overrides.json").is_file()
    ocr_copied = release_dir / "resource" / "model" / "ocr"
    assert sorted(p.name for p in ocr_copied.iterdir()) == sorted(OCR_REQUIRED_FILES)

    # Portable python runtime stripped dev packages & tkinter, includes maa_sp_root.pth
    assert (release_dir / "python" / "Lib" / "site-packages" / "maa_sp_root.pth").read_text(
        encoding="utf-8"
    ) == "../../..\n"
    assert (release_dir / "python" / "Lib" / "site-packages" / "strenum").is_dir()
    assert not (release_dir / "python" / "Lib" / "site-packages" / "pytest").exists()
    assert not (release_dir / "python" / "DLLs" / "_tkinter.pyd").exists()
    assert not (release_dir / "python" / "Lib" / "tkinter").exists()

    # Manifests rewritten to ./python/python.exe without uv or --project
    iface = json.loads((release_dir / "interface.json").read_text(encoding="utf-8"))
    assert iface["agent"][0]["child_exec"] == "./python/python.exe"
    assert iface["agent"][0]["child_args"] == ["-m", "agent.main"]
    pretask = json.loads(
        (release_dir / "tasks" / "pretasks" / "LaunchGamePC.json").read_text(encoding="utf-8")
    )
    assert pretask["pretask"]["exec"] == "./python/python.exe"
    assert pretask["pretask"]["args"] == ["-m", "agent.main", "--pretask", "LaunchGamePC"]

    # Internal docs excluded
    assert not (release_dir / "AGENTS.md").exists()
    assert not (release_dir / "docs").exists()

    # Zip preserves top-level folder and matches SHA256SUMS.txt
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "MAA-SP-v0.1.0-win-x86_64/MAA-SP.exe" in names
        assert "MAA-SP-v0.1.0-win-x86_64/agent/WebView2Loader.dll" in names
    expected_hash = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    assert sha256_hex == expected_hash
    assert checksum_path.read_text(encoding="utf-8") == f"{expected_hash}  {zip_path.name}\n"


def test_package_release_populates_maafw_from_wheel_for_single_exe_mxu(tmp_path: Path) -> None:
    repo = _create_fake_repo(tmp_path / "repo")
    single_mxu = tmp_path / "single_mxu.zip"
    with zipfile.ZipFile(single_mxu, "w") as zf:
        zf.writestr("mxu.exe", b"MZ-SINGLE-MXU")
        zf.writestr("mxu.pdb", b"DEBUG")
    py_base, sp = _create_fake_python_env(tmp_path)
    ocr_dir = _create_fake_ocr_dir(tmp_path / "ocr")

    release_dir, _zip_path, _sum_path, _sha = build_release(
        repo_root=repo,
        dist_dir=tmp_path / "dist",
        mxu_zip=single_mxu,
        ocr_dir=ocr_dir,
        python_base=py_base,
        site_packages=sp,
        run_smoke_tests=False,
    )
    assert (release_dir / "MAA-SP.exe").read_bytes() == b"MZ-SINGLE-MXU"
    assert (release_dir / "maafw" / "MaaFramework.dll").read_bytes() == b"FAKE-MAAFW-FROM-WHEEL"
    assert verify_release_dir(release_dir) == []


def test_verify_release_dir_flags_forbidden_entries_and_telemetry(tmp_path: Path) -> None:
    repo = _create_fake_repo(tmp_path / "repo")
    mxu_zip = _create_fake_mxu_zip(tmp_path / "mxu.zip", wrapped=False)
    py_base, sp = _create_fake_python_env(tmp_path)
    ocr_dir = _create_fake_ocr_dir(tmp_path / "ocr")

    release_dir, _zip_path, _sum_path, _sha = build_release(
        repo_root=repo,
        dist_dir=tmp_path / "dist",
        mxu_zip=mxu_zip,
        ocr_dir=ocr_dir,
        python_base=py_base,
        site_packages=sp,
        run_smoke_tests=False,
    )
    (release_dir / "AGENTS.md").write_text("leak", encoding="utf-8")
    iface_path = release_dir / "interface.json"
    iface = json.loads(iface_path.read_text(encoding="utf-8"))
    iface["telemetry"] = {"sentry": True}
    iface_path.write_text(json.dumps(iface), encoding="utf-8")

    errors = verify_release_dir(release_dir)
    assert any("AGENTS.md" in e for e in errors)
    assert any("telemetry" in e for e in errors)
