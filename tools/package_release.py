"""Build a standalone, zero-dependency Windows x64 MXU release package for MAA-SP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.build_install import (  # noqa: E402
    FORBIDDEN_BUNDLE_ENTRIES,
    IGNORE_PATTERNS,
    OCR_REQUIRED_FILES,
    copy_ocr_models,
    resolve_local_ocr_dir,
)
from tools.validate_assets import validate_repo  # noqa: E402

MXU_DOWNLOAD_CANDIDATES: tuple[tuple[str, str], ...] = (
    (
        "MXU-win-x86_64-v2.14.0-beta.1.zip",
        "https://github.com/MaaXYZ/MXU/releases/download/v2.14.0-beta.1/"
        "MXU-win-x86_64-v2.14.0-beta.1.zip",
    ),
    (
        "MXU-win-x86_64-v2.13.1.zip",
        "https://github.com/MaaXYZ/MXU/releases/download/v2.13.1/MXU-win-x86_64-v2.13.1.zip",
    ),
)
RELEASE_LEGAL_FILES: tuple[str, ...] = ("LICENSE", "THIRD_PARTY_LICENSES.md", "README.md")
MXU_DEMO_PATHS_TO_CLEAN: tuple[str, ...] = (
    "interface.json",
    "resource",
    "resource_global",
    "tasks",
)

PYTHON_BASE_FILES: tuple[str, ...] = (
    "python.exe",
    "pythonw.exe",
    "python3.dll",
    "python312.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "LICENSE.txt",
)
PYTHON_DLLS_IGNORE = shutil.ignore_patterns("_tkinter.pyd", "tcl*.dll", "tk*.dll", "__pycache__")
PYTHON_STDLIB_IGNORE = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    "test",
    "tests",
    "idlelib",
    "tkinter",
    "turtledemo",
    "ensurepip",
    "pydoc_data",
    "venv",
    "site-packages",
)
RUNTIME_SITE_PATTERNS: tuple[str, ...] = (
    "maa",
    "maafw-*.dist-info",
    "strenum",
    "strenum-*.dist-info",
    "MaaAgentBinary",
    "MaaAgentBinary-*.dist-info",
    "numpy",
    "numpy-*.dist-info",
    "numpy.libs",
    "cv2",
    "opencv_python_headless-*.dist-info",
)


def read_project_version(repo_root: Path = REPO_ROOT) -> str:
    data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("pyproject.toml 缺少有效的 project.version")
    return version.strip()


def ensure_mxu_zip(repo_root: Path, mxu_zip: Path | None = None) -> Path:
    """Return an explicit MXU zip path, or download and cache official MXU into cache/mxu/."""
    if mxu_zip is not None:
        resolved = mxu_zip if mxu_zip.is_absolute() else (repo_root / mxu_zip)
        if not resolved.is_file():
            raise FileNotFoundError(f"指定的 MXU 压缩包不存在: {resolved}")
        return resolved

    cache_dir = repo_root / "cache" / "mxu"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for filename, _url in MXU_DOWNLOAD_CANDIDATES:
        cached = cache_dir / filename
        if cached.is_file() and cached.stat().st_size > 0:
            print(f"[INFO] 复用已缓存的 MXU 外壳: {cached}")
            return cached

    errors: list[str] = []
    for filename, url in MXU_DOWNLOAD_CANDIDATES:
        target = cache_dir / filename
        tmp_path = cache_dir / f".{filename}.part"
        print(f"[INFO] 正在下载官方 MXU 外壳: {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MAA-SP-Packager/0.1"})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            tmp_path.replace(target)
            print(f"[INFO] 下载完成: {target}")
            return target
        except (OSError, urllib.error.URLError) as exc:
            tmp_path.unlink(missing_ok=True)
            errors.append(f"{filename}: {exc}")

    raise RuntimeError("无法下载官方 MXU 发行包: " + "; ".join(errors))


def _safe_extract_mxu_zip(mxu_zip: Path, dest_dir: Path) -> None:
    """Extract MXU zip safely (skipping *.pdb debug symbols) and flatten single wrapper dir."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(mxu_zip, "r") as zf:
        for info in zf.infolist():
            norm = Path(info.filename)
            if norm.is_absolute() or ".." in norm.parts:
                raise ValueError(f"MXU 压缩包包含非法路径: {info.filename}")
            if info.is_dir():
                continue
            if norm.suffix.lower() == ".pdb":
                continue
            target = (dest_resolved / norm).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"MXU 压缩包路径越界: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    entries = list(dest_resolved.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        wrapper = entries[0]
        for child in list(wrapper.iterdir()):
            shutil.move(str(child), str(dest_resolved / child.name))
        wrapper.rmdir()


def _prepare_mxu_shell(mxu_zip: Path, release_dir: Path) -> None:
    _safe_extract_mxu_zip(mxu_zip, release_dir)

    exe_found = False
    for child in list(release_dir.iterdir()):
        if child.is_file() and child.name.lower() == "mxu.exe":
            target_exe = release_dir / "MAA-SP.exe"
            if target_exe.exists():
                target_exe.unlink()
            child.rename(target_exe)
            exe_found = True
            break
    if not exe_found:
        raise FileNotFoundError(f"MXU 压缩包中未找到 MXU.exe / mxu.exe: {mxu_zip}")

    for demo_rel in MXU_DEMO_PATHS_TO_CLEAN:
        demo_path = release_dir / demo_rel
        if demo_path.is_dir():
            shutil.rmtree(demo_path)
        elif demo_path.is_file():
            demo_path.unlink()


def _bundle_portable_python(
    python_base: Path,
    site_packages: Path,
    release_dir: Path,
) -> Path:
    """Assemble standalone portable CPython 3.12 runtime under <release_dir>/python/."""
    py_out = release_dir / "python"
    py_out.mkdir(parents=True, exist_ok=True)

    for filename in PYTHON_BASE_FILES:
        src = python_base / filename
        if src.is_file():
            shutil.copy2(src, py_out / filename)
    if not (py_out / "python.exe").is_file():
        raise FileNotFoundError(f"未在 {python_base} 找到 python.exe")

    dlls_src = python_base / "DLLs"
    if dlls_src.is_dir():
        shutil.copytree(dlls_src, py_out / "DLLs", ignore=PYTHON_DLLS_IGNORE, dirs_exist_ok=True)

    lib_src = python_base / "Lib"
    if not lib_src.is_dir():
        raise FileNotFoundError(f"未在 {python_base} 找到标准库目录 Lib/")
    shutil.copytree(lib_src, py_out / "Lib", ignore=PYTHON_STDLIB_IGNORE, dirs_exist_ok=True)

    sp_out = py_out / "Lib" / "site-packages"
    sp_out.mkdir(parents=True, exist_ok=True)
    if site_packages.is_dir():
        for pattern in RUNTIME_SITE_PATTERNS:
            for match in sorted(site_packages.glob(pattern)):
                dest = sp_out / match.name
                if match.is_dir():
                    shutil.copytree(match, dest, ignore=IGNORE_PATTERNS, dirs_exist_ok=True)
                elif match.is_file():
                    shutil.copy2(match, dest)

    (sp_out / "maa_sp_root.pth").write_text("../../..\n", encoding="utf-8")
    return py_out


def _rewrite_standalone_manifests(release_dir: Path) -> None:
    interface_path = release_dir / "interface.json"
    interface_data = json.loads(interface_path.read_text(encoding="utf-8"))
    agents = interface_data.get("agent", [])
    if isinstance(agents, list):
        for entry in agents:
            if isinstance(entry, dict):
                entry["child_exec"] = "./python/python.exe"
                entry["child_args"] = ["-m", "agent.main"]
    interface_path.write_text(
        json.dumps(interface_data, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )

    pretask_path = release_dir / "tasks" / "pretasks" / "LaunchGamePC.json"
    pretask_data = json.loads(pretask_path.read_text(encoding="utf-8"))
    pretask = pretask_data.get("pretask")
    if isinstance(pretask, dict):
        pretask["exec"] = "./python/python.exe"
        pretask["args"] = ["-m", "agent.main", "--pretask", "LaunchGamePC"]
    pretask_path.write_text(
        json.dumps(pretask_data, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )


def verify_release_dir(release_dir: Path, *, require_maafw_dll: bool = True) -> list[str]:
    """Static verification of an assembled standalone release directory."""
    errors: list[str] = []

    exe_path = release_dir / "MAA-SP.exe"
    if not exe_path.is_file() or exe_path.stat().st_size == 0:
        errors.append("缺少或为空的主程序: MAA-SP.exe")

    if require_maafw_dll:
        maafw_dll = release_dir / "maafw" / "MaaFramework.dll"
        if not maafw_dll.is_file() or maafw_dll.stat().st_size == 0:
            errors.append("缺少 MaaFramework 运行库: maafw/MaaFramework.dll")

    for rel in (
        "interface.json",
        "tasks/pretasks/LaunchGamePC.json",
        "agent/main.py",
        "python/python.exe",
        "python/Lib/site-packages/maa_sp_root.pth",
        "resource/default_pipeline.json",
        "resource_global/pipeline/global_overrides.json",
    ):
        if not (release_dir / rel).is_file():
            errors.append(f"发行目录缺少必要文件: {rel}")

    for ocr_file in OCR_REQUIRED_FILES:
        if not (release_dir / "resource" / "model" / "ocr" / ocr_file).is_file():
            errors.append(f"发行目录缺少 PP-OCR 权重: resource/model/ocr/{ocr_file}")

    for forbidden in FORBIDDEN_BUNDLE_ENTRIES:
        if (release_dir / forbidden).exists():
            errors.append(f"发行目录严禁包含内部路径: {forbidden}")

    if any(release_dir.rglob("*.pdb")):
        errors.append("发行目录不应残留 *.pdb 调试符号文件")

    interface_path = release_dir / "interface.json"
    if interface_path.is_file():
        raw_text = interface_path.read_text(encoding="utf-8")
        iface = json.loads(raw_text)
        if "telemetry" in iface or "sentry" in raw_text.lower():
            errors.append("发行目录 interface.json 严禁包含 telemetry 或 sentry")
        for entry in iface.get("agent", []):
            if (
                not isinstance(entry, dict)
                or entry.get("child_exec") != "./python/python.exe"
                or entry.get("child_args") != ["-m", "agent.main"]
            ):
                errors.append("发行目录 interface.json 的 agent 配置未指向 ./python/python.exe")

    pretask_path = release_dir / "tasks" / "pretasks" / "LaunchGamePC.json"
    if pretask_path.is_file():
        pretask = json.loads(pretask_path.read_text(encoding="utf-8")).get("pretask", {})
        if pretask.get("exec") != "./python/python.exe" or pretask.get("args") != [
            "-m",
            "agent.main",
            "--pretask",
            "LaunchGamePC",
        ]:
            errors.append("发行目录 LaunchGamePC.json 未指向 ./python/python.exe")

    return errors


def _clean_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "UV_PROJECT_ENVIRONMENT"):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_standalone_smoke_tests(release_dir: Path) -> None:
    """Execute clean-environment subprocess checks against bundled python/python.exe."""
    py_exe = release_dir / "python" / "python.exe"
    env = _clean_subprocess_env()

    proc1 = subprocess.run(
        [str(py_exe), "-m", "agent.main", "--check"],
        cwd=str(release_dir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    if proc1.returncode != 0:
        raise RuntimeError(
            f"独立 Python agent --check 失败 (rc={proc1.returncode}): "
            f"stdout={proc1.stdout.strip()} stderr={proc1.stderr.strip()}"
        )

    bundle_check_code = (
        "from maa.resource import Resource; "
        "r1 = Resource(); assert r1.post_bundle('./resource').wait().succeeded, 'resource failed'; "
        "r2 = Resource(); "
        "assert r2.post_bundle('./resource_global').wait().succeeded, 'resource_global failed'; "
        "print('BOTH_BUNDLES_OK')"
    )
    proc2 = subprocess.run(
        [str(py_exe), "-c", bundle_check_code],
        cwd=str(release_dir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    if proc2.returncode != 0 or "BOTH_BUNDLES_OK" not in proc2.stdout:
        raise RuntimeError(
            f"独立 Python MaaFramework 资源加载校验失败 (rc={proc2.returncode}): "
            f"stdout={proc2.stdout.strip()} stderr={proc2.stderr.strip()}"
        )


def create_release_zip_and_checksum(release_dir: Path, dist_dir: Path) -> tuple[Path, Path, str]:
    """Zip release_dir preserving its top-level folder and write dist/SHA256SUMS.txt."""
    zip_path = dist_dir / f"{release_dir.name}.zip"
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(release_dir.rglob("*")):
            if file_path.suffix in (".pyc", ".pyo") or "__pycache__" in file_path.parts:
                continue
            if file_path.is_file():
                arcname = Path(release_dir.name) / file_path.relative_to(release_dir)
                zf.write(file_path, arcname.as_posix())

    digest = hashlib.sha256()
    with zip_path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    sha256_hex = digest.hexdigest()

    checksum_path = dist_dir / "SHA256SUMS.txt"
    checksum_path.write_text(f"{sha256_hex}  {zip_path.name}\n", encoding="utf-8")
    return zip_path, checksum_path, sha256_hex


def build_release(
    *,
    repo_root: Path = REPO_ROOT,
    dist_dir: Path | None = None,
    mxu_zip: Path | None = None,
    ocr_dir: Path | None = None,
    python_base: Path | None = None,
    site_packages: Path | None = None,
    run_smoke_tests: bool = True,
) -> tuple[Path, Path, Path, str]:
    """Assemble, verify, zip, and hash a standalone MAA-SP Windows x64 release."""
    resolved_root = repo_root.resolve()
    repo_errors = validate_repo(resolved_root)
    if repo_errors:
        raise ValueError("仓库静态校验未通过: " + "; ".join(repo_errors))

    version = read_project_version(resolved_root)
    out_dist = (dist_dir if dist_dir is not None else (resolved_root / "dist")).resolve()
    release_dir = out_dist / f"MAA-SP-v{version}-win-x86_64"
    if release_dir == resolved_root:
        raise ValueError("发行目录不能与仓库根目录相同")

    resolved_mxu_zip = ensure_mxu_zip(resolved_root, mxu_zip)
    resolved_ocr_dir = resolve_local_ocr_dir(resolved_root, ocr_dir)
    resolved_py_base = (python_base or Path(sys.base_prefix)).resolve()
    resolved_sp = (site_packages or (Path(sys.prefix) / "Lib" / "site-packages")).resolve()

    if release_dir.exists():
        shutil.rmtree(release_dir)
    release_dir.mkdir(parents=True, exist_ok=True)

    _prepare_mxu_shell(resolved_mxu_zip, release_dir)

    # Ensure MXU's maafw/ runtime DLL directory is populated if the MXU zip is a single binary
    maafw_bin_src = resolved_sp / "maa" / "bin"
    maafw_dst = release_dir / "maafw"
    if not (maafw_dst / "MaaFramework.dll").is_file() and maafw_bin_src.is_dir():
        shutil.copytree(maafw_bin_src, maafw_dst, dirs_exist_ok=True)

    # Overlay MAA-SP assets/* without deleting MXU runtime directories (e.g. agent/, maafw/)
    for child in (resolved_root / "assets").iterdir():
        dest = release_dir / child.name
        if child.is_dir():
            shutil.copytree(child, dest, ignore=IGNORE_PATTERNS, dirs_exist_ok=True)
        else:
            shutil.copy2(child, dest)

    # Merge MAA-SP Python agent/ onto release_dir/agent/ preserving MXU DLLs (e.g. WebView2Loader)
    shutil.copytree(
        resolved_root / "agent",
        release_dir / "agent",
        ignore=IGNORE_PATTERNS,
        dirs_exist_ok=True,
    )

    for legal_name in RELEASE_LEGAL_FILES:
        src_file = resolved_root / legal_name
        if src_file.is_file():
            shutil.copy2(src_file, release_dir / legal_name)

    copy_ocr_models(resolved_ocr_dir, release_dir)
    _bundle_portable_python(resolved_py_base, resolved_sp, release_dir)
    _rewrite_standalone_manifests(release_dir)

    require_dll = maafw_bin_src.is_dir() or (maafw_dst / "MaaFramework.dll").is_file()
    verify_errors = verify_release_dir(release_dir, require_maafw_dll=require_dll)
    if verify_errors:
        raise RuntimeError("发行目录静态校验失败: " + "; ".join(verify_errors))

    if run_smoke_tests:
        run_standalone_smoke_tests(release_dir)

    zip_path, checksum_path, sha256_hex = create_release_zip_and_checksum(release_dir, out_dist)
    return release_dir, zip_path, checksum_path, sha256_hex


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="package_release",
        description="Build a standalone Windows x64 MAA-SP release package with MXU & Python 3.12.",
    )
    parser.add_argument("--mxu-zip", type=Path, default=None, help="Override MXU zip archive.")
    parser.add_argument("--ocr-dir", type=Path, default=None, help="Override PP-OCR weights dir.")
    parser.add_argument("--dist-dir", type=Path, default=None, help="Output dist directory.")
    return parser


def main(argv: list[str] | None = None, *, repo_root: Path = REPO_ROOT) -> int:
    args = build_parser().parse_args(argv)
    try:
        release_dir, zip_path, checksum_path, sha256_hex = build_release(
            repo_root=repo_root,
            dist_dir=args.dist_dir,
            mxu_zip=args.mxu_zip,
            ocr_dir=args.ocr_dir,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] 打包发行版失败: {exc}", file=sys.stderr)
        return 1

    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Standalone release dir : {release_dir}")
    print(f"[OK] Release archive        : {zip_path} ({zip_mb:.2f} MiB)")
    print(f"[OK] SHA-256 checksum       : {sha256_hex} -> {checksum_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
