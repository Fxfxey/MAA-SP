"""Assemble and verify an MXU-ready MAA-SP installation bundle."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.validate_assets import validate_repo  # noqa: E402

FORBIDDEN_BUNDLE_ENTRIES: tuple[str, ...] = (
    "AGENTS.md",
    "ROADMAP.md",
    "docs",
    "MaaEnd",
)
OPTIONAL_LEGAL_FILES: tuple[str, ...] = ("LICENSE", "THIRD_PARTY_LICENSES.md")
OCR_REQUIRED_FILES: tuple[str, ...] = ("det.onnx", "rec.onnx", "keys.txt")
IGNORE_PATTERNS = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".pytest_cache")


def _rewrite_project_arg(args: list[Any]) -> list[Any]:
    """Rewrite ['--project', '..'] to ['--project', '.'] in uv CLI argument lists."""
    rewritten = list(args)
    for idx in range(len(rewritten) - 1):
        if rewritten[idx] == "--project" and rewritten[idx + 1] == "..":
            rewritten[idx + 1] = "."
    return rewritten


def _has_project_pair(args: Any, target: str) -> bool:
    if not isinstance(args, list):
        return False
    return any(args[idx] == "--project" and args[idx + 1] == target for idx in range(len(args) - 1))


def _rewrite_bundle_manifests(output_dir: Path) -> None:
    interface_path = output_dir / "interface.json"
    interface_data = json.loads(interface_path.read_text(encoding="utf-8"))
    agents = interface_data.get("agent", [])
    if isinstance(agents, list):
        for entry in agents:
            if isinstance(entry, dict) and isinstance(entry.get("child_args"), list):
                entry["child_args"] = _rewrite_project_arg(entry["child_args"])
    interface_path.write_text(
        json.dumps(interface_data, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )

    pretask_path = output_dir / "tasks" / "pretasks" / "LaunchGamePC.json"
    pretask_data = json.loads(pretask_path.read_text(encoding="utf-8"))
    pretask = pretask_data.get("pretask")
    if isinstance(pretask, dict) and isinstance(pretask.get("args"), list):
        pretask["args"] = _rewrite_project_arg(pretask["args"])
    pretask_path.write_text(
        json.dumps(pretask_data, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )


def _has_complete_ocr_models(candidate_dir: Path) -> bool:
    return candidate_dir.is_dir() and all(
        (candidate_dir / filename).is_file() for filename in OCR_REQUIRED_FILES
    )


def resolve_local_ocr_dir(
    repo_root: Path,
    ocr_dir: Path | None = None,
) -> Path:
    """Locate a directory containing det.onnx, rec.onnx, and keys.txt."""
    if ocr_dir is not None:
        resolved = ocr_dir if ocr_dir.is_absolute() else (repo_root / ocr_dir)
        if not resolved.is_dir():
            raise FileNotFoundError(f"指定的 OCR 模型目录不存在: {resolved}")
        missing = [f for f in OCR_REQUIRED_FILES if not (resolved / f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"指定的 OCR 模型目录缺少必要文件 ({', '.join(missing)}): {resolved}"
            )
        return resolved

    candidates = (
        repo_root / "assets" / "resource" / "model" / "ocr",
        repo_root / "MaaEnd" / "resource" / "model" / "ocr",
    )
    for candidate in candidates:
        if _has_complete_ocr_models(candidate):
            return candidate

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"未找到本地 PP-OCR 模型 ({', '.join(OCR_REQUIRED_FILES)})；"
        f"已检查目录: {searched}，请通过 --ocr-dir 显式指定目录。"
    )


def copy_ocr_models(source_dir: Path, output_dir: Path) -> Path:
    """Copy ONLY det.onnx, rec.onnx, and keys.txt into <output>/resource/model/ocr/."""
    target_dir = output_dir / "resource" / "model" / "ocr"
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename in OCR_REQUIRED_FILES:
        src = source_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"OCR 模型文件缺失: {src}")
        shutil.copy2(src, target_dir / filename)
    return target_dir


def assemble_bundle(
    repo_root: Path,
    output_dir: Path,
    *,
    ocr_dir: Path | None = None,
    with_local_ocr: bool = False,
) -> Path | None:
    """Copy assets, agent package, uv manifests (and optional PP-OCR models) into output_dir."""
    resolved_root = repo_root.resolve()
    resolved_out = output_dir.resolve()
    if resolved_out == resolved_root:
        raise ValueError("输出目录不能与仓库根目录相同")

    assets_dir = resolved_root / "assets"
    agent_dir = resolved_root / "agent"
    pyproject_file = resolved_root / "pyproject.toml"
    uv_lock_file = resolved_root / "uv.lock"

    for required in (assets_dir, agent_dir, pyproject_file, uv_lock_file):
        if not required.exists():
            raise FileNotFoundError(f"打包所需路径不存在: {required}")

    resolved_ocr_src: Path | None = None
    if ocr_dir is not None or with_local_ocr:
        resolved_ocr_src = resolve_local_ocr_dir(resolved_root, ocr_dir)

    if resolved_out.exists():
        shutil.rmtree(resolved_out)
    resolved_out.mkdir(parents=True, exist_ok=True)

    for child in assets_dir.iterdir():
        dest = resolved_out / child.name
        if child.is_dir():
            shutil.copytree(child, dest, ignore=IGNORE_PATTERNS)
        else:
            shutil.copy2(child, dest)

    shutil.copytree(agent_dir, resolved_out / "agent", ignore=IGNORE_PATTERNS)
    shutil.copy2(pyproject_file, resolved_out / "pyproject.toml")
    shutil.copy2(uv_lock_file, resolved_out / "uv.lock")

    for filename in OPTIONAL_LEGAL_FILES:
        src = resolved_root / filename
        if src.is_file():
            shutil.copy2(src, resolved_out / filename)

    _rewrite_bundle_manifests(resolved_out)

    if resolved_ocr_src is not None:
        return copy_ocr_models(resolved_ocr_src, resolved_out)
    return None


def verify_bundle(output_dir: Path, *, expect_ocr: bool = False) -> list[str]:
    """Validate an assembled MXU install directory and return any errors."""
    errors: list[str] = []

    required_files = (
        "interface.json",
        "tasks/pretasks/LaunchGamePC.json",
        "resource/default_pipeline.json",
        "agent/main.py",
        "pyproject.toml",
        "uv.lock",
    )
    for rel in required_files:
        if not (output_dir / rel).is_file():
            errors.append(f"打包产物缺少必要文件: {rel}")

    for forbidden in FORBIDDEN_BUNDLE_ENTRIES:
        if (output_dir / forbidden).exists():
            errors.append(f"打包产物严禁包含内部文件/目录: {forbidden}")

    interface_path = output_dir / "interface.json"
    if interface_path.is_file():
        interface_data = json.loads(interface_path.read_text(encoding="utf-8"))
        if "telemetry" in interface_data or "sentry" in json.dumps(interface_data).lower():
            errors.append("打包产物 interface.json 严禁包含 telemetry 或 sentry")
        agents = interface_data.get("agent", [])
        if not isinstance(agents, list) or not agents:
            errors.append("打包产物 interface.json 缺少 agent 配置")
        else:
            for entry in agents:
                child_args = entry.get("child_args") if isinstance(entry, dict) else None
                if not _has_project_pair(child_args, "."):
                    errors.append(
                        "打包产物 interface.json 的 agent.child_args 未改写为 --project ."
                    )
                if _has_project_pair(child_args, ".."):
                    errors.append("打包产物 interface.json 的 agent.child_args 仍残留 --project ..")

    pretask_path = output_dir / "tasks" / "pretasks" / "LaunchGamePC.json"
    if pretask_path.is_file():
        pretask_data = json.loads(pretask_path.read_text(encoding="utf-8"))
        pretask = pretask_data.get("pretask", {})
        args = pretask.get("args") if isinstance(pretask, dict) else None
        if not _has_project_pair(args, "."):
            errors.append("打包产物 LaunchGamePC.json 的 pretask.args 未改写为 --project .")
        if _has_project_pair(args, ".."):
            errors.append("打包产物 LaunchGamePC.json 的 pretask.args 仍残留 --project ..")

    if expect_ocr:
        ocr_target = output_dir / "resource" / "model" / "ocr"
        for filename in OCR_REQUIRED_FILES:
            if not (ocr_target / filename).is_file():
                errors.append(f"打包产物缺少本地 OCR 模型文件: resource/model/ocr/{filename}")

    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_install",
        description="Assemble or verify an MXU-ready MAA-SP bundle.",
    )
    parser.add_argument(
        "--output",
        default="install",
        help="Target output directory (default: install).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate repo and dry-run assemble/verify bundle in a temporary directory.",
    )
    parser.add_argument(
        "--ocr-dir",
        type=Path,
        default=None,
        help="Directory containing det.onnx, rec.onnx, keys.txt to copy into output bundle.",
    )
    parser.add_argument(
        "--with-local-ocr",
        action="store_true",
        help="Auto-locate local PP-OCR weights and copy them into <output>/resource/model/ocr/.",
    )
    return parser


def main(argv: list[str] | None = None, *, repo_root: Path = REPO_ROOT) -> int:
    args = build_parser().parse_args(argv)
    expect_ocr = args.ocr_dir is not None or bool(args.with_local_ocr)

    repo_errors = validate_repo(repo_root)
    if repo_errors:
        for err in repo_errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    if args.check:
        with tempfile.TemporaryDirectory(prefix="maa_sp_bundle_check_") as tmp_dir:
            bundle_dir = Path(tmp_dir) / "install"
            try:
                ocr_target = assemble_bundle(
                    repo_root,
                    bundle_dir,
                    ocr_dir=args.ocr_dir,
                    with_local_ocr=args.with_local_ocr,
                )
            except (OSError, ValueError) as exc:
                print(f"[ERROR] 打包预检失败: {exc}", file=sys.stderr)
                return 1
            bundle_errors = verify_bundle(bundle_dir, expect_ocr=expect_ocr)
            if bundle_errors:
                for err in bundle_errors:
                    print(f"[ERROR] {err}", file=sys.stderr)
                return 1
            if ocr_target is not None:
                print(
                    "[INFO] 已验证本地 PP-OCR 模型打包 "
                    f"({', '.join(OCR_REQUIRED_FILES)}) -> {ocr_target.name}"
                )
        print("[OK] MXU install bundle check passed.")
        return 0

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = repo_root / output_path

    try:
        ocr_target = assemble_bundle(
            repo_root,
            output_path,
            ocr_dir=args.ocr_dir,
            with_local_ocr=args.with_local_ocr,
        )
    except (OSError, ValueError) as exc:
        print(f"[ERROR] 打包失败: {exc}", file=sys.stderr)
        return 1

    bundle_errors = verify_bundle(output_path, expect_ocr=expect_ocr)
    if bundle_errors:
        for err in bundle_errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    if ocr_target is not None:
        print(f"[INFO] 已复制本地 PP-OCR 模型 ({', '.join(OCR_REQUIRED_FILES)}) 至: {ocr_target}")
    print(f"[OK] MXU install bundle built at: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
