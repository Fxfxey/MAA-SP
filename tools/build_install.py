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


def assemble_bundle(repo_root: Path, output_dir: Path) -> None:
    """Copy assets, agent package, and uv project manifests into output_dir."""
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


def verify_bundle(output_dir: Path) -> list[str]:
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
    return parser


def main(argv: list[str] | None = None, *, repo_root: Path = REPO_ROOT) -> int:
    args = build_parser().parse_args(argv)

    repo_errors = validate_repo(repo_root)
    if repo_errors:
        for err in repo_errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    if args.check:
        with tempfile.TemporaryDirectory(prefix="maa_sp_bundle_check_") as tmp_dir:
            bundle_dir = Path(tmp_dir) / "install"
            try:
                assemble_bundle(repo_root, bundle_dir)
            except (OSError, ValueError) as exc:
                print(f"[ERROR] 打包预检失败: {exc}", file=sys.stderr)
                return 1
            bundle_errors = verify_bundle(bundle_dir)
            if bundle_errors:
                for err in bundle_errors:
                    print(f"[ERROR] {err}", file=sys.stderr)
                return 1
        print("[OK] MXU install bundle check passed.")
        return 0

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = repo_root / output_path

    try:
        assemble_bundle(repo_root, output_path)
    except (OSError, ValueError) as exc:
        print(f"[ERROR] 打包失败: {exc}", file=sys.stderr)
        return 1

    bundle_errors = verify_bundle(output_path)
    if bundle_errors:
        for err in bundle_errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    print(f"[OK] MXU install bundle built at: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
