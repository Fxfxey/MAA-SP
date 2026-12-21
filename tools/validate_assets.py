"""Static validation gate for MAA-SP assets, metadata, and safety rules."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
REQUIRED_GITIGNORE_ENTRIES = ("AGENTS.md", "ROADMAP.md", "docs/")


def _load_json(path: Path, root: Path = REPO_ROOT) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        try:
            display = path.relative_to(root)
        except ValueError:
            display = path
        raise ValueError(f"JSON 解析失败: {display}: {exc}") from exc


def _collect_i18n_keys(node: Any, found: set[str]) -> None:
    if isinstance(node, dict):
        for value in node.values():
            _collect_i18n_keys(value, found)
    elif isinstance(node, list):
        for item in node:
            _collect_i18n_keys(item, found)
    elif isinstance(node, str) and node.startswith("$"):
        found.add(node[1:])


def validate_repo(root: Path = REPO_ROOT) -> list[str]:
    """Validate project assets and governance constraints. Returns a list of errors."""
    errors: list[str] = []

    interface_path = root / "assets" / "interface.json"
    pyproject_path = root / "pyproject.toml"

    if not interface_path.exists():
        return [f"缺少接口文件: {interface_path}"]
    if not pyproject_path.exists():
        return [f"缺少项目配置文件: {pyproject_path}"]

    try:
        interface_data = _load_json(interface_path, root)
    except ValueError as exc:
        return [str(exc)]

    # 1. Zero-telemetry enforcement
    if "telemetry" in interface_data or "sentry" in json.dumps(interface_data).lower():
        errors.append("安全红线违规: assets/interface.json 严禁包含 telemetry 或 sentry 配置")

    # 2. Interface version check
    if interface_data.get("interface_version") != 2:
        errors.append("assets/interface.json 的 interface_version 必须为 2")

    # 3. Version sync between interface.json and pyproject.toml
    pyproject_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    py_version = pyproject_data.get("project", {}).get("version")
    iface_version = interface_data.get("version")
    if py_version != iface_version:
        errors.append(
            f"版本号不一致: pyproject.toml={py_version!r}, assets/interface.json={iface_version!r}"
        )

    # 4. Validate locales
    languages = interface_data.get("languages", {})
    locale_maps: dict[str, dict[str, str]] = {}
    for lang, rel_path in languages.items():
        loc_path = root / "assets" / rel_path
        if not loc_path.exists():
            errors.append(f"缺少语言文件 ({lang}): assets/{rel_path}")
            continue
        try:
            loc_data = _load_json(loc_path, root)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if not isinstance(loc_data, dict):
            errors.append(f"语言文件必须为 JSON 对象: assets/{rel_path}")
            continue
        locale_maps[lang] = loc_data

    # 5. Validate imported task/preset files and collect referenced $i18n keys
    referenced_keys: set[str] = set()
    _collect_i18n_keys(interface_data, referenced_keys)

    for rel_import in interface_data.get("import", []):
        import_path = root / "assets" / rel_import
        if not import_path.exists():
            errors.append(f"interface.json 引用的文件不存在: assets/{rel_import}")
            continue
        try:
            imported_data = _load_json(import_path, root)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        _collect_i18n_keys(imported_data, referenced_keys)

    for lang, loc_data in locale_maps.items():
        missing = sorted(k for k in referenced_keys if k not in loc_data)
        if missing:
            errors.append(f"语言文件 {lang} 缺少以下文案键: {', '.join(missing)}")

    # 6. Validate default_pipeline.json & any pipeline JSON files
    default_pipeline = root / "assets" / "resource" / "default_pipeline.json"
    if not default_pipeline.exists():
        errors.append("缺少 assets/resource/default_pipeline.json")
    else:
        try:
            _load_json(default_pipeline, root)
        except ValueError as exc:
            errors.append(str(exc))

    pipeline_dir = root / "assets" / "resource" / "pipeline"
    image_dir = root / "assets" / "resource" / "image"
    if pipeline_dir.exists():
        for json_file in sorted(pipeline_dir.rglob("*.json")):
            try:
                pipeline_data = _load_json(json_file, root)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if not isinstance(pipeline_data, dict):
                errors.append(f"Pipeline 文件必须为 JSON 对象: {json_file.relative_to(root)}")
                continue
            for node_name, node_body in pipeline_data.items():
                if not isinstance(node_body, dict):
                    continue
                rec = node_body.get("recognition", {})
                if isinstance(rec, dict) and isinstance(rec.get("param"), dict):
                    templates = rec["param"].get("template", [])
                    if isinstance(templates, str):
                        templates = [templates]
                    for tpl in templates:
                        tpl_path = image_dir / tpl
                        if not tpl_path.exists():
                            errors.append(
                                f"节点 {node_name} 引用的模板图不存在: assets/resource/image/{tpl}"
                            )

    # 7. Ensure no '_' prefixed directories under assets/resource/image/
    if image_dir.exists():
        for sub in image_dir.rglob("*"):
            if sub.is_dir() and sub.name.startswith("_"):
                errors.append(f"图片资源目录名禁止以 '_' 开头: {sub.relative_to(root)}")

    # 8. Ensure internal docs remain ignored in .gitignore
    gitignore_path = root / ".gitignore"
    if gitignore_path.exists():
        ignore_lines = {
            line.strip()
            for line in gitignore_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        for entry in REQUIRED_GITIGNORE_ENTRIES:
            if entry not in ignore_lines:
                errors.append(f".gitignore 必须忽略内部文档路径: {entry}")
    else:
        errors.append("缺少 .gitignore 文件")

    return errors


def main() -> int:
    errors = validate_repo()
    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1
    print("[OK] MAA-SP assets & governance validation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
