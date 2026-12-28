"""Static validation gate for MAA-SP assets, pipeline graph integrity, and safety rules."""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
REQUIRED_GITIGNORE_ENTRIES = ("AGENTS.md", "ROADMAP.md", "docs/")
_NEXT_PREFIX_RE = re.compile(r"^(?:\[([A-Za-z_]+)\])+")
_PREFIX_TOKEN_RE = re.compile(r"\[([A-Za-z_]+)\]")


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


def _collect_pipeline_override_nodes(
    node: Any,
    source_label: str,
    found: list[tuple[str, str]],
) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "pipeline_override" and isinstance(value, dict):
                for target_node in value:
                    found.append((source_label, str(target_node)))
            else:
                _collect_pipeline_override_nodes(value, source_label, found)
    elif isinstance(node, list):
        for item in node:
            _collect_pipeline_override_nodes(item, source_label, found)


def _extract_anchors(anchor_field: Any) -> set[str]:
    anchors: set[str] = set()
    if isinstance(anchor_field, str) and anchor_field.strip():
        anchors.add(anchor_field.strip())
    elif isinstance(anchor_field, list):
        for item in anchor_field:
            if isinstance(item, str) and item.strip():
                anchors.add(item.strip())
    elif isinstance(anchor_field, dict):
        for key in anchor_field:
            if isinstance(key, str) and key.strip():
                anchors.add(key.strip())
    return anchors


def _parse_next_target(entry: Any) -> tuple[str | None, bool, str | None]:
    """Parse one `next`/`on_error` item -> (target_name, is_anchor, error_msg)."""
    if isinstance(entry, str):
        raw = entry.strip()
        if not raw:
            return None, False, "存在空的跳转目标字符串"
        is_anchor = False
        match = _NEXT_PREFIX_RE.match(raw)
        if match:
            prefixes = _PREFIX_TOKEN_RE.findall(match.group(0))
            is_anchor = any(p.lower() == "anchor" for p in prefixes)
            target = raw[match.end() :].strip()
        else:
            target = raw
        if not target:
            return None, is_anchor, f"跳转目标缺少节点名: {entry!r}"
        return target, is_anchor, None

    if isinstance(entry, dict):
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            return None, False, f"字典形式跳转目标缺少有效 name 字段: {entry!r}"
        return name.strip(), bool(entry.get("anchor", False)), None

    return None, False, f"不支持的跳转目标类型: {entry!r}"


def _is_do_nothing_action(action: Any) -> bool:
    if isinstance(action, str):
        return action == "DoNothing"
    if isinstance(action, dict):
        return action.get("type") == "DoNothing"
    return False


def _collect_pipeline_nodes_and_check_templates(
    root: Path,
    pipeline_dir: Path,
    image_dir: Path,
    errors: list[str],
    merged_nodes: dict[str, dict[str, Any]],
    defined_anchors: set[str],
) -> None:
    if not pipeline_dir.exists():
        return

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
            if isinstance(node_body, dict):
                merged_nodes[node_name] = node_body
                defined_anchors |= _extract_anchors(node_body.get("anchor"))
            else:
                merged_nodes[node_name] = {}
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


def _validate_pipeline_graph_and_rules(
    merged_nodes: dict[str, dict[str, Any]],
    defined_anchors: set[str],
    errors: list[str],
) -> None:
    """Validate next/on_error references and AGENTS.md §3.1 wait_freezes rules."""
    for node_name, node_body in merged_nodes.items():
        # Rule 1: DoNothing must never define post_wait_freezes
        if (
            _is_do_nothing_action(node_body.get("action"))
            and "post_wait_freezes" in node_body
            and node_body["post_wait_freezes"] is not None
        ):
            errors.append(f"节点 {node_name} 为 DoNothing，禁止配置 post_wait_freezes")

        # Rule 2: dict pre_wait_freezes must explicitly declare target
        pwf = node_body.get("pre_wait_freezes")
        if isinstance(pwf, dict) and ("target" not in pwf or pwf["target"] is None):
            errors.append(f"节点 {node_name} 的 pre_wait_freezes 必须显式指定 target")

        # Rule 3: every next / on_error target must exist
        for field in ("next", "on_error"):
            raw_targets = node_body.get(field)
            if raw_targets is None:
                continue
            target_list = raw_targets if isinstance(raw_targets, list) else [raw_targets]
            for item in target_list:
                target_name, is_anchor, parse_err = _parse_next_target(item)
                if parse_err is not None:
                    errors.append(f"节点 {node_name} 的 {field} 配置无效: {parse_err}")
                    continue
                assert target_name is not None
                if is_anchor:
                    if target_name not in defined_anchors and target_name not in merged_nodes:
                        errors.append(
                            f"节点 {node_name} 的 {field} 引用了未定义的锚点/节点: {item}"
                        )
                elif target_name not in merged_nodes:
                    errors.append(f"节点 {node_name} 的 {field} 引用了不存在的节点: {target_name}")


def _validate_tasks_and_overrides(
    root: Path,
    interface_data: dict[str, Any],
    defined_nodes: set[str],
    parsed_task_files: dict[Path, Any],
    errors: list[str],
) -> None:
    override_refs: list[tuple[str, str]] = []

    def _check_tasks_list(tasks: Any, source_label: str) -> None:
        if not isinstance(tasks, list):
            return
        for item in tasks:
            if not isinstance(item, dict):
                continue
            task_name = str(item.get("name", "<unnamed>"))
            entry = item.get("entry")
            if not isinstance(entry, str) or not entry.strip():
                errors.append(f"任务 {task_name} ({source_label}) 缺少有效的 entry 字段")
                continue
            if entry not in defined_nodes:
                errors.append(
                    f"任务 {task_name} ({source_label}) 引用的入口节点不存在于 Pipeline 中: {entry}"
                )

    _check_tasks_list(interface_data.get("task"), "assets/interface.json")
    _collect_pipeline_override_nodes(interface_data, "assets/interface.json", override_refs)

    tasks_dir = root / "assets" / "tasks"
    if tasks_dir.exists():
        for task_file in sorted(tasks_dir.rglob("*.json")):
            rel_label = str(task_file.relative_to(root)).replace("\\", "/")
            if task_file in parsed_task_files:
                task_data = parsed_task_files[task_file]
            else:
                try:
                    task_data = _load_json(task_file, root)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue
            if isinstance(task_data, dict):
                _check_tasks_list(task_data.get("task"), rel_label)
                _collect_pipeline_override_nodes(task_data, rel_label, override_refs)

    for source_label, target_node in override_refs:
        if target_node not in defined_nodes:
            errors.append(
                f"pipeline_override ({source_label}) 引用了不存在的 Pipeline 节点: {target_node}"
            )


def _validate_presets(
    interface_data: dict[str, Any], imports: dict[Path, Any], errors: list[str]
) -> None:
    """Resolve preset entries against the interface and its imports, regardless of order."""
    tasks: dict[str, dict[str, Any]] = {}
    options: dict[str, Any] = {}
    presets: list[dict[str, Any]] = []
    for data in (interface_data, *imports.values()):
        if not isinstance(data, dict):
            continue
        if isinstance(data.get("task"), list):
            for task in data["task"]:
                if isinstance(task, dict) and isinstance(task.get("name"), str):
                    tasks[task["name"]] = task
        if isinstance(data.get("option"), dict):
            options.update(data["option"])
        entries = data.get("preset", [])
        if not isinstance(entries, list) or not all(isinstance(p, dict) for p in entries):
            errors.append("preset 必须为预设对象数组")
            continue
        presets.extend(entries)

    def reachable_options(task: dict[str, Any]) -> set[str]:
        # Nested options may be declared under any case. Follow references only once.
        allowed: set[str] = set()
        pending = [task]
        while pending:
            owner = pending.pop()
            if not isinstance(owner.get("option"), list):
                continue
            for key in owner["option"]:
                if not isinstance(key, str) or key in allowed:
                    continue
                allowed.add(key)
                definition = options.get(key)
                if isinstance(definition, dict) and isinstance(definition.get("cases"), list):
                    pending.extend(c for c in definition["cases"] if isinstance(c, dict))
        return allowed

    for preset in presets:
        label = f"预设 {preset.get('name', '<unnamed>')}"
        if not isinstance(preset.get("task"), list):
            errors.append(f"{label} 的 task 必须为数组")
            continue
        seen: set[str] = set()
        for item in preset["task"]:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                errors.append(f"{label} 缺少有效的任务名")
                continue
            name = item["name"]
            where = f"{label} 的任务 {name}"
            if name in seen:
                errors.append(f"{where} 重复")
            seen.add(name)
            if "enabled" in item and not isinstance(item["enabled"], bool):
                errors.append(f"{where} 的 enabled 必须为布尔值")
            if name not in tasks:
                errors.append(f"{where} 不存在或未导入")
                continue
            values = item.get("option", {})
            if not isinstance(values, dict):
                errors.append(f"{where} 的 option 必须为对象")
                continue
            allowed = reachable_options(tasks[name])
            for key, value in values.items():
                definition = options.get(key)
                if key not in allowed or not isinstance(definition, dict):
                    errors.append(f"{where} 引用了未知选项 {key}")
                    continue
                if definition.get("type") not in ("select", "switch"):
                    continue
                cases = definition.get("cases")
                available = (
                    [c.get("name") for c in cases if isinstance(c, dict)]
                    if isinstance(cases, list)
                    else []
                )
                if not isinstance(value, str) or value not in available:
                    errors.append(f"{where} 的选项 {key} 没有对应的 case")


def _validate_resource_paths(
    root: Path,
    interface_data: dict[str, Any],
    errors: list[str],
) -> None:
    """Validate every resource[].path exists and has pipeline/*.json for MaaFramework."""
    resources = interface_data.get("resource", [])
    if not isinstance(resources, list):
        return
    assets_root = root / "assets"
    for item in resources:
        if not isinstance(item, dict):
            continue
        res_name = str(item.get("name", "<unnamed>"))
        raw_paths = item.get("path", [])
        path_list = [raw_paths] if isinstance(raw_paths, str) else raw_paths
        if not isinstance(path_list, list):
            continue
        for raw_rel in path_list:
            if not isinstance(raw_rel, str) or not raw_rel.strip():
                errors.append(f"资源组 {res_name} 包含无效的空 path 项")
                continue
            resolved = (assets_root / raw_rel).resolve()
            if not resolved.is_dir():
                errors.append(f"资源组 {res_name} 引用的资源目录不存在: assets/{raw_rel}")
                continue
            pipeline_sub = resolved / "pipeline"
            if not pipeline_sub.is_dir() or not any(pipeline_sub.rglob("*.json")):
                errors.append(f"资源组 {res_name} 的资源目录缺少 pipeline/*.json: assets/{raw_rel}")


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
    parsed_imports: dict[Path, Any] = {}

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
        parsed_imports[import_path] = imported_data
        _collect_i18n_keys(imported_data, referenced_keys)

    _validate_presets(interface_data, parsed_imports, errors)

    for lang, loc_data in locale_maps.items():
        missing = sorted(k for k in referenced_keys if k not in loc_data)
        if missing:
            errors.append(f"语言文件 {lang} 缺少以下文案键: {', '.join(missing)}")

    # 6. Validate default_pipeline.json, resource paths, pipeline graph, rules, and task references
    _validate_resource_paths(root, interface_data, errors)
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
    merged_nodes: dict[str, dict[str, Any]] = {}
    defined_anchors: set[str] = set()
    _collect_pipeline_nodes_and_check_templates(
        root, pipeline_dir, image_dir, errors, merged_nodes, defined_anchors
    )
    global_pipeline_dir = root / "assets" / "resource_global" / "pipeline"
    if global_pipeline_dir.exists():
        _collect_pipeline_nodes_and_check_templates(
            root,
            global_pipeline_dir,
            root / "assets" / "resource_global" / "image",
            errors,
            merged_nodes,
            defined_anchors,
        )

    _validate_pipeline_graph_and_rules(merged_nodes, defined_anchors, errors)
    _validate_tasks_and_overrides(
        root, interface_data, set(merged_nodes.keys()), parsed_imports, errors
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
