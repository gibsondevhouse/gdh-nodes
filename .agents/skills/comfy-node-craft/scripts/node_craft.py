"""GDH Nodes craft CLI: lint, manifest lockfile, session context, and doctor.

Stdlib-only so it runs inside ComfyUI's Python (.venv) with zero extra installs.
Usage from the gdh-nodes repo root:
    python node_craft.py context [--root .]
    python node_craft.py lint [--root .] [--require-schema] [--quiet] [--hook-json]
    python node_craft.py manifest [--root .] [--init | --update | --check]
    python node_craft.py doctor [--root .]
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

V1_FORBIDDEN_ATTRS = {
    "INPUT_TYPES",
    "RETURN_TYPES",
    "RETURN_NAMES",
    "FUNCTION",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
}
LIFECYCLE_METHODS = {
    "define_schema",
    "execute",
    "validate_inputs",
    "fingerprint_inputs",
    "check_lazy_status",
}
INPLACE_TENSOR_METHODS = {
    "add_",
    "sub_",
    "mul_",
    "div_",
    "clamp_",
    "zero_",
    "fill_",
    "copy_",
    "normal_",
    "uniform_",
}
OLD_GDH_SKILLS = [
    "comfyui-frontend-js-widgets",
    "comfyui-node-debugger-and-tester",
    "comfyui-pack-packaging",
    "comfyui-v3-node-builder",
    "gdh-node-creator-review",
    "gdh-node-design",
]
COMFY_ENDPOINTS = (
    "http://127.0.0.1:8188/system_stats",
    "http://127.0.0.1:8000/system_stats",
)


# --------------------------------------------------------------------------- AST lint


def _decorator_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(node, ast.Name):
        names.add(node.id)
    elif isinstance(node, ast.Attribute):
        names.add(node.attr)
    return names


def _is_comfy_node_base(base: ast.expr) -> bool:
    if isinstance(base, ast.Attribute) and base.attr == "ComfyNode":
        return True
    if isinstance(base, ast.Name) and base.id == "ComfyNode":
        return True
    return False


def _read_all_nodes(root: Path) -> tuple[set[str], list[str]]:
    init_path = root / "nodes" / "__init__.py"
    if not init_path.is_file():
        return set(), ["nodes/__init__.py is missing"]
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    names: set[str] = set()
    found = False
    for stmt in tree.body:
        targets = []
        value = None
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets = [stmt.target]
            value = stmt.value
        if any(isinstance(t, ast.Name) and t.id == "ALL_NODES" for t in targets):
            found = True
            if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
                for elt in value.elts:
                    if isinstance(elt, ast.Name):
                        names.add(elt.id)
    if not found:
        return names, ["nodes/__init__.py must define ALL_NODES"]
    return names, []


def _check_init_file(root: Path) -> list[str]:
    init_path = root / "__init__.py"
    if not init_path.is_file():
        return ["__init__.py is missing"]
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "NODE_CLASS_MAPPINGS":
                    errors.append(
                        f"__init__.py:{node.lineno}: Never define NODE_CLASS_MAPPINGS "
                        "(even {{}}); it disables V3 comfy_entrypoint."
                    )
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "NODE_CLASS_MAPPINGS":
                errors.append(
                    f"__init__.py:{node.lineno}: Never define NODE_CLASS_MAPPINGS."
                )
    return errors


def _check_inplace_mutations(tree: ast.AST, rel: str) -> list[str]:
    errors: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
        if node.args.vararg:
            params.add(node.args.vararg.arg)
        if node.args.kwarg:
            params.add(node.args.kwarg.arg)
        has_copy = False
        latent_writes: list[tuple[int, str, str]] = []
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                if child.func.attr == "copy":
                    has_copy = True
                if child.func.attr in INPLACE_TENSOR_METHODS and isinstance(child.func.value, ast.Name):
                    if child.func.value.id in params:
                        errors.append(
                            f"{rel}:{child.lineno}: In-place method .{child.func.attr}() "
                            f"on parameter '{child.func.value.id}' risks corrupting cached ComfyUI tensors."
                        )
            elif isinstance(child, ast.Assign):
                for target in child.targets:
                    if (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Name)
                        and target.value.id in params
                    ):
                        key = target.slice.value if isinstance(target.slice, ast.Constant) else None
                        if key in ("samples", "noise_mask", "batch_index"):
                            latent_writes.append((child.lineno, target.value.id, str(key)))
                        elif key is None and not has_copy:
                            # Subscript write on a parameter tensor (e.g. image[..., 0] = ...)
                            errors.append(
                                f"{rel}:{child.lineno}: In-place subscript write on parameter "
                                f"'{target.value.id}'; clone/copy first."
                            )
        if latent_writes and not has_copy:
            for lineno, var_name, key in latent_writes:
                errors.append(
                    f"{rel}:{lineno}: Mutating '{var_name}[\"{key}\"]' without .copy() "
                    "corrupts ComfyUI's cached LATENT."
                )
    return errors


def ast_lint(root: Path) -> tuple[list[str], dict[str, str]]:
    """Run fast stdlib AST checks across __init__.py, nodes/, and core/.

    Returns (errors, discovered_node_classes_to_relpath).
    """
    errors: list[str] = []
    errors.extend(_check_init_file(root))

    all_nodes, reg_errors = _read_all_nodes(root)
    errors.extend(reg_errors)

    discovered_classes: dict[str, str] = {}
    nodes_dir = root / "nodes"
    if nodes_dir.is_dir():
        for py_file in sorted(nodes_dir.glob("*.py")):
            if py_file.name == "__init__.py":
                continue
            rel = py_file.relative_to(root).as_posix()
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            errors.extend(_check_inplace_mutations(tree, rel))

            for stmt in tree.body:
                if not isinstance(stmt, ast.ClassDef):
                    continue
                is_node_cls = any(_is_comfy_node_base(b) for b in stmt.bases)
                if is_node_cls:
                    discovered_classes[stmt.name] = rel
                    if stmt.name not in all_nodes:
                        errors.append(
                            f"{rel}:{stmt.lineno}: Node class '{stmt.name}' is not listed in "
                            "nodes/__init__.py ALL_NODES."
                        )

                for item in stmt.body:
                    if isinstance(item, ast.Assign):
                        for target in item.targets:
                            if isinstance(target, ast.Name) and target.id in V1_FORBIDDEN_ATTRS:
                                errors.append(
                                    f"{rel}:{item.lineno}: V1 attribute '{target.id}' is forbidden in V3 nodes."
                                )
                    elif isinstance(item, ast.FunctionDef) and item.name in V1_FORBIDDEN_ATTRS:
                        errors.append(
                            f"{rel}:{item.lineno}: V1 method '{item.name}' is forbidden in V3 nodes."
                        )
                    elif is_node_cls and isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if item.name in LIFECYCLE_METHODS:
                            decs = set()
                            for dec in item.decorator_list:
                                decs |= _decorator_names(dec)
                            if "classmethod" not in decs:
                                errors.append(
                                    f"{rel}:{item.lineno}: {stmt.name}.{item.name} must use @classmethod."
                                )
                            args = item.args.posonlyargs + item.args.args
                            if args and args[0].arg == "self":
                                errors.append(
                                    f"{rel}:{item.lineno}: {stmt.name}.{item.name} uses 'self'; use 'cls'."
                                )
                        for child in ast.walk(item):
                            if isinstance(child, ast.Assign):
                                for t in child.targets:
                                    if (
                                        isinstance(t, ast.Attribute)
                                        and isinstance(t.value, ast.Name)
                                        and t.value.id == "self"
                                    ):
                                        errors.append(
                                            f"{rel}:{child.lineno}: Mutable state on 'self.{t.attr}' "
                                            "is forbidden on stateless V3 nodes."
                                        )

    core_dir = root / "core"
    if core_dir.is_dir():
        for py_file in sorted(core_dir.rglob("*.py")):
            if py_file.name == "__init__.py":
                continue
            rel = py_file.relative_to(root).as_posix()
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            errors.extend(_check_inplace_mutations(tree, rel))

    return errors, discovered_classes


# --------------------------------------------------------------------------- Live V3 schema + manifest


def _load_gdh_package(root: Path):
    pkg_name = "gdh_nodes"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    init_path = root / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        init_path,
        submodule_search_locations=[str(root)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {init_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    return module


def _try_import_schemas(root: Path) -> tuple[bool, list[Any], str | None]:
    """Return (available, [(node_cls, schema)], error_message)."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        import comfy_api.latest  # noqa: F401
    except Exception as exc:
        return False, [], f"comfy_api.latest not importable ({exc})"

    try:
        _load_gdh_package(root)
        from gdh_nodes.nodes import ALL_NODES

        out = []
        for cls in ALL_NODES:
            out.append((cls, cls.GET_SCHEMA()))
        return True, out, None
    except Exception as exc:
        return True, [], f"Failed loading gdh_nodes schemas: {exc}"


def _serialize_input(inp: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": inp.id,
        "type": inp.get_io_type(),
        "optional": bool(getattr(inp, "optional", False)),
    }
    options = getattr(inp, "options", None)
    if options and hasattr(options[0], "inputs") and hasattr(options[0], "key"):
        entry["options"] = {
            opt.key: [_serialize_input(sub) for sub in opt.inputs]
            for opt in options
        }
    return entry


def build_manifest_data(schemas: list[tuple[Any, Any]]) -> dict[str, Any]:
    nodes: dict[str, Any] = {}
    for _cls, schema in schemas:
        nodes[schema.node_id] = {
            "category": schema.category,
            "is_dev_only": bool(schema.is_dev_only),
            "is_deprecated": bool(schema.is_deprecated),
            "inputs": [_serialize_input(inp) for inp in (schema.inputs or [])],
            "outputs": [
                {
                    "display_name": out.display_name or out.id or "",
                    "type": out.get_io_type(),
                }
                for out in (schema.outputs or [])
            ],
        }
    return {"version": 1, "nodes": nodes}


def check_schemas_and_manifest(root: Path, schemas: list[tuple[Any, Any]]) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    for cls, schema in schemas:
        nid = schema.node_id
        if not nid or not nid.startswith("GDH_"):
            errors.append(f"{cls.__name__}: node_id '{nid}' must start with 'GDH_'.")
        if nid in seen_ids:
            errors.append(f"{cls.__name__}: duplicate node_id '{nid}'.")
        seen_ids.add(nid)

        if not schema.category or not schema.category.startswith("GDH/"):
            errors.append(f"{nid}: category '{schema.category}' must start with 'GDH/'.")
        if not (schema.description or "").strip():
            errors.append(f"{nid}: schema.description must not be empty.")
        if not schema.search_aliases:
            errors.append(f"{nid}: schema.search_aliases must not be empty.")

        seen_inputs: set[int] = set()
        for top_inp in schema.inputs or []:
            all_inps = top_inp.get_all() if hasattr(top_inp, "get_all") else [top_inp]
            for inp in all_inps:
                if id(inp) in seen_inputs:
                    continue
                seen_inputs.add(id(inp))
                if not (getattr(inp, "tooltip", None) or "").strip():
                    errors.append(f"{nid}.{inp.id}: missing non-empty tooltip.")

    manifest_path = root / "node-manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        live = build_manifest_data(schemas)["nodes"]
        locked = manifest.get("nodes", {})
        for node_id, expected in locked.items():
            if node_id not in live:
                errors.append(
                    f"node-manifest.json: shipped node '{node_id}' was removed/renamed! "
                    "Restore it or mark it is_deprecated=True with io.NodeReplace — never "
                    "regenerate node-manifest.json to silence a failure."
                )
                continue
            actual = live[node_id]
            exp_in = [i["id"] for i in expected.get("inputs", [])]
            act_in = [i["id"] for i in actual.get("inputs", [])]
            if act_in != exp_in:
                errors.append(
                    f"node-manifest.json: '{node_id}' input IDs/order changed "
                    f"({exp_in} -> {act_in}). Never rename/reorder shipped inputs without io.NodeReplace."
                )
            for exp_inp, act_inp in zip(expected.get("inputs", []), actual.get("inputs", [])):
                if "options" in exp_inp:
                    for opt_key, exp_subs in exp_inp["options"].items():
                        act_subs = act_inp.get("options", {}).get(opt_key)
                        if act_subs is None:
                            errors.append(
                                f"node-manifest.json: '{node_id}.{exp_inp['id']}' option '{opt_key}' removed."
                            )
                        else:
                            e_sub_ids = [s["id"] for s in exp_subs]
                            a_sub_ids = [s["id"] for s in act_subs]
                            if a_sub_ids != e_sub_ids:
                                errors.append(
                                    f"node-manifest.json: '{node_id}.{exp_inp['id']}[{opt_key}]' "
                                    f"nested input order changed ({e_sub_ids} -> {a_sub_ids})."
                                )
            exp_out = [o["display_name"] for o in expected.get("outputs", [])]
            act_out = [o["display_name"] for o in actual.get("outputs", [])]
            if act_out != exp_out:
                errors.append(
                    f"node-manifest.json: '{node_id}' outputs changed ({exp_out} -> {act_out})."
                )
    return errors


# --------------------------------------------------------------------------- Subcommands


def _hook_target_relevant() -> bool:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except ValueError:
        payload = {}
    tool_input = payload.get("toolInput") or payload.get("tool_input") or {}
    target = (
        tool_input.get("TargetFile")
        or tool_input.get("Path")
        or tool_input.get("file_path")
        or tool_input.get("path")
        or ""
    )
    norm = target.replace("\\", "/").lower()
    return (
        not target
        or "/nodes/" in norm
        or "/core/" in norm
        or norm.endswith("/__init__.py")
        or norm == "__init__.py"
    )


def cmd_lint(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()

    if args.hook_json or args.hook_claude:
        if not _hook_target_relevant():
            if args.hook_json:
                print("{}")
            return 0
        ast_errors, _ = ast_lint(root)
        if not ast_errors:
            if args.hook_json:
                print("{}")
            return 0
        msg = "node_craft lint findings (fix before finishing):\n- " + "\n- ".join(ast_errors[:10])
        if args.hook_json:
            print(json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}))
            return 0
        print(msg, file=sys.stderr)
        return 2

    errors, _ = ast_lint(root)
    available, schemas, import_err = _try_import_schemas(root)
    if args.require_schema and not available:
        errors.append(f"--require-schema set, but {import_err}")
    elif import_err:
        errors.append(import_err)
    elif available and schemas:
        errors.extend(check_schemas_and_manifest(root, schemas))

    if errors:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    if not args.quiet:
        schema_note = f"{len(schemas)} node schemas + manifest" if available else "AST only (set PYTHONPATH for schema check)"
        print(f"node_craft lint: PASS ({schema_note})")
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    available, schemas, import_err = _try_import_schemas(root)
    if not available or import_err:
        print(f"Cannot inspect schemas: {import_err}", file=sys.stderr)
        return 1

    manifest_path = root / "node-manifest.json"
    if args.init or args.update:
        data = build_manifest_data(schemas)
        manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {manifest_path} ({len(data['nodes'])} nodes).")
        return 0

    # Default / --check
    if not manifest_path.is_file():
        print(f"Missing {manifest_path}; run 'manifest --init' first.", file=sys.stderr)
        return 1
    errors = check_schemas_and_manifest(root, schemas)
    if errors:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    print(f"node-manifest.json: PASS ({len(schemas)} nodes match locked signatures).")
    return 0


def _git_branch(root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(root), "branch", "--show-current"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        return res.stdout.strip() or "(detached)"
    except Exception:
        return "(unknown)"


def _latest_plan_info(root: Path) -> str:
    plans_dir = root / "plans"
    if not plans_dir.is_dir():
        return "none"
    stages = sorted(
        (d for d in plans_dir.iterdir() if d.is_dir() and d.name.startswith("stage-")),
        key=lambda p: p.name,
    )
    if not stages:
        return "none"
    latest = stages[-1]
    unchecked = 0
    for md in latest.glob("phase-*.md"):
        for line in md.read_text(encoding="utf-8").splitlines():
            if re.match(r"^\s*-\s*\[\s\]\s+", line):
                unchecked += 1
    return f"{latest.name} ({unchecked} unchecked phase items)"


def _newest_workflows(root: Path) -> list[str]:
    candidates: list[Path] = []
    wf_local = root / "workflows"
    if wf_local.is_dir():
        candidates.extend(wf_local.glob("*.json"))
    comfy_wf = Path.home() / "Documents" / "ComfyUI" / "user" / "default" / "workflows"
    if comfy_wf.is_dir():
        candidates.extend(comfy_wf.glob("*.json"))
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.as_posix() for p in candidates[:3]]


def _live_comfy_status() -> str:
    for url in COMFY_ENDPOINTS:
        try:
            with urllib.request.urlopen(url, timeout=0.4) as resp:
                if resp.status == 200:
                    return f"running at {url.rsplit('/', 1)[0]}"
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return "not detected on :8188 or :8000"


def cmd_context(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    print(f"=== GDH Nodes Context ({root}) ===")
    print(f"Git branch : {_git_branch(root)}")
    print(f"Latest plan: {_latest_plan_info(root)}")
    print(f"ComfyUI    : {_live_comfy_status()}")

    pack_md = root / "PACK.md"
    if pack_md.is_file():
        print("\n--- PACK.md ---")
        print(pack_md.read_text(encoding="utf-8").strip())
    else:
        print("\n--- PACK.md: MISSING (run phase 4 / create PACK.md) ---")

    ast_errors, discovered = ast_lint(root)
    available, schemas, import_err = _try_import_schemas(root)
    print("\n--- Registered Nodes ---")
    if available and schemas:
        for _cls, s in schemas:
            all_inps = []
            seen = set()
            for top in s.inputs or []:
                for sub in (top.get_all() if hasattr(top, "get_all") else [top]):
                    if id(sub) not in seen:
                        seen.add(id(sub))
                        all_inps.append(sub)
            missing_tt = [i.id for i in all_inps if not (getattr(i, "tooltip", None) or "").strip()]
            flags = []
            if s.is_dev_only:
                flags.append("dev_only")
            if s.is_deprecated:
                flags.append("deprecated")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            tt_note = f" | missing tooltips: {missing_tt}" if missing_tt else ""
            alias_note = "" if s.search_aliases else " | MISSING search_aliases"
            print(
                f"  - {s.node_id} ({s.category}){flag_str}: "
                f"{len(s.inputs or [])} in, {len(s.outputs or [])} out{tt_note}{alias_note}"
            )
    else:
        print(f"  (Schema load skipped: {import_err})")
        for cls_name, rel in sorted(discovered.items()):
            print(f"  - {cls_name} ({rel})")

    wfs = _newest_workflows(root)
    print("\n--- Newest Workflows ---")
    if wfs:
        for w in wfs:
            print(f"  - {w}")
    else:
        print("  - none found")

    all_errors = list(ast_errors)
    if available and schemas:
        all_errors.extend(check_schemas_and_manifest(root, schemas))
    print("\n--- Lint Summary ---")
    if all_errors:
        for err in all_errors:
            print(f"  [WARN/FAIL] {err}")
    else:
        print("  PASS (0 issues)")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    issues: list[str] = []

    skills_dir = root / ".agents" / "skills"
    if not (skills_dir / "comfy-node-craft" / "SKILL.md").is_file():
        issues.append("Missing .agents/skills/comfy-node-craft/SKILL.md (run sync.py push gdh-nodes --apply).")
    for old in OLD_GDH_SKILLS:
        if (skills_dir / old).exists():
            issues.append(f"Old split skill still present in .agents/skills/{old} — remove it so comfy-node-craft owns routing.")

    hooks_file = root / ".agents" / "hooks.json"
    if hooks_file.is_file():
        try:
            json.loads(hooks_file.read_text(encoding="utf-8"))
        except ValueError as exc:
            issues.append(f".agents/hooks.json is invalid JSON: {exc}")
    else:
        issues.append("Missing .agents/hooks.json (post-edit lint hook not installed).")

    ast_errors, _ = ast_lint(root)
    issues.extend(ast_errors)

    available, schemas, import_err = _try_import_schemas(root)
    if not available or import_err:
        issues.append(f"Schema check unavailable: {import_err}")
    else:
        if not (root / "node-manifest.json").is_file():
            issues.append("Missing node-manifest.json (run node_craft.py manifest --init).")
        issues.extend(check_schemas_and_manifest(root, schemas))

        pack_md = root / "PACK.md"
        if not pack_md.is_file():
            issues.append("Missing PACK.md at repo root.")
        else:
            pack_text = pack_md.read_text(encoding="utf-8")
            for _cls, s in schemas:
                if s.node_id not in pack_text:
                    issues.append(f"PACK.md does not mention registered node '{s.node_id}'.")

    if issues:
        print(f"node_craft doctor: {len(issues)} issue(s) found:")
        for item in issues:
            print(f"  - {item}")
        return 1
    print("node_craft doctor: PASS (skill, hooks, PACK.md, schemas, and node-manifest.json are healthy).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GDH Nodes craft CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ctx = sub.add_parser("context", help="Print pack context for the current session")
    p_ctx.add_argument("--root", default=".", help="gdh-nodes repo root")

    p_lint = sub.add_parser("lint", help="Run AST, V3 schema, and manifest checks")
    p_lint.add_argument("--root", default=".", help="gdh-nodes repo root")
    p_lint.add_argument("--require-schema", action="store_true", help="Fail if comfy_api.latest cannot be imported")
    p_lint.add_argument("--quiet", action="store_true", help="Print nothing on pass")
    p_lint.add_argument("--hook-json", action="store_true", help="Antigravity PostToolUse JSON hook mode")
    p_lint.add_argument("--hook-claude", action="store_true", help="Claude Code PostToolUse hook mode (exit 2 on findings)")

    p_man = sub.add_parser("manifest", help="Manage node-manifest.json workflow lockfile")
    p_man.add_argument("--root", default=".", help="gdh-nodes repo root")
    p_man.add_argument("--init", action="store_true")
    p_man.add_argument("--update", action="store_true")
    p_man.add_argument("--check", action="store_true")

    p_doc = sub.add_parser("doctor", help="Check skill, PACK.md, manifest, and hooks for drift")
    p_doc.add_argument("--root", default=".", help="gdh-nodes repo root")

    args = parser.parse_args(argv)
    if args.cmd == "context":
        return cmd_context(args)
    if args.cmd == "lint":
        return cmd_lint(args)
    if args.cmd == "manifest":
        return cmd_manifest(args)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
