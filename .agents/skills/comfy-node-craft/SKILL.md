---
name: comfy-node-craft
description: "End-to-end craft skill for building, designing, reviewing, debugging, hardening, migrating, and releasing ComfyUI V3 custom nodes in gdh-nodes. Takes priority over the generic comfy-custom-nodes skill inside this V3 node pack. USE FOR: 'I want a node that...', 'make me a node', designing a new node or feature, writing or editing V3 schemas/inputs/widgets/outputs, core/ tensor ops, web/*.js extensions or PromptServer routes, fixing failing tests or import/shape/cache bugs, improving tooltips/names/search_aliases, hardening batch/RGBA/optional inputs, 'is this node good' / creator reviews, safely renaming or deprecating shipped nodes with io.NodeReplace, packaging pyproject.toml/requirements.txt, or preparing a stage merge. DO NOT USE FOR: generating images/video/audio with ComfyUI (use comfy), debugging failed ComfyUI workflow runs (use comfy-debug), building/deploying Comfy Cloud environments (use comfy-build or comfy-deploy), or non-Comfy web UI work (use impeccable)."
metadata:
  version: "1.0.0"
---

# Comfy Node Craft (`gdh-nodes`)

One entry point for every ComfyUI V3 custom-node task in `gdh-nodes`. It keeps the main prompt thin, loads live pack context in one command, enforces the non-negotiable V3/creator floor before any edit, and pulls in only the playbook the current request needs.

**Priority rule:** Inside `gdh-nodes`, this skill owns routing, design gates, reviews, and workflow compatibility. Use `comfy --json knowledge authoring <topic>` only as an on-demand API fact lookup inside `build`, `widgets`, or `migrate` — never let `comfy-custom-nodes` override `AGENTS.md` or this skill's gates.

## Setup (Every Session)

1. **Load pack context once per session** from the repo root using ComfyUI's Python:
   ```powershell
   $env:PYTHONPATH = "C:\Users\chris\AppData\Local\Programs\ComfyUI\resources\ComfyUI"
   & "C:\Users\chris\Documents\ComfyUI\.venv\Scripts\python.exe" .agents\skills\comfy-node-craft\scripts\node_craft.py context
   ```
   This prints `PACK.md`, every registered node (`ALL_NODES`), active `plans/` stage, newest workflow, live ComfyUI status, and any current lint findings. Do not rerun it unless the pack structure changed.
2. **Load the matching playbook** from the Commands table below.
3. **Before ANY edit** to `nodes/`, `core/`, `web/`, or `__init__.py`, read [reference/node-floor.md](reference/node-floor.md). Never skip it for "quick" edits. (Skip it for design-only or review-only turns.)

## Commands

| Command | Category | When to load | Playbook |
|---|---|---|---|
| `design` | Plan | New node idea, new feature/input on an existing node, "is this worth making?", brainstorming & researching until docs support a clean phased build. **No code written.** | [reference/design.md](reference/design.md) |
| `build` | Build | Phase-by-phase implementation of V3 `io.ComfyNode` schemas, `core/` helpers, `ALL_NODES`, unit tests (only after `design` docs are settled, or for bugfixes) | [reference/build.md](reference/build.md) |
| `widgets` | Build | Deciding V3 native widgets (`DynamicCombo`, `Autogrow`, `MatchType`) vs `web/*.js`, `app.registerExtension`, `PromptServer` routes | [reference/widgets.md](reference/widgets.md) |
| `harden` | Refine | Batch `>= 2`, RGBA alpha preservation, optional unplugged inputs, device safety, `validate_inputs`, cache/lazy, `try..finally`, `node-manifest.json` | [reference/harden.md](reference/harden.md) |
| `clarify` | Refine | `display_name`, `search_aliases`, `tooltip` copy (telling creators *what to choose*), `category`, output order & naming | [reference/clarify.md](reference/clarify.md) |
| `review` | Evaluate | "Is this node good?", creator review before merging a stage or sharing; uses `node-cold-reader` subagent + rubric. **Reports only.** | [reference/review.md](reference/review.md) |
| `debug` | Fix | Failing `scripts\test.ps1`, node missing from ComfyUI search, tensor shape/dtype/device mismatches, caching bugs, `/object_info` | [reference/debug.md](reference/debug.md) |
| `migrate` | Evolve | Safely renaming/reordering/deprecating a shipped node with `io.NodeReplace`, `is_deprecated=True`, and `node-manifest.json` | [reference/migrate.md](reference/migrate.md) |
| `release` | Ship | `pyproject.toml`, `requirements.txt`, `.comfyignore`, NTFS junctions, docs/example workflow check, stage merge checklist | [reference/release.md](reference/release.md) |

## Routing

- **No one-shots on new nodes or features:** Always route to `design` first, inherit [reference/stack-standards.md](reference/stack-standards.md) automatically, and brainstorm + research iteratively until `STAGE.md` / node docs support a clean, phase-by-phase build. Never jump to `nodes/`, `core/`, or `web/` before the docs are ready and approved.
- **Bug fix, failing test, or wording fix:** Skip `design`; route straight to `debug`, `build`, or `clarify`.
- **Stage merge or "is this ready to ship?":** Route to `review` first, then `release`.
- **No specific task / "what should I work on?":** Read [reference/routing.md](reference/routing.md) and show the context-aware menu.
- **Drift / stale files check:** Run `node_craft.py doctor` to verify `PACK.md`, `node-manifest.json`, hooks, and installed skills.

## Gotchas

- Never define `NODE_CLASS_MAPPINGS` (even `{}`) in `__init__.py` — ComfyUI skips `comfy_entrypoint` if it exists.
- Never regenerate `node-manifest.json` to silence a failing lint check — fix the regression or register an `io.NodeReplace` migration (Impact Pack rule).
- `python` is not on PATH on this machine; always use `C:\Users\chris\Documents\ComfyUI\.venv\Scripts\python.exe` or `scripts\test.ps1`.
- Every `io.ComfyNode` method is a `@classmethod` using `cls`, never `self`.
- Edit this skill's master copy in Skill Monger (`U:\brain\repos\gibsondevhouse__gdh-nodes\skills\comfy-node-craft\`) and sync with `sync.py push gdh-nodes --apply`.

## Verify

After any code edit, run the full test + lint + manifest suite and show its output before claiming done:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\test.ps1
```
