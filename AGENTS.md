# GDH Nodes — Developer & AI Agent Rules

This file is the canonical instruction set for both Antigravity and Claude Code (`CLAUDE.md` imports this file).

## Local Environment Paths

- **Workspace root:** `Z:\z-dev\tools\gdh-nodes`
- **ComfyUI Python `.venv`:** `C:\Users\chris\Documents\ComfyUI\.venv\Scripts\python.exe`
- **ComfyUI core source:** `C:\Users\chris\AppData\Local\Programs\ComfyUI\resources\ComfyUI`
- **ComfyUI custom_nodes link:** `C:\Users\chris\Documents\ComfyUI\custom_nodes\gdh-nodes` (NTFS junction to workspace root)
- **Official V3 node reference:** `C:\Users\chris\AppData\Local\Programs\ComfyUI\resources\ComfyUI\custom_nodes\example_node.py.example`

## Architecture & V3 Rules

- **Use ComfyUI V3 (`comfy_api.latest`) exclusively.** Do not write V1 `INPUT_TYPES` / `RETURN_TYPES` / `FUNCTION` nodes.
- **NEVER define `NODE_CLASS_MAPPINGS` (even `{}`) in `__init__.py`.** ComfyUI's `nodes.py` checks `if hasattr(module, "NODE_CLASS_MAPPINGS")` first and skips `comfy_entrypoint` if it exists.
- **Keep `core/` separate from `nodes/`:**
  - Put reusable image, mask, latent, text, and math logic in `core/` as pure Python/PyTorch functions.
  - Keep `nodes/` as thin `io.ComfyNode` wrappers (`define_schema` + `execute`) that call `core/`.
  - Register every new node class in `nodes/__init__.py` (`ALL_NODES`), which `__init__.py` loads via `GDHNodesExtension.get_node_list()`.
- **Stateless `@classmethod` execution:** V3 nodes use `@classmethod` methods (`define_schema`, `execute`, `validate_inputs`, `fingerprint_inputs`, `check_lazy_status`). Do not store mutable state on `self`.

## Design Before Build (No One-Shots)

- **Never one-shot a new node or feature, and never build the bare minimum by default.** Any request for a new node or a new feature on an existing node starts in `comfy-node-craft` (`reference/design.md`). Inherit settled stack choices automatically from `.agents/skills/comfy-node-craft/reference/stack-standards.md` so we don't re-debate solved basics, and brainstorm + research iteratively until `plans/stage-NN-<slug>/STAGE.md` (and the node's doc contract) is clear enough to drive a clean, phased build. Do not edit `nodes/`, `core/`, or `web/` until the docs are ready and the user approves moving to build.
- **Give advice the user did not ask for.** Every design comes with at least five suggestions, their costs, three levels, and a recommendation. If the node is not worth making, say so and say what to do instead.
- **Before a stage merges, run `comfy-node-craft` review** (`reference/review.md` + `node-cold-reader` agent) on each node it touched and show the user the report.
- The quality floor and 10-point bar live in `.agents/skills/comfy-node-craft/reference/node-floor.md`. Read it immediately before any edit to `nodes/`, `core/`, `web/`, or `__init__.py`. When the user corrects a design choice twice, add it to the floor (and to `node_craft.py` if a script can check it).
- Bug fixes, test fixes and wording changes skip the design step.

## Naming & Workflow Compatibility

- **Unique IDs & categories:**
  - Prefix every `node_id` with `GDH_` (e.g., `GDH_ImageResize`).
  - Set `category` under `GDH/...` (e.g., `GDH/Image`, `GDH/Text`).
  - Add a clear `description`, `search_aliases`, and a `tooltip` on every input.
- **Protect saved workflows:** `node-manifest.json` locks every shipped `node_id`, input ID/order, and output. Never rename a shipped `node_id`, rename input IDs, or reorder inputs/outputs on existing nodes without `io.NodeReplace` + `Schema(is_deprecated=True)` (`reference/migrate.md`). Never regenerate `node-manifest.json` to silence a failing check.

## ComfyUI Tensor & Data Contracts

- **`IMAGE`:** `torch.Tensor` with shape `[B, H, W, C]`, `float32` in `[0.0, 1.0]`. Always handle batch sizes `B >= 2` and both 3-channel RGB and 4-channel RGBA without mutating input tensors in place.
- **`MASK`:** `torch.Tensor` with shape `[B, H, W]`, `float32` in `[0.0, 1.0]`. Preserve the leading batch dimension even when `B == 1`.
- **`LATENT`:** `dict` containing `"samples"` (`[B, C, H, W]`) and optional `"noise_mask"` / `"batch_index"`. Always shallow-copy (`out = latent.copy()`) before replacing `"samples"` so upstream cached latents are never mutated.

## Environment Safety

- **Never run `pip install` without explicit user approval.** Prefer packages already shipped in ComfyUI's `.venv` (`torch`, `numpy`, `Pillow`, `scipy`, etc.).
- **Never pin or upgrade `torch`, `torchvision`, `torchaudio`, or `numpy`** in `requirements.txt` or `pyproject.toml`.

## Verification Rule

After any code edit, always run the fast test + lint + manifest suite before asking the user to restart ComfyUI:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\test.ps1
```

## Docs, Local Plans & Git Workflow

- **`docs/`** is tracked in Git for permanent, public documentation, and **`PACK.md`** holds the durable pack brief.
- **`plans/`** is gitignored and holds local development plans following the integration-branch workflow (see `plans/README.md`):
  - **Stage** (`plans/stage-NN-<slug>/STAGE.md`) = integration branch `stage/NN-<slug>` + 1 PR into `master`.
  - **Phase** (`plans/stage-NN-<slug>/phase-MM-<slug>.md`) = branch `stage/NN-phase-MM-<slug>` created off the stage branch and merged back into the stage branch (`git merge --no-ff`).
  - **Checklist item** = 1 commit on the phase branch (mark `[x]` in the phase file after committing).

## Workspace Skill & Agent

All ComfyUI custom-node work in this repo is routed through one unified skill in `.agents/skills/` (mirrored at `.claude/skills/`), taking priority over the generic `comfy-custom-nodes` skill:

- **`comfy-node-craft`** — Router + `scripts/node_craft.py` (`context | lint | manifest | doctor`) + on-demand playbooks (`design`, `build`, `widgets`, `harden`, `clarify`, `review`, `debug`, `migrate`, `release`) + `reference/node-floor.md`.
- **`node-cold-reader`** (`.claude/agents/node-cold-reader.md`) — Read-only subagent used during `review` for an unspoiled schema-first cold read.
