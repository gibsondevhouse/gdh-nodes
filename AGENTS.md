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

## Naming & Workflow Compatibility

- **Unique IDs & categories:**
  - Prefix every `node_id` with `GDH_` (e.g., `GDH_ImageResize`).
  - Set `category` under `GDH/...` (e.g., `GDH/Image`, `GDH/Text`).
  - Add a clear `description`, `search_aliases`, and a `tooltip` on every input.
- **Protect saved workflows:** Never rename a shipped `node_id`, rename input IDs, or reorder inputs/outputs on existing nodes without asking the user first. When migrating or renaming an existing node, use `io.NodeReplace` + `Schema(is_deprecated=True)` instead of silently breaking saved JSON workflows.

## ComfyUI Tensor & Data Contracts

- **`IMAGE`:** `torch.Tensor` with shape `[B, H, W, C]`, `float32` in `[0.0, 1.0]`. Always handle batch sizes `B >= 2` and both 3-channel RGB and 4-channel RGBA without mutating input tensors in place.
- **`MASK`:** `torch.Tensor` with shape `[B, H, W]`, `float32` in `[0.0, 1.0]`. Preserve the leading batch dimension even when `B == 1`.
- **`LATENT`:** `dict` containing `"samples"` (`[B, C, H, W]`) and optional `"noise_mask"` / `"batch_index"`. Always shallow-copy (`out = latent.copy()`) before replacing `"samples"` so upstream cached latents are never mutated.

## Environment Safety

- **Never run `pip install` without explicit user approval.** Prefer packages already shipped in ComfyUI's `.venv` (`torch`, `numpy`, `Pillow`, `scipy`, etc.).
- **Never pin or upgrade `torch`, `torchvision`, `torchaudio`, or `numpy`** in `requirements.txt` or `pyproject.toml`.

## Verification Rule

After any code edit, always run the fast test suite before asking the user to restart ComfyUI:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\test.ps1
```

## Docs, Local Plans & Git Workflow

- **`docs/`** is tracked in Git for permanent, public documentation.
- **`plans/`** is gitignored and holds local development plans following the integration-branch workflow (see `plans/README.md`):
  - **Stage** (`plans/stage-NN-<slug>/STAGE.md`) = integration branch `stage/NN-<slug>` + 1 PR into `master`.
  - **Phase** (`plans/stage-NN-<slug>/phase-MM-<slug>.md`) = branch `stage/NN-phase-MM-<slug>` created off the stage branch and merged back into the stage branch (`git merge --no-ff`).
  - **Checklist item** = 1 commit on the phase branch (mark `[x]` in the phase file after committing).

## Workspace Skills

Four specialized skills live in `.agents/skills/` (mirrored at `.claude/skills/`):

1. `comfyui-v3-node-builder` — Creating/modifying V3 nodes, schemas, and tensor helpers.
2. `comfyui-node-debugger-and-tester` — Fast `unittest` checks, schema/batch verification, and bug lookup.
3. `comfyui-frontend-js-widgets` — Deciding if JS is needed, `WEB_DIRECTORY`, `app.registerExtension`, and `PromptServer` routes.
4. `comfyui-pack-packaging` — `pyproject.toml`, `requirements.txt`, safe `io.NodeReplace` deprecations, and Git hygiene.
