# Judgment Calls for Comfy Node Craft

Evidence-backed judgment calls harvested from Skill Monger teardowns (`Comfy-Org/comfy-mcp` and `ltdrdata/ComfyUI-Impact-Pack`), applied to `gdh-nodes`.

## 1. Who owns this behavior?
- **Default agent move:** Builds the requested feature inside whatever node or file is open.
- **Better call:** Ask whether core ComfyUI, an existing pack, or `gdh-nodes` owns the job. If a core node or subgraph already handles it, say so and refuse to build a redundant node.
- **Evidence:** `Comfy-Org/comfy-mcp` `AGENTS.md` lines 16-29.

## 2. Never regenerate a failing manifest or snapshot
- **Default agent move:** Updates the expected JSON snapshot (`node-manifest.json`) so the test suite turns green.
- **Better call:** Fix the node regression, or keep the old schema deprecated and register an `io.NodeReplace` migration. Never overwrite `node-manifest.json` to silence a failure.
- **Evidence:** `ltdrdata/ComfyUI-Impact-Pack` `AGENTS.md` lines 18-22; commit `31692344` (reverted `inpaint_model` -> `inpainting_model` rename).

## 3. Who does this change make worse?
- **Default agent move:** Ships a broad refactor or breaks older workflows/versions because the new behavior looks cleaner.
- **Better call:** Narrow the change until existing saved workflows and supported ComfyUI builds are unharmed, and add a test for each side.
- **Evidence:** `Comfy-Org/comfy-mcp` PR #291.

## 4. Try it, don't trust the docs
- **Default agent move:** Copies API names or defaults from memory or older docs.
- **Better call:** Verify exact V3 types and behavior against `resources/ComfyUI/comfy_api/latest/_io.py` or `comfy --json knowledge authoring` and record the verified behavior in tests/notes.
- **Evidence:** `Comfy-Org/comfy-mcp` commit `42cf0d1` (PR #221); `gdh-nodes` `web/sdxl_loader.js` version note (`1933917`).

## 5. Never silently mutate cached inputs or swallow bad states
- **Default agent move:** Mutates `latent["noise_mask"]` or input lists in place, or silently falls back when inputs mismatch.
- **Better call:** Copy inputs before modifying, clean up temporary state in `try ... finally`, and either fail early with an input-named fix or emit an explicit warning.
- **Evidence:** `ltdrdata/ComfyUI-Impact-Pack` commit `4c878bb8` (`tests/test_node_inputs.py`); `modules/impact/node_base.py` lines 16-21.

## 6. No new dependencies for optional or rare helpers
- **Default agent move:** Adds a PyPI dependency to `requirements.txt` / `pyproject.toml`.
- **Better call:** Use ComfyUI-bundled libraries (`torch`, `numpy`, `Pillow`, `scipy`, `einops`) and never run `pip install` without explicit user approval.
- **Evidence:** `ltdrdata/ComfyUI-Impact-Pack` `core.py` lines 36-41; `Comfy-Org/comfy-mcp` `pyproject.toml` lines 54-72.
