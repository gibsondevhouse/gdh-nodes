---
name: comfyui-v3-node-builder
description: "Build or modify ComfyUI custom nodes in gdh-nodes using the modern ComfyUI V3 API (comfy_api.latest). USE FOR: creating a new custom node, editing node inputs/outputs/widgets, converting V1 nodes to V3, working with IMAGE/MASK/LATENT/STRING/Combo or dynamic inputs (DynamicCombo, Autogrow, MatchType). DO NOT USE FOR: frontend JS widgets (use comfyui-frontend-js-widgets) or debugging test/runtime crashes (use comfyui-node-debugger-and-tester)."
metadata:
  version: "1.0.0"
---

# ComfyUI V3 Node Builder (`gdh-nodes`)

Use this skill whenever adding a new node or modifying an existing node in `Z:\z-dev\tools\gdh-nodes`.

## Core Rules (Read First)

1. **V3 API only (`comfy_api.latest`)**: Never write V1 `INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, or `NODE_CLASS_MAPPINGS`.
2. **Never define `NODE_CLASS_MAPPINGS` in `__init__.py`** (not even `{}`): ComfyUI's `nodes.py` checks `NODE_CLASS_MAPPINGS` first and silently skips `comfy_entrypoint` if it exists.
3. **Split `core/` and `nodes/`**:
   - Put reusable math, image/mask/latent transforms, and string parsing in `core/` as plain Python/PyTorch functions.
   - Put thin `io.ComfyNode` wrappers in `nodes/` that call `core/`.
4. **Register every new node in `nodes/__init__.py` (`ALL_NODES`)** so `GDHNodesExtension.get_node_list()` picks it up.
5. **Preserve saved workflows**: Never rename an existing `node_id` or rename/reorder existing inputs on a shipped node without asking the user.

## Step-by-Step Procedure

1. **Read references as needed**:
   - For exact V3 input/output types, `Schema` flags, `Hidden`, `ui.*`, and lifecycle methods: read [v3-api-cheatsheet.md](./references/v3-api-cheatsheet.md).
   - For tensor shapes, RGB/RGBA, batch handling, masks, latents, and device safety: read [tensor-contracts.md](./references/tensor-contracts.md).
2. **Implement pure logic in `core/<topic>.py`**:
   - Keep functions stateless, validate tensor shapes, and never mutate inputs in place.
3. **Create or update the V3 node wrapper in `nodes/<topic>_nodes.py`**:
   ```python
   from comfy_api.latest import io
   from ..core.my_ops import my_helper


   class GDHMyNode(io.ComfyNode):
       @classmethod
       def define_schema(cls) -> io.Schema:
           return io.Schema(
               node_id="GDH_MyNode",
               display_name="GDH My Node",
               category="GDH/Category",
               description="Clear one-sentence description of what this node does.",
               search_aliases=["my node", "gdh helper"],
               inputs=[
                   io.Image.Input("image", tooltip="Input image batch."),
               ],
               outputs=[
                   io.Image.Output(display_name="image"),
               ],
           )

       @classmethod
       def execute(cls, image) -> io.NodeOutput:
           result = my_helper(image)
           return io.NodeOutput(result)
   ```
4. **Export the node** in `nodes/__init__.py` by appending it to `ALL_NODES`.
5. **Write unit tests in `tests/`** covering:
   - Schema validity (`GET_SCHEMA()`).
   - Batch size `>= 2` (and RGBA if it processes `IMAGE`).
   - Non-mutation of input tensors / `LATENT` dicts.
6. **Verify before finishing**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\test.ps1
   ```

## Beginner Quality Checklist

- [ ] `node_id` starts with `GDH_` (globally unique) and `display_name` is human-friendly.
- [ ] `category` starts with `GDH/` (e.g., `GDH/Image`, `GDH/Text`, `GDH/Latent`).
- [ ] Every input has a helpful `tooltip=...`.
- [ ] All node methods (`define_schema`, `execute`, `validate_inputs`, `fingerprint_inputs`, `check_lazy_status`) use `@classmethod` and `cls` (never `self`).
- [ ] Every `core/` helper handles batches (`B >= 2`) and returns new tensors/dicts rather than mutating inputs.
