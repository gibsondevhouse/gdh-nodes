---
name: comfyui-node-debugger-and-tester
description: "Test, validate, and troubleshoot ComfyUI V3 custom nodes in gdh-nodes without blindly restarting ComfyUI. USE FOR: running unit tests, debugging node import failures, node missing from search, tensor shape/device mismatches, caching bugs, or checking live ComfyUI /object_info. DO NOT USE FOR: authoring brand-new node schemas from scratch (use comfyui-v3-node-builder) or packaging/releases (use comfyui-pack-packaging)."
metadata:
  version: "1.0.0"
---

# ComfyUI Node Debugger & Tester (`gdh-nodes`)

Use this skill to catch bugs in ~1 second via `unittest` before restarting ComfyUI, and to diagnose nodes that fail to load or behave unexpectedly.

## Fast 1-Second Test Loop

Always run the project test script after any code edit:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\test.ps1
```

What `scripts\test.ps1` does:
- Sets `PYTHONPATH` to `C:\Users\chris\AppData\Local\Programs\ComfyUI\resources\ComfyUI` (leaving ComfyUI's `nodes.py` and `tests/` unshadowed).
- Runs `C:\Users\chris\Documents\ComfyUI\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
- Verifies `__init__.py` loads cleanly as a ComfyUI V3 extension, `GET_SCHEMA()` passes for every node, and `core/` + `execute()` handle real tensor shapes.

## Writing Standalone Node Tests

You do **not** need a running ComfyUI server to test V3 nodes:
1. Start each test file with `from helpers import load_gdh_package; load_gdh_package()` and import modules as `from gdh_nodes.core.<mod> import ...` and `from gdh_nodes.nodes.<mod> import ...` so tests mirror ComfyUI's package loading and never collide with ComfyUI's `nodes.py` or `tests/`.
2. Test pure math/helpers directly in `core/` with synthetic `torch.rand(2, 16, 16, 3)` (batch >= 2) and `torch.rand(2, 16, 16, 4)` (RGBA) tensors.
3. Test `NodeClass.GET_SCHEMA()` to confirm schema serialization succeeds.
4. Test `NodeClass.execute(...)` directly and check `result.args` (the output tuple inside `io.NodeOutput`).
5. Assert inputs are never mutated (`torch.equal(inp, inp_before)` or `out_latent is not in_latent`).

## Common V3 Bug Lookup Table

| Symptom | Likely Cause | Fix |
|---|---|---|
| Node pack loads with 0 nodes or V3 nodes never appear | `NODE_CLASS_MAPPINGS` was defined (even `{}`) in `__init__.py` | Remove `NODE_CLASS_MAPPINGS` completely so ComfyUI hits `elif hasattr(module, "comfy_entrypoint")` |
| `TypeError` calling `define_schema` or `execute` | Missing `@classmethod` or using `self` instead of `cls` | Add `@classmethod` and change `self` to `cls` |
| Works for 1 image, crashes in batch workflows | Code assumed `B == 1` or called `.squeeze()` dropping batch dim | Loop over `range(tensor.shape[0])` or preserve `[B, H, W, C]` / `[B, H, W]` |
| Colors look weird or node crashes on PNG with transparency | Assumed 3 channels (`RGB`) when input is 4-channel `RGBA` | Check `image.shape[-1] == 4` and preserve alpha `[..., 3:4]` |
| Upstream nodes behave weirdly after running your latent node | Mutated `latent["samples"]` in place | Always do `out = latent.copy(); out["samples"] = ...` |
| Preview/Save node never runs | Missing `is_output_node=True` in `io.Schema(...)` | Set `is_output_node=True` on sink/output nodes |
| Node won't re-run when external file/seed changes | Same inputs cached by ComfyUI | Implement `@classmethod def fingerprint_inputs(cls, ...)` or set `not_idempotent=True` |
| Lazy input arrives as `None` even when connected | Expected before `check_lazy_status` requests it | Return its input ID string from `check_lazy_status`; use `MISSING = object()` default to distinguish unconnected vs unevaluated |
| ComfyUI Desktop doesn't see `gdh-nodes` at all | Junction missing or named `.disabled` | Run `scripts\setup_links.ps1` and check `C:\Users\chris\Documents\ComfyUI\custom_nodes\gdh-nodes` |

## Checking a Running ComfyUI Server

When ComfyUI Desktop is running locally (default port `8188` or `8000` depending on Desktop settings), you can verify your nodes are registered by inspecting the startup console for `Import times for custom nodes:` (look for `gdh-nodes` without `(IMPORT FAILED)`) or querying `/object_info/GDH_YourNodeId` on the active local server URL.
