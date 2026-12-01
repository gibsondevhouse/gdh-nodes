---
name: comfyui-pack-packaging
description: "Manage gdh-nodes packaging, dependencies, safe node renames/deprecations, and workspace links. USE FOR: updating pyproject.toml or requirements.txt, safely deprecating or migrating an existing node with io.NodeReplace without breaking saved workflows, managing junctions, or preparing Git commits/releases. DO NOT USE FOR: writing node execution logic (use comfyui-v3-node-builder)."
metadata:
  version: "1.0.0"
---

# ComfyUI Pack Packaging & Safe Evolution (`gdh-nodes`)

## 1. Dependencies (`requirements.txt` & `pyproject.toml`)

- **Prefer built-in / ComfyUI-bundled libraries** (`torch`, `numpy`, `Pillow`, `scipy`, `einops`) before adding anything new.
- **Never run `pip install` without explicit user approval.**
- **Never pin or override `torch`, `torchvision`, `torchaudio`, or `numpy`** in `requirements.txt` or `pyproject.toml`—doing so can break ComfyUI Desktop's shared `.venv`.
- Keep `[tool.comfy]` in `pyproject.toml` accurate (`PublisherId`, `DisplayName`, `Icon`, and `web` if using `web/`).

## 2. Safely Renaming or Deprecating a Node (No Broken Workflows!)

Once you've used a node in real ComfyUI workflows, changing its `node_id` or renaming an input ID directly will break those saved `.json` / `.png` workflows.

Instead, use ComfyUI V3's built-in replacement mechanism (`io.NodeReplace` + `ComfyAPI().node_replacement.register(...)`):

1. Mark the old node with `is_deprecated=True` in its `io.Schema(...)` (or keep a compatibility alias while migrating).
2. Register a replacement mapping in `GDHNodesExtension.on_load()`:
   ```python
   from typing_extensions import override
   from comfy_api.latest import ComfyAPI, ComfyExtension, io


   class GDHNodesExtension(ComfyExtension):
       @override
       async def on_load(self) -> None:
           await ComfyAPI().node_replacement.register(
               io.NodeReplace(
                   new_node_id="GDH_NewNodeName",
                   old_node_id="GDH_OldNodeName",
                   input_mapping=[
                       io.NodeReplace.InputMapOldId(
                           new_id="new_input_name",
                           old_id="old_input_name",
                       ),
                   ],
                   output_mapping=[
                       io.NodeReplace.OutputMap(new_idx=0, old_idx=0),
                   ],
               )
           )
   ```
3. Run `scripts\test.ps1` and verify your saved workflows in `workflows/` still load cleanly.

## 3. Links, Toggling & Git Hygiene

- Recreate or verify both NTFS junctions anytime via:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\setup_links.ps1
  ```
- Never run `Remove-Item -Recurse` on a junction! To unlink safely, delete the junction in File Explorer or run `cmd /c rmdir "<junction_path>"`.
- To temporarily disable the pack in ComfyUI without deleting code, rename `C:\Users\chris\Documents\ComfyUI\custom_nodes\gdh-nodes` to `gdh-nodes.disabled`.
- Commit each working milestone in Git so you always have a clean rollback point.
