# Safe Node Migration (`comfy-node-craft migrate`)

Use whenever renaming a shipped `node_id`, renaming or removing input IDs, or replacing a node without breaking saved `.json` / `.png` workflows.

## Before you start

- Read [node-floor.md](node-floor.md) (especially §7: Saved workflows keep working, and Impact Pack's rule: **never regenerate `node-manifest.json` to silence a failure**).
- For upstream migration details, query:
  ```powershell
  comfy --json knowledge authoring v1-to-v3-migration --api-generation v3
  ```

## Procedure (`io.NodeReplace`)

1. **Keep the old node deprecated (or keep a compatibility alias) while migrating:**
   - Set `is_deprecated=True` in the old node's `io.Schema(...)`.
2. **Register a replacement mapping in `GDHNodesExtension.on_load()`** (`__init__.py`):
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
                   old_widget_ids=["old_widget_1", "old_widget_2"],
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
   *(Verified against `resources/ComfyUI/comfy_api/latest/_io.py` lines 2087-2146: `old_widget_ids` maps positional `widgets_values` indices from older JSON workflows to input IDs!)*
3. **Update `node-manifest.json` explicitly** after `io.NodeReplace` is registered and tested:
   ```powershell
   $env:PYTHONPATH = "C:\Users\chris\AppData\Local\Programs\ComfyUI\resources\ComfyUI"
   & "C:\Users\chris\Documents\ComfyUI\.venv\Scripts\python.exe" .agents\skills\comfy-node-craft\scripts\node_craft.py manifest --update
   ```
4. **Verify** with `scripts\test.ps1` and test loading any saved workflows in `workflows/` inside ComfyUI.
