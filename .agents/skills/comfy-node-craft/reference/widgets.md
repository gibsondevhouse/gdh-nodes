# Frontend JS & Custom Routes (`comfy-node-craft widgets`)

Use when deciding whether a node needs custom JavaScript under `web/`, writing `app.registerExtension` hooks, or adding `PromptServer` routes.

## Before you start

- Read [node-floor.md](node-floor.md).
- For upstream ComfyUI frontend extension details, you may query:
  ```powershell
  comfy --json knowledge authoring frontend-extension --api-generation v3
  ```

## Step 1: Do You Even Need Custom JavaScript?

Check if ComfyUI V3 already handles it natively in Python:
- **Show/hide inputs based on a dropdown:** `io.DynamicCombo.Input(...)`
- **Add more slots dynamically ("+ Add input"):** `io.Autogrow.Input(...)`
- **Auto-match input & output wire types:** `io.MatchType`
- **Rich built-in widgets:** `io.Color`, `io.BoundingBox`, `io.Curve`, `io.ImageCompare`
- **Previews or text on the node:** `ui.PreviewImage`, `ui.PreviewMask`, `ui.PreviewText`
- **Progress bar during execution:** `ComfyAPI().execution.set_progress(value, max_value)`

Only write JS under `web/` for custom canvas drawing, custom right-click node context menus, or custom widget ergonomics (like scrubbable numeric strengths). **The node must still work 100% without JS** (API mode, Legacy Canvas, and Nodes 2.0), and UI state must be stored in a real hidden input (e.g. `lora_count`).

## Step 2: `WEB_DIRECTORY` in `__init__.py`

`WEB_DIRECTORY = "./web"` is already enabled in `__init__.py`. ComfyUI serves all `.js` files inside `web/`.

## Step 3: Correct Import Paths (Watch Folder Depth!)

ComfyUI serves extension files at `/extensions/<pack>/<path>`:
- File at `web/my_ext.js`: `import { app } from "../../scripts/app.js";`
- File at `web/js/my_ext.js`: `import { app } from "../../../scripts/app.js";`

## Step 4: Minimal `app.registerExtension` Template

```javascript
import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "GDH.CustomUI",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== "GDH_MyNode") return;
        // Extend nodeType.prototype here if needed
    },
    nodeCreated(node, app) {
        if (node.comfyClass !== "GDH_MyNode") return;
        // Runs whenever a matching node is created on the canvas
    },
});
```

Keep pure UI state/logic in a separate ESM module (e.g. `web/<topic>_ui.js`) tested via `tests/frontend/*.test.mjs` (see `tests/frontend/sdxl_loader_ui.test.mjs`), and keep `web/<topic>.js` as thin LiteGraph/ComfyUI glue.

## Step 5: Optional Backend Routes (`PromptServer`)

```python
from aiohttp import web
from server import PromptServer


@PromptServer.instance.routes.get("/gdh/ping")
async def gdh_ping(request):
    return web.json_response({"ok": True})
```

**Unit test note:** Importing `server` outside a running ComfyUI process can fail or initialize server state — guard route registration and test pure logic separately in `core/`.
