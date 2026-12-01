---
name: comfyui-frontend-js-widgets
description: "Add optional frontend JavaScript extensions, custom canvas UI hooks, or PromptServer HTTP routes to gdh-nodes. USE FOR: adding web/*.js extensions, app.registerExtension hooks, custom right-click node menus, or backend PromptServer routes. DO NOT USE FOR: standard Python node inputs/outputs/previews (use comfyui-v3-node-builder first)."
metadata:
  version: "1.0.0"
---

# ComfyUI Frontend JS & Custom Routes (`gdh-nodes`)

## Step 1: Do You Even Need Custom JavaScript?

Before writing any `.js`, check if ComfyUI V3 already handles it natively in Python:
- **Show/hide inputs based on a dropdown:** Use `io.DynamicCombo.Input(...)`.
- **Add more slots dynamically ("+ Add input"):** Use `io.Autogrow.Input(...)`.
- **Auto-match input & output wire types:** Use `io.MatchType`.
- **Rich built-in widgets:** Use `io.Color`, `io.BoundingBox`, `io.Curve`, `io.ImageCompare`.
- **Show previews or text on the node:** Use `ui.PreviewImage`, `ui.PreviewMask`, `ui.PreviewText`.
- **Show a progress bar during execution:** Use `ComfyAPI().execution.set_progress(value, max_value)`.

Only write JS under `web/` when you need custom canvas drawing, custom node context-menu actions, or custom DOM panels.

## Step 2: Enable `WEB_DIRECTORY` in `__init__.py`

Uncomment `WEB_DIRECTORY = "./web"` in `Z:\z-dev\tools\gdh-nodes\__init__.py` (or configure `[tool.comfy] web = "web"` in `pyproject.toml`). ComfyUI serves all `.js` files inside `web/`.

## Step 3: Correct Import Paths (Watch Folder Depth!)

ComfyUI serves extension files at `/extensions/<pack>/<path>`. Relative imports to `scripts/app.js` and `scripts/api.js` depend on nesting depth:
- File at `web/my_ext.js`: `import { app } from "../../scripts/app.js";`
- File at `web/js/my_ext.js`: `import { app } from "../../../scripts/app.js";`

## Step 4: Minimal `app.registerExtension` Template

Create `web/gdh_ui.js`:

```javascript
import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "GDH.CustomUI",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== "GDH_ExampleInvert") return;
        // Extend nodeType.prototype here if needed
    },
    nodeCreated(node, app) {
        if (node.comfyClass !== "GDH_ExampleInvert") return;
        // Runs whenever a matching node is created on the canvas
    },
});
```

## Optional Backend Routes (`PromptServer`)

If frontend JS needs to fetch data from Python:

```python
from aiohttp import web
from server import PromptServer


@PromptServer.instance.routes.get("/gdh/ping")
async def gdh_ping(request):
    return web.json_response({"ok": True})
```

**Note for unit tests:** Importing `server` outside a running ComfyUI process can fail or initialize server state—guard route registration or test pure logic separately in `core/`.
