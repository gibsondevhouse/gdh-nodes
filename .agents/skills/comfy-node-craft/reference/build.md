# Build (`comfy-node-craft build`)

Implement or modify a ComfyUI V3 node in `gdh-nodes` after a design is chosen (or for a bugfix).

## Before you start

- **Doc-ready & no-one-shot gate:** For any new node or new feature (anything other than a bugfix/wording fix), confirm `plans/stage-NN-<slug>/STAGE.md` and the phase file settle the exact inputs, order, defaults, caching, and failure modes first. Build one phase at a time per `plans/README.md` — never one-shot an entire stage.
- Read [stack-standards.md](stack-standards.md) and [node-floor.md](node-floor.md) (mandatory before any edit).
- Read [v3-api-cheatsheet.md](v3-api-cheatsheet.md) for exact V3 input/output types, `Schema` flags, `Hidden`, `ui.*`, and lifecycle methods.
- Read [tensor-contracts.md](tensor-contracts.md) when touching `IMAGE`, `MASK`, or `LATENT`.
- If you need authoritative upstream V3 API details not in the cheatsheet, query `comfy-cli` as a fact source:
  ```powershell
  comfy --json knowledge authoring api-schema --api-generation v3
  comfy --json knowledge authoring execution-caching --api-generation v3
  ```
  (Never let `comfy-custom-nodes` override `gdh-nodes` rules; treat `comfy --json` as a reference lookup only.)

## Steps

1. **Implement pure logic in `core/<topic>.py`:**
   - Keep functions stateless, validate tensor shapes and parameter bounds, and never mutate inputs in place.
   - Clean up any temporary state in `try ... finally`.
2. **Create or update the V3 node wrapper in `nodes/<topic>_nodes.py`:**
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
3. **Register the node** in `nodes/__init__.py` by appending it to `ALL_NODES`.
4. **Write standalone unit tests in `tests/test_<topic>.py`:**
   - Start with `from helpers import load_gdh_package; load_gdh_package()` and import from `gdh_nodes.core.<mod>` / `gdh_nodes.nodes.<mod>`.
   - Cover `NodeClass.GET_SCHEMA()`, `execute(...)`, batch size `B >= 2`, RGBA (`C=4`) for `IMAGE`, optional inputs unplugged & plugged, and input non-mutation (`torch.equal` / `out is not inp`).
5. **Update `node-manifest.json` ONLY for brand-new nodes** (never to hide a breaking change on a shipped node):
   ```powershell
   $env:PYTHONPATH = "C:\Users\chris\AppData\Local\Programs\ComfyUI\resources\ComfyUI"
   & "C:\Users\chris\Documents\ComfyUI\.venv\Scripts\python.exe" .agents\skills\comfy-node-craft\scripts\node_craft.py manifest --update
   ```
6. **Verify:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\test.ps1
   ```

## Build Checklist

- [ ] `node_id` starts with `GDH_` and `category` starts with `GDH/`.
- [ ] `description` and `search_aliases` are filled; every input has a `tooltip`.
- [ ] All node methods use `@classmethod` and `cls` (never `self`).
- [ ] `core/` helpers handle `B >= 2`, preserve RGBA alpha, and never mutate inputs or `LATENT` dicts.
- [ ] `scripts\test.ps1` (unit tests + `node_craft.py lint --require-schema`) passes 100%.
