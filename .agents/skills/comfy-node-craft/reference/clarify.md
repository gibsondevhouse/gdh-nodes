# Clarify (`comfy-node-craft clarify`)

Improve how a workflow creator discovers, reads, and wires a node in their first minute — without breaking saved workflows.

## Before you start

- Read [node-floor.md](node-floor.md) (especially §8: A creator can find it and understand it).
- Remember: `display_name`, `description`, `search_aliases`, `tooltip`, and `category` can be improved safely **without** breaking saved workflows. **Never** change `node_id`, input IDs, or input/output order here (that requires [migrate.md](migrate.md)).

## What to audit and improve

1. **`display_name`:** Name it for what it does to the workflow, not its internal implementation.
2. **`category`:** Must start with `GDH/` and group logically with sibling nodes (`GDH/Loaders`, `GDH/Sampling`, `GDH/Image`, `GDH/Examples`).
3. **`description`:** One or two plain sentences saying what the node replaces or solves, and any key behavior (like baked-in VAE fallback or alpha preservation).
4. **`search_aliases`:** Include the exact words a creator types in ComfyUI's search box:
   - The core nodes it replaces (`checkpoint loader`, `ksampler`, `lora stack`)
   - The task (`sdxl loader`, `multi lora`, `empty latent`)
   - Common shorthand or spelling variants
5. **Input `tooltip`s:** Tell the creator **what to choose**, not just what the field is:
   - Bad: `"The CLIP skip value."`
   - Good: `"-1 disables CLIP skip (recommended for base SDXL). Use -2 for Pony / Illustrious style models."`
   - Mention special values (`0.0` = untouched, `'None'` = empty slot, leave unplugged for fallback).
6. **Widget hierarchy:**
   - Most-used controls at the top; rare controls marked `advanced=True`.
   - Ranges and steps match real usage (so dragging and typing land on the same numbers).
7. **Output `display_name`s:** Match core ComfyUI conventions and order (`MODEL`, `CLIP`, `VAE`; `LATENT`; `IMAGE`).
8. **Error messages:** Name the exact input/slot and the fix.

## Verify

```powershell
powershell -ExecutionPolicy Bypass -File scripts\test.ps1
```
Confirm `node-manifest.json` still passes untouched (no input IDs or order changed).
