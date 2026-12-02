# GDH SDXL Loader

`GDH_SDXLLoader` — category `GDH/Loaders`

Loads one SDXL checkpoint plus up to five LoRAs and outputs `MODEL`, `CLIP`, and `VAE`.
Leave the VAE socket unplugged and you get the checkpoint's baked-in VAE; plug an
external VAE in and that one is passed straight through.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `ckpt_name` | combo | first checkpoint | Any file in `models/checkpoints`. |
| `vae` | VAE (optional) | unplugged | When connected, bypasses the checkpoint's baked VAE. |
| `clip_skip` | int, `-24`..`-1` | `-1` | Advanced. `-1` applies nothing; use `-2` for Pony / Illustrious style SDXL models. |

Per LoRA slot (`lora_1_*` … `lora_5_*`):

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `lora_<N>_enabled` | boolean | `true` | Bypass the slot without losing its file or strengths. |
| `lora_<N>_name` | combo | `None` | `None` plus every file in `models/loras`. |
| `lora_<N>_strength_model` | float, `-2.0`..`2.0`, step `0.05` | `1.0` | UNet weight. |
| `lora_<N>_strength_clip` | float, `-2.0`..`2.0`, step `0.05` | `1.0` | Text-encoder weight. |

`lora_count` (`0`..`5`, default `1`) is not a control: it carries the visible slot
count for saved workflows and is always hidden. Use the buttons instead.

## Outputs

| Output | Meaning |
| --- | --- |
| `MODEL` | Checkpoint model after every active LoRA. |
| `CLIP` | Checkpoint CLIP after `clip_skip` and every active LoRA. |
| `VAE` | Attached VAE if wired, otherwise the checkpoint's baked VAE. |

## Slot buttons

A fresh node shows one LoRA slot. `+ Add LoRA` reveals the next slot (up to five),
`- Remove LoRA` hides the last one (down to zero). Hidden slots keep their selected
file and strengths, so they come back intact — removing a slot is a UI action, not a
data reset. The visible count lives in the `lora_count` widget, so it is saved with the
workflow and restored when you reload it.

Setting a slot's file to `None` does **not** collapse the row; the row stays visible
until you remove it.

## Which slots actually load

A slot is skipped when it is disabled, set to `None`, or when **both** strengths are
`0.0`. A single zero strength is respected, so text-encoder-only (`0.0` / `0.8`) and
model-only (`0.6` / `0.0`) LoRAs still load.

If the checkpoint or any active LoRA file is missing, the node fails before execution
with a message naming the missing file (and the slot number for LoRAs). Inactive slots
are never validated, so a stale file in a hidden slot cannot block a render. Refresh
the node (`R`) after adding files to disk.

## Caching

The node expands into native ComfyUI nodes at execution time —
`CheckpointLoaderSimple` → optional `CLIPSetLastLayer` → one `LoraLoader` per active
slot — using stable internal ids. ComfyUI's subgraph cache therefore reuses the
checkpoint and every unchanged LoRA when you only tweak a downstream slider: moving
LoRA #3 does not reload the SDXL checkpoint.

Because the expansion uses the built-in loader nodes, `comfyui-multigpu` patches
`CheckpointLoaderSimple` as usual, and nothing needs configuring for GPU placement.

`clip_skip = -1` adds no `CLIPSetLastLayer` node at all, so leaving it alone changes
nothing about the graph.

## Workflow and API use

The node is a normal V3 node with standard widgets. Every input in the tables above is
part of the API prompt; the `+ Add LoRA` / `- Remove LoRA` buttons are UI-only and
carry no data, so they never shift the saved widget values.
