# GDH SDXL Loader

`GDH_SDXLLoader` — category `GDH/Loaders`

Loads one SDXL checkpoint plus up to five LoRAs and outputs `MODEL`, `CLIP`, and `VAE`.
Leave the VAE socket unplugged and you get the checkpoint's baked-in VAE; plug an
external VAE in and that one is passed straight through.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `ckpt_name` | combo | first checkpoint | Any file in `models/checkpoints`. Linkable. |
| `vae` | VAE (optional) | unplugged | When connected, bypasses the checkpoint's baked VAE. |
| `clip_skip` | int, `-24`..`-1` | `-1` | Advanced. `-1` applies nothing; use `-2` for Pony / Illustrious style SDXL models. |
| `lora_count` | int, `0`..`5` | `1` | Hidden state carrier for the visible slot count; use the buttons. |

Per LoRA slot (`lora_1_*` … `lora_5_*`):

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `lora_<N>_enabled` | boolean | `true` | Bypass the slot without losing its file or strengths. |
| `lora_<N>_name` | combo | `None` | `None` plus every file in `models/loras`. |
| `lora_<N>_strength_model` | float, `-2.0`..`2.0`, step `0.05` | `1.0` | UNet weight. |
| `lora_<N>_strength_clip` | float, `-2.0`..`2.0`, step `0.05` | `1.0` | Text-encoder weight. |

`lora_count` and all twenty slot widgets are widget-only (`socketless`): they have no
input socket, so a hidden slot can never hold a dangling link. `ckpt_name`, `vae`, and
`clip_skip` remain normal inputs and can be converted to links.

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

A missing checkpoint is reported by ComfyUI's own input validation (`ckpt_name` is a
combo), and a linked `ckpt_name` is accepted as usual. A missing LoRA file is reported
by the node before execution, naming the file and its slot number; inactive slots are
never checked, so a stale file in a hidden slot cannot block a render. Strengths are
range-checked (`-2.0`..`2.0`, finite) and `lora_count` is checked against `0`..`5` by the
node, because inputs named in its validator skip ComfyUI's built-in min/max checks.

`folder_paths` invalidates its file list when a model directory changes, so newly added
files usually appear without restarting. Press `R` (Refresh Node Definitions) to rebuild
the dropdowns and see them on an already-open node.

## Caching

The node expands into native ComfyUI nodes at execution time —
`CheckpointLoaderSimple` → optional `CLIPSetLastLayer` → one `LoraLoader` per active
slot — using stable internal ids. ComfyUI's subgraph cache therefore reuses the
checkpoint and every unchanged LoRA when you only tweak a downstream slider: moving
LoRA #3 does not reload the SDXL checkpoint.

`clip_skip = -1` adds no `CLIPSetLastLayer` node at all, so leaving it alone changes
nothing about the graph.

### MultiGPU

The expansion uses `CheckpointLoaderSimple`, so it loads on ComfyUI's default device.
`comfyui-multigpu` does not patch that node: it registers separate loaders
(`CheckpointLoaderSimpleMultiGPU`, `CheckpointLoaderAdvancedMultiGPU`, and the DisTorch2
variants) that record a device placement for the next checkpoint load. Using this node
alongside MultiGPU is safe, and you can feed its `vae` input from `VAELoaderMultiGPU`,
but it will not place the checkpoint across devices. If you need that, use a MultiGPU
checkpoint loader in front and wire its `MODEL`/`CLIP` into your sampler instead.

## Workflow and API use

The node is a normal V3 node with standard widgets. Every input in the tables above is
part of the API prompt (all are required); the `+ Add LoRA` / `- Remove LoRA` buttons
are marked `serialize: false` in their widget options, so they are excluded from both
saved workflows and API prompts.
