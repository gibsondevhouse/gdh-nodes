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

Both strengths use ComfyUI's numeric field, the same widget as KSampler's
`steps`/`cfg`: click a value and drag left or right to scrub it, or click it to type
an exact number. A slider display is deliberately not used because its track pairs
with a plain number field in Nodes 2.0, which has no drag-to-scrub gesture. In Nodes
2.0 the numeric field still fills proportionally behind the value, so the level stays
visible at a glance.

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

### Strength lock

The `Lock model/clip` toggle keeps each slot's two strengths equal. Switching it on
copies `strength_model` into `strength_clip` for every visible slot, and a slot you add
while the lock is on is synced as it appears. While it is on, editing either strength
field mirrors the other for that slot. Switching it off leaves the current values
alone, and hidden slots are never rewritten behind your back. The lock adds no input:
the preference is stored in the node's workflow properties, not in `widgets_values`.
Mirroring rides on the standard widget callback, which both the legacy canvas and
Nodes 2.0 call for a strength edit (verified against frontend 1.59.15).

### Reordering

Right-click the node and choose `Swap LoRA N ↔ N+1` to exchange everything about two
adjacent visible slots — on/off state, file, and both strengths. Only values move; the
schema, slot count, and saved widget layout are unchanged, and a swap is one undo step.

## Which slots actually load

A slot is skipped when it is disabled, set to `None`, or when **both** strengths are
`0.0`. A single zero strength is respected, so text-encoder-only (`0.0` / `0.8`) and
model-only (`0.6` / `0.0`) LoRAs still load.

ComfyUI range-checks `clip_skip`, `lora_count`, and both strengths for every slot,
and rejects dropdown values that are no longer in the file list (the five LoRA
dropdowns excepted, below). A linked `ckpt_name` is accepted as usual. To keep a
bypassed slot from blocking the queue, the node opts those five dropdowns out of the
eager list check — they are named in its validator, which always accepts them. Ranges
and `lora_count` stay native.

When the node executes, before it expands into loader nodes, it checks the slots that
will actually load and raises a single error naming the LoRA file and slot. Slots that
are disabled, set to `None`, or beyond the visible count are never checked, so a stale
selection in a hidden slot cannot block a render. Non-finite strengths (`NaN` /
infinity) are rejected here too, because ComfyUI's numeric comparisons let them pass.

`folder_paths` invalidates its file list when a model directory changes, so newly added
files usually appear without restarting. Press `R` (Refresh Node Definitions) to rebuild
the dropdowns on an already-open node. If a file disappears after the last refresh, the
loader that needs it reports the failure when it runs.

A fully cached prompt does not re-run this node, so a file removed between identical
runs is only re-checked once the prompt changes.

## Caching

The node expands into native ComfyUI nodes at execution time —
`CheckpointLoaderSimple` → optional `CLIPSetLastLayer` → one `LoraLoader` per active
slot — using stable internal ids. ComfyUI's subgraph cache therefore reuses the
checkpoint and every unchanged LoRA when you only tweak a downstream strength: moving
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
part of the API prompt and required, except `vae`, which is optional. The
`+ Add LoRA` / `- Remove LoRA` buttons and the strength lock are UI-only controls
marked `serialize: false`, and the reorder menu is UI-only too; none of them adds an
input or shifts the stored slot values.
