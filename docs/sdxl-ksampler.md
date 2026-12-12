# GDH SDXL KSampler

`GDH_SDXLKSampler` — category `GDH/Sampling`

SDXL KSampler combining built-in SDXL empty-latent resolution presets (or an optional
external `LATENT` override) with `KSamplerAdvanced`-style multi-pass handover controls.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `model` | `MODEL` | — | SDXL model (e.g., from `GDH SDXL Loader`). |
| `positive` | `CONDITIONING` | — | Positive prompt conditioning, e.g. from [GDH SDXL Prompt](sdxl-prompt.md). |
| `negative` | `CONDITIONING` | — | Negative prompt conditioning, e.g. from [GDH SDXL Prompt](sdxl-prompt.md). |
| `latent_image` | `LATENT` (optional) | unplugged | When connected, overrides `latent_resolution` and `batch_size`. |
| `latent_resolution` | dynamic combo | `1024x1024 (1:1 Square)` | SDXL preset or `Custom` (reveals `width` and `height`). |
| `width` *(Custom only)* | int, `16`..`16384`, step `8` | `1024` | Custom latent width in pixels (`// 8` in latent space). |
| `height` *(Custom only)* | int, `16`..`16384`, step `8` | `1024` | Custom latent height in pixels (`// 8` in latent space). |
| `batch_size` | int, `1`..`4096` | `1` | Batch size when generating an empty SDXL latent. |
| `seed` | int, `0`..`2^64-1` | `0` | Noise seed (`control_after_generate` enabled). |
| `steps` | int, `1`..`10000` | `20` | Total steps in the full noise schedule. |
| `cfg` | float, `0.0`..`100.0`, step `0.1` | `7.0` | Classifier-Free Guidance scale (numeric scrubbable field). |
| `sampler_name` | combo | `euler` | Registered ComfyUI sampler algorithm. |
| `scheduler` | combo | `normal` | Registered ComfyUI noise scheduler. |
| `add_noise` | boolean (`enable`/`disable`) | `enable` (`true`) | Inject noise before sampling; disable for handover Pass 2. |
| `start_at_step` | int, `0`..`10000` | `0` | First step index in the schedule to execute. |
| `end_at_step` | int, `0`..`10000` | `10000` | Step to stop before (not included). Values above `steps` run to the end. |
| `return_with_leftover_noise` | boolean (`enable`/`disable`) | `disable` (`false`) | Keep remaining noise in the output latent for downstream handover. |

**Steps that actually run:** `min(end_at_step, steps) - start_at_step`. If that is zero or less, nothing is sampled and the input latent comes back unchanged, with no warning. To repaint a fraction `d` of an existing latent, leave `add_noise` on and set `start_at_step` to `steps * (1 - d)`.

## Outputs

| Output | Meaning |
| --- | --- |
| `LATENT` | Denoised (or partially denoised) SDXL latent image batch `[B, 4, H//8, W//8]`. |

## Selectable Latent Behavior

- **Unplugged `latent_image`:** Allocates a fresh 4-channel SDXL empty latent (`[batch_size, 4, height // 8, width // 8]`, `downscale_ratio_spacial: 8`) on ComfyUI's intermediate device/dtype using either the selected preset or `Custom` `width`/`height`.
- **Connected `latent_image`:** Automatically bypasses `latent_resolution` and `batch_size` and passes a shallow copy of the incoming `LATENT` (preserving `noise_mask`, `batch_index`, etc.) directly to `common_ksampler`. This lets you reuse the same node for img2img, inpainting, or Pass 2 handover without swapping nodes.

### Built-in SDXL Resolution Presets

- `1024x1024 (1:1 Square)`
- `1152x896 (Landscape ~4:3)`
- `1216x832 (Landscape ~3:2)`
- `1344x768 (Landscape ~16:9)`
- `1536x640 (Landscape ~21:9)`
- `896x1152 (Portrait ~3:4)`
- `832x1216 (Portrait ~2:3)`
- `768x1344 (Portrait ~9:16)`
- `640x1536 (Portrait ~9:21)`
- `Custom` — reveals `width` and `height` inputs.

## Handover Recipes (Base → Refiner / Two-Pass)

All four handover controls (`add_noise`, `start_at_step`, `end_at_step`, `return_with_leftover_noise`) are visible on the node by default:

### Standard single pass
- `add_noise`: `enable`
- `start_at_step`: `0`
- `end_at_step`: `10000`
- `return_with_leftover_noise`: `disable`

### Pass 1 (Base model, e.g., steps `0..20` of `30`)
- Leave `latent_image` unplugged and pick an SDXL preset (or wire an initial latent).
- `steps`: `30`
- `add_noise`: `enable`
- `start_at_step`: `0`
- `end_at_step`: `20`
- `return_with_leftover_noise`: `enable`

### Pass 2 (Refiner / second sampler, steps `20..30` of `30`)
- Wire Pass 1's `LATENT` output into Pass 2's `latent_image` input.
- `steps`: `30` (match Pass 1's total `steps` and `scheduler` so sigmas align)
- `add_noise`: `disable`
- `start_at_step`: `20`
- `end_at_step`: `10000` (or `30`)
- `return_with_leftover_noise`: `disable`

## Workflow and API Use

`GDH_SDXLKSampler` is a standard ComfyUI V3 node using `io.DynamicCombo.Input` for `latent_resolution`. In ComfyUI API prompts, `latent_resolution` maps to the selected option key (and `width`/`height` are populated when `"Custom"` is active).
