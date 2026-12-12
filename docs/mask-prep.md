# GDH Mask Prep

`GDH_MaskPrep` — category `GDH/Masking`

Prepares a `[B, H, W]` mask in one step: invert, speck removal, solidify, small-hole fill, smooth grow/shrink, outward contour feathering, optional protected area (with halo), and a tinted overlay `preview`. Replaces `GrowMask` + `FeatherMask` + `InvertMask` + `MaskComposite` chains, and adds true **contour feathering** (ComfyUI's built-in `FeatherMask` only fades the four outer borders of the canvas).

> [!NOTE]
> Status: implemented (core, node, unit tests, example workflow). Run verified in ComfyUI 0.48.2 through the API on 2026-12-12; the MaskEditor and canvas steps are still to be checked by hand. Contract approved 2026-12-07 after critique. Decisions are tracked as sub-issues of [GDH-6](https://linear.app/gdh-nodes/issue/GDH-6/stage-05-gdh-maskprep-reusable-mask-grow-feather-subtract-and-preview): GDH-18 to GDH-29. Input IDs, types, defaults and order below become permanent once `node-manifest.json` locks.

## Ownership boundary

`GDH_MaskPrep` owns the **shape** of a mask: cleanup, grow/shrink, feather, protection. Stage 07 `GDH_InpaintCrop` / `GDH_InpaintStitch` own only context padding and stitching and do **not** get their own grow or blend knobs, so the pack never processes the same mask twice.

## Inputs

Order is permanent. `mask` (input 1) lines up with output 0 and `image` (input 3) with output 1 so bypass passes both wires through.

| # | Input | Type | Default | Notes |
| --- | --- | --- | --- | --- |
| 1 | `mask` | `MASK` | — | Input mask `[B, H, W]` (binary or soft hair-aware matte). |
| 2 | `protect_mask` | `MASK` (optional) | unplugged | Area that must stay untouched (for example `face_hair_mask`). Applied **last**, so grow and feather never bleed into it. |
| 3 | `image` | `IMAGE` (optional) | unplugged | Optional photo for the `preview` overlay. Unplugged gives a grayscale preview. |
| 4 | `grow_shrink` | int, `-256`..`256` | `0` | Expand (`> 0`) or shrink (`< 0`) the active mask in pixels with smooth rounded corners. |
| 5 | `feather` | int, `0`..`256` | `0` | Width in pixels of the soft transition at the mask edge. |
| 6 | `invert` | boolean | `false` | Flip white and black **before** everything else. |
| 7 | `feather_mode` *(advanced)* | combo `outward` / `centered` / `inward` | `outward` | Where the soft transition sits. See below. |
| 8 | `protect_halo` *(advanced)* | int, `-128`..`128` | `0` | Grow (`> 0`) or shrink (`< 0`) `protect_mask` before it is applied. |
| 9 | `fill_holes_max_area` *(advanced)* | int, `0`..`100000` | `0` (off) | Fill enclosed empty regions up to this many pixels (buttons, buckles, pinholes). Larger gaps are left alone. |
| 10 | `remove_specks` *(advanced)* | int, `0`..`100000` | `0` (off) | Delete isolated blobs smaller than this many pixels. |
| 11 | `solidify` *(advanced)* | float, `0.0`..`1.0`, step `0.01` | `1.0` (off) | Values at or above this become `1.0`, so a mask interior at 0.9 repaints fully. |
| 12 | `preview_opacity` *(advanced)* | float, `0.0`..`1.0`, step `0.05` | `0.45` | Tint strength on `preview` (red = final mask, cyan = effective `protect_mask`). |

*(advanced)* inputs sit in the node's advanced section. They are always visible if the ComfyUI setting **Always show advanced widgets** is on. All size values are in pixels of the `mask` (a resized `image` or `protect_mask` follows the mask's resolution) for now; a percent-of-image option is planned as a new last input later ([GDH-28](https://linear.app/gdh-nodes/issue/GDH-28)).

## Outputs

| Output | Meaning |
| --- | --- |
| `mask` | Refined mask `[B, H, W]` (`float32` in `0.0..1.0`) on the device of the input `mask`. |
| `preview` | RGB inspection image `[B, H, W, 3]` (`float32` in `0.0..1.0`) with the red/cyan overlay on `image` (or grayscale when `image` is unplugged). |

## Operation order

```text
mask ─→ (1) normalize & validate ─→ (2) invert ─→ (3) remove_specks ─→ (4) solidify
     ─→ (5) fill_holes_max_area ─→ (6) grow_shrink ─→ (7) feather (feather_mode)
     ─→ (8) protect_mask (after protect_halo) ─→ mask
```

1. **`invert` runs first.** A `person_mask` with `invert = true` becomes a background mask before anything grows, so `+12` always expands the white target and `protect_mask` always protects.
2. **`remove_specks` and `solidify` run before grow.** Stray blobs are deleted before dilation can turn them into big blobs, and a 0.9 interior is pushed to 1.0 before feathering so the sampler repaints it fully.
3. **`fill_holes_max_area` fills small holes only.** An enclosed empty region is filled only if it is at or below the size limit. The gap made by a hand on a hip or two linked arms is far larger than a button and stays open, so the new outfit is not generated into it. Soft outer edges are kept (`max(mask, filled)`).
4. **`protect_mask` runs last.** Growing `clothes_mask` by `+16` and feathering by `12` can never bleed onto faces or hair when `face_hair_mask` is wired into `protect_mask`. Soft protect edges attenuate cleanly (`mask * (1 - protect)`).

### Speck and hole rules

- `remove_specks`: connected regions are found on the area where the mask is above `0.05`, so a speck's soft fringe goes with it. A region smaller than the limit is zeroed. Regions at or above the limit are untouched.
- `fill_holes_max_area`: holes are enclosed regions where the mask is at or below `0.5` and which do not touch the image border. Holes at or below the limit are filled to `1.0`.

## Grow and feather behavior

- **Smooth rounded corners (`grow_shrink`):** alternating 3×3 cross and 3×3 square greyscale dilation or erosion, so corners stay rounded and soft hair mattes stay soft.
- **Edge-safe padding:** `grow_shrink` and `feather` use `replicate` border padding, so a subject touching the frame edge never gets a dark seam.
- **Feather width:** `feather` is the transition width in pixels (`sigma = max(feather / 3.0, 0.5)` over a `2 * feather + 1` separable Gaussian). `outward` and `inward` double the blurred edge so the fade meets the solid mask with no step (sharp corners keep a small one).
- **`feather_mode`:**
  - `outward` (default): the mask stays `1.0` wherever it was `1.0` and fades only **outside** the edge. Thin straps and narrow garments stay fully repainted.
  - `centered`: plain Gaussian blur across the edge (`blurred`). The inside of thin shapes gets weaker.
  - `inward`: the mask stays at or below its original value and fades only **inside**. Features thinner than about half the feather width fade out.
- **Device:** all spatial work runs on the device of the input `mask`. Masks are computed once and cached across a series, so no GPU offload step is used. `scipy` is imported only when `fill_holes_max_area` or `remove_specks` is above `0`.

## Preview behavior (RGB, RGBA, unplugged)

`preview` is always RGB `[B, H, W, 3]`:

- **With an RGB `image`:** cyan over the effective `protect_mask` (after `protect_halo`) and red over the final `mask`, scaled by `preview_opacity`.
- **With an RGBA `image`:** the image is composited over neutral charcoal using its alpha first, so overlays stay readable on cutouts.
- **Without `image`:** grayscale final mask, plus a subtle cyan tint over `protect_mask` when it is wired.
- **Empty-mask marker:** a frame whose final mask is completely empty gets a red border and an `EMPTY` label drawn on that frame of `preview`, and a warning is logged. A completely full mask only logs an info message. Other frames are unchanged.

The node does **not** set `is_output_node=True`, so batch runs never write temporary PNGs; wire `preview` into `Preview Image` or `Save Image` to inspect it.

## Batching, resizing, and errors

- **Batches (`B >= 1`):** `B` is always preserved. `B = 1` inputs broadcast to a `B > 1` batch. Two inputs with different `B > 1` raise an error naming both.
- **Same shape ratio, different size:** if `protect_mask` or `image` has a different `(H, W)` but the same aspect ratio (within 7%) as `mask`, it is bilinearly resized and a warning is logged naming the input and both sizes.
- **Different aspect ratio:** this almost certainly means the input came from a different photo, so the node raises an error naming both inputs and sizes. It does not resize.
- **Empty-mask warning:** any frame that ends up completely black logs a warning (for example from over-shrinking or `protect_mask` covering the whole target).
- **Close people:** growing a mask with two people standing close together can merge them into one region. The node does not split people. Stage 06 is expected to return one mask per batch entry covering all people in a frame.

## Recipes

Sizes below are for a roughly 1024px image.

### Step 1: Background swap

- `background_mask` → `mask` (or `person_mask` → `mask` with `invert = true`), original photo → `image`.
- `grow_shrink`: `4` to `12`. `feather`: `8` to `16`, `feather_mode = outward`. `remove_specks`: `200`.

### Background swap with long falloff

- Same wiring as Step 1. `grow_shrink`: `8`. `feather`: `64` to `200`, `feather_mode = outward`.
- Fed into Differential Diffusion, the far background is fully repainted and the area near people is only gently repainted, which reduces the pasted-on look before Stage 11 `GDH_LightingHarmony` exists.

### Step 2: Clothes swap with face and hair protection

- `clothes_mask` → `mask`, `face_hair_mask` → `protect_mask`, Step 1 photo → `image`.
- `grow_shrink`: `12` to `20`. `feather`: `10` to `16`, `feather_mode = outward`. `solidify`: `0.9`. `remove_specks`: `150`. `fill_holes_max_area`: `400` (button and buckle sized).
- `protect_halo`: leave at `0`. Growing the protected area leaves a ring of the **old** clothing next to the chin, which shows on a high-neck top. Raise it only if you see the face edge repainted, and keep `protect_mask` soft.

### Standalone MaskEditor cleanup

- `GDH Image Loader` (or core `LoadImage`; `image` → `image`, `mask` → `mask`), `grow_shrink = 8`, `feather = 10`, `mask` → `GDH_SDXLInpaintSampler` (or `InpaintModelConditioning`), `preview` → `Preview Image`.

## Bypass and API use

- **Bypass / mute:** input `mask` aligns with output `mask`, and input `image` aligns with output `preview`, so bypassing the node passes both through.
- **Headless / API:** `GDH_MaskPrep` is pure Python/PyTorch with no JavaScript. `protect_mask` and `image` are optional.

## Example workflows

- [`workflows/mask-prep-basic.json`](../workflows/mask-prep-basic.json): `LoadImage` into Mask Prep with the mask and preview shown.
- [`workflows/gdh-all-nodes-test.json`](../workflows/gdh-all-nodes-test.json): the full pack in one inpaint chain: `GDH SDXL Loader`, `GDH SDXL Prompt`, `GDH Mask Prep`, core `InpaintModelConditioning`, `GDH SDXL KSampler`, then decode and save. Load a photo with a mask (paint one in MaskEditor) before queueing.
