# GDH Mask Prep

`GDH_MaskPrep` — category `GDH/Masking`

Prepares a `[B, H, W]` mask in one step: invert, speck cleanup, interior hole fill, smooth grow/shrink, contour feathering, optional protected subtraction (with safety halo), and a tinted overlay `preview`. Replaces multi-node `GrowMask` + `FeatherMask` + `InvertMask` + `MaskComposite` chains—and adds true **contour feathering** (ComfyUI's built-in `FeatherMask` only fades the four outer borders of the canvas).

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `mask` | `MASK` | — | Input mask `[B, H, W]` (binary or soft hair-aware alpha matte). |
| `subtract_mask` | `MASK` (optional) | unplugged | Optional protection mask (for example `face_hair_mask`) subtracted **last** so grow and feather never bleed into protected areas. |
| `image` | `IMAGE` (optional) | unplugged | Optional image for the tinted `preview` overlay. Leave unplugged for grayscale preview (plus subtle cyan if `subtract_mask` is wired). |
| `grow_shrink` | int, `-256`..`256`, step `1` | `0` | Expand (`> 0`) or shrink (`< 0`) the active mask in pixels with smooth rounded corners. Try `+8`..`+20` for clothes swap, `+4`..`+12` for background swap. |
| `feather` | int, `0`..`256`, step `1` | `0` | Soft contour transition radius in pixels (Gaussian blur around mask edges). Try `8`..`16` for seamless blending, `2`..`6` for crisp edges. |
| `invert` | boolean (`invert`/`normal`) | `normal` (`false`) | Flip white and black **before** all other steps. |
| `subtract_grow` *(advanced)* | int, `-128`..`128`, step `1` | `0` | Expand (`> 0`) or shrink (`< 0`) `subtract_mask` before subtracting. Try `+4`..`+8` for a safety halo around faces and hair. |
| `fill_holes` *(advanced)* | boolean (`fill`/`off`) | `off` (`false`) | Close interior pinholes (buttons, necklaces, buckles) while preserving soft outer hair/garment edges. |
| `noise_floor` *(advanced)* | float, `0.0`..`0.5`, step `0.01` | `0.0` | Zero out faint stray pixels below this threshold before hole-filling or growing. Try `0.02`..`0.05` to clear segmenter corner haze before cropping. |
| `preview_opacity` *(advanced)* | float, `0.0`..`1.0`, step `0.05` | `0.45` | Tint strength on `preview` (red = active `mask`, cyan = effective `subtract_mask`). |

*(advanced)* inputs sit in the node's advanced section. They are always visible if the ComfyUI setting **Always show advanced widgets** is on.

## Outputs

| Output | Meaning |
| --- | --- |
| `mask` | Refined mask `[B, H, W]` (`float32` in `0.0..1.0`) returned on the input `mask`'s device. |
| `preview` | RGB inspection image `[B, H, W, 3]` (`float32` in `0.0..1.0`) showing the red/cyan overlay on `image` (or grayscale + subtle cyan when `image` is unplugged). |

## Operation order

```text
mask ─→ (1) normalize & validate ─→ (2) invert ─→ (3) noise_floor ─→ (4) fill_holes
     ─→ (5) grow_shrink ─→ (6) feather ─→ (7) subtract_mask (after subtract_grow) ─→ mask
```

1. **`invert` runs first:** Wiring a `person_mask` with `invert = true` converts it to a background mask *before* growing, feathering, or subtracting—so `+12` always expands the white target area and `subtract_mask` always protects rather than inverting into white.
2. **`noise_floor` runs before `fill_holes` and `grow_shrink`:** Faint `0.01` segmentation specks are cleared before dilation can blow them up into large blobs, and values `>= noise_floor` keep their continuous soft weights (never binarized).
3. **`fill_holes` preserves soft edges:** Interior holes (`mask <= 0.5` surrounded by `> 0.5`) are filled per batch frame and unioned back (`max(mask, filled)`), closing button/buckle pinholes without hardening outer hair strands.
4. **`subtract_mask` runs last:** Expanding `clothes_mask` by `+16` and feathering by `12` can never bleed onto faces or hair when `face_hair_mask` is wired into `subtract_mask`. Soft edges in `subtract_mask` attenuate cleanly (`mask * (1 - sub)`).

## Grow and feather behavior

- **Smooth rounded corners (`grow_shrink`):** Uses alternating 3×3 cross + 3×3 square greyscale dilation/erosion so corners stay rounded and continuous `[0.0, 1.0]` hair mattes stay soft instead of snapping to binary diamonds or boxes.
- **Edge-safe padding:** Both `grow_shrink` and `feather` use `replicate` border padding, so a person or garment touching the edge of the frame never gets an artificial dark seam pulled inward.
- **True contour feathering (`feather`):** `feather` is the visual blur radius in pixels (`sigma = max(feather / 3.0, 0.5)` across a `2 * feather + 1` separable Gaussian kernel). At `feather = 12`, the transition tapers smoothly over ~12 pixels into Differential Diffusion / inpaint samplers.
- **GPU speed, caller device out:** When spatial ops (`grow_shrink`, `feather`, `subtract_grow`) are non-zero, work is offloaded to ComfyUI's active compute device and returned on the input `mask`'s original device—so CPU `LoadImage` masks still run fast on GPU without breaking CPU-only downstream nodes.

## Preview behavior (RGB, RGBA, and unplugged)

`preview` is always an RGB `[B, H, W, 3]` image (`float32` in `0.0..1.0`):

- **With an RGB `image`:** Overlays cool cyan on the effective `subtract_mask` (after `subtract_grow`) and vivid red on the final active `mask`, scaled by `preview_opacity`.
- **With an RGBA `image`:** Composites `image` over neutral dark charcoal using its alpha channel first so overlays stay readable even on transparent cutouts.
- **Without `image` (`unplugged`):** Renders the final `mask` as grayscale (white active on black); if `subtract_mask` is connected, adds a subtle cyan tint over the excluded region so you can still verify the protected silhouette.

The node does **not** set `is_output_node=True`, so batch/series runs never write stray temporary PNGs to disk; wire `preview` into `Preview Image` or `Save Image` whenever you want to inspect it.

## Batching, resizing, and warnings

- **Batches (`B >= 1`):** Leading batch dimension `B` is always preserved (even `B = 1`). Single-frame inputs (`B = 1`) broadcast cleanly to match a `B > 1` batch; mismatched multi-frame batches (e.g., `B = 2` vs `B = 3`) raise a clear error instead of dropping frames.
- **Spatial `(H, W)` mismatch:** If `subtract_mask` or `image` has a different width or height than `mask`, it is bilinearly resized to `mask`'s `(H, W)` and a warning is logged naming the input and both sizes.
- **Empty-mask warning:** If any frame ends up completely black (`max == 0.0`)—for example from over-shrinking or `subtract_mask` erasing the whole target—a warning is logged to the console.

## Recipes

### Step 1: Background swap (`GDH_SubjectSegmenter` → `GDH_MaskPrep`)

- Wire `background_mask` → `mask` (or `person_mask` → `mask` with `invert = invert`), and the original photo → `image`.
- `grow_shrink`: `4` to `12` (pulls slightly into outer garment/halo edges)
- `feather`: `8` to `16`
- `noise_floor`: `0.02`

### Step 2: Clothes swap with face/hair protection

- Wire `clothes_mask` → `mask`, `face_hair_mask` → `subtract_mask`, and the Step 1 photo → `image`.
- `grow_shrink`: `12` to `20` (gives the new outfit room to drape naturally)
- `feather`: `10` to `16`
- `subtract_grow`: `4` to `8` (safety halo protecting chin, ears, and hairline)
- `fill_holes`: `fill` (`true`)
- `noise_floor`: `0.02`

### Standalone MaskEditor cleanup

- Wire `LoadImage` (`IMAGE` → `image`, `MASK` → `mask`), set `grow_shrink = 8`, `feather = 10`, and wire `mask` → `GDH_SDXLInpaintSampler` (or `InpaintModelConditioning`) and `preview` → `Preview Image`.

## Bypass and API use

- **Bypass / mute:** `mask` (input #1) aligns with `mask` (output 0), and `image` (input #3) aligns with `preview` (output 1), so bypassing the node in ComfyUI passes both primary wires through cleanly.
- **Headless / API:** `GDH_MaskPrep` is 100% pure Python/PyTorch with zero JavaScript dependencies; all 10 inputs are standard V3 primitives (`subtract_mask` and `image` are optional).
