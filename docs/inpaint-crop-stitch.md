# GDH Inpaint Crop & Stitch

`GDH_InpaintCrop` and `GDH_InpaintStitch` — category `GDH/Inpaint`

> [!NOTE]
> Status: **Implemented (core, V3 nodes, unit tests). Run verified in ComfyUI 0.48.2 through the API on 2026-12-12; the MaskEditor and canvas steps are still to be checked by hand.** Tracked by [GDH-8](https://linear.app/gdh-nodes/issue/GDH-8). Input IDs, types, defaults and order below are locked in `node-manifest.json`.

## The job

Run SDXL on **just the part of the photo that matters, at a size SDXL is good at**, then put the result back into the **untouched full-resolution original** so nothing outside the mask changes by a single pixel.

- **Crop & Stitch** (Step 2, clothes swap): cut a context box around the mask, scale it to an SDXL size, sample, scale back, paste. A 300 px garment gets 1024 px of detail.
- **Full Canvas** (Step 1, background swap): the whole photo goes through at ~1 MP, and the result is pasted back over the original at full resolution, so the people keep their original pixels.

Same two nodes and the same wiring in both modes. Flip one combo.

## Ownership boundary

`GDH_MaskPrep` owns mask **shape** (grow, feather, cleanup, protect). These nodes own **where the crop box sits, what size it is scaled to, and the paste-back**. They never grow, blur or threshold the mask. The mask you wire in is the paste alpha, so a feather made in Mask Prep is the seam blend. Mask Prep runs once, upstream ([GDH-24](https://linear.app/gdh-nodes/issue/GDH-24)).

## What already exists (who owns this?)

- ComfyUI core has `ImageCrop`, `ImageScale`, `ImageCompositeMasked`. They do the pieces, but not the context box, aspect fitting, edge handling or exact reversal, so a 6-node chain is needed and rarely round-trips cleanly.
- `ComfyUI-Inpaint-CropAndStitch` (lquesada) is the known pack. Per its README it offers mask-based context, forced target size, padding to a multiple, outpaint extension, hole fill, expand and blend. It mixes mask shaping into the crop node, which this pack keeps in Mask Prep. Its stitch payload is not documented on its README page, so nothing here depends on it.
- Verdict: worth building, because the pack's pipeline needs the paste-back to use `original_image` from `GDH_ImageLoader` and the mask from Mask Prep, and no core node does that.

## Inputs: `GDH_InpaintCrop`

Order is permanent. `image` (1) lines up with output `cropped_image` (1) and `mask` (2) with `cropped_mask` (2), so bypass passes both through.

| # | Input | Type | Default | Notes |
| --- | --- | --- | --- | --- |
| 1 | `image` | `IMAGE` | — | The photo to paste back into. Wire `original_image` from the Image Loader (full resolution). Step 1's stitched output works too. |
| 2 | `mask` | `MASK` | — | The finished mask from Mask Prep. May be smaller than `image` (for example the loader's SDXL-sized one); it is resized to `image` size. |
| 3 | `mode` | combo `Crop & Stitch` / `Full Canvas` | `Crop & Stitch` | `Full Canvas` ignores the mask for the box and uses the whole photo. |
| 4 | `context` | int `0`..`400` %, step `5` | `50` | Extra surroundings on every side, as a percent of the mask's box size. Not used in `Full Canvas`. |
| 5 | `target_size` | combo `SDXL (auto)` / `1024×1024` / `1152×896` / `896×1152` / `1216×832` / `832×1216` / `1344×768` / `768×1344` / `1536×640` / `640×1536` / `Keep size` | `SDXL (auto)` | `SDXL (auto)` picks the bucket whose shape is closest to the box. `Keep size` does not rescale, it only rounds to `multiple_of`. |
| 6 | `context_mask` *(optional)* | `MASK` | unplugged | Area that must stay inside the box but is **not** repainted (for example `face_hair_mask`, so the face stays in view while clothes are swapped). It only widens the box. |
| 7 | `min_crop_size` *(advanced)* | int `64`..`2048` px, step `8` | `384` | Smallest box side in photo pixels. Stops a tiny mask (a button) from being blown up 10×. |
| 8 | `resize_method` *(advanced)* | combo `lanczos` / `bicubic` / `bilinear` | `lanczos` | Used when scaling **up**. Scaling down always uses area averaging. |
| 9 | `edge_fill` *(advanced)* | combo `edge` / `reflect` / `black` | `edge` | What fills the box where it hangs past the photo edge. Filled pixels are never pasted back. |
| 10 | `batch_mode` *(advanced)* | combo `per image` / `shared box` | `per image` | `shared box` uses one box covering every frame's mask. Forced when `target_size` is `Keep size`, so all frames come out the same size. |
| 11 | `bbox_threshold` *(advanced)* | float `0.0`..`1.0`, step `0.01` | `0.05` | Mask values at or below this do not count when finding the box. Only finds the box, never changes the mask. |
| 12 | `multiple_of` *(advanced)* | combo `8` / `16` / `32` / `64` | `64` | Rounds sizes when `target_size` is `Keep size` or in `Full Canvas`. |
| 13 | `on_empty_mask` *(advanced)* | combo `error` / `full canvas` | `error` | A frame with no mask. `full canvas` makes that frame behave as `Full Canvas`, so a series run does not die on one photo. |

## Outputs: `GDH_InpaintCrop`

| # | Output | Type | Meaning |
| --- | --- | --- | --- |
| 1 | `cropped_image` | `IMAGE` `[B, h, w, C]` | The box, scaled to the target size. Channels follow `image`. |
| 2 | `cropped_mask` | `MASK` `[B, h, w]` | The input mask, only cut and scaled to match. Wire it to the sampler. |
| 3 | `stitch` | `GDH_STITCH` | Everything `GDH_InpaintStitch` needs, including the full photo and mask. A typed wire, so it cannot be plugged into the wrong place. |
| 4 | `preview` | `IMAGE` `[B, H, W, 3]` | The full photo with the box outlined and the mask tinted. Check the crop here before spending GPU time. |

## Inputs and outputs: `GDH_InpaintStitch`

| # | Input | Type | Default | Notes |
| --- | --- | --- | --- | --- |
| 1 | `image` | `IMAGE` | — | The sampler result (decoded), at the crop size. |
| 2 | `stitch` | `GDH_STITCH` | — | From `GDH_InpaintCrop`. |

| # | Output | Meaning |
| --- | --- | --- |
| 1 | `image` | The full photo with the result pasted in, at the original size. Outside the mask it is the original, bit for bit. |
| 2 | `mask` | The paste mask at full size. Useful for chaining Step 1 into Step 2 or for a later comparison. |

No blend, grow or color knobs on purpose. The paste alpha is the mask exactly as Mask Prep shaped it.

## How the crop works

1. **Find the box.** In `Crop & Stitch`, take the bounding box of mask values above `bbox_threshold` (and of `context_mask`, if wired), then grow it by `context` percent on each side.
2. **Fit the shape.** Pick the SDXL bucket closest to the box's aspect ratio and widen the box to that ratio. If the photo is too small to widen into, the crop is stretched instead (the stitch undoes it) and the console says by how much. Enforce `min_crop_size`.
3. **Fit the photo.** Shift the box inside the photo. If it is still larger than the photo on one side, the missing strip is filled with `edge_fill` and recorded as padding, so it is cut off again at stitch time.
4. **Scale.** Resize to the bucket size (or `Keep size`, rounded to `multiple_of`).
5. **`Full Canvas`.** The box is the whole photo. It is scaled to about 1 MP keeping its shape, with sides rounded to `multiple_of` (usually a stretch of under 4%, the same rule as the Image Loader). If the photo already is that size, nothing is resized.
6. **Batches.** `B >= 1`. A single mask or image broadcasts against a larger batch. Two different `B > 1` raise an error naming both.

## How the stitch works

1. Check that `image` matches the crop size and batch. Same shape ratio but another size (a sampler upscale): resized with a warning. Different shape: error naming both sizes and the fix.
2. Scale the result back to the box size (area averaging down, `lanczos` up), cut off any edge padding.
3. Blend into the original: `out = original * (1 - m) + result * m`, where `m` is the full-resolution mask sliced to the box. Outside the mask the original is untouched. RGBA photos keep their alpha untouched.
4. Nothing is changed in place. The stitch payload keeps its own normalized copy of the photo, plus the mask.

Because the paste uses the mask as alpha, `GDH_MaskPrep`'s `feather_mode = outward` gives a seam that fades away from the repainted area, and `protect_mask` keeps faces exactly original. If you see a hard seam, raise the Mask Prep `feather`, not anything here.

## Edge cases

| Case | Behavior |
| --- | --- |
| Mask touches the photo edge | Box shifts inward. Padding is used only when the box cannot fit at all. |
| Two people far apart | One box covers both, so detail per person drops. Use `Full Canvas` or run Step 2 per person. Per-region crops are deliberately not built now. |
| Empty mask | `error` names the frame and the fix, or `full canvas` for that frame. In `Full Canvas` mode an empty mask is allowed and logs a warning. |
| Mask size differs from `image` | Resized to the photo size if the shape ratio is within 7%, with a warning. Otherwise error naming both sizes. |
| Sampler returns another size | See stitch step 1. |
| Soft mask (0..1) | Used as is for the paste alpha. |
| Output size not divisible by 8 | Never happens: every target size is a multiple of 8. |

## Recipes

### Step 1: Background swap (Full Canvas)

`GDH_ImageLoader` `original_image` → Crop `image`. Mask Prep `mask` → Crop `mask`. `mode = Full Canvas`. `cropped_image` and `cropped_mask` → `InpaintModelConditioning` (or `GDH_SDXLInpaintSampler`) → KSampler → decode → Stitch `image`. The people come back at the loader's original resolution.

### Step 2: Clothes swap (Crop & Stitch)

Step 1 stitched `image` → Crop `image`. `clothes` mask through Mask Prep (`protect_mask` = `face` or `selected` of `face` + `hair`) → Crop `mask`. `face` (or `face` + `hair`) → `context_mask` keeps the face in view. `context = 50`.

### Checking the crop

Wire `preview` to `Preview Image` while tuning `context`. The outline is the exact box SDXL will see.

## Failure modes and validation

- Everything is checked before any resize: sizes, batch, empty mask, `context_mask` shape. Each error names the input and the fix.
- Hidden or unused optional inputs (`context_mask`) never block.
- No new dependencies. Pure PyTorch (`torch.nn.functional.interpolate`), runs on the device of the inputs.
- Works without JavaScript. Pure V3, API and headless safe.
- The payload carries a `version` field; Stitch refuses a payload from a different version.

## Design levels

| Level | Adds | Size |
| --- | --- | --- |
| Does the job | Inputs 1 to 5, outputs 1 to 3, Stitch `image` + `stitch` | 3 phases |
| **Done right (recommended)** | Inputs 6 to 13, `preview`, Stitch `mask` output, size guards, round-trip tests | 4 phases |
| Worth sharing | Docs recipes, working example workflow, `workflows/gdh-all-nodes-test.json` updated to every node | included in phase 4 |

Done right is the recommendation: `preview`, `context_mask` and `min_crop_size` are what stop a creator from losing an evening to a wrong crop. Worth sharing adds only docs and workflows, no JavaScript.

## Advice you did not ask for

| # | Suggestion | Why | Cost / risk |
| --- | --- | --- | --- |
| 1 | `preview` output with the box drawn | Wrong crops are the top failure; this shows it before sampling | Small. None |
| 2 | `context_mask` | Keeps the face in view for clothes without repainting it | Small. One more optional input |
| 3 | Typed `GDH_STITCH` carrying the original, plus a `version` field | One wire instead of five, and the payload can evolve without breaking saved workflows | Small. A custom type shows as a new color in the UI |
| 4 | `min_crop_size` | A button-sized mask blown up 10× gives mush | Small. A little less zoom on tiny masks by design |
| 5 | `on_empty_mask = full canvas` | One bad segmentation does not kill a 10-shot series (Stage 13) | Small. A silent full repaint if you forget; it logs a warning |
| 6 | **Leave out:** color matching at stitch | Tempting, but it would fight an intentional new garment color. Stage 11 `GDH_LightingHarmony` owns tone matching | Saves a medium build and a trap |
| 7 | **Leave out for now:** outpaint extension and per-region crops | Outpainting is a separate job (`GDH_Outpaint` later, the padding code exists); per-region returns lists and breaks the single-wire design | Saves two phases. Revisit at Level 3 |

## Challenge to the plan

The lquesada pack gives hole fill, expand and blend inside the crop node. Copying that here would process the mask twice and undo the Mask Prep rule, so these nodes deliberately do less. If a creator wants the pieces in one node, that is a Mask Prep preset, not a crop knob.

Decisions I made (all reversible before build): context as a percent of the mask box rather than pixels; nine SDXL buckets in one combo instead of free width and height; `Full Canvas` as a mode instead of a third node.

## Phases (each small and testable)

1. `core/inpaint_crop.py`: bucket choice, box math, crop and scale, tests for edges, padding, batches, RGBA.
2. `core/inpaint_stitch.py` plus payload: round trip (crop then stitch with no change returns the original exactly), soft masks, size guards.
3. `nodes/inpaint_nodes.py`: both nodes, schemas, validation, registration, `node-manifest.json`.
4. Docs, `workflows/inpaint-crop-stitch-basic.json`, `workflows/gdh-all-nodes-test.json` covering every node (it currently lacks the Subject Segmenter), live check on Gibson's PC, `node-cold-reader` review.

## Verification plan

Unit tests run with `scripts\test.ps1` on Gibson's machine (the cloud container has no torch or `comfy_api`). Live checks: Step 1 and Step 2 on a single-person portrait, then a two-person photo; confirm outside-mask pixels equal the original.
