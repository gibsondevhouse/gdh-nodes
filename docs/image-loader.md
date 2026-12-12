# GDH Image Loader

`GDH_ImageLoader` — category `GDH/Loaders`

Loads one photo from ComfyUI's `input`, `temp` or `output` folder and hands the rest of the pack a clean starting point: rotated upright, an RGB image, a mask that always matches the image size, the width and height, the filename, and an optional SDXL-sized copy with the original kept for paste-back.

> [!NOTE]
> Status: **approved 2026-12-07, built; run verified in ComfyUI 0.48.2 through the API on 2026-12-12; the MaskEditor and canvas steps are still to be checked by hand** ([GDH-57](https://linear.app/gdh-nodes/issue/GDH-57)). Input and output IDs and order below become permanent once `node-manifest.json` locks.

## Why this node exists (and what core already does)

Core `LoadImage` already rotates from EXIF, reads PNG alpha as a mask and offers MaskEditor. This node is worth having for four things core does not do:

1. **The mask always matches the image.** Core returns a 64×64 zero mask when the file has no alpha. Wired into `GDH_MaskPrep` that is a size mismatch error. Here the mask is always `[1, H, W]` at the image's size (all zeros when nothing is painted).
2. **`width`, `height` and `filename` outputs**, so Save Image prefixes and size-aware nodes need no extra nodes.
3. **Optional SDXL resize with the original kept**, replacing `LoadImage` + `ImageScaleToTotalPixels` + `GetImageSize` + a string split.
4. **Safer loading**: path checked to stay inside ComfyUI's input, temp and output folders, first frame only, and odd formats (16-bit, palette, CMYK, phone multi-picture JPEG) handled.

## Mask and transparency are one thing

ComfyUI's MaskEditor does not save a separate mask file. It writes your painted area into the **alpha channel** of the image. A transparent PNG and a painted mask are therefore the same mechanism, and the rule is identical: `mask = 1 - alpha`. Transparent or painted area becomes `1.0` (the area to repaint). Opaque area becomes `0.0`.

A cutout PNG (subject opaque, background transparent) gives a **background** mask. For a subject mask, set `invert` on `GDH_MaskPrep`. This node deliberately has no invert option because Mask Prep owns mask shape.

## Inputs

Order is permanent. New inputs are only ever appended.

| # | Input | Type | Default | Notes |
| --- | --- | --- | --- | --- |
| 1 | `image` | combo + upload (`input` folder) | first file | Named `image` on purpose: ComfyUI's MaskEditor right-click option looks for a widget with that name. Accepts `folder/name.png` and MaskEditor's `name [input]` form. Linkable. |
| 2 | `resize` | combo `Off` / `SDXL (~1 MP)` | `Off` | `Off` returns the photo at its own size. |
| 3 | `multiple_of` *(advanced)* | combo `8` / `16` / `32` / `64` | `64` | Both sides are rounded to this. 64 is the SDXL convention; the minimum for the UNet is 8. |

## Outputs

Order is permanent. New outputs are only ever appended.

| # | Output | Type | Meaning |
| --- | --- | --- | --- |
| 0 | `image` | `IMAGE` `[1, H, W, 3]` | Upright RGB photo, at the resized size when `resize` is on. |
| 1 | `mask` | `MASK` `[1, H, W]` | `1 - alpha`, resized together with the image so they always align. |
| 2 | `width` | `INT` | Width of `image`. |
| 3 | `height` | `INT` | Height of `image`. |
| 4 | `filename` | `STRING` | File name without folder or extension, for example `beach_01`. Feed it to Save Image's prefix. |
| 5 | `original_image` | `IMAGE` `[1, H0, W0, 3]` | Upright photo at its **original** size, for paste-back. When `resize` is `Off` it is the same tensor as `image`, so no extra memory. |

`original_mask` is not shipped now. It can be appended as output 6 later if Stage 07 needs it, without breaking saved workflows.

Because the node has no `IMAGE` input, bypass has nothing to pass through; bypassing it simply removes the entry point.

## Behavior

1. **Open safely.** Resolve the name with ComfyUI's annotated-path helper, then require the real path to be inside ComfyUI's `input`, `temp` or `output` folder (rejects `..` and absolute paths sent through the API). Pillow's decompression-bomb limit stays on.
2. **First frame only.** Animated GIF/WebP and phone "multi-picture" JPEGs (MPO) can contain extra frames at other sizes. Only frame 0 is used.
3. **Rotate upright first** with EXIF orientation, **before** the alpha is split off, so image and mask rotate together.
4. **Split colour and alpha.** 8-bit and 16-bit (`I;16`) grayscale, palette with transparency, `LA`, `RGBA`, `CMYK` and `1` modes all end as straight (non-premultiplied) RGB plus an `L` alpha. CMYK is converted without an ICC profile (colour management is a later item).
5. **Mask.** `1 - alpha / 255`. No alpha means an all-zero mask at image size, and an info line is logged ("no transparent or painted area").
6. **Resize (only if on).**
   - `scale = sqrt(1 048 576 / (W × H))`, then each side is `max(multiple_of, round(side × scale / multiple_of) × multiple_of)`.
   - Aspect ratio is kept except for the rounding, which usually stretches under 4% on a side, and up to about 7% for unusual shapes (a 3:2 photo becomes 1280×832). Paste-back resizes to the original size, which undoes it exactly. Smaller photos are scaled **up** because SDXL wants about 1 MP.
   - Image uses Lanczos. The mask uses antialiased bilinear and is clamped to `0..1`, so a soft painted edge stays soft.
7. **Tensors.** `float32`, batch dimension kept (`B = 1`), returned as new tensors every run.

## Caching and errors

- **Cache key is the file's content hash**, so repainting in MaskEditor or replacing the file re-runs the node, and an untouched file never does.
- **Validation (before any work):** the file must exist; the error names the input and the fix ("Pick an image from the list or upload one.").
- **Unreadable or unsupported file:** error names the file and the Pillow reason.
- **Very large photos:** a 24 MP photo is about 290 MB as a float32 tensor. With `resize` on, both sizes are held in memory. This is noted in the docs; it is the price of keeping the original.

## Leaving room for a folder batch

The schema is append-only, but a folder batch changes what the node returns (many images, possibly different sizes), so it should be a **separate node**, `GDH_ImageFolderLoader`, not a mode on this one. Both will call the same `core/image_loader.py` function (`load_image_file(path, resize, multiple_of)`), so behavior cannot drift. Nothing on this node needs to change for that.

## Follow-up: mask mode

Inverting through Mask Prep is a little clunky for cutout PNGs. A `mask_mode` combo (for example `Painted / transparent area`, `Opaque area`) can be appended as input 4 with default equal to today's behavior, so saved workflows are unchanged. Tracked in Linear.

## Rejected for now

- **Invert mask option:** Mask Prep owns mask shape.
- **Custom megapixels knob:** YAGNI. A `megapixels` input and a `Custom` resize option can be appended later.
- **Snapping to the nearest SDXL bucket (832×1216 and friends):** more exact aspect but less predictable sizes; the sampler's presets already cover that.
- **`has_mask` boolean output:** Mask Prep already flags an empty mask with an `EMPTY` label.
- **Info preview, ICC conversion, mask filmstrip:** Soon/Later items.

## Test plan

Fixtures are generated inside the tests (no binary files committed) and cover: EXIF orientations 1–8 (image and mask rotate together), RGB / RGBA / palette-with-transparency / 16-bit / CMYK, no-alpha mask size, painted-alpha mask polarity, resize math (landscape, portrait, tiny, panorama, already-1MP), `multiple_of` options, original kept untouched, MPO/GIF first frame, path traversal rejected, missing file error, content-hash cache key, schema and manifest lock, and a loader → `GDH_MaskPrep` end-to-end test. Live ComfyUI checks (on Gibson's machine): MaskEditor round trip on this node, `scripts\test.ps1`, and the all-nodes workflow.

## Build phases

1. `core/image_loader.py` + tests (open, rotate, split, mask, resize).
2. `nodes/image_nodes.py` node + schema tests + manifest lock.
3. Docs, README/PACK/roadmap entries, `workflows/image-loader-mask-prep.json`, and `workflows/gdh-all-nodes-test.json` switched to this node.
4. Review (`comfy-node-craft review` + cold reader), then live verification.

## Example workflows

- [`workflows/image-loader-basic.json`](../workflows/image-loader-basic.json): Image Loader (SDXL resize on) into Mask Prep, with the preview shown. Open the loader in MaskEditor, paint, and queue.
- [`workflows/gdh-all-nodes-test.json`](../workflows/gdh-all-nodes-test.json): the full pack; `LoadImage` is replaced by `GDH Image Loader` with resize on, and `filename` goes to a preview box.
