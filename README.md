# GDH Nodes

Custom node pack for ComfyUI built on the **ComfyUI V3 API** (`comfy_api.latest`).

- **Requires:** ComfyUI `0.18+` (V3 extension entrypoint + `enable_expand` support)
- **Extra Python dependencies:** None (`dependencies = []`)

## Nodes

### GDH SDXL Loader (`GDH_SDXLLoader`, `GDH/Loaders`)

All-in-one SDXL loader combining a checkpoint, optional external VAE, CLIP skip, and up to five LoRA slots in a single node:

- **Automatic baked-in VAE fallback:** Leave `vae` unplugged to use the checkpoint's baked VAE, or connect an external `VAE` to pass it through.
- **Dynamic LoRA slots (`0`–`5`):** Expand or collapse rows with `+ Add LoRA` / `- Remove LoRA` while preserving hidden slot selections and saving the count in `lora_count`.
- **Strength lock & reordering:** Toggle `Lock model/clip` to mirror UNet/CLIP weights per slot, and right-click to swap adjacent slots (`Swap LoRA N ↔ N+1`).
- **Deterministic subgraph caching:** Expands into `CheckpointLoaderSimple` → optional `CLIPSetLastLayer` → `LoraLoader` chain with stable internal IDs so tweaking a downstream LoRA does not reload the checkpoint.
- **Non-blocking bypassed slots:** Stale filenames in disabled, `"None"`, `0.0`/`0.0`, or hidden slots never block execution.

See [docs/sdxl-loader.md](docs/sdxl-loader.md) for full input, validation, caching, MultiGPU, and API details.

### GDH SDXL KSampler (`GDH_SDXLKSampler`, `GDH/Sampling`)

SDXL-focused KSampler pairing selectable empty-latent resolution presets with `KSamplerAdvanced`-style handover controls:

- **Selectable SDXL empty latent:** Choose from 9 standard SDXL aspect-ratio presets or `Custom` (`width` / `height` + `batch_size`) right on the sampler when `latent_image` is unplugged.
- **Automatic external `LATENT` override:** Wire an external `LATENT` (for img2img, inpainting, or Pass 2) to automatically override the preset and batch size while preserving `noise_mask` and `batch_index`.
- **Visible handover controls:** Exposes `add_noise`, `start_at_step`, `end_at_step`, and `return_with_leftover_noise` directly on the node for clean multi-pass / base-to-refiner handovers.

See [docs/sdxl-ksampler.md](docs/sdxl-ksampler.md) for inputs, resolution presets, and Pass 1 → Pass 2 handover recipes.

### GDH SDXL Prompt (`GDH_SDXLPrompt`, `GDH/Conditioning`)

SDXL positive and negative conditioning in one node, replacing two `CLIP Text Encode (SDXL)` nodes and negative-prompt boilerplate:

- **Size conditioning that can't go stale:** `Auto (match latent)` lets SDXL's size conditioning follow whatever latent is sampled (preset changes, external latents, inpaint crops). Core `CLIP Text Encode (SDXL)` defaults to a fixed 1024×1024.
- **Prompt, scene and style parts:** wire the same scene and style into every pass of a multi-pass restyle; parts are joined cleanly without touching weights inside your text.
- **Quality and negative presets:** `Photo`, `Pony` and `Illustrious` tags placed where each model family expects them, plus a `Standard` negative by default.
- **Warnings for silent failures:** the console names fields that fall past the first ~75 tokens and fields with a stray parenthesis that cancels later weights.

See [docs/sdxl-prompt.md](docs/sdxl-prompt.md) for inputs, presets, size modes and the three-pass restyle recipe.

### GDH Image Loader (`GDH_ImageLoader`, `GDH/Loaders`)

Entry node for a photo, replacing `LoadImage` + `ImageScaleToTotalPixels` + `GetImageSize` + a filename split:

- **Mask that always fits:** transparent or MaskEditor-painted area becomes a `MASK` at the image's own size. Core `LoadImage` returns a 64×64 empty mask when nothing is painted.
- **Upright and safe:** EXIF rotation applied, first frame only, odd formats handled, and paths outside ComfyUI's folders are refused.
- **Optional SDXL resize:** about 1 MP with sides in multiples of 64, while `original_image` keeps the full-size photo for paste-back.
- **Handy outputs:** `width`, `height` and `filename` (no extension) for size-aware nodes and Save Image prefixes.

See [docs/image-loader.md](docs/image-loader.md) for inputs, outputs and behavior.

### GDH Mask Prep (`GDH_MaskPrep`, `GDH/Masking`)

Clean, refine, protect and inspect a mask in one node, replacing `GrowMask` + `FeatherMask` + `InvertMask` + `MaskComposite` chains:

- **Real contour feathering:** core `FeatherMask` only fades the four canvas borders. `outward` feathering fades around the mask edge and keeps thin straps solid.
- **Protection that wins:** a `protect_mask` (such as a face and hair mask) is applied last, so grow and feather never bleed into it.
- **Segmenter cleanup:** remove stray specks, solidify 0.9 interiors and fill button-sized holes without closing a hand-on-hip gap.
- **See it before you render:** a red/cyan overlay `preview` on your photo, with a red border and `EMPTY` label on any frame that ended up blank.

See [docs/mask-prep.md](docs/mask-prep.md) for inputs, operation order and the background-swap and clothes-swap recipes.

### GDH Subject Segmenter (`GDH_SubjectSegmenter`, `GDH/Masking`)

Tick the regions you want and get clean masks for a restyle, replacing RMBG + SegFormer + mask-math chains. Use `GDH_SubjectSegmenterV2`; the original `GDH_SubjectSegmenter` is deprecated.

- **One output per mask:** `person`, `background`, `clothes`, `face`, `hair`, `skin`, `eyes`, plus `selected` (everything ticked) and `mouth`. Unticked masks come out black, so wiring never changes.
- **Color-coded preview:** ticked masks in color, the rest greyed out.
- **Swappable parsing models:** SegFormer models loaded from `models/gdh_segmentation`. Weights are not shipped; check each model's license before commercial use.
- **Finds regions, does not shape them:** pair it with `GDH_MaskPrep` for grow, feather and cleanup.

See [docs/subject-segmenter.md](docs/subject-segmenter.md) for the output contract, models and recipes.

### GDH Inpaint Crop & Stitch (`GDH_InpaintCrop`, `GDH_InpaintStitch`, `GDH/Inpaint`)

Redraw only the masked part of a photo at an SDXL size, then paste it back into the untouched original.

- **Crop & Stitch or Full Canvas:** one combo, same wiring.
- **Status:** unit tested and run in ComfyUI through the API (2026-12-12).

See [docs/inpaint-crop-stitch.md](docs/inpaint-crop-stitch.md).

### GDH Tiled Finish (`GDH_TiledFinish`, `GDH/Image`)

Upscale a finished image, repaint it lightly in tiles and sharpen it, in one node:

- **Tiles fitted to the image:** 1024 to 2048 is four tiles, blended across the whole overlap.
- **Upscale model optional:** plug one in for crisper detail; otherwise lanczos.
- **No checkpoint needed for a plain upscale:** set `redraw_strength` to 0.

See [docs/tiled-finish.md](docs/tiled-finish.md) for wiring, settings and limits.

### GDH Upscale Loader (`GDH_UpscaleLoader`, `GDH/Loaders`)

The upscale model and an upscale-only prompt in one node, wired straight into GDH Tiled Finish.

See [docs/upscale-loader.md](docs/upscale-loader.md).

### GDH Region Detail (`GDH_RegionDetail`, `GDH/Image`)

Redraw face, hair, eyes, mouth and teeth, or clothes at full SDXL size, each with its own prompt and strength, before upscaling. Eyes and mouth need a face-parsing segmentation model.

See [docs/region-detail.md](docs/region-detail.md).

## Installation

1. Clone this repository into your ComfyUI `custom_nodes` directory:
   ```bash
   git clone https://github.com/gibsondevhouse/gdh-nodes.git custom_nodes/gdh-nodes
   ```
2. Restart ComfyUI. No extra `pip install` step is required.

<details>
<summary>Windows NTFS junction setup (optional, for keeping the repo outside custom_nodes)</summary>

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_links.ps1
```

This links `$HOME\Documents\ComfyUI\custom_nodes\gdh-nodes` (override with `$env:COMFYUI_CUSTOM_NODES`) to your checkout and mirrors `.agents\skills` to `.claude\skills`. To remove a junction safely without deleting source files, use File Explorer or `cmd /c rmdir "<junction_path>"`.

</details>

## Repository Layout

```text
gdh-nodes/
├── __init__.py          # ComfyUI V3 entrypoint (comfy_entrypoint) + WEB_DIRECTORY
├── core/                # Pure Python/PyTorch logic (unit-testable without a server)
├── nodes/               # Thin ComfyUI V3 node wrappers (io.ComfyNode)
├── web/                 # Frontend JS extensions (Legacy Canvas & Nodes 2.0)
├── docs/                # User-facing node documentation + roadmap
├── tests/               # Fast unittest & Node.js UI tests
├── workflows/           # Example ComfyUI .json workflows (e.g. sdxl-prompt-basic.json)
├── scripts/             # Junction setup and test runner helpers
├── .agents/skills/      # comfy-node-craft skill (design/build/review playbooks, lint + manifest checker)
├── node-manifest.json   # Locked node IDs, input IDs/order and outputs (protects saved workflows)
├── PACK.md              # Durable pack brief: purpose, conventions, shipped nodes
├── CHANGELOG.md         # What shipped in each stage
├── pyproject.toml       # Pack metadata & Comfy Registry configuration
└── LICENSE              # MIT License
```

## Development & Testing

Testing is local only: run `scripts\test.ps1` before pushing. The repo has no hosted CI, by choice.

Run the fast suite via ComfyUI's Python environment. It runs every `tests/test_*.py` unit test (including the Node.js UI tests, skipped if Node.js is missing), then the `comfy-node-craft` V3 schema lint and the `node-manifest.json` compatibility check:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\test.ps1
```

Override paths if your ComfyUI install lives elsewhere:

```powershell
$env:COMFYUI_CORE = "C:\path\to\ComfyUI"
$env:COMFYUI_PYTHON = "C:\path\to\.venv\Scripts\python.exe"
powershell -ExecutionPolicy Bypass -File scripts\test.ps1
```

Run the frontend UI behavioural tests directly with Node.js:

```bash
node tests/frontend/sdxl_loader_ui.test.mjs
```

## Roadmap

Stages 01–06 are on `master`. Stage 07 (inpaint crop and stitch) and Stages 17–20 (tiled finish, upscale loader, region detail, mouth and teeth) are in open pull requests. Next is Stage 21, hardening the shipped nodes. See [docs/sdxl-restyle-roadmap.md](docs/sdxl-restyle-roadmap.md) for the full plan and [CHANGELOG.md](CHANGELOG.md) for what shipped when.

## License

MIT — see [LICENSE](LICENSE).
