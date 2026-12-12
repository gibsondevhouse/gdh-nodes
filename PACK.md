# GDH Nodes (`gdh-nodes`)

Durable pack brief loaded automatically by `comfy-node-craft context`.

## Purpose & Audience

Personal-first, shareable ComfyUI V3 (`comfy_api.latest`) custom node pack focused on **SDXL** workflows—replacing fragmented multi-node chains and V1 packs with high-performing, easy-to-understand, cache-friendly nodes. (**Flux is out of scope until further notice.**)

## Conventions

- **V3 API only:** `comfy_api.latest` (`io.ComfyNode` with `@classmethod` methods). Never define `NODE_CLASS_MAPPINGS` in `__init__.py`.
- **Naming:** Every `node_id` is prefixed `GDH_`; every `category` lives under `GDH/...`.
- **Architecture:** Pure Python/PyTorch logic lives in `core/`; thin `io.ComfyNode` wrappers live in `nodes/` and register in `nodes/__init__.py` (`ALL_NODES`). Optional JS ergonomics live in `web/` and must never be required for API execution.
- **Compatibility:** Shipped node IDs, input IDs, and input/output order are locked in [node-manifest.json](node-manifest.json). Use `io.NodeReplace` + `is_deprecated=True` for migrations.
- **Dependencies:** External Python/ML dependencies are permitted when needed for high-performing, pack-replacing nodes (always ask explicit user approval before running `pip install`, and never pin or override `torch`, `torchvision`, `torchaudio`, or `numpy`). Prefer ComfyUI's bundled stack (`torch`, `numpy`, `Pillow`, `scipy`, `einops`, `cv2`, `transformers`, `ultralytics`) when sufficient.

## Shipped & Registered Nodes

| `node_id` | Category | Role | Docs |
|---|---|---|---|
| `GDH_SDXLLoader` | `GDH/Loaders` | All-in-one SDXL checkpoint + up to 5 LoRAs + CLIP skip + baked-in VAE fallback | [docs/sdxl-loader.md](docs/sdxl-loader.md) |
| `GDH_SDXLKSampler` | `GDH/Sampling` | SDXL KSampler with 9 resolution presets (`Custom` escape hatch) & handover controls | [docs/sdxl-ksampler.md](docs/sdxl-ksampler.md) |
| `GDH_SDXLPrompt` | `GDH/Conditioning` | SDXL positive + negative conditioning: prompt, scene/style parts, quality & negative presets, size conditioning that matches the sampled latent | [docs/sdxl-prompt.md](docs/sdxl-prompt.md) |
| `GDH_MaskPrep` | `GDH/Masking` | Mask cleanup, grow/shrink, outward feather, protected area and tinted preview in one deterministic step | [docs/mask-prep.md](docs/mask-prep.md) |
| `GDH_SubjectSegmenter` | `GDH/Masking` | **Deprecated, use V2.** Checkbox auto-masking: person, background, clothes, face, hair, skin, eyes plus a color-coded preview, from swappable SegFormer parsing models | [docs/subject-segmenter.md](docs/subject-segmenter.md) |
| `GDH_ImageLoader` | `GDH/Loaders` | Photo loader: EXIF rotate, size-matched mask from alpha or MaskEditor, width/height/filename, optional SDXL resize with the original kept | [docs/image-loader.md](docs/image-loader.md) |
| `GDH_SubjectSegmenterV2` | `GDH/Masking` | Checkbox auto-masking (person, background, clothes, face, hair, skin, eyes, selected, preview, mouth) via SegFormer body and face parsing models | [docs/subject-segmenter.md](docs/subject-segmenter.md) |
| `GDH_InpaintCrop` | `GDH/Inpaint` | Crop & scale to an SDXL bucket (or Full Canvas) with typed `GDH_STITCH` payload and crop preview | [docs/inpaint-crop-stitch.md](docs/inpaint-crop-stitch.md) |
| `GDH_InpaintStitch` | `GDH/Inpaint` | Paste a sampled crop back into the untouched full-resolution original photo | [docs/inpaint-crop-stitch.md](docs/inpaint-crop-stitch.md) |
| `GDH_TiledFinish` | `GDH/Image` | Upscale, tiled redraw and sharpen for a finished image | [docs/tiled-finish.md](docs/tiled-finish.md) |
| `GDH_UpscaleLoader` | `GDH/Loaders` | Upscale model plus an upscale-only prompt | [docs/upscale-loader.md](docs/upscale-loader.md) |
| `GDH_RegionDetail` | `GDH/Image` | Redraw selected subject parts before upscaling | [docs/region-detail.md](docs/region-detail.md) |
| `GDH_ExampleInvert` | `GDH/Examples` | **Deprecated.** Starter dev-only example node blending an image with its RGB-inverted copy (alpha preserved) | — |

## Roadmap

- **SDXL Photo Restyle & Series Roadmap:** [docs/sdxl-restyle-roadmap.md](docs/sdxl-restyle-roadmap.md) — Incremental three-level SDXL plan (Level 1 core Background/Clothes/Style pipeline -> Level 2 ControlNet, IP-Adapter, Lighting Harmony & Face Protect -> Level 3 series automation & polish).
- **Linear Project:** [SDXL Photo Restyle & Series Suite](https://linear.app/gdh-nodes/project/sdxl-photo-restyle-and-series-suite-6a521929a366) (`P-GDH-1`, team `GDH-Nodes`) — tracks Level 1-3 milestones and Stages 04-15 (`GDH-5` through `GDH-16`).
