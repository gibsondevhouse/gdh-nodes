# Changelog

All notable changes to GDH Nodes, grouped by development stage. Each stage lands as one pull request into `master`. Node IDs, input IDs and input/output order for shipped nodes are locked in [node-manifest.json](node-manifest.json).

No version has been tagged yet; `pyproject.toml` reads `0.1.0`.

## Unreleased

### Stage 21: fixes from the fresh review

- **Fixed** outward and inward feathering stepping from 100% to about 45% in one pixel; the fade is now smooth, in GDH Mask Prep and Region Detail. Saved workflows render slightly differently near mask edges.
- **Changed** a newly added GDH Subject Segmenter starts with background unticked, so `selected` no longer covers the whole picture. Saved workflows keep their own ticks.

### Stage 21 Phase 04: proof

- **Changed** the tests also run on a machine with no GPU. Testing stays local (`scripts\test.ps1`); there is no hosted CI.
- **Fixed** the Tiled Finish and Region Detail example workflows still randomising the seed, and the KSampler zero-step error giving the wrong advice when `end_at_step` is the limit.

### Stage 21 Phase 03: clarity and compatibility

- **Changed** tooltips now say `end_at_step` is exclusive, how to do img2img, and that ControlNet and area conditioning are not cropped in Region Detail.
- **Added** the Region Detail report and the segmenter preview are shown on the node itself.
- **Fixed** `GDH_SDXLLoader` resetting its saved height on load; `GDH_ImageLoader` now follows ComfyUI's intermediate device and dtype.

### Stage 21 Phase 02: memory and speed

- **Changed** lanczos resizing works one tap at a time, Tiled Finish works through a batch one image at a time, and needless tensor copies are gone. Peak extra RAM measured on CPU: 24 MP stitch 4575 to 1000 MB, four-image finish 3529 to 669 MB.
- **Changed** segmenter role maps are kept in half precision, so photos up to about 36 MP stay cached.
- **Changed** the segmenter asks ComfyUI to free GPU memory before loading a parsing model.

### Stage 21 Phase 01: wrong or silent results

- **Changed** `GDH_SDXLKSampler` now stops with an error when no steps would run, or when `add_noise` is disabled with no latent. Workflows that relied on either need their values fixed.
- **Changed** the seed control on `GDH_TiledFinish` and `GDH_RegionDetail` starts on `fixed`.
- **Changed** mask and photo shapes may differ by up to 7% before an error.
- **Deprecated** `GDH_ExampleInvert`.
- **Fixed** `solidify = 0` whitening the whole mask; the segmenter cache mixing up images of different shape; parsing models staying on the GPU with `keep_loaded` off; values outside 0..1 from inpaint crops; dark 16-bit images loading far too bright; Tiled Finish resizing through 8-bit; inpaint errors naming the wrong node.
- **Added** console warnings for a stretched inpaint crop and a Region Detail run with nothing to do.

### Stage 20: mouth and teeth (2026-12-12)

- **Added** a `mouth` mask and `include_mouth` to `GDH_SubjectSegmenterV2`, and `mouth_*` inputs to `GDH_RegionDetail`. All are appended, so saved workflows keep their wiring.

### Stage 19: `GDH_RegionDetail` (2026-12-12)

- **Added** `GDH_RegionDetail` (`GDH/Image`): masked detail pass for clothes, hair, face and eyes, each with its own switch, mask, prompt and strength. Docs: [docs/region-detail.md](docs/region-detail.md).

### Stage 18: `GDH_UpscaleLoader` (2026-12-12)

- **Added** `GDH_UpscaleLoader` (`GDH/Loaders`): upscale model plus positive and negative prompts used only by the tiled redraw, with an optional `base_text`. Docs: [docs/upscale-loader.md](docs/upscale-loader.md).

### Stage 17: `GDH_TiledFinish` (2026-12-12)

- **Added** `GDH_TiledFinish` (`GDH/Image`): upscale (optional upscale model), tiled low-strength redraw with tiles fitted to the image, and sharpen. Docs: [docs/tiled-finish.md](docs/tiled-finish.md); example workflow `workflows/tiled-finish-basic.json`.

### Stage 07: `GDH_InpaintCrop` and `GDH_InpaintStitch`

- **Added** crop-to-mask and paste-back nodes (`GDH/Inpaint`) with `Crop & Stitch` and `Full Canvas` modes. Docs: [docs/inpaint-crop-stitch.md](docs/inpaint-crop-stitch.md). Not yet verified in a live ComfyUI run.

### Stage 06 — `GDH_SubjectSegmenter` ([PR #8](https://github.com/gibsondevhouse/gdh-nodes/pull/8), 2026-12-07)

- **Added** `GDH_SubjectSegmenter` (`GDH/Masking`): checkbox auto-masking (person, background, clothes, face, hair, skin, eyes plus a color-coded preview) with swappable SegFormer parsing models loaded from `models/gdh_segmentation`. Docs: [docs/subject-segmenter.md](docs/subject-segmenter.md). Better models are tracked in GDH-59.

### Stage 05b — `GDH_ImageLoader` ([PR #7](https://github.com/gibsondevhouse/gdh-nodes/pull/7), 2026-12-07)

- **Added** `GDH_ImageLoader` (`GDH/Loaders`): EXIF rotate, size-matched mask from alpha or MaskEditor, width/height/filename outputs, and optional SDXL resize with the original kept. Docs: [docs/image-loader.md](docs/image-loader.md); example workflow `workflows/image-loader-basic.json`.

### Stage 05 — `GDH_MaskPrep` ([PR #6](https://github.com/gibsondevhouse/gdh-nodes/pull/6), 2026-12-07)

- **Added** `GDH_MaskPrep` (`GDH/Masking`): cleanup, grow/shrink, outward/centered/inward feather, invert, hole fill, protected area with halo, and a tinted preview. Docs: [docs/mask-prep.md](docs/mask-prep.md); workflows `mask-prep-basic.json` and `gdh-all-nodes-test.json`.

### Stage 04 — `GDH_SDXLPrompt` ([PR #4](https://github.com/gibsondevhouse/gdh-nodes/pull/4), 2026-12-05)

- **Added** `GDH_SDXLPrompt` (`GDH/Conditioning`): SDXL positive and negative conditioning in one node, replacing two `CLIP Text Encode (SDXL)` nodes.
  - `Auto (match latent)` size conditioning that follows the sampled latent, plus a `Custom` mode.
  - Prompt, scene and style parts joined without touching weights inside the text.
  - Quality presets (`Photo`, `Pony`, `Illustrious`) and negative presets (`Standard` by default), with optional zeroing of an empty negative.
  - Console warnings for fields past the first ~75 tokens and for unbalanced parentheses.
- **Added** [docs/sdxl-prompt.md](docs/sdxl-prompt.md) and the example workflow [workflows/sdxl-prompt-basic.json](workflows/sdxl-prompt-basic.json).
- **Added** [docs/sdxl-restyle-roadmap.md](docs/sdxl-restyle-roadmap.md), the three-level SDXL photo restyle plan (Stages 04–15).
- **Fixed** test tooling to find the relocated ComfyUI core and the lint hook path.

### Stage 03 — Scrubbable strengths, `GDH_SDXLKSampler` and tooling ([PR #3](https://github.com/gibsondevhouse/gdh-nodes/pull/3), 2026-12-05)

- **Added** `GDH_SDXLKSampler` (`GDH/Sampling`): 9 SDXL resolution presets plus `Custom`, automatic external `LATENT` override, and visible `KSamplerAdvanced`-style handover controls. Docs: [docs/sdxl-ksampler.md](docs/sdxl-ksampler.md).
- **Changed** `GDH_SDXLLoader` strength fields to drag-to-scrub numeric widgets, re-wrapped safely when the node is refreshed.
- **Added** the `comfy-node-craft` skill, `node_craft.py` lint/manifest checker, `node-manifest.json`, `PACK.md` and pack metadata in `pyproject.toml`.
- **Changed** `GDH_ExampleInvert` to dev-only.

### Stage 02 — SDXL Loader UI polish ([PR #2](https://github.com/gibsondevhouse/gdh-nodes/pull/2), 2026-12-05)

- **Added** a `Lock model/clip` strength toggle and right-click `Swap LoRA N ↔ N+1` slot reordering to `GDH_SDXLLoader`, with canvas undo support and UI tests. No schema changes.

### Stage 01 — `GDH_SDXLLoader` ([PR #1](https://github.com/gibsondevhouse/gdh-nodes/pull/1), 2026-12-05)

- **Added** `GDH_SDXLLoader` (`GDH/Loaders`): checkpoint, optional external VAE with baked-in fallback, CLIP skip, and up to five LoRA slots with `+ Add LoRA` / `- Remove LoRA`. Expands into a cached core subgraph. Docs: [docs/sdxl-loader.md](docs/sdxl-loader.md).
