# SDXL Photo Restyle & Series Roadmap

Multi-stage roadmap for building a high-performing, creator-friendly **SDXL** node suite in `gdh-nodes` that transforms photos of one or more people—swapping the background, matching wardrobe to the new scene, and applying a cohesive visual style—while keeping faces, hair, and poses intact.

> [!NOTE]
> **Linear Tracking:** Tracked in Linear project [SDXL Photo Restyle & Series Suite](https://linear.app/gdh-nodes/project/sdxl-photo-restyle-and-series-suite-6a521929a366) (`P-GDH-1`, team `GDH-Nodes`). Project milestones correspond 1-to-1 with **Build Level 1**, **Build Level 2**, and **Build Level 3**.

---

## 1. Purpose & Scope

- **Workflow Goal:** Take any input photo containing **one person or multiple people**, replace the **background** (Step 1), swap **clothes** to match the new setting (Step 2), and apply a cohesive **global style** across the whole scene (Step 3)—without losing facial identity, hair, or natural pose.
- **Strictly SDXL-Only:** All builds in this roadmap target **SDXL**. Flux (`FLUX.1` / `FLUX.2`) is **out of scope until further notice**.
- **Dependency Philosophy:** This pack is **not** restricted to zero external dependencies. We prioritize high-performing, easy-to-understand ComfyUI V3 nodes that replace fragmented V1 node packs (`ComfyUI_IPAdapter_plus`, `comfyui_controlnet_aux`, RMBG/SegFormer, `ComfyUI-Inpaint-CropAndStitch`, etc.). Any new Python dependency requires explicit user approval before running `pip install`, and we never pin or override `torch`, `torchvision`, `torchaudio`, or `numpy`.
- **Incremental Build & Ship Cadence:**
  1. Each stage follows the `comfy-node-craft` gate (`design` docs in `plans/stage-NN-<slug>/` -> phased `build` -> `scripts\test.ps1` -> `review` -> PR).
  2. Smaller, single-purpose composable nodes are encouraged on the way to the goal so every stage is independently testable, cacheable, and reusable.
  3. **Ship by level:** Stabilize, verify, and push **Build Level 1** first; build **Build Level 2** additively on top of Level 1 without breaking saved workflows; then polish and ship **Build Level 3**.

---

## 2. High-Level Pipeline Overview

Splitting the workflow into **three cached generation stages** fed by a **single upstream segmentation pass** solves the three classic restyling failures—mask drift across passes, pasted-on lighting, and melted faces during stylization:

```mermaid
flowchart TD
    A["Input Photo (1+ people)"] --> B["Mask & Subject Pass (Run ONCE on original)"]
    B -->|"person_mask & background_mask"| S1["Step 1: Background Swap + Lighting Harmony"]
    A --> S1
    B -->|"clothes_mask (face, hair, hands excluded)"| S2["Step 2: Wardrobe / Clothes Swap (Crop & Stitch)"]
    S1 --> S2
    B -->|"face_hair_mask"| S3["Step 3: Global Style Transfer (Structure + Style + Face Protection)"]
    S2 --> S3
    S3 --> Z["Final Styled Image / Series"]
```

### How Existing Shipped Nodes Fit In

- **[`GDH_SDXLLoader`](sdxl-loader.md)** (`GDH/Loaders`) remains the single entry point supplying `MODEL`, `CLIP`, and `VAE` (with up to 5 LoRAs, CLIP skip, and baked-in VAE fallback) to every stage below.
- **[`GDH_SDXLKSampler`](sdxl-ksampler.md)** (`GDH/Sampling`) stays completely untouched and backwards-compatible (`node-manifest.json` locked), continuing to serve standard txt2img, img2img, and Pass 1 -> Pass 2 refiner workflows.

---

## Status at a glance

| Stage | Node(s) | Status |
|---|---|---|
| 01 | `GDH_SDXLLoader` | Shipped ([PR #1](https://github.com/gibsondevhouse/gdh-nodes/pull/1)) |
| 02 | `GDH_SDXLLoader` UI polish (strength lock, slot swap) | Shipped ([PR #2](https://github.com/gibsondevhouse/gdh-nodes/pull/2)) |
| 03 | Scrubbable strengths + `GDH_SDXLKSampler` | Shipped ([PR #3](https://github.com/gibsondevhouse/gdh-nodes/pull/3)) |
| 04 | `GDH_SDXLPrompt` | Shipped ([PR #4](https://github.com/gibsondevhouse/gdh-nodes/pull/4)) |
| 05 | `GDH_MaskPrep` | Shipped ([PR #6](https://github.com/gibsondevhouse/gdh-nodes/pull/6)) |
| 05b | `GDH_ImageLoader` | Shipped ([PR #7](https://github.com/gibsondevhouse/gdh-nodes/pull/7)) |
| 06 | `GDH_SubjectSegmenter` | Shipped ([PR #8](https://github.com/gibsondevhouse/gdh-nodes/pull/8)); better models tracked in GDH-59 |
| 07 | `GDH_InpaintCrop` + `GDH_InpaintStitch` | In review ([PR #10](https://github.com/gibsondevhouse/gdh-nodes/pull/10)); live API run passed, canvas check pending ([inpaint-crop-stitch.md](inpaint-crop-stitch.md)) |
| 08–15 | See below | Planned |
| 17 | `GDH_TiledFinish` | In review ([PR #11](https://github.com/gibsondevhouse/gdh-nodes/pull/11)) |
| 18 | `GDH_UpscaleLoader` | In review ([PR #12](https://github.com/gibsondevhouse/gdh-nodes/pull/12)) |
| 19 | `GDH_RegionDetail` | In review ([PR #13](https://github.com/gibsondevhouse/gdh-nodes/pull/13)) |
| 20 | Mouth and teeth mask and detail part | In review ([PR #14](https://github.com/gibsondevhouse/gdh-nodes/pull/14)) |
| 21 | Hardening of all shipped nodes | Planning |

Stages 01–03 predate this roadmap; Stage 04 is the first Level 1 stage. Last updated 2026-12-12.

---

## 3. Build Level 1 — Does the Job (SDXL Core Restyle Pipeline)

**Goal:** Deliver a reliable, end-to-end SDXL workflow for **Background -> Clothes -> Style** using small, composable V3 nodes and standard ComfyUI types (`MODEL`, `CLIP`, `VAE`, `CONDITIONING`, `LATENT`, `IMAGE`, `MASK`). Every Level 1 node is designed so Level 2's `ControlNet`, `IPAdapter`, `LightingHarmony`, and `FaceProtect` nodes plug straight into existing wires with zero breaking changes.

### Stages in Level 1

1. **Stage 04 — `GDH_SDXLPrompt`** (`GDH/Conditioning`) — **Shipped on `master` (PR #4)** · docs: [sdxl-prompt.md](sdxl-prompt.md) · workflow: [sdxl-prompt-basic.json](../workflows/sdxl-prompt-basic.json) ([GDH-5](https://linear.app/gdh-nodes/issue/GDH-5/stage-04-gdh-sdxlprompt-unified-sdxl-prompt-and-negative-conditioning))
   - **Replaces:** Dual `CLIPTextEncodeSDXL` nodes + repetitive negative-prompt boilerplate.
   - **Role:** Clean bridge between `GDH_SDXLLoader` (`CLIP`) and SDXL samplers, with positive/negative text boxes, optional negative/quality presets, optional scene/style suffix appending, and automatic SDXL target-size conditioning.
2. **Stage 05 — `GDH_MaskPrep`** (`GDH/Masking`) — **Shipped on `master`** · docs: [mask-prep.md](mask-prep.md) · workflow: [mask-prep-basic.json](../workflows/mask-prep-basic.json) ([GDH-6](https://linear.app/gdh-nodes/issue/GDH-6/stage-05-gdh-maskprep-reusable-mask-grow-feather-subtract-and-preview))
   - **Replaces:** `GrowMask` + `FeatherMask` + `InvertMask` + `MaskComposite` chains.
   - **Role:** Complete mask-refinement node: `grow_shrink`, outward/centered/inward `feather`, `invert`, speck removal, `solidify`, small-hole fill, an optional `protect_mask` with halo (e.g., protecting faces, hair, and hands in a clothes mask), and a tinted overlay `preview` image. Owns mask shape; design: [mask-prep.md](mask-prep.md).
   - **Stage 05b — `GDH_ImageLoader`** (`GDH/Loaders`) — **Shipped on `master`** · docs: [image-loader.md](image-loader.md) · workflow: [image-loader-basic.json](../workflows/image-loader-basic.json) ([GDH-57](https://linear.app/gdh-nodes/issue/GDH-57)). Entry node that makes Mask Prep testable end to end.
3. **Stage 06 — `GDH_SubjectSegmenter`** (`GDH/Masking`) — **Level 1 shipped (checkbox auto-masking, SegFormer parsing models); better models tracked in [GDH-59](https://linear.app/gdh-nodes/issue/GDH-59/subject-segmenter-find-better-segmentation-models)** · docs: [subject-segmenter.md](subject-segmenter.md) ([GDH-7](https://linear.app/gdh-nodes/issue/GDH-7/stage-06-gdh-subjectsegmenter-multi-person-parsing-and-hair-aware))
   - **Replaces:** RMBG/BiRefNet + SegFormer human-parsing + multi-node mask math (6-8 nodes -> 1).
   - **Role:** Runs human parsing + hair-aware matting **once** on the original photo (supports 1 person or multiple people) and outputs:
     - `person_mask` (all detected people, hair-aware edges)
     - `background_mask` (inverse of `person_mask`)
     - `clothes_mask` (garments across all people, with face, hair, and hands automatically excluded)
     - `face_hair_mask` (combined face + hair protection mask)
     - `preview` (color-coded overlay `IMAGE` for instant visual verification)
   - **Forward compatibility:** Exposes a V3 `DynamicCombo` for the segmentation backend so Level 2/future matting upgrades never break saved Level 1 workflows.
4. **Stage 07 — `GDH_InpaintCrop` + `GDH_InpaintStitch`** (`GDH/Inpaint`) — **Implemented, in review (PR #10); live API run passed, canvas check pending** · docs: [inpaint-crop-stitch.md](inpaint-crop-stitch.md) · workflow: [inpaint-crop-stitch-basic.json](../workflows/inpaint-crop-stitch-basic.json) ([GDH-8](https://linear.app/gdh-nodes/issue/GDH-8/stage-07-gdh-inpaintcrop-and-gdh-inpaintstitch-full-canvas-and-crop))
   - **Replaces:** `InpaintCropAndStitch` / manual `ImageCrop` + `ImageCompositeMasked` chains.
   - **Role:** Composable crop-to-mask and stitch-back pair. Owns context padding and stitching only; mask shape (grow, feather) stays in `GDH_MaskPrep`, so Stage 07 gets no grow or blend knobs:
     - **`Full Canvas` mode** for Step 1 (Background Swap) where the entire scene must regenerate around all people.
     - **`Crop & Stitch` mode** for Step 2 (Clothes Swap), cropping tightly around `clothes_mask` with configurable context padding so SDXL generates crisp fabric texture at full resolution before seamlessly stitching back into the scene.
5. **Stage 08 — `GDH_SDXLInpaintSampler`** (`GDH/Sampling`) ([GDH-9](https://linear.app/gdh-nodes/issue/GDH-9/stage-08-gdh-sdxlinpaintsampler-sdxl-masked-and-img2img-denoise))
   - **Replaces:** `InpaintModelConditioning` + `DifferentialDiffusion` + `KSampler` + `VAEDecode` chains (and avoids altering `GDH_SDXLKSampler`'s locked manifest).
   - **Role:** Clean SDXL masked/img2img sampler with a creator-friendly `denoise` (`0.0-1.0`) control, built-in soft-edge / differential diffusion blending, proper `noise_mask` propagation, and optional `VAE` decode. Powers Step 1 (Background), Step 2 (Clothes), and Level 1 Step 3 (prompt-driven img2img Style).

### Level 1 Push Gate

Before starting Level 2, Level 1 must be stabilized and pushed to `master`:

- [ ] Every Stage 04-08 passes `powershell -ExecutionPolicy Bypass -File scripts\test.ps1` (unit tests, V3 schema lint, `node-manifest.json` integrity).
- [ ] Each touched node passes `comfy-node-craft review` (including `node-cold-reader` audit).
- [ ] Live ComfyUI end-to-end verification succeeds on both a **single-person portrait** and a **multi-person photo**.
- [ ] Permanent docs (`docs/*.md`) and a runnable Level 1 workflow JSON (`workflows/`) are committed.
- [ ] Stage PRs are merged and pushed cleanly.

---

## 4. Build Level 2 — Done Right (Full Precision SDXL Suite)

**Goal:** Upgrade Level 1 from "prompt-only restyle" into a production-grade replacement for fragmented V1 third-party packs—adding **structure locking**, **reference-image style transfer**, **background-to-subject relighting**, and **multi-person face protection**.

**Compatibility Rule:** Level 2 is strictly **additive** on top of Level 1. All Level 1 node IDs, input IDs, and port orders stay locked.

### Stages in Level 2

1. **Stage 09 — `GDH_ControlNet`** (`GDH/Conditioning`) ([GDH-10](https://linear.app/gdh-nodes/issue/GDH-10/stage-09-gdh-controlnet-unified-sdxl-controlnet-with-built-in))
   - **Replaces:** `ControlNetLoader` + `comfyui_controlnet_aux` preprocessors + `ControlNetApplyAdvanced` (4-5 nodes -> 1).
   - **Role:** Unified SDXL ControlNet node with built-in, auto-matched preprocessors (`Depth`, `Lineart / SoftEdge`, `Canny`, `OpenPose`) and cached preprocessor outputs (`enable_expand` / intermediate caching) so adjusting strength or switching styles never re-runs preprocessing or reloads ControlNet weights. Locks pose, framing, and facial geometry during Step 2 and Step 3.
2. **Stage 10 — `GDH_IPAdapter`** (`GDH/Conditioning`) ([GDH-11](https://linear.app/gdh-nodes/issue/GDH-11/stage-10-gdh-ipadapter-native-v3-sdxl-ip-adapter-for-style-and))
   - **Replaces:** `IPAdapterUnifiedLoader` + `CLIPVisionLoader` + `PrepImageForClipVision` + `IPAdapterAdvanced` (5-7 nodes -> 1).
   - **Role:** Native V3 SDXL IP-Adapter with plain-English presets (`Style Only`, `Strong Style`, `Style + Composition`, `Subject Reference`), aspect-safe reference image preparation (no center-crop distortion), and cached CLIP Vision embeddings. Drives Step 3 (Style Transfer) from any reference artwork or photo.
3. **Stage 11 — `GDH_LightingHarmony`** (`GDH/Image` or `GDH/Sampling`) ([GDH-12](https://linear.app/gdh-nodes/issue/GDH-12/stage-11-gdh-lightingharmony-subject-to-background-relighting-and))
   - **Replaces:** Manual color-match + edge-blur + low-denoise img2img hacks after background swaps.
   - **Role:** Eliminates the "cut-and-pasted" look in Step 1 by matching ambient color temperature, contrast, and soft rim/edge light from the new background onto the segmented people while preserving skin and hair detail.
4. **Stage 12 — `GDH_FaceProtect`** (`GDH/Sampling`) ([GDH-13](https://linear.app/gdh-nodes/issue/GDH-13/stage-12-gdh-faceprotect-multi-person-face-protection-for-style))
   - **Replaces:** Multi-node `FaceDetailer` / mask-blend workarounds during heavy stylization.
   - **Role:** Uses `face_hair_mask` from `GDH_SubjectSegmenter` during Step 3 (Style Transfer) to apply controlled denoise damping and/or multi-person face refinement—so bold painterly, comic, or cinematic styles unify the scene without melting or distorting anyone's face.

### Level 2 Push Gate

- [ ] `powershell -ExecutionPolicy Bypass -File scripts\test.ps1` passes with zero manifest regressions on Level 1 nodes.
- [ ] Each new Level 2 node passes `comfy-node-craft review` (`node-cold-reader`).
- [ ] Live ComfyUI verification confirms seamless lighting in Step 1, crisp garment fit in Step 2, and recognizable multi-person faces under strong Step 3 styles.
- [ ] Level 1 saved workflows still load and execute without errors alongside Level 2 upgrades.
- [ ] Docs (`docs/*.md`) and a Level 2 workflow JSON (`workflows/`) are committed and pushed.

---

## 5. Build Level 3 — Worth Sharing (SDXL Series Automation & Polish)

**Goal:** Turn the Level 2 SDXL suite into a polished, shareable pack for generating **entire series** of consistent restyled images from one photo (e.g., 10 scenes x matched outfits x consistent style) with minimal manual wiring. **Still strictly SDXL (Flux remains out of scope).**

### Stages in Level 3

1. **Stage 13 — `GDH_SeriesPromptList`** (`GDH/Workflow`) ([GDH-14](https://linear.app/gdh-nodes/issue/GDH-14/stage-13-gdh-seriespromptlist-multi-shot-background-clothes-style))
   - **Role:** Multi-row shot-list node pairing `(background_prompt, clothes_prompt, style_prompt)` entries (plus optional per-shot seed/denoise overrides) to generate an entire series from a single input photo without hand-editing prompts each run.
2. **Stage 14 — `GDH_ContactSheet`** (`GDH/Image`) ([GDH-15](https://linear.app/gdh-nodes/issue/GDH-15/stage-14-gdh-contactsheet-labeled-series-comparison-grid))
   - **Role:** Assembles generated series frames into a clean, labeled comparison grid (shot index, style name, seed) for fast curation and side-by-side review.
3. **Stage 15 — Ergonomics, Recipes & Release Polish** ([GDH-16](https://linear.app/gdh-nodes/issue/GDH-16/stage-15-level-3-ergonomics-docs-example-workflows-and-release))
   - **Role:** Optional `web/*.js` canvas conveniences (interactive mask preview toggles, preset cards—always 100% functional without JS for API / Nodes 2.0 / headless use), complete `docs/` workflow guides, bundled `workflows/` JSON templates for Levels 1-3, and `pyproject.toml` / `requirements.txt` packaging polish.

### Level 3 Push Gate

- [ ] Full `scripts\test.ps1` + frontend Node.js tests (`node tests/frontend/*.test.mjs`) pass.
- [ ] All nodes pass `comfy-node-craft review` and `node_craft.py doctor` reports zero drift.
- [ ] API / headless execution verified (zero reliance on `web/*.js`).
- [ ] Bundled `workflows/` tested clean on a fresh ComfyUI load, then pushed to `master`.

---

## 6. Forward-Compatibility & Design Guardrails

1. **Separate cached stages, never one mega-node:** Keeping Mask -> Background -> Clothes -> Style as distinct nodes means tweaking a style or outfit never re-runs segmentation or upstream image generation.
2. **Extract all masks once from the untouched original photo:** `GDH_SubjectSegmenter` runs on the original photo so `clothes_mask` and `face_hair_mask` never drift after background or lighting edits. (Silhouette changes are handled safely via an outward `mask_expand` control that never encroaches on faces or hair.)
3. **Harmonize lighting in Step 1:** Background swaps look pasted-on without color-temperature and edge-light blending; `GDH_SDXLInpaintSampler` differential edges (Level 1) and `GDH_LightingHarmony` (Level 2) solve this cleanly.
4. **Combine structure + style + face protection in Step 3:** High-strength style transfer needs `GDH_ControlNet` (pose/edges) + `GDH_IPAdapter` (style) + `GDH_FaceProtect` (`face_hair_mask` damping) so every person remains recognizable.
5. **Lock schemas with V3 `DynamicCombo` & `node-manifest.json`:** New segmentation models, ControlNet preprocessors, or IP-Adapter variants live as `DynamicCombo` options inside permanent node IDs—never breaking existing user workflows.
