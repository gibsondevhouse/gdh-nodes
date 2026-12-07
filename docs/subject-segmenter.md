# GDH Subject Segmenter (design draft)

`GDH_SubjectSegmenter` — category `GDH/Masking`

> [!NOTE]
> Status: **design draft, no code written.** Tracked by [GDH-7](https://linear.app/gdh-nodes/issue/GDH-7/stage-06-gdh-subjectsegmenter-multi-person-parsing-and-hair-aware). The output contract below also settles [GDH-25](https://linear.app/gdh-nodes/issue/GDH-25/maskprep-sketch-stage-06-output-contract-soft-vs-hard-per-person-masks). Nothing here is permanent until Gibson approves the build and `node-manifest.json` locks it.

## The job

Take one photo and automatically find the regions a restyle workflow needs (person, background, clothes, face, hair, skin, eyes), let the creator pick which ones they want from a Lightroom-style mask panel, and hand clean masks to `GDH_MaskPrep`.

The Segmenter **finds regions**. `GDH_MaskPrep` owns **mask shape** (grow, feather, cleanup). The Segmenter never grows or feathers.

## What already exists (who owns this?)

- ComfyUI core now ships SAM 3 / SAM 3.1 image segmentation (workflow template "SAM3: Image Segmentation", model `sam3.1_multiplex_fp16.safetensors` in `models/checkpoints`). It is prompt-driven ("person", "hair"), not an automatic parts panel. See research below.
- Community packs (`comfyui_face_parsing`, `human-parser-comfyui-node`, `ComfyUI-RMBG`, `Comfyui_segformer_b2_clothes`) each do one slice, usually returning one mask per node.
- Nothing combines person matte + clothes/hair/face/skin + a checkbox panel + per-part outputs. That is the gap this node fills.

## Research summary (checked 2026-12-07 from model cards; nothing run yet)

| Model | Gives us | License | Size | Notes |
| --- | --- | --- | --- | --- |
| `fashn-ai/fashn-human-parser` (SegFormer-B4) | 18 classes: face, hair, top, dress, skirt, pants, belt, bag, hat, scarf, glasses, arms, hands, legs, feet, torso, jewelry | NVIDIA SegFormer license (research-oriented, review before commercial use) | 64M | Has **hands**. No eyes. Card says optimized for single person. Runs at 384x576, so small subjects lose detail. |
| `mattmdjaga/segformer_b2_clothes` (ATR) | 18 classes: hair, face, clothes, arms, legs, shoes, bag... | NVIDIA SegFormer license | 27M | Light. No hands class. Weak on belt/scarf/dress (IoU 0.3 to 0.55). |
| `jonathandinu/face-parsing` (SegFormer-B5, CelebAMask-HQ) | skin, nose, **l_eye, r_eye**, brows, lips, ears, hair, neck, cloth | **Non-commercial research only** | 85M | Only option with eyes. Trained on aligned face crops, so it needs a face crop per person, not the whole photo. |
| `ZhengPeng7/BiRefNet-portrait` | Soft, hair-aware person matte | **MIT** | 0.2B | Best fit for `person_mask` / `background_mask`. One matte for everyone in frame. |
| SAM 3.1 (core ComfyUI) | Prompted instance masks, multi-person native | SAM License (permissive, check terms) | large | Great for "everyone", weak for tiny parts like eyes at SDXL sizes. VRAM not documented on the pages I could read. |
| Meta Sapiens2 seg | 29 body-part classes | Proprietary, with use restrictions | unknown | Skip: license and unknown class list. |

**Unknowns I could not verify from here:** VRAM and speed on your GPU, whether `transformers` in your ComfyUI `.venv` is new enough to load these SegFormer models (it is a ComfyUI dependency, so likely yes), how fashn behaves on two people close together, and exact SAM 3 node names in your install. The first build phase measures all of these on your machine before we commit to a default.

**Licenses, plainly:** the pack does not ship any weights, the creator downloads them. NVIDIA's SegFormer license and the CelebAMask-HQ model are not commercial-friendly. If you only make personal or portfolio work this is fine. If you sell client work or the pack, tell me and we weight the MIT / SAM-licensed backends higher.

## Recommended design

### Backends (a `DynamicCombo`, so new models never break saved graphs)

- **`Human parsing + matte` (default, Level 1).** `person` and `background` from BiRefNet-portrait (soft, hair-aware). `clothes`, `face`, `hair`, `skin`, `hands` from the fashn parser. Clothes = top + dress + skirt + pants + belt + scarf, minus face, hair, hands, glasses.
- **`SAM 3 (prompted)` (Level 2).** Uses core's SAM 3 nodes for multi-person `person`; best fallback for crowds.
- **`+ Eyes (face crops)` (Level 2 add-on).** Detect faces, crop, run the face-parsing model, paste eye masks back. Non-commercial license, so it is opt-in.

Each backend declares which outputs it can fill. An output a backend cannot produce returns an **empty mask and logs one clear warning** (never a silent fake).

### Honest conflict with your vision

You asked for eyes from day one. No model that handles whole multi-person photos has an eyes class. The only reliable route is face crops plus the non-commercial face-parsing model, which is a second pass and a second download. So I recommend: the `eyes` output **exists from day one** (so the slot order is permanent) but is filled in Level 2. Level 1 ships person, background, clothes, face, hair, skin, hands. If eyes are the priority, say so and I move that pass into Level 1 and accept the extra size.

## Output contract (settles GDH-25)

All masks are `MASK` `[B, H, W]`, `float32`, `0.0..1.0`, same size as the input image, batch `B` preserved.

| Output | Edge quality | Meaning |
| --- | --- | --- |
| `person` | **Soft** (matte) | Everyone in the frame, merged into one mask per image. |
| `background` | **Soft** | `1 - person`, exactly. |
| `clothes` | Hard-ish (class probability, lightly soft) | Garments of everyone; face, hair, hands, glasses already removed. |
| `face` | Hard-ish | Face skin region. |
| `hair` | Hard-ish | Hair (soft where the matte overlaps). |
| `skin` | Hard-ish | Face + arms + hands + legs + torso skin. |
| `eyes` | Hard | Both eyes. Level 2. |
| `face_hair` | Hard-ish | `max(face, hair)`, the roadmap's protection mask. |
| `selected` | Mixed | Union of every ticked mask (see panel). |
| `preview` | n/a | `IMAGE` `[B,H,W,3]`, color-coded overlay, unticked masks greyed. |

Rules for Mask Prep:

1. **One mask per frame for all people.** No per-person split at Level 1. A future per-person `instances` output can be added as a **new last output**; it never changes existing slots.
2. **Mask Prep needs no input change.** It already accepts soft or hard masks and already documents that growing can merge two close people. The Segmenter does not try to prevent that, because splitting people belongs in a future instance output, not in shape cleanup.
3. Unticked masks output an all-zero mask of the right size (not `None`), so downstream wiring never breaks.

## Inputs (draft order, permanent once locked)

| # | Input | Type | Default | Notes |
| --- | --- | --- | --- | --- |
| 1 | `image` | `IMAGE` | n/a | Original, untouched photo. |
| 2 | `backend` | `DynamicCombo` | `Human parsing + matte` | Sub-widgets per backend (model file, precision). |
| 3 | `include_person` | boolean | true | Checkbox for the panel. |
| 4 | `include_background` | boolean | true | |
| 5 | `include_clothes` | boolean | true | |
| 6 | `include_face` | boolean | true | |
| 7 | `include_hair` | boolean | true | |
| 8 | `include_skin` | boolean | true | |
| 9 | `include_eyes` | boolean | true | Level 2 fills it. |
| 10 | `threshold` *(advanced)* | float `0.0..1.0` | `0.5` | Binarizing point for the hard-ish masks. |
| 11 | `keep_loaded` *(advanced)* | boolean | false | Keep the model on GPU between runs. |

Room is left after input 11 for new options. Booleans are the real source of truth, so the node works with no JavaScript (API, headless, Nodes 2.0).

## The Lightroom-style workspace

**What works with no JavaScript:** the checkboxes above, the per-mask outputs, and the greyed `preview`.

**What the JavaScript panel adds (Level 3):** the photo large, a **filmstrip of mask thumbnails** under it, a checkbox on each thumbnail, click to solo a mask on the photo, unticked thumbnails shown grey. It only mirrors the real boolean widgets, so removing the JS never breaks a workflow.

**What ComfyUI limits:** a node only computes when the graph runs, so thumbnails appear **after the first run**. After that, ticking a box re-runs the node but the heavy model result is held in a small in-memory cache (keyed by image fingerprint + backend), so it takes milliseconds. Showing masks the instant a photo loads needs a custom server route; I recommend it as a Level 3 extra, not part of the first build.

## Suggestions you did not ask for

1. **Split out "Mask Picker" (cost: low, risk: one more node).** The model pass is the expensive part. If the checkboxes live in a second cheap node, ComfyUI's own cache makes ticking instant with no custom cache code. Risk: you asked for one node, and Lightroom feel suffers across two nodes. Recommendation: keep one node with the small internal cache; revisit if the cache misbehaves.
2. **Process at a fixed analysis size, upsample masks (cost: low, saves VRAM and time).** Run models at ~1024 long edge, then resize masks back. Risk: thin hair strands soften, which BiRefNet's soft matte covers.
3. **Per-person instances as a reserved future output (cost: none now, medium later).** Matters when you want to restyle one person's clothes only. Protects saved workflows by reserving the slot rule now.
4. **Model downloader with a clear "missing model" error (cost: low).** The node names the exact file and folder (`models/gdh_segmentation/`) and the download link instead of crashing. We never auto-download: you approve every model.
5. **Mask quality report on `preview` (cost: low).** Flags frames where a part is empty (no face found, no clothes) with an `EMPTY` label, mirroring Mask Prep. Makes failures obvious on series runs.
6. **Leave out: skin-tone/eye-color recoloring and per-part blend modes.** They sound close but are separate jobs (Stage 11+).

## Three levels

| Level | Contents | Size |
| --- | --- | --- |
| **Does the job** | Default backend, outputs person / background / clothes / face / hair / skin / face_hair / selected / preview, checkboxes as plain widgets, clear missing-model errors. | ~4 phases |
| **Done right** | Plus `eyes` (face-crop pass), SAM 3 backend, model cache and `keep_loaded`, multi-person tests, RGBA and `B>=2` handling, example workflow with Mask Prep. | ~7 phases |
| **Worth sharing** | Plus the JS filmstrip panel, server route for instant-on-load masks, docs recipes. | ~10 phases |

**Recommendation:** build **Does the job** first as a complete vertical slice so Mask Prep finally has real masks to prep, then add the filmstrip panel. Reason: the model choices carry the risk, the UI does not, and the panel is worthless on top of masks we have not yet proven good.

## Proposed phases (Level 1)

1. **Measure on your machine.** Throwaway script: run fashn + BiRefNet on 3 of your photos (1 person, 2 close people, a hard hair photo), record VRAM, time, quality. Decides the default backend. No node yet.
2. **Core.** `core/segmentation.py`: class-to-mask recipes (clothes minus face/hair/hands), probability to mask, caching. Unit tests with fake model outputs.
3. **Node.** `nodes/segmentation_nodes.py`, schema, outputs, greyed preview, errors. Manifest lock.
4. **Docs + workflow.** This page finalized, `workflows/subject-segmenter-basic.json` wired into Mask Prep.

## Open decisions for Gibson

1. Eyes in Level 1 (extra pass, non-commercial model) or Level 2?
2. Is any of your work commercial? This decides how we weigh the NVIDIA and CelebAMask-HQ licenses.
3. Approve downloading models for the phase 1 test (fashn parser ~250 MB, BiRefNet-portrait ~900 MB, sizes estimated from parameter counts). No `pip install` is needed if `transformers` is already in your `.venv`.
