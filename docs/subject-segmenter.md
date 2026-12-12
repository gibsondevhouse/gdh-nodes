# GDH Subject Segmenter

`GDH_SubjectSegmenterV2` — category `GDH/Masking`

`GDH_SubjectSegmenter` (V1) is deprecated. ComfyUI does not swap it for V2 on its own while V1 is still installed: replace the node by hand, and rewire anything that used its `face_hair` output to `selected` with only face and hair ticked.

> [!NOTE]
> Status: **Level 1 shipped (PR #8) and verified live in ComfyUI.** Tracked by [GDH-7](https://linear.app/gdh-nodes/issue/GDH-7/stage-06-gdh-subjectsegmenter-multi-person-parsing-and-hair-aware). The output contract below also settles [GDH-25](https://linear.app/gdh-nodes/issue/GDH-25/maskprep-sketch-stage-06-output-contract-soft-vs-hard-per-person-masks). Input IDs, types, defaults and order below are permanent once `node-manifest.json` locks.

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

## What you get

Tick the masks you want. Every mask has its own fixed output, so wiring never changes when you tick or untick. An unticked mask comes out as an all-black mask of the right size. `selected` merges everything you ticked. `preview` shows ticked masks in color and greys out the rest.

Masks appear after the first run. After that, ticking a box re-runs the node but the model result is held in a small in-memory cache (keyed by the image content, model and analysis size), so it is nearly instant. Showing masks the moment a photo loads needs a custom server route and is a later extra.

## Install a model (one time)

The pack ships no weights and installs no packages. It uses `transformers`, which ComfyUI already depends on.

1. Download a SegFormer human-parsing model folder from Hugging Face, for example `mattmdjaga/segformer_b2_clothes` (clothes, hair, face, arms, legs) or `fashn-ai/fashn-human-parser` (adds hands, skin parts) if it loads as a SegFormer model.
2. Put the folder (it must contain `config.json` and the `.safetensors` file) in `ComfyUI/models/gdh_segmentation/<model name>/`. The node creates `gdh_segmentation` the first time ComfyUI starts.
3. Restart ComfyUI and pick the folder in `parsing_model`.

**The model decides which masks exist.** Roles are matched from the model's own class names, so you can swap models without code changes:

| Mask | Built from class names like |
| --- | --- |
| `person` | everything except `background` (soft) |
| `clothes` | top, dress, skirt, pants, belt, scarf, upper-clothes, cloth |
| `face` | face, nose, mouth, lips, brows, ears, eyes (and `skin` on face-only models) |
| `hair` | hair |
| `skin` | face classes + neck, arms, hands, legs, torso |
| `eyes` | l_eye, r_eye, eye |
| `mouth` | mouth (inner), u_lip, l_lip, lips |

A mask the model has no class for comes out empty and logs one warning naming the model. **Eyes:** plain body parsers have none. A face-parsing model such as `jonathandinu/face-parsing` has them, but it was trained on close-up face crops, so it works best on portraits and is non-commercial licensed. A face-crop pass for full photos is planned (Level 2).

Clothes never include face, hair or hands, because every pixel belongs to exactly one model class.

## Body parser and face parser

Use two segmenter nodes when you want eyes and mouth:

| Node | Model | `analysis_long_edge` | Tick |
| --- | --- | --- | --- |
| Body parser | `segformer_b2_clothes` | 768 | clothes, face, hair |
| Face parser | a `jonathandinu/face-parsing` folder | 1536 on a full picture | eyes, mouth |

Take only eyes and mouth from the face parser. Its `face` mask also covers shoulder and arm skin on a full picture.

## Inputs (order is permanent)

| # | Input | Type | Default | Notes |
| --- | --- | --- | --- | --- |
| 1 | `image` | `IMAGE` | n/a | Original, untouched photo. |
| 2 | `parsing_model` | combo | first installed | Model folders in `models/gdh_segmentation`. |
| 3 to 9 | `include_person`, `include_background`, `include_clothes`, `include_face`, `include_hair`, `include_skin`, `include_eyes` | boolean | on, except `include_background` | The checkboxes. Person plus background is the whole picture. |
| 10 | `threshold` *(advanced)* | float `0.05..0.95` | `0.5` | Certainty needed for clothes/face/hair/skin/eyes. Narrow soft edge of +/-0.1 around it. |
| 11 | `analysis_long_edge` *(advanced)* | int `256..2048`, step 32 | `768` | Size the photo is analyzed at; masks are scaled back. |
| 12 | `preview_opacity` *(advanced)* | float `0..1` | `0.45` | Tint strength of `preview`. |
| 13 | `keep_loaded` *(advanced)* | boolean | off | Keep one model in memory between runs. Off unloads it, even when the result comes from the cache. |
| 14 | `include_mouth` | boolean | off | Teeth area and lips. Needs a face-parsing model; use `analysis_long_edge` 1536 for a small face. |

## Outputs (order is permanent)

`person`, `background`, `clothes`, `face`, `hair`, `skin`, `eyes`, `selected` (all `MASK` `[B, H, W]`, `float32` `0..1`) and `preview` (`IMAGE` `[B, H, W, 3]`), then `mouth` (`MASK`, last so saved workflows keep their wiring). *(Use `face` + `hair` via `selected` or `GDH_MaskPrep` if you need them combined; the `face_hair` output exists only on the deprecated V1.)*

Contract for Mask Prep (settles GDH-25): `person` and `background` are soft (`background` is exactly `1 - person`); the part masks are near-binary with a thin soft edge. All people in a frame are merged into one mask. Per-person masks, if ever added, come as a new last output. Mask Prep needs no input change.

## Differences from the first design draft

- **`parsing_model` is a plain dropdown, not a `DynamicCombo`.** I could not check the `DynamicCombo` API from the build environment. A dropdown of model folders is just as swappable for SegFormer-style models. A different engine family (SAM 3) would be added as a new last input.
- **No separate matte model in Level 1.** BiRefNet needs custom code loading (`trust_remote_code`), which I did not want to ship untested. `person` is `1 - P(background)` from the parser, soft but less hair-fine than a true matte. A matte backend is the first Level 2 item.
- **Eyes** come from whichever parsing model has an eye class (see above), not from a face-crop pass yet.

## Licenses

The pack does not redistribute any model. The usual models carry research-oriented terms: the NVIDIA SegFormer license (clothes and fashn parsers) and a non-commercial license (`jonathandinu/face-parsing`, CelebAMask-HQ). Check each model card before using masks in paid work.

## Next (not built)

Level 2: BiRefNet matte backend, face-crop eyes pass, SAM 3 backend, example workflow. Level 3: the Lightroom-style filmstrip panel (JS mirroring the real checkboxes) and instant masks on load.
