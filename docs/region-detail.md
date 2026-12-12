# GDH Region Detail

`GDH_RegionDetail`, category `GDH/Image`.

Add fine detail to chosen parts of the subject before upscaling. Each part is cropped, redrawn at
SDXL size with its own prompt and strength, and pasted back.

```
base image -> GDH Subject Segmenter -> face / hair / clothes masks
base image + masks + checkpoint     -> GDH Region Detail -> GDH Tiled Finish
```

Example: [workflows/region-detail-basic.json](../workflows/region-detail-basic.json).

## Inputs

| Input | What to choose |
| --- | --- |
| `image` | The finished base image |
| `model`, `vae`, `negative` | From your checkpoint and base prompt |
| `positive` | Used for any part whose prompt is empty |
| `clip` | Needed when a part has its own prompt |
| `seed`, `steps`, `cfg`, `sampler_name`, `scheduler` | Like KSampler |
| `grow`, `feather` (advanced) | Widen each mask, then soften its edge |
| `<part>_on` | Redraw or skip. Face, hair, eyes and mouth start on; clothes starts off |
| `<part>_mask` | The matching Subject Segmenter output |
| `<part>_prompt` | Words for that part only |
| `<part>_strength` | 0.25 to 0.45 sharpens detail; higher changes shapes and identity |

Parts run in this order: clothes, hair, face, mouth, eyes.

Outputs: `image`, `preview` (redrawn areas tinted), `report` (what ran and what was skipped).

## Good to know

- A part runs only when it is on and its mask is wired and not empty. Skipped parts are listed in
  `report`.
- Tick the same parts in GDH Subject Segmenter. An unticked part gives an empty mask.
- The eyes mask needs a parsing model with an eye class. `segformer_b2_clothes` has none, so eyes
  are skipped with that model.
- Teeth: tick `include_mouth` on a segmenter using a face-parsing model, set its
  `analysis_long_edge` to 1536, and keep `mouth_strength` near 0.35. A prompt such as
  `natural white teeth, even teeth` helps. A closed mouth redraws the lips only.
- Two people in one photo share one crop per part, so each face gets fewer pixels.
- ControlNet and area conditioning are not cropped to match each part.
- The checkpoint is loaded only when at least one part will run.
