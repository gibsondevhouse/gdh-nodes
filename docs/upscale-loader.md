# GDH Upscale Loader

`GDH_UpscaleLoader`, category `GDH/Loaders`.

Load an upscale model and keep the prompt used only while upscaling.

```
Checkpoint CLIP -> GDH Upscale Loader -> upscale_model, positive, negative -> GDH Tiled Finish
```

Example: [workflows/upscale-loader-basic.json](../workflows/upscale-loader-basic.json).

## Inputs

| Input | What to choose |
| --- | --- |
| `model_name` | A file from `models/upscale_models` |
| `clip` | CLIP from the checkpoint that does the redraw |
| `prompt` | Texture and quality words. Every tile gets them, so subject words can paint extra faces |
| `negative_prompt` | What the redrawn tiles should avoid |
| `base_text` (optional) | The base prompt's `positive_text`, added after `prompt` |

Outputs: `upscale_model`, `positive`, `negative`, `positive_text`.

## Good to know

- The upscale model reads no text. The prompts steer Tiled Finish's redraw and do nothing at
  `redraw_strength` 0.
- Editing a prompt re-encodes text only; the upscale model file is not read again.
- This node always needs `clip`, so the checkpoint still loads at `redraw_strength` 0. For a plain
  upscale with no checkpoint, use `Load Upscale Model`.
