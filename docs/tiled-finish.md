# GDH Tiled Finish

`GDH_TiledFinish`, category `GDH/Image`.

Make a finished image larger and more detailed: upscale, repaint lightly one tile at a time, sharpen.

```
... final VAE Decode -> GDH Tiled Finish -> Save Image
```

## Wiring

| Input | Connect |
| --- | --- |
| `image` | The finished picture |
| `model`, `positive`, `negative`, `vae` | The same checkpoint and prompts that made it. Not needed when `redraw_strength` is 0 |
| `upscale_model` (optional) | `Load Upscale Model`, any 2x or 4x model |

Example: [workflows/tiled-finish-basic.json](../workflows/tiled-finish-basic.json).

## Settings

| Input | Default | What to choose |
| --- | --- | --- |
| `scale_by` | 2.0 | Final size compared with the input. Sides are rounded to multiples of 8 |
| `redraw_strength` | 0.2 | Denoise per tile. 0.15 to 0.3 adds detail; higher can invent things. 0 is upscale and sharpen only |
| `sharpen` | 0.2 | 0 is off; above 0.6 looks harsh |
| `seed`, `steps`, `cfg`, `sampler_name`, `scheduler` | 0, 20, 5.0, `dpmpp_2m`, `karras` | As in KSampler. All `steps` run on every tile |
| `tile_size` (advanced) | 1024 | Preferred tile edge. Lower it if VRAM runs out |
| `overlap` (advanced) | 128 | Minimum pixels neighbouring tiles share. Raise it if you see seams |

## How tiles are chosen

Tiles are fitted to the image, so they can be smaller than `tile_size`, or up to 1/8 larger when
that saves a row or column. 832x1216 at 2x is six 896 px tiles.
1024 to 2048 is four tiles of 1088 with 128 px shared. Each tile gets `seed` plus its number, and
tiles blend across the whole shared band.

With no `upscale_model`, or at `scale_by` 1, the resize is lanczos. The result of a 4x model is
resized down to `scale_by`.

## Limits

- Every tile gets the whole prompt. If extra faces or objects appear, lower `redraw_strength` or
  wire a prompt that describes only quality and setting.
- ControlNet and area conditioning are not cropped per tile.
- Tiles are sampled one after another, so time grows with the tile count.

## Measured

RTX 3060 12 GB, 1024 to 2048, four tiles, 20 steps: about 130 s with redraw, 15 s without, while
another ComfyUI instance was also holding VRAM. At 0.2 the redraw is subtle: compare with
`redraw_strength` 0 before paying for it.
