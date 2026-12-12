"""GDH finishing node: upscale, redraw in tiles, sharpen."""

from __future__ import annotations

import logging
from typing import Any

import comfy.samplers
from comfy_api.latest import io

from ..core.inpaint_crop import resize_nchw
from ..core.tiled_finish import (
    OVERLAP_MAX,
    SCALE_MAX,
    SCALE_MIN,
    SHARPEN_MAX,
    STRENGTH_MAX,
    TILE_MAX,
    TILE_MIN,
    apply_tiled,
    sharpen_image,
    target_size,
    tile_boxes,
    validate_settings,
)

_MAX_SEED = 0xFFFFFFFFFFFFFFFF
_REDRAW_INPUTS = ("model", "positive", "negative", "vae")


def _default_option(options: list[str], preferred: str) -> str:
    return preferred if preferred in options else options[0]


def _resize(image, height: int, width: int, method: str):
    """Resize ``[B, H, W, C]``; lanczos stays in float (ComfyUI's goes through 8-bit)."""
    if image.shape[1] == height and image.shape[2] == width:
        return image
    if method == "lanczos":
        planes = resize_nchw(image.movedim(-1, 1), height, width, method)
    else:
        import comfy.utils

        planes = comfy.utils.common_upscale(image.movedim(-1, 1), width, height, method, "disabled")
    return planes.movedim(1, -1).clamp(0.0, 1.0)


def _model_upscale(upscale_model, image):
    """Run core ``ImageUpscaleWithModel`` (handles VRAM loading and OOM tiling)."""
    from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel

    return ImageUpscaleWithModel.execute(upscale_model, image).args[0]


def _sample(
    model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise, callback
):
    """Core KSampler's sampling call, with our own callback so one bar covers every tile."""
    import comfy.sample
    import comfy.utils

    samples = latent["samples"]
    samples = comfy.sample.fix_empty_latent_channels(
        model, samples, latent.get("downscale_ratio_spacial")
    )
    noise = comfy.sample.prepare_noise(samples, seed)
    result = comfy.sample.sample(
        model, noise, steps, cfg, sampler_name, scheduler, positive, negative, samples,
        denoise=denoise, callback=callback,
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed,
    )
    return {"samples": result}


def _progress_bar(total: int):
    import comfy.utils

    return comfy.utils.ProgressBar(total)


class GDHTiledFinish(io.ComfyNode):
    """Make a finished image larger and more detailed in one node."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define V3 inputs, outputs, and metadata for ComfyUI."""
        samplers = list(comfy.samplers.KSampler.SAMPLERS)
        schedulers = list(comfy.samplers.KSampler.SCHEDULERS)
        return io.Schema(
            node_id="GDH_TiledFinish",
            display_name="GDH Tiled Finish",
            category="GDH/Image",
            description=(
                "Upscales a finished image, repaints it lightly one tile at a time to add "
                "detail, then sharpens it. Seams are feathered. Set redraw_strength to 0 for "
                "a fast upscale with no diffusion and no model, prompts or VAE."
            ),
            search_aliases=[
                "upscale",
                "upscaler",
                "hires",
                "enlarge image",
                "sharpen",
                "denoise",
                "tiled upscale",
                "ultimate sd upscale",
                "tile diffusion",
                "tiled redraw",
                "hires fix",
                "upscale and sharpen",
                "gdh upscale",
                "gdh finish",
            ],
            inputs=[
                io.Image.Input("image", tooltip="The finished image to enlarge."),
                io.Model.Input(
                    "model",
                    optional=True,
                    lazy=True,
                    tooltip="SDXL model used to redraw each tile. Not needed at redraw_strength 0.",
                ),
                io.Conditioning.Input(
                    "positive",
                    optional=True,
                    lazy=True,
                    tooltip=(
                        "Applied to every tile, usually the prompt that made the image. If extra "
                        "faces appear, describe only quality and setting. ControlNet and area "
                        "prompts are not cropped per tile."
                    ),
                ),
                io.Conditioning.Input(
                    "negative", optional=True, lazy=True, tooltip="What every tile should avoid."
                ),
                io.Vae.Input(
                    "vae",
                    optional=True,
                    lazy=True,
                    tooltip="VAE used to encode and decode each tile. Match it to model.",
                ),
                io.Float.Input(
                    "scale_by",
                    default=2.0,
                    min=SCALE_MIN,
                    max=SCALE_MAX,
                    step=0.25,
                    tooltip=(
                        "Final size compared with the input. 2 turns 1024 into 2048. Sides are "
                        "rounded to multiples of 8."
                    ),
                ),
                io.Float.Input(
                    "redraw_strength",
                    default=0.2,
                    min=0.0,
                    max=STRENGTH_MAX,
                    step=0.01,
                    round=0.01,
                    tooltip=(
                        "Denoise for each tile. 0.15 to 0.3 adds detail; higher can invent "
                        "new things. 0 skips the redraw."
                    ),
                ),
                io.Float.Input(
                    "sharpen",
                    default=0.2,
                    min=0.0,
                    max=SHARPEN_MAX,
                    step=0.05,
                    round=0.01,
                    tooltip="Edge sharpening after the redraw. 0 is off; above 0.6 looks harsh.",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=_MAX_SEED,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                    tooltip="Noise seed for the redraw. Each tile gets its own offset from it.",
                ),
                io.Int.Input(
                    "steps",
                    default=20,
                    min=1,
                    max=200,
                    tooltip="Sampling steps run on each tile, like KSampler steps. 15 to 25 is plenty.",
                ),
                io.Float.Input(
                    "cfg",
                    default=5.0,
                    min=0.0,
                    max=30.0,
                    step=0.1,
                    round=0.01,
                    tooltip="Prompt guidance for the redraw. 4 to 7 suits SDXL.",
                ),
                io.Combo.Input(
                    "sampler_name",
                    options=samplers,
                    default=_default_option(samplers, "dpmpp_2m"),
                    tooltip="Sampling algorithm for the redraw.",
                ),
                io.Combo.Input(
                    "scheduler",
                    options=schedulers,
                    default=_default_option(schedulers, "karras"),
                    tooltip="Noise schedule for the redraw.",
                ),
                io.Int.Input(
                    "tile_size",
                    default=1024,
                    min=TILE_MIN,
                    max=TILE_MAX,
                    step=64,
                    advanced=True,
                    tooltip=(
                        "Preferred tile edge. Tiles are fitted to the image, so they can be smaller "
                        "or up to 1/8 larger. 1024 suits SDXL; lower it if VRAM runs out."
                    ),
                ),
                io.Int.Input(
                    "overlap",
                    default=128,
                    min=0,
                    max=OVERLAP_MAX,
                    step=8,
                    advanced=True,
                    tooltip="Minimum pixels shared by neighbouring tiles. Raise it if you see seams.",
                ),
                io.UpscaleModel.Input(
                    "upscale_model",
                    optional=True,
                    tooltip=(
                        "Recommended: any 2x or 4x model from Load Upscale Model; the result is "
                        "resized to scale_by. Unplugged uses lanczos. Skipped when scale_by is 1."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(display_name="image", tooltip="The enlarged, finished image."),
            ],
        )

    @classmethod
    def check_lazy_status(cls, redraw_strength=0.0, **kwargs) -> list[str]:
        """Only load the checkpoint side of the graph when tiles will be redrawn."""
        if redraw_strength <= 0:
            return []
        return [name for name in _REDRAW_INPUTS if name in kwargs and kwargs[name] is None]

    @classmethod
    def execute(
        cls,
        image,
        scale_by,
        redraw_strength,
        sharpen,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        tile_size,
        overlap,
        model: Any = None,
        positive: Any = None,
        negative: Any = None,
        vae: Any = None,
        upscale_model=None,
    ) -> io.NodeOutput:
        """Upscale, redraw tile by tile, then sharpen each batch frame."""
        import torch

        validate_settings(scale_by, redraw_strength, sharpen, tile_size, overlap)
        if redraw_strength > 0:
            wired = {"model": model, "positive": positive, "negative": negative, "vae": vae}
            missing = [name for name, value in wired.items() if value is None]
            if missing:
                raise ValueError(
                    f"redraw_strength is {redraw_strength}, so connect {', '.join(missing)}. "
                    "Or set redraw_strength to 0 to upscale without redrawing."
                )

        rgb = image[..., :3]
        height, width = target_size(image.shape[1], image.shape[2], scale_by)

        frame_count = rgb.shape[0]
        upscaler = upscale_model if scale_by > 1.0 else None
        redrawing = redraw_strength > 0
        if redrawing:
            count = len(tile_boxes(height, width, tile_size, overlap))
            total_steps = frame_count * count * steps
            progress = _progress_bar(total_steps)

        # One image at a time, so a batch never holds several full-size copies of itself.
        out = None
        for frame in range(frame_count):
            piece = rgb[frame : frame + 1]
            if upscaler is not None:
                piece = _model_upscale(upscaler, piece)
            piece = _resize(piece, height, width, "lanczos")

            if redrawing:

                def redraw(tile, index, frame=frame):
                    logging.info(
                        "[GDH Tiled Finish] image %d/%d, tile %d/%d",
                        frame + 1, frame_count, index + 1, count,
                    )
                    done = (frame * count + index) * steps
                    tile_seed = (seed + frame * count + index) % (_MAX_SEED + 1)
                    latent = {"samples": vae.encode(tile)}
                    sampled = _sample(
                        model, tile_seed, steps, cfg, sampler_name, scheduler,
                        positive, negative, latent, redraw_strength,
                        lambda step, *_: progress.update_absolute(done + step + 1, total_steps),
                    )
                    decoded = vae.decode(sampled["samples"])
                    return decoded.reshape(-1, *decoded.shape[-3:])

                piece = apply_tiled(piece, tile_size, overlap, redraw)

            piece = sharpen_image(piece, sharpen)
            if image.shape[-1] == 4:
                alpha = image[frame : frame + 1, ..., 3:4].to(piece.device)
                alpha = _resize(alpha, height, width, "bilinear")
                piece = torch.cat((piece, alpha.to(piece.dtype)), dim=-1)
            if out is None:
                out = piece.new_empty((frame_count, *piece.shape[1:]))
            out[frame] = piece[0]
        return io.NodeOutput(out)
