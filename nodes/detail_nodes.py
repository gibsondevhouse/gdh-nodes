"""GDH Region Detail: redraw selected subject parts before upscaling."""

from __future__ import annotations

import logging
from typing import Any

import comfy.samplers
from comfy_api.latest import io, ui

from ..core.mask_prep import FEATHER_MAX, GROW_MAX
from ..core.region_detail import (
    DEFAULT_ON,
    DEFAULT_STRENGTH,
    PARTS,
    STRENGTH_MAX,
    STRENGTH_MIN,
    detail_parts,
    job_seed_offset,
    plan_jobs,
)

_MAX_SEED = 0xFFFFFFFFFFFFFFFF


def _default_option(options: list[str], preferred: str) -> str:
    return preferred if preferred in options else options[0]


def _sample(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, samples,
            denoise, noise_mask, callback):
    """Core KSampler's call with a noise mask and our own progress callback."""
    import comfy.sample
    import comfy.utils

    samples = comfy.sample.fix_empty_latent_channels(model, samples)
    noise = comfy.sample.prepare_noise(samples, seed)
    return comfy.sample.sample(
        model, noise, steps, cfg, sampler_name, scheduler, positive, negative, samples,
        denoise=denoise, noise_mask=noise_mask, callback=callback,
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed,
    )


def _progress_bar(total: int):
    import comfy.utils

    return comfy.utils.ProgressBar(total)


def _encode(clip, text: str):
    return clip.encode_from_tokens_scheduled(clip.tokenize(text))


def _part_inputs(part: str) -> list:
    # Parts added after release must be optional, or older API prompts are rejected.
    late = part == "mouth"
    return [
        io.Boolean.Input(
            f"{part}_on",
            optional=late,
            default=DEFAULT_ON[part],
            label_on="redraw",
            label_off="skip",
            tooltip=f"Redraw the {part}. Needs {part}_mask.",
        ),
        io.Mask.Input(
            f"{part}_mask",
            optional=True,
            tooltip=f"The {part} output of GDH Subject Segmenter (tick {part} there too).",
        ),
        io.String.Input(
            f"{part}_prompt",
            optional=late,
            multiline=True,
            default="",
            tooltip=f"Words for the {part} only. Empty uses the positive input.",
        ),
        io.Float.Input(
            f"{part}_strength",
            optional=late,
            default=DEFAULT_STRENGTH[part],
            min=STRENGTH_MIN,
            max=STRENGTH_MAX,
            step=0.05,
            round=0.01,
            tooltip=(
                f"Denoise for the {part}. 0.25 to 0.45 sharpens detail; higher changes "
                "shapes and identity."
            ),
        ),
    ]


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


class GDHRegionDetail(io.ComfyNode):
    """Crop, redraw and paste back each selected subject part."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define V3 inputs, outputs, and metadata for ComfyUI."""
        samplers = list(comfy.samplers.KSampler.SAMPLERS)
        schedulers = list(comfy.samplers.KSampler.SCHEDULERS)
        inputs = [
            io.Image.Input("image", tooltip="The finished base image, before upscaling."),
            io.Model.Input("model", optional=True, lazy=True, tooltip="SDXL model for the redraw."),
            io.Clip.Input(
                "clip", optional=True, lazy=True,
                tooltip="Needed when a part has its own prompt.",
            ),
            io.Vae.Input("vae", optional=True, lazy=True, tooltip="VAE matching model."),
            io.Conditioning.Input(
                "positive", optional=True, lazy=True,
                tooltip="Used for any part whose prompt is empty. ControlNet and area "
                "conditioning are not cropped to match each part.",
            ),
            io.Conditioning.Input(
                "negative", optional=True, lazy=True, tooltip="What every part should avoid."
            ),
            io.Int.Input(
                "seed", default=0, min=0, max=_MAX_SEED, control_after_generate=io.ControlAfterGenerate.fixed,
                tooltip="Noise seed. Each part and image gets its own fixed offset from it.",
            ),
            io.Int.Input(
                "steps", default=20, min=1, max=200,
                tooltip="Sampling steps for each part. 15 to 25 is plenty.",
            ),
            io.Float.Input(
                "cfg", default=5.0, min=0.0, max=30.0, step=0.1, round=0.01,
                tooltip="Prompt guidance. 4 to 7 suits SDXL.",
            ),
            io.Combo.Input(
                "sampler_name", options=samplers,
                default=_default_option(samplers, "dpmpp_2m"),
                tooltip="Sampling algorithm.",
            ),
            io.Combo.Input(
                "scheduler", options=schedulers,
                default=_default_option(schedulers, "karras"),
                tooltip="Noise schedule.",
            ),
            io.Int.Input(
                "grow", default=8, min=0, max=GROW_MAX, advanced=True,
                tooltip="Pixels each mask is widened before redrawing.",
            ),
            io.Int.Input(
                "feather", default=16, min=0, max=FEATHER_MAX, advanced=True,
                tooltip="Soft edge outside each mask, in pixels.",
            ),
        ]
        for part in PARTS:
            inputs.extend(_part_inputs(part))
        return io.Schema(
            node_id="GDH_RegionDetail",
            display_name="GDH Region Detail",
            category="GDH/Image",
            description=(
                "Adds fine detail to chosen parts of the subject before upscaling. Each part is "
                "cropped, redrawn at SDXL size with its own prompt and strength, and pasted back. "
                "Order: clothes, hair, face, mouth, eyes."
            ),
            search_aliases=[
                "face detailer",
                "detailer",
                "eye detail",
                "teeth",
                "mouth detail",
                "hair detail",
                "masked refine",
                "inpaint parts",
                "gdh detail",
            ],
            inputs=inputs,
            outputs=[
                io.Image.Output(display_name="image", tooltip="Image with the parts redrawn."),
                io.Image.Output(display_name="preview", tooltip="Redrawn areas tinted."),
                io.String.Output(display_name="report", tooltip="What ran and what was skipped."),
            ],
        )

    @classmethod
    def check_lazy_status(cls, image=None, **kwargs) -> list[str]:
        """Load the checkpoint side only if a part will actually be redrawn."""
        jobs, _, _ = plan_jobs(
            image.shape[0],
            {part: kwargs.get(f"{part}_on") for part in PARTS},
            {part: kwargs.get(f"{part}_mask") for part in PARTS},
            image.shape[1:3],
        )
        if not jobs:
            return []
        prompts = [_text(kwargs.get(f"{job.part}_prompt")) for job in jobs]
        needed = ["model", "vae", "negative"]
        if any(prompts):
            needed.append("clip")
        if not all(prompts):
            needed.append("positive")
        return [name for name in needed if name in kwargs and kwargs[name] is None]

    @classmethod
    def execute(
        cls,
        image,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        grow,
        feather,
        model: Any = None,
        clip: Any = None,
        vae: Any = None,
        positive: Any = None,
        negative: Any = None,
        **parts: Any,
    ) -> io.NodeOutput:
        """Redraw every selected part, in order."""
        jobs, masks, notes = plan_jobs(
            image.shape[0],
            {part: parts.get(f"{part}_on") for part in PARTS},
            {part: parts.get(f"{part}_mask") for part in PARTS},
            image.shape[1:3],
        )
        if not jobs:
            logging.warning("[GDH Region Detail] nothing to redraw: %s", "; ".join(notes))
        prompts = {job.part: _text(parts.get(f"{job.part}_prompt")) for job in jobs}
        if jobs:
            wired = {"model": model, "vae": vae, "negative": negative}
            if any(prompts.values()):
                wired["clip"] = clip
            if not all(prompts.values()):
                wired["positive"] = positive
            missing = [name for name, value in wired.items() if value is None]
            if missing:
                raise ValueError(
                    f"Connect {', '.join(missing)}, or switch off the parts you don't want."
                )

        encoded = {part: _encode(clip, text) for part, text in prompts.items() if text}
        total = len(jobs) * steps
        progress = _progress_bar(total) if jobs else None

        def redraw(crop, crop_mask, job, index):
            logging.info(
                "[GDH Region Detail] %d/%d: %s", index + 1, len(jobs), job.part
            )
            done = index * steps
            noise_mask = crop_mask.reshape(-1, 1, crop_mask.shape[-2], crop_mask.shape[-1])
            sampled = _sample(
                model, (seed + job_seed_offset(job)) % (_MAX_SEED + 1), steps, cfg, sampler_name, scheduler,
                encoded.get(job.part, positive), negative, vae.encode(crop),
                parts.get(f"{job.part}_strength", DEFAULT_STRENGTH[job.part]), noise_mask,
                lambda step, *_: progress.update_absolute(done + step + 1, total),
            )
            decoded = vae.decode(sampled)
            return decoded.reshape(-1, *decoded.shape[-3:])

        out, preview, report = detail_parts(
            image, jobs, masks, notes, grow=grow, feather=feather, redraw=redraw
        )
        return io.NodeOutput(out, preview, report, ui=ui.PreviewText(report))
