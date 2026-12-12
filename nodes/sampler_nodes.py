"""GDH sampler nodes: SDXL KSampler with selectable latent and handover controls."""

from __future__ import annotations

from typing import Any

import comfy.samplers
from comfy_api.latest import io

from ..core.sdxl_ksampler import (
    CFG_MAX,
    CFG_MIN,
    CFG_ROUND,
    CFG_STEP,
    CUSTOM_RESOLUTION,
    DEFAULT_CFG,
    DEFAULT_HEIGHT,
    DEFAULT_STEPS,
    DEFAULT_WIDTH,
    MAX_BATCH_SIZE,
    MAX_RESOLUTION,
    MAX_SEED,
    MAX_STEPS,
    MIN_RESOLUTION,
    RESOLUTION_STEP,
    SDXL_RESOLUTION_PRESETS,
    build_handover_config,
    resolve_latent_input,
    validate_sampling_params,
)


def _sampler_names() -> list[str]:
    """Return ComfyUI's registered sampler algorithm names."""
    return list(comfy.samplers.KSampler.SAMPLERS)


def _scheduler_names() -> list[str]:
    """Return ComfyUI's registered noise scheduler names."""
    return list(comfy.samplers.KSampler.SCHEDULERS)


def _default_option(options: list[str], preferred: str) -> str:
    """Return ``preferred`` if present in ``options``, otherwise the first entry."""
    return preferred if preferred in options else options[0]


def _intermediate_device_and_dtype() -> tuple[Any, Any]:
    """Lazily read ComfyUI's intermediate tensor device and dtype."""
    import comfy.model_management

    return (
        comfy.model_management.intermediate_device(),
        comfy.model_management.intermediate_dtype(),
    )


def _run_common_ksampler(
    model: Any,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    positive: Any,
    negative: Any,
    latent_image: dict[str, Any],
    *,
    disable_noise: bool,
    start_step: int,
    last_step: int,
    force_full_denoise: bool,
) -> dict[str, Any]:
    """Lazily invoke ComfyUI's ``common_ksampler`` without module-level ``nodes`` import."""
    import nodes as comfy_nodes

    return comfy_nodes.common_ksampler(
        model,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        positive,
        negative,
        latent_image,
        denoise=1.0,
        disable_noise=disable_noise,
        start_step=start_step,
        last_step=last_step,
        force_full_denoise=force_full_denoise,
    )[0]


class GDHSDXLKSampler(io.ComfyNode):
    """SDXL KSampler with selectable empty latent presets and handover controls."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define V3 inputs, outputs, and metadata for ComfyUI."""
        samplers = _sampler_names()
        schedulers = _scheduler_names()
        resolution_options = [
            *(io.DynamicCombo.Option(label, []) for label in SDXL_RESOLUTION_PRESETS),
            io.DynamicCombo.Option(
                CUSTOM_RESOLUTION,
                [
                    io.Int.Input(
                        "width",
                        default=DEFAULT_WIDTH,
                        min=MIN_RESOLUTION,
                        max=MAX_RESOLUTION,
                        step=RESOLUTION_STEP,
                        tooltip="Custom latent image width in pixels (must be >= 16).",
                    ),
                    io.Int.Input(
                        "height",
                        default=DEFAULT_HEIGHT,
                        min=MIN_RESOLUTION,
                        max=MAX_RESOLUTION,
                        step=RESOLUTION_STEP,
                        tooltip="Custom latent image height in pixels (must be >= 16).",
                    ),
                ],
            ),
        ]

        return io.Schema(
            node_id="GDH_SDXLKSampler",
            display_name="GDH SDXL KSampler",
            category="GDH/Sampling",
            description=(
                "SDXL KSampler with selectable empty latent presets "
                "(or external LATENT override) and KSamplerAdvanced-style handover controls."
            ),
            search_aliases=[
                "gdh ksampler",
                "sdxl ksampler",
                "ksampler advanced",
                "handover sampler",
                "gdh sampler",
            ],
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="SDXL model used for denoising the latent image.",
                ),
                io.Conditioning.Input(
                    "positive",
                    tooltip="Positive conditioning describing what to generate.",
                ),
                io.Conditioning.Input(
                    "negative",
                    tooltip="Negative conditioning describing what to avoid.",
                ),
                io.Latent.Input(
                    "latent_image",
                    optional=True,
                    tooltip=(
                        "Optional external LATENT input. When connected, overrides "
                        "latent_resolution and batch_size. For img2img, raise start_at_step to keep more "
                        "of it: start_at_step = steps x (1 - repaint amount)."
                    ),
                ),
                io.DynamicCombo.Input(
                    "latent_resolution",
                    options=resolution_options,
                    tooltip=(
                        "SDXL empty latent resolution preset (or Custom WxH) used "
                        "when latent_image is unplugged."
                    ),
                ),
                io.Int.Input(
                    "batch_size",
                    default=1,
                    min=1,
                    max=MAX_BATCH_SIZE,
                    tooltip="Number of empty SDXL latents to create when latent_image is unplugged.",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=MAX_SEED,
                    control_after_generate=True,
                    tooltip="Random seed used for initial noise generation.",
                ),
                io.Int.Input(
                    "steps",
                    default=DEFAULT_STEPS,
                    min=1,
                    max=MAX_STEPS,
                    tooltip="Total number of sampling steps in the full noise schedule.",
                ),
                io.Float.Input(
                    "cfg",
                    default=DEFAULT_CFG,
                    min=CFG_MIN,
                    max=CFG_MAX,
                    step=CFG_STEP,
                    round=CFG_ROUND,
                    display_mode=io.NumberDisplay.number,
                    tooltip="Classifier-Free Guidance scale balancing prompt adherence and coherence.",
                ),
                io.Combo.Input(
                    "sampler_name",
                    options=samplers,
                    default=_default_option(samplers, "euler"),
                    tooltip="Sampling algorithm used to denoise the latent.",
                ),
                io.Combo.Input(
                    "scheduler",
                    options=schedulers,
                    default=_default_option(schedulers, "normal"),
                    tooltip="Noise schedule controlling sigma spacing across steps.",
                ),
                io.Boolean.Input(
                    "add_noise",
                    default=True,
                    label_on="enable",
                    label_off="disable",
                    tooltip=(
                        "Enable to inject fresh noise before sampling; disable for "
                        "handover Pass 2 when continuing a noisy latent."
                    ),
                ),
                io.Int.Input(
                    "start_at_step",
                    default=0,
                    min=0,
                    max=MAX_STEPS,
                    tooltip="First step index of the schedule to execute (inclusive).",
                ),
                io.Int.Input(
                    "end_at_step",
                    default=MAX_STEPS,
                    min=0,
                    max=MAX_STEPS,
                    tooltip="Step to stop before (not included). Values above steps run to the end.",
                ),
                io.Boolean.Input(
                    "return_with_leftover_noise",
                    default=False,
                    label_on="enable",
                    label_off="disable",
                    tooltip=(
                        "Enable to leave remaining noise in the output latent for "
                        "handover to a refiner or second sampler."
                    ),
                ),
            ],
            outputs=[
                io.Latent.Output(
                    display_name="LATENT",
                    tooltip="The denoised (or partially denoised) SDXL latent image batch.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        positive,
        negative,
        latent_resolution,
        batch_size,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        add_noise,
        start_at_step,
        end_at_step,
        return_with_leftover_noise,
        latent_image=None,
    ) -> io.NodeOutput:
        """Resolve latent/handover settings and run ComfyUI's common_ksampler."""
        validate_sampling_params(
            steps=steps,
            cfg=cfg,
            start_at_step=start_at_step,
            end_at_step=end_at_step,
        )
        if latent_image is None and not add_noise:
            raise ValueError(
                "GDH SDXL KSampler: add_noise is disabled, so it needs a latent_image from an "
                "earlier pass. Connect one, or enable add_noise."
            )
        if latent_image is None:
            device, dtype = _intermediate_device_and_dtype()
        else:
            device, dtype = None, None

        resolved_latent = resolve_latent_input(
            latent_image,
            latent_resolution,
            batch_size,
            device=device,
            dtype=dtype,
        )
        handover = build_handover_config(
            add_noise=add_noise,
            start_at_step=start_at_step,
            end_at_step=end_at_step,
            return_with_leftover_noise=return_with_leftover_noise,
        )
        result = _run_common_ksampler(
            model,
            seed,
            steps,
            cfg,
            sampler_name,
            scheduler,
            positive,
            negative,
            resolved_latent,
            disable_noise=handover.disable_noise,
            start_step=handover.start_step,
            last_step=handover.last_step,
            force_full_denoise=handover.force_full_denoise,
        )
        return io.NodeOutput(result)
