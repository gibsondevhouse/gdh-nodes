"""Pure helpers for GDH SDXL KSampler latent selection and handover config.

Nothing in here imports ComfyUI server/execution modules so all logic can be
unit-tested directly with PyTorch without a running ComfyUI instance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch

SDXL_RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "1024x1024 (1:1 Square)": (1024, 1024),
    "1152x896 (Landscape ~4:3)": (1152, 896),
    "1216x832 (Landscape ~3:2)": (1216, 832),
    "1344x768 (Landscape ~16:9)": (1344, 768),
    "1536x640 (Landscape ~21:9)": (1536, 640),
    "896x1152 (Portrait ~3:4)": (896, 1152),
    "832x1216 (Portrait ~2:3)": (832, 1216),
    "768x1344 (Portrait ~9:16)": (768, 1344),
    "640x1536 (Portrait ~9:21)": (640, 1536),
}
"""Standard SDXL base resolutions (width, height) in pixels."""

CUSTOM_RESOLUTION = "Custom"
"""DynamicCombo option key enabling manual width and height inputs."""

DEFAULT_RESOLUTION = "1024x1024 (1:1 Square)"
"""Default preset selected on a fresh GDH SDXL KSampler."""

MIN_RESOLUTION = 16
MAX_RESOLUTION = 16384
RESOLUTION_STEP = 8
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
MAX_BATCH_SIZE = 4096

SDXL_LATENT_CHANNELS = 4
SDXL_DOWNSCALE_RATIO = 8

MAX_SEED = 0xFFFFFFFFFFFFFFFF
MAX_STEPS = 10000
DEFAULT_STEPS = 20

DEFAULT_CFG = 7.0
CFG_MIN = 0.0
CFG_MAX = 100.0
CFG_STEP = 0.1
CFG_ROUND = 0.01


@dataclass(frozen=True)
class HandoverConfig:
    """Resolved ``common_ksampler`` handover flags."""

    disable_noise: bool
    start_step: int
    last_step: int
    force_full_denoise: bool


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate an integer parameter, rejecting ``bool`` and out-of-range values."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}.")
    return value


def resolve_latent_dimensions(latent_resolution: Mapping[str, Any] | str) -> tuple[int, int]:
    """Resolve pixel ``(width, height)`` from a ``DynamicCombo`` dict or preset string."""
    if isinstance(latent_resolution, str):
        key = latent_resolution
        payload: Mapping[str, Any] = {}
    elif isinstance(latent_resolution, Mapping):
        raw_key = latent_resolution.get("latent_resolution")
        if not isinstance(raw_key, str):
            raise ValueError("latent_resolution['latent_resolution'] must be a preset string.")
        key = raw_key
        payload = latent_resolution
    else:
        raise ValueError(
            "latent_resolution must be a mapping or preset string, "
            f"got {type(latent_resolution).__name__}."
        )

    if key in SDXL_RESOLUTION_PRESETS:
        return SDXL_RESOLUTION_PRESETS[key]

    if key == CUSTOM_RESOLUTION:
        width = _require_int(
            payload.get("width", DEFAULT_WIDTH),
            "width",
            min_value=MIN_RESOLUTION,
            max_value=MAX_RESOLUTION,
        )
        height = _require_int(
            payload.get("height", DEFAULT_HEIGHT),
            "height",
            min_value=MIN_RESOLUTION,
            max_value=MAX_RESOLUTION,
        )
        return width, height

    raise ValueError(f"Unknown latent_resolution option: {key!r}.")


def create_empty_sdxl_latent(
    width: int,
    height: int,
    batch_size: int = 1,
    *,
    device: Any = None,
    dtype: Any = None,
) -> dict[str, Any]:
    """Allocate a fresh SDXL empty ``LATENT`` dictionary without mutating external state."""
    w = _require_int(width, "width", min_value=MIN_RESOLUTION, max_value=MAX_RESOLUTION)
    h = _require_int(height, "height", min_value=MIN_RESOLUTION, max_value=MAX_RESOLUTION)
    b = _require_int(batch_size, "batch_size", min_value=1, max_value=MAX_BATCH_SIZE)

    samples = torch.zeros(
        [b, SDXL_LATENT_CHANNELS, h // SDXL_DOWNSCALE_RATIO, w // SDXL_DOWNSCALE_RATIO],
        device=device,
        dtype=dtype,
    )
    return {
        "samples": samples,
        "downscale_ratio_spacial": SDXL_DOWNSCALE_RATIO,
    }


def resolve_latent_input(
    latent_image: Mapping[str, Any] | None,
    latent_resolution: Mapping[str, Any] | str,
    batch_size: int = 1,
    *,
    device: Any = None,
    dtype: Any = None,
) -> dict[str, Any]:
    """Return a shallow copy of an external ``LATENT`` or build an empty SDXL latent."""
    if latent_image is not None:
        if not isinstance(latent_image, Mapping):
            raise ValueError(
                f"latent_image must be a LATENT dict, got {type(latent_image).__name__}."
            )
        if "samples" not in latent_image:
            raise ValueError("latent_image dict must contain a 'samples' tensor.")
        samples = latent_image["samples"]
        if not isinstance(samples, torch.Tensor) or samples.ndim != 4:
            raise ValueError(
                "latent_image['samples'] must be a 4D torch.Tensor [B, C, H, W]."
            )
        return dict(latent_image)

    width, height = resolve_latent_dimensions(latent_resolution)
    return create_empty_sdxl_latent(
        width,
        height,
        batch_size,
        device=device,
        dtype=dtype,
    )


def build_handover_config(
    *,
    add_noise: bool = True,
    start_at_step: int = 0,
    end_at_step: int = MAX_STEPS,
    return_with_leftover_noise: bool = False,
) -> HandoverConfig:
    """Translate node handover controls into ``common_ksampler`` keyword values."""
    start_step = _require_int(start_at_step, "start_at_step", min_value=0, max_value=MAX_STEPS)
    last_step = _require_int(end_at_step, "end_at_step", min_value=0, max_value=MAX_STEPS)
    return HandoverConfig(
        disable_noise=not bool(add_noise),
        start_step=start_step,
        last_step=last_step,
        force_full_denoise=not bool(return_with_leftover_noise),
    )


def validate_sampling_params(
    *,
    steps: int,
    cfg: float,
    start_at_step: int,
    end_at_step: int,
) -> None:
    """Validate scalar sampling and handover arguments before invoking ComfyUI."""
    _require_int(steps, "steps", min_value=1, max_value=MAX_STEPS)
    _require_int(start_at_step, "start_at_step", min_value=0, max_value=MAX_STEPS)
    _require_int(end_at_step, "end_at_step", min_value=0, max_value=MAX_STEPS)

    if isinstance(cfg, bool):
        raise ValueError("cfg must be a number, got bool.")
    try:
        cfg_val = float(cfg)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cfg must be a number, got {type(cfg).__name__}.") from exc

    if not math.isfinite(cfg_val):
        raise ValueError(f"cfg must be a finite number, got {cfg_val}.")
    if cfg_val < CFG_MIN or cfg_val > CFG_MAX:
        raise ValueError(f"cfg must be between {CFG_MIN} and {CFG_MAX}, got {cfg_val}.")

    stop = min(end_at_step, steps)
    if start_at_step >= stop:
        raise ValueError(
            f"GDH SDXL KSampler: no steps would run. start_at_step is {start_at_step} but sampling "
            f"stops at step {stop} (steps={steps}, end_at_step={end_at_step}). "
            + ("Raise end_at_step above start_at_step." if end_at_step <= start_at_step
               else "Raise steps or lower start_at_step.")
        )
