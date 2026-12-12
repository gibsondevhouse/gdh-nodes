"""Pure tile math and sharpening for GDH Tiled Finish (no ComfyUI imports)."""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F

SCALE_MIN = 1.0
SCALE_MAX = 4.0
STRENGTH_MAX = 0.6
SHARPEN_MAX = 2.0
TILE_MIN = 512
TILE_MAX = 2048
OVERLAP_MAX = 512
SIZE_MULTIPLE = 8
TILE_STEP = 64
TILE_GROW_DIVISOR = 8
_SHARPEN_SIGMA = 1.0
_SHARPEN_RADIUS = 2


def validate_settings(
    scale_by: float, redraw_strength: float, sharpen: float, tile_size: int, overlap: int
) -> None:
    """Fail early, naming the input and the fix."""
    if not SCALE_MIN <= scale_by <= SCALE_MAX:
        raise ValueError(f"scale_by must be {SCALE_MIN} to {SCALE_MAX}, got {scale_by}.")
    if not 0.0 <= redraw_strength <= STRENGTH_MAX:
        raise ValueError(
            f"redraw_strength must be 0 to {STRENGTH_MAX}, got {redraw_strength}."
        )
    if not 0.0 <= sharpen <= SHARPEN_MAX:
        raise ValueError(f"sharpen must be 0 to {SHARPEN_MAX}, got {sharpen}.")
    if not TILE_MIN <= tile_size <= TILE_MAX or tile_size % TILE_STEP:
        raise ValueError(
            f"tile_size must be a multiple of 64 from {TILE_MIN} to {TILE_MAX}, got {tile_size}."
        )
    if not 0 <= overlap <= OVERLAP_MAX or overlap >= tile_size // 2:
        raise ValueError(
            f"overlap ({overlap}) must be smaller than half of tile_size ({tile_size}). "
            "Lower overlap or raise tile_size."
        )


def target_size(height: int, width: int, scale_by: float) -> tuple[int, int]:
    """Scaled (height, width), rounded to multiples of 8 so the VAE keeps every pixel."""

    def snap(value: int) -> int:
        return max(SIZE_MULTIPLE, round(value * scale_by / SIZE_MULTIPLE) * SIZE_MULTIPLE)

    return snap(height), snap(width)


def fit_axis(length: int, tile_size: int, overlap: int) -> tuple[int, list[int]]:
    """Tile length and start positions along one axis, fitted to the image.

    ``tile_size`` is the preferred size. A tile may grow by up to one eighth so that the
    image does not need an extra row or column (1024 to 2048 is 2 tiles of 1088, not 3 of
    1024). Neighbours share at least ``overlap`` pixels.
    """
    limit = tile_size + tile_size // TILE_GROW_DIVISOR
    if length <= limit:
        return length, [0]
    count = 2
    while True:
        needed = math.ceil((length + (count - 1) * overlap) / count)
        tile = math.ceil(needed / TILE_STEP) * TILE_STEP
        if tile <= limit:
            break
        count += 1
    spacing = (length - tile) / (count - 1)
    starts = [round(i * spacing / SIZE_MULTIPLE) * SIZE_MULTIPLE for i in range(count)]
    starts[-1] = length - tile
    return tile, starts


def tile_boxes(
    height: int, width: int, tile_size: int, overlap: int
) -> list[tuple[int, int, int, int]]:
    """Row-major ``(top, left, bottom, right)`` boxes."""
    tile_h, tops = fit_axis(height, tile_size, overlap)
    tile_w, lefts = fit_axis(width, tile_size, overlap)
    return [(top, left, top + tile_h, left + tile_w) for top in tops for left in lefts]


def _ramp(size: int, fade_in: int, fade_out: int) -> torch.Tensor:
    """1-D blend weights fading in and out over the pixels shared with each neighbour."""
    weights = torch.ones(size, dtype=torch.float32)
    for length, at_start in ((min(fade_in, size), True), (min(fade_out, size), False)):
        if length <= 0:
            continue
        fade = (torch.arange(length, dtype=torch.float32) + 0.5) / length
        if at_start:
            weights[:length] *= fade
        else:
            weights[-length:] *= fade.flip(0)
    return weights


def _axis_ramps(length: int, tile_size: int, overlap: int) -> dict[int, torch.Tensor]:
    """Blend weights for each tile on one axis, keyed by its start position."""
    tile, starts = fit_axis(length, tile_size, overlap)
    ramps = {}
    for i, start in enumerate(starts):
        fade_in = starts[i - 1] + tile - start if i > 0 else 0
        fade_out = start + tile - starts[i + 1] if i + 1 < len(starts) else 0
        ramps[start] = _ramp(tile, fade_in, fade_out)
    return ramps


def apply_tiled(
    image: torch.Tensor,
    tile_size: int,
    overlap: int,
    process: Callable[[torch.Tensor, int], torch.Tensor],
) -> torch.Tensor:
    """Run ``process(tile_image, index)`` over ``[1, H, W, C]`` and feather-merge the results."""
    _, height, width, _ = image.shape
    total = torch.zeros_like(image, dtype=torch.float32)
    weight_sum = torch.zeros((1, height, width, 1), dtype=torch.float32, device=image.device)
    rows = _axis_ramps(height, tile_size, overlap)
    columns = _axis_ramps(width, tile_size, overlap)

    for index, (top, left, bottom, right) in enumerate(
        tile_boxes(height, width, tile_size, overlap)
    ):
        piece = image[:, top:bottom, left:right, :].clone()
        result = process(piece, index).to(device=image.device, dtype=torch.float32)
        if result.shape != piece.shape:
            raise ValueError(
                f"Tile {index} came back as {tuple(result.shape)}, expected "
                f"{tuple(piece.shape)}. Connect the SDXL vae that matches model."
            )
        weights = torch.outer(rows[top], columns[left]).to(image.device)[None, :, :, None]
        total[:, top:bottom, left:right, :] += result * weights
        weight_sum[:, top:bottom, left:right, :] += weights

    return total / weight_sum


def sharpen_image(image: torch.Tensor, amount: float) -> torch.Tensor:
    """Unsharp mask on ``[B, H, W, C]``; returns a new tensor (or the input when amount is 0)."""
    if amount <= 0:
        return image
    channels = image.shape[-1]
    offsets = torch.arange(-_SHARPEN_RADIUS, _SHARPEN_RADIUS + 1, dtype=torch.float32)
    kernel = torch.exp(-(offsets**2) / (2 * _SHARPEN_SIGMA**2))
    kernel = (kernel / kernel.sum()).to(image.device, image.dtype)

    planes = image.movedim(-1, 1)
    pad = _SHARPEN_RADIUS
    blurred = F.conv2d(
        F.pad(planes, (pad, pad, 0, 0), mode="replicate"),
        kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1),
        groups=channels,
    )
    blurred = F.conv2d(
        F.pad(blurred, (0, 0, pad, pad), mode="replicate"),
        kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1),
        groups=channels,
    )
    return (planes + amount * (planes - blurred)).clamp(0.0, 1.0).movedim(1, -1)
