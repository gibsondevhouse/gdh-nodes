"""Mask preparation for GDH Nodes: clean, grow/shrink, feather, protect and preview.

Pure PyTorch (plus lazy ``scipy`` for connected regions and Pillow for the
``EMPTY`` label). No ComfyUI imports. Every operation runs on the device of the
input ``mask`` and no input tensor is ever mutated.

Operation order (see ``docs/mask-prep.md``)::

    normalize -> invert -> remove_specks -> solidify -> fill_holes_max_area
              -> grow_shrink -> feather -> protect_mask
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

_LOG_PREFIX = "GDH Mask Prep:"

FEATHER_OUTWARD = "outward"
FEATHER_CENTERED = "centered"
FEATHER_INWARD = "inward"
FEATHER_MODES = (FEATHER_OUTWARD, FEATHER_CENTERED, FEATHER_INWARD)
DEFAULT_FEATHER_MODE = FEATHER_OUTWARD

GROW_MIN, GROW_MAX = -256, 256
FEATHER_MIN, FEATHER_MAX = 0, 256
HALO_MIN, HALO_MAX = -128, 128
AREA_MIN, AREA_MAX = 0, 100000
SOLIDIFY_DEFAULT = 1.0
OPACITY_DEFAULT = 0.45

# Aspect ratios within this fraction count as the same shape and are resized.
ASPECT_TOLERANCE = 0.07
SPECK_THRESHOLD = 0.05
HOLE_THRESHOLD = 0.5
RED_TINT = (1.0, 0.15, 0.25)
CYAN_TINT = (0.10, 0.75, 1.0)
CHARCOAL = (0.12, 0.12, 0.12)
EMPTY_BORDER_RGB = (1.0, 0.0, 0.0)
PROTECT_TINT_WITH_IMAGE = 0.75
PROTECT_TINT_GRAYSCALE = 0.60


# ---------------------------------------------------------------------------
# Validation and normalization
# ---------------------------------------------------------------------------


def _check_int(name: str, value, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{_LOG_PREFIX} '{name}' must be a whole number, got {value!r}.")
    value = int(value)
    if not low <= value <= high:
        raise ValueError(f"{_LOG_PREFIX} '{name}' must be between {low} and {high}, got {value}.")
    return value


def _check_float(name: str, value, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise ValueError(f"{_LOG_PREFIX} '{name}' must be a number, got {value!r}.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{_LOG_PREFIX} '{name}' must be a finite number, got {value}.")
    if not low <= value <= high:
        raise ValueError(f"{_LOG_PREFIX} '{name}' must be between {low} and {high}, got {value}.")
    return value


def _to_float01(tensor: torch.Tensor, name: str, prefix: str = _LOG_PREFIX) -> torch.Tensor:
    """Convert to float32 in [0, 1] as a fresh tensor; reject NaN and Inf."""
    if tensor.numel() == 0 or 0 in tensor.shape:
        raise ValueError(f"{prefix} '{name}' is empty (shape {tuple(tensor.shape)}).")
    if tensor.dtype == torch.uint8:
        out = tensor.to(torch.float32) / 255.0
    else:
        out = tensor.to(torch.float32)
    if not bool(torch.isfinite(out).all()):
        raise ValueError(
            f"{prefix} '{name}' contains NaN or Inf values. "
            "Check the node that produces it."
        )
    return out.clamp(0.0, 1.0)


def normalize_mask(
    mask: torch.Tensor, name: str = "mask", prefix: str = _LOG_PREFIX
) -> torch.Tensor:
    """Return a fresh float32 ``[B, H, W]`` tensor in [0, 1]; ``[H, W]`` becomes ``[1, H, W]``."""
    if not isinstance(mask, torch.Tensor):
        raise ValueError(f"{prefix} '{name}' must be a MASK tensor, got {type(mask).__name__}.")
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3:
        raise ValueError(
            f"{prefix} '{name}' must have shape [B, H, W] (or [H, W]), "
            f"got {tuple(mask.shape)}."
        )
    return _to_float01(mask, name, prefix)


def normalize_image(
    image: torch.Tensor, name: str = "image", prefix: str = _LOG_PREFIX
) -> torch.Tensor:
    """Return a fresh float32 ``[B, H, W, C]`` tensor in [0, 1] with ``C`` of 3 or 4."""
    if not isinstance(image, torch.Tensor):
        raise ValueError(f"{prefix} '{name}' must be an IMAGE tensor, got {type(image).__name__}.")
    if image.ndim != 4 or image.shape[-1] not in (3, 4):
        raise ValueError(
            f"{prefix} '{name}' must have shape [B, H, W, C] with C of 3 or 4, "
            f"got {tuple(image.shape)}."
        )
    return _to_float01(image, name, prefix)


# ---------------------------------------------------------------------------
# Batch and spatial alignment
# ---------------------------------------------------------------------------


def _resolve_batch(named: dict, prefix: str = _LOG_PREFIX) -> int:
    """Target batch size: the largest B; every input is that size or 1."""
    target: Optional[int] = None
    owner = ""
    for name, tensor in named.items():
        count = int(tensor.shape[0])
        if count == 1:
            continue
        if target is None:
            target, owner = count, name
        elif count != target:
            raise ValueError(
                f"{prefix} batch size mismatch: '{owner}' has {target} frames but "
                f"'{name}' has {count}. Use matching batch sizes, or a single frame to "
                "apply to every frame."
            )
    return target or 1


def _broadcast(tensor: torch.Tensor, batch: int) -> torch.Tensor:
    if tensor.shape[0] == batch:
        return tensor
    return tensor.expand(batch, *tensor.shape[1:])  # read-only view; callers never write to it


def _match_size(tensor: torch.Tensor, name: str, size: tuple, *, channels_last: bool) -> torch.Tensor:
    """Resize ``tensor`` to ``size`` (H, W) if its aspect ratio matches; raise if not."""
    target_h, target_w = size
    src_h, src_w = int(tensor.shape[1]), int(tensor.shape[2])
    if (src_h, src_w) == (target_h, target_w):
        return tensor
    ratio = (src_w / src_h) / (target_w / target_h)
    if abs(ratio - 1.0) > ASPECT_TOLERANCE:
        raise ValueError(
            f"{_LOG_PREFIX} '{name}' is {src_w}x{src_h} but 'mask' is {target_w}x{target_h}. "
            "The shapes differ too much to resize safely; this usually means they come "
            "from different photos. Wire inputs from the same image."
        )
    logging.warning(
        "%s resized %s from (%d, %d) to match mask (%d, %d).",
        _LOG_PREFIX,
        name,
        src_h,
        src_w,
        target_h,
        target_w,
    )
    if channels_last:
        x = tensor.permute(0, 3, 1, 2)
        x = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
        return x.permute(0, 2, 3, 1).clamp(0.0, 1.0).contiguous()
    x = tensor.unsqueeze(1)
    x = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
    return x.squeeze(1).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Mask refinement ops (all take and return float32 [B, H, W] and never mutate)
# ---------------------------------------------------------------------------


def remove_specks_op(mask: torch.Tensor, min_area: int) -> torch.Tensor:
    """Zero connected blobs (8-connectivity, mask > 0.05) smaller than ``min_area`` pixels."""
    if min_area <= 0:
        return mask
    from scipy import ndimage

    out = mask.clone()
    structure = np.ones((3, 3), dtype=bool)
    for index in range(out.shape[0]):
        active = (out[index] > SPECK_THRESHOLD).cpu().numpy()
        labels, count = ndimage.label(active, structure=structure)
        if count == 0:
            continue
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        small = sizes < min_area
        small[0] = False
        kill = small[labels]
        if kill.any():
            out[index][torch.from_numpy(kill).to(out.device)] = 0.0
    return out


def solidify_op(mask: torch.Tensor, threshold: float) -> torch.Tensor:
    """Set every value at or above ``threshold`` to 1.0; ``1.0`` is a no-op."""
    if threshold >= 1.0:
        return mask
    solid = (mask >= threshold) & (mask > 0)
    return torch.where(solid, torch.ones_like(mask), mask)


def fill_holes_op(mask: torch.Tensor, max_area: int) -> torch.Tensor:
    """Fill enclosed regions (4-connectivity, mask <= 0.5) of at most ``max_area`` pixels.

    Regions touching the image border are background and are never filled.
    """
    if max_area <= 0:
        return mask
    from scipy import ndimage

    out = mask.clone()
    for index in range(out.shape[0]):
        empty = (out[index] <= HOLE_THRESHOLD).cpu().numpy()
        labels, count = ndimage.label(empty)  # default structure is 4-connectivity
        if count == 0:
            continue
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        border = np.unique(
            np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
        )
        fill = sizes <= max_area
        fill[0] = False
        fill[border] = False
        holes = fill[labels]
        if holes.any():
            filled = torch.from_numpy(holes).to(out.device).to(out.dtype)
            out[index] = torch.maximum(out[index], filled)
    return out


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Greyscale dilation: alternating 3x3 cross and 3x3 square, replicate padding."""
    x = mask.unsqueeze(1)
    for step in range(radius):
        padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
        if step % 2 == 0:
            center = padded[..., 1:-1, 1:-1]
            up = padded[..., :-2, 1:-1]
            down = padded[..., 2:, 1:-1]
            left = padded[..., 1:-1, :-2]
            right = padded[..., 1:-1, 2:]
            x = torch.maximum(
                torch.maximum(torch.maximum(center, up), torch.maximum(down, left)), right
            )
        else:
            x = F.max_pool2d(padded, kernel_size=3, stride=1)
    return x.squeeze(1)


def grow_shrink_op(mask: torch.Tensor, amount: int) -> torch.Tensor:
    """Grow (``amount > 0``) or shrink (``amount < 0``) by rounded steps; 0 is a no-op."""
    if amount == 0:
        return mask
    if amount > 0:
        return _dilate(mask, amount).clamp(0.0, 1.0)
    return (-_dilate(-mask, -amount)).clamp(0.0, 1.0)


def _local_max(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Largest mask value within ``radius`` of each pixel (square window, one axis at a time).

    The window is built by doubling, so a wide feather costs little more than a narrow one.
    """
    size = 2 * radius + 1
    out = mask
    for dim in (mask.ndim - 1, mask.ndim - 2):
        pad = (radius, radius) if dim == mask.ndim - 1 else (0, 0, radius, radius)
        x = F.pad(out, pad)  # zeros: masks are never negative
        span = 1
        while 2 * span <= size:
            x = torch.maximum(x.narrow(dim, 0, x.shape[dim] - span), x.narrow(dim, span, x.shape[dim] - span))
            span *= 2
        rest = size - span
        out = torch.maximum(x.narrow(dim, 0, x.shape[dim] - rest), x.narrow(dim, rest, x.shape[dim] - rest))
    return out


def _gaussian_blur(mask: torch.Tensor, radius: int, sigma: float) -> torch.Tensor:
    taps = torch.arange(-radius, radius + 1, dtype=mask.dtype, device=mask.device)
    kernel = torch.exp(-(taps**2) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    x = mask.unsqueeze(1)
    x = F.pad(x, (radius, radius, 0, 0), mode="replicate")
    x = F.conv2d(x, kernel.view(1, 1, 1, -1))
    x = F.pad(x, (0, 0, radius, radius), mode="replicate")
    x = F.conv2d(x, kernel.view(1, 1, -1, 1))
    return x.squeeze(1)


def feather_op(mask: torch.Tensor, width: int, mode: str = DEFAULT_FEATHER_MODE) -> torch.Tensor:
    """Soften the mask edge; ``outward`` keeps the mask solid and fades only outside it."""
    if width <= 0:
        return mask
    blurred = _gaussian_blur(mask, int(width), max(width / 3.0, 0.5))
    if mode == FEATHER_OUTWARD:
        # A blurred edge is only half strength, so double it to meet the solid mask without a step,
        # capped at the nearby mask value so soft masks are not made stronger.
        result = torch.maximum(mask, torch.minimum(2.0 * blurred, _local_max(mask, int(width))))
    elif mode == FEATHER_INWARD:
        result = torch.minimum(mask, (2.0 * blurred - _local_max(mask, int(width))).clamp(min=0.0))
    else:
        result = blurred
    return result.clamp(0.0, 1.0)


def protect_op(mask: torch.Tensor, protect: torch.Tensor) -> torch.Tensor:
    """Remove the protected area from the mask (soft protect edges attenuate smoothly)."""
    return (mask * (1.0 - protect)).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------


def _tint(rgb: torch.Tensor, weight: torch.Tensor, color: tuple) -> torch.Tensor:
    tint = torch.tensor(color, dtype=rgb.dtype, device=rgb.device)
    alpha = weight.unsqueeze(-1).clamp(0.0, 1.0)
    return rgb * (1.0 - alpha) + tint * alpha


def _empty_marker(height: int, width: int):
    """RGBA float overlay (border + EMPTY label) for one empty frame, via Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    border = max(4, int(round(min(height, width) * 0.01)))
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    red = tuple(int(round(c * 255)) for c in EMPTY_BORDER_RGB) + (255,)
    for offset in range(border):
        draw.rectangle(
            [offset, offset, width - 1 - offset, height - 1 - offset], outline=red
        )
    size = max(12, int(round(min(height, width) * 0.06)))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow older than 10.1 has a fixed-size default font only.
        font = ImageFont.load_default()
    left, top, right, bottom = draw.textbbox((0, 0), "EMPTY", font=font)
    pad = max(2, border // 2)
    x, y = border + pad, border + pad
    draw.rectangle(
        [x, y, x + (right - left) + 2 * pad, y + (bottom - top) + 2 * pad],
        fill=(0, 0, 0, 200),
    )
    draw.text((x + pad - left, y + pad - top), "EMPTY", fill=red, font=font)
    return np.asarray(canvas, dtype=np.float32) / 255.0


def build_preview(
    mask: torch.Tensor,
    protect: Optional[torch.Tensor],
    image: Optional[torch.Tensor],
    opacity: float,
) -> torch.Tensor:
    """Render the ``[B, H, W, 3]`` inspection image for an already aligned ``mask``."""
    if image is None:
        rgb = mask.unsqueeze(-1).expand(-1, -1, -1, 3).clone()
        if protect is not None and opacity > 0.0:
            rgb = _tint(rgb, protect * opacity * PROTECT_TINT_GRAYSCALE, CYAN_TINT)
    else:
        rgb = image[..., :3]
        if image.shape[-1] == 4:
            alpha = image[..., 3:4]
            backing = torch.tensor(CHARCOAL, dtype=rgb.dtype, device=rgb.device)
            rgb = rgb * alpha + backing * (1.0 - alpha)
        if protect is not None:
            rgb = _tint(rgb, protect * opacity * PROTECT_TINT_WITH_IMAGE, CYAN_TINT)
        rgb = _tint(rgb, mask * opacity, RED_TINT)

    rgb = rgb.clamp(0.0, 1.0)
    empty = (mask.amax(dim=(1, 2)) <= 0.0).tolist()
    if any(empty):
        height, width = int(mask.shape[1]), int(mask.shape[2])
        marker = None
        for index, is_empty in enumerate(empty):
            if not is_empty:
                continue
            if marker is None:
                marker = torch.from_numpy(_empty_marker(height, width)).to(rgb.device)
            alpha = marker[..., 3:4]
            rgb[index] = rgb[index] * (1.0 - alpha) + marker[..., :3] * alpha
    return rgb


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def prepare_mask(
    mask: torch.Tensor,
    protect_mask: Optional[torch.Tensor] = None,
    image: Optional[torch.Tensor] = None,
    grow_shrink: int = 0,
    feather: int = 0,
    invert: bool = False,
    feather_mode: str = DEFAULT_FEATHER_MODE,
    protect_halo: int = 0,
    fill_holes_max_area: int = 0,
    remove_specks: int = 0,
    solidify: float = SOLIDIFY_DEFAULT,
    preview_opacity: float = OPACITY_DEFAULT,
) -> tuple:
    """Prepare ``mask`` in the documented order; return ``(mask, preview)``.

    ``mask`` comes back as float32 ``[B, H, W]`` in [0, 1] and ``preview`` as float32
    ``[B, H, W, 3]``, both on the device of the input ``mask``. Inputs are never mutated.
    """
    grow_shrink = _check_int("grow_shrink", grow_shrink, GROW_MIN, GROW_MAX)
    feather = _check_int("feather", feather, FEATHER_MIN, FEATHER_MAX)
    protect_halo = _check_int("protect_halo", protect_halo, HALO_MIN, HALO_MAX)
    fill_holes_max_area = _check_int("fill_holes_max_area", fill_holes_max_area, AREA_MIN, AREA_MAX)
    remove_specks = _check_int("remove_specks", remove_specks, AREA_MIN, AREA_MAX)
    solidify = _check_float("solidify", solidify, 0.0, 1.0)
    preview_opacity = _check_float("preview_opacity", preview_opacity, 0.0, 1.0)
    if not isinstance(invert, (bool, np.bool_)):
        raise ValueError(f"{_LOG_PREFIX} 'invert' must be true or false, got {invert!r}.")
    if feather_mode not in FEATHER_MODES:
        raise ValueError(
            f"{_LOG_PREFIX} 'feather_mode' must be one of {', '.join(FEATHER_MODES)}, "
            f"got {feather_mode!r}."
        )

    work = normalize_mask(mask, "mask")
    device = work.device
    protect = normalize_mask(protect_mask, "protect_mask").to(device) if protect_mask is not None else None
    photo = normalize_image(image, "image").to(device) if image is not None else None

    named = {"mask": work}
    if protect is not None:
        named["protect_mask"] = protect
    if photo is not None:
        named["image"] = photo
    batch = _resolve_batch(named)
    size = (int(work.shape[1]), int(work.shape[2]))
    work = _broadcast(work, batch)
    if protect is not None:
        protect = _broadcast(_match_size(protect, "protect_mask", size, channels_last=False), batch)
    if photo is not None:
        photo = _broadcast(_match_size(photo, "image", size, channels_last=True), batch)

    if invert:
        work = 1.0 - work
    work = remove_specks_op(work, remove_specks)
    work = solidify_op(work, solidify)
    work = fill_holes_op(work, fill_holes_max_area)
    work = grow_shrink_op(work, grow_shrink)
    work = feather_op(work, feather, feather_mode)
    if protect is not None:
        protect = grow_shrink_op(protect, protect_halo)
        work = protect_op(work, protect)

    work = work.clamp(0.0, 1.0)
    for index, (low, high) in enumerate(zip(work.amin(dim=(1, 2)).tolist(), work.amax(dim=(1, 2)).tolist())):
        if high <= 0.0:
            logging.warning(
                "%s frame %d is empty after processing, so nothing will be inpainted. "
                "Check the mask wiring, shrink amount and protect_mask.",
                _LOG_PREFIX,
                index,
            )
        elif low >= 1.0:
            logging.info("%s frame %d is completely full.", _LOG_PREFIX, index)

    preview = build_preview(work, protect, photo, preview_opacity)
    return work, preview
