"""Pure PyTorch crop-to-mask and SDXL bucket scaling for GDH_InpaintCrop."""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn.functional as F

from .image_loader import sdxl_target_size
from .mask_prep import ASPECT_TOLERANCE, _broadcast, _resolve_batch, normalize_image, normalize_mask

LOG_PREFIX = "GDH Inpaint Crop:"
STITCH_VERSION = 1

MODES = ("Crop & Stitch", "Full Canvas")
DEFAULT_MODE = "Crop & Stitch"

SDXL_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (1152, 896),
    (896, 1152),
    (1216, 832),
    (832, 1216),
    (1344, 768),
    (768, 1344),
    (1536, 640),
    (640, 1536),
)

TARGET_SIZES = (
    "SDXL (auto)",
    "1024x1024",
    "1152x896",
    "896x1152",
    "1216x832",
    "832x1216",
    "1344x768",
    "768x1344",
    "1536x640",
    "640x1536",
    "Keep size",
)
DEFAULT_TARGET_SIZE = "SDXL (auto)"

RESIZE_METHODS = ("lanczos", "bicubic", "bilinear")
DEFAULT_RESIZE_METHOD = "lanczos"

EDGE_FILLS = ("edge", "reflect", "black")
DEFAULT_EDGE_FILL = "edge"

BATCH_MODES = ("per image", "shared box")
DEFAULT_BATCH_MODE = "per image"

MULTIPLE_OF_OPTIONS = ("8", "16", "32", "64")
DEFAULT_MULTIPLE_OF = "64"

ON_EMPTY_MASK_OPTIONS = ("error", "full canvas")
DEFAULT_ON_EMPTY_MASK = "error"

_ASPECT_TOLERANCE = ASPECT_TOLERANCE
# Say so when the crop has to be stretched by more than this to fit the target.
_STRETCH_WARNING = 0.10


def _parse_target_size(target_size: str) -> tuple[int, int] | None:
    """Return ``(w, h)`` for a fixed bucket label, or ``None`` for auto/keep."""
    if target_size in ("SDXL (auto)", "Keep size"):
        return None
    cleaned = target_size.replace("×", "x").strip()
    parts = cleaned.split("x")
    if len(parts) != 2:
        raise ValueError(
            f"{LOG_PREFIX} unknown target_size {target_size!r}. "
            f"Choose one of: {', '.join(TARGET_SIZES)}."
        )
    try:
        w, h = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(
            f"{LOG_PREFIX} invalid target_size {target_size!r}. "
            f"Choose one of: {', '.join(TARGET_SIZES)}."
        ) from exc
    if w <= 0 or h <= 0:
        raise ValueError(f"{LOG_PREFIX} target_size dimensions must be positive, got {target_size!r}.")
    return w, h


def _parse_multiple_of(multiple_of: str | int) -> int:
    val = int(multiple_of)
    if val not in (8, 16, 32, 64):
        raise ValueError(
            f"{LOG_PREFIX} multiple_of must be 8, 16, 32 or 64, got {multiple_of!r}."
        )
    return val


def _round_up_multiple(value: int, multiple: int) -> int:
    return max(multiple, ((value + multiple - 1) // multiple) * multiple)


def pick_sdxl_bucket(width: int, height: int) -> tuple[int, int]:
    """Return the SDXL bucket ``(w, h)`` whose aspect ratio is closest to ``width / height``."""
    if width <= 0 or height <= 0:
        raise ValueError(f"{LOG_PREFIX} box dimensions must be positive, got {width}x{height}.")
    ar = width / height
    return min(
        SDXL_BUCKETS,
        key=lambda wh: (abs(math.log(ar / (wh[0] / wh[1]))), abs(wh[0] - wh[1])),
    )


def _lanczos_kernel(x: torch.Tensor, a: int = 3) -> torch.Tensor:
    """Evaluates Lanczos-a kernel on tensor ``x``."""
    pi_x = math.pi * x
    sinc_x = torch.where(x == 0, torch.ones_like(x), torch.sin(pi_x) / pi_x)
    sinc_xa = torch.where(x == 0, torch.ones_like(x), torch.sin(pi_x / a) / (pi_x / a))
    mask = x.abs() < a
    return torch.where(mask, sinc_x * sinc_xa, torch.zeros_like(x))


def _lanczos_1d_weights(
    in_size: int,
    out_size: int,
    device: torch.device,
    dtype: torch.dtype,
    a: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute gather indices ``[out, K]`` and normalized weights ``[out, K]`` for Lanczos-3."""
    scale = in_size / out_size
    out_coords = (torch.arange(out_size, device=device, dtype=dtype) + 0.5) * scale - 0.5
    support = a * max(scale, 1.0)
    k_radius = int(math.ceil(support))
    offsets = torch.arange(-k_radius, k_radius + 1, device=device, dtype=torch.long)
    centers = torch.floor(out_coords).long().unsqueeze(1) + offsets.unsqueeze(0)
    dist = (centers.to(dtype) - out_coords.unsqueeze(1)) / max(scale, 1.0)
    weights = _lanczos_kernel(dist, a=a)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
    indices = centers.clamp(0, in_size - 1)
    return indices, weights


def _weighted_taps(
    tensor: torch.Tensor, dim: int, indices: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Resample ``dim`` one tap at a time, so only one extra image-sized tensor is live."""
    shape = [1] * tensor.ndim
    shape[dim] = -1
    out = None
    for tap in range(indices.shape[1]):
        piece = tensor.index_select(dim, indices[:, tap]).mul_(weights[:, tap].view(shape))
        out = piece if out is None else out.add_(piece)
    return out


def resize_nchw(
    tensor: torch.Tensor,
    out_h: int,
    out_w: int,
    method: str = DEFAULT_RESIZE_METHOD,
) -> torch.Tensor:
    """Resize ``[B, C, H, W]`` on its own device.

    Downscaling uses area averaging; upscaling uses ``method`` (``lanczos`` / ``bicubic`` / ``bilinear``).
    """
    _, _, in_h, in_w = tensor.shape
    if in_h == out_h and in_w == out_w:
        return tensor.clone()

    if out_h <= in_h and out_w <= in_w:
        return F.interpolate(tensor, size=(out_h, out_w), mode="area")

    if method == "lanczos":
        idx_h, w_h = _lanczos_1d_weights(in_h, out_h, tensor.device, tensor.dtype)
        tmp = _weighted_taps(tensor, 2, idx_h, w_h)
        idx_w, w_w = _lanczos_1d_weights(in_w, out_w, tensor.device, tensor.dtype)
        return _weighted_taps(tmp, 3, idx_w, w_w)

    if method in ("bicubic", "bilinear"):
        return F.interpolate(tensor, size=(out_h, out_w), mode=method, align_corners=False)

    raise ValueError(
        f"{LOG_PREFIX} unknown resize_method {method!r}. Choose one of: {', '.join(RESIZE_METHODS)}."
    )


def _match_mask_to_image(
    mask: torch.Tensor,
    name: str,
    target_h: int,
    target_w: int,
) -> torch.Tensor:
    """Ensure ``mask`` ``[B, H, W]`` matches ``(target_h, target_w)`` within the shared aspect tolerance."""
    _, mh, mw = mask.shape
    if mh == target_h and mw == target_w:
        return mask
    img_ar = target_w / target_h
    mask_ar = mw / mh
    if abs(mask_ar - img_ar) / img_ar > _ASPECT_TOLERANCE:
        raise ValueError(
            f"{LOG_PREFIX} {name} size {mw}x{mh} does not match image size {target_w}x{target_h} "
            f"(aspect ratio differs by more than 7%). Resize {name} or check your wiring."
        )
    logging.warning(
        "%s %s size %dx%d differs from image size %dx%d; resizing %s to match.",
        LOG_PREFIX, name, mw, mh, target_w, target_h, name,
    )
    resized = resize_nchw(mask.unsqueeze(1), target_h, target_w, method="bilinear")
    return resized.squeeze(1).clamp(0.0, 1.0)


def _mask_bbox(mask_2d: torch.Tensor, threshold: float) -> tuple[int, int, int, int] | None:
    """Return ``(x0, y0, x1, y1)`` (exclusive end) of pixels ``> threshold``, or ``None``."""
    active = mask_2d > threshold
    if not torch.any(active):
        return None
    ys, xs = torch.where(active)
    return int(xs.min().item()), int(ys.min().item()), int(xs.max().item()) + 1, int(ys.max().item()) + 1


def _union_boxes(
    a: tuple[int, int, int, int] | None,
    b: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _expand_symmetrically(x0: int, y0: int, x1: int, y1: int, target_w: int, target_h: int) -> tuple[int, int, int, int]:
    """Widen ``[x0, y0, x1, y1]`` symmetrically around its center to at least ``target_w x target_h``."""
    w = x1 - x0
    h = y1 - y0
    if target_w > w:
        dw = target_w - w
        left = dw // 2
        x0 -= left
        x1 += dw - left
    if target_h > h:
        dh = target_h - h
        top = dh // 2
        y0 -= top
        y1 += dh - top
    return x0, y0, x1, y1


def _fit_box_to_image(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    img_w: int,
    img_h: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Shift box inside ``[0..img_w, 0..img_h]``; return ``(crop_box, edge_pad)``.

    ``crop_box`` is always clamped inside the image; ``edge_pad`` is ``(left, top, right, bottom)``
    of synthetic border padding needed when the box is wider/taller than the photo itself.
    """
    bw = x1 - x0
    bh = y1 - y0

    if bw <= img_w:
        if x0 < 0:
            x1 -= x0
            x0 = 0
        elif x1 > img_w:
            x0 -= x1 - img_w
            x1 = img_w
        pad_left = 0
        pad_right = 0
    else:
        pad_left = max(0, -x0)
        pad_right = max(0, x1 - img_w)
        # Keep box centered on photo if overhanging both sides, or preserve overhang proportions
        if pad_left + pad_right != bw - img_w:
            extra = bw - img_w
            pad_left = extra // 2
            pad_right = extra - pad_left
        x0 = 0
        x1 = img_w

    if bh <= img_h:
        if y0 < 0:
            y1 -= y0
            y0 = 0
        elif y1 > img_h:
            y0 -= y1 - img_h
            y1 = img_h
        pad_top = 0
        pad_bottom = 0
    else:
        pad_top = max(0, -y0)
        pad_bottom = max(0, y1 - img_h)
        if pad_top + pad_bottom != bh - img_h:
            extra = bh - img_h
            pad_top = extra // 2
            pad_bottom = extra - pad_top
        y0 = 0
        y1 = img_h

    return (x0, y0, x1, y1), (pad_left, pad_top, pad_right, pad_bottom)


def _pad_nchw(
    tensor: torch.Tensor,
    pad: tuple[int, int, int, int],
    edge_fill: str,
    *,
    is_mask: bool = False,
) -> torch.Tensor:
    """Apply ``(left, top, right, bottom)`` padding to ``[1, C, H, W]``."""
    pad_left, pad_top, pad_right, pad_bottom = pad
    if pad_left == 0 and pad_top == 0 and pad_right == 0 and pad_bottom == 0:
        return tensor
    if is_mask or edge_fill == "black":
        return F.pad(tensor, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)
    if edge_fill == "edge":
        return F.pad(tensor, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
    if edge_fill == "reflect":
        # F.pad reflect requires pad < dimension; fall back to replicate if photo is tiny
        _, _, h, w = tensor.shape
        if pad_left < w and pad_right < w and pad_top < h and pad_bottom < h:
            return F.pad(tensor, (pad_left, pad_right, pad_top, pad_bottom), mode="reflect")
        return F.pad(tensor, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
    raise ValueError(
        f"{LOG_PREFIX} unknown edge_fill {edge_fill!r}. Choose one of: {', '.join(EDGE_FILLS)}."
    )


def _draw_preview_frame(
    frame_rgb: torch.Tensor,
    mask_2d: torch.Tensor,
    crop_box: tuple[int, int, int, int],
    is_full_canvas: bool,
) -> torch.Tensor:
    """Return ``[H, W, 3]`` preview with mask tint and crop box outline."""
    out = frame_rgb[..., :3].clone()
    h, w, _ = out.shape
    m = mask_2d.unsqueeze(-1).clamp(0.0, 1.0)
    tint = torch.tensor([0.95, 0.35, 0.2], device=out.device, dtype=out.dtype).view(1, 1, 3)
    out = out * (1.0 - 0.35 * m) + tint * (0.35 * m)

    x0, y0, x1, y1 = crop_box
    x0c = max(0, min(w - 1, x0))
    y0c = max(0, min(h - 1, y0))
    x1c = max(x0c + 1, min(w, x1))
    y1c = max(y0c + 1, min(h, y1))
    thickness = max(2, min(h, w) // 180)
    color = torch.tensor(
        [0.15, 0.85, 1.0] if not is_full_canvas else [0.25, 0.95, 0.45],
        device=out.device,
        dtype=out.dtype,
    )
    out[y0c : min(h, y0c + thickness), x0c:x1c] = color
    out[max(0, y1c - thickness) : y1c, x0c:x1c] = color
    out[y0c:y1c, x0c : min(w, x0c + thickness)] = color
    out[y0c:y1c, max(0, x1c - thickness) : x1c] = color
    return out.clamp(0.0, 1.0)


def _compute_crop_box(
    raw_box: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    context: int,
    min_crop_size: int,
    target_size: str,
    multiple_of: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int]]:
    """Expand ``raw_box`` by context/min_crop_size/aspect ratio and fit inside image.

    Context expansion is clamped to the photo dimensions so large masks with high
    ``context`` never spill into synthetic edge-fill streaks.
    """
    x0, y0, x1, y1 = raw_box
    bw = x1 - x0
    bh = y1 - y0
    pad_x = round(bw * (context / 100.0))
    pad_y = round(bh * (context / 100.0))
    x0 = max(0, x0 - pad_x)
    x1 = min(img_w, x1 + pad_x)
    y0 = max(0, y0 - pad_y)
    y1 = min(img_h, y1 + pad_y)

    x0, y0, x1, y1 = _expand_symmetrically(x0, y0, x1, y1, min_crop_size, min_crop_size)
    bw = x1 - x0
    bh = y1 - y0

    fixed = _parse_target_size(target_size)
    if target_size == "Keep size":
        tw = _round_up_multiple(bw, multiple_of)
        th = _round_up_multiple(bh, multiple_of)
        x0, y0, x1, y1 = _expand_symmetrically(x0, y0, x1, y1, tw, th)
    else:
        tw, th = fixed if fixed is not None else pick_sdxl_bucket(bw, bh)
        target_ar = tw / th
        box_ar = bw / bh
        if box_ar < target_ar:
            new_bw = max(bw, int(math.ceil(bh * target_ar)))
            if new_bw <= img_w or img_w < min_crop_size:
                x0, y0, x1, y1 = _expand_symmetrically(x0, y0, x1, y1, new_bw, bh)
            else:
                # Widening past img_w would force synthetic edge streaks; use full width instead
                x0, x1 = 0, img_w
        elif box_ar > target_ar:
            new_bh = max(bh, int(math.ceil(bw / target_ar)))
            if new_bh <= img_h or img_h < min_crop_size:
                x0, y0, x1, y1 = _expand_symmetrically(x0, y0, x1, y1, bw, new_bh)
            else:
                y0, y1 = 0, img_h

    crop_box, edge_pad = _fit_box_to_image(x0, y0, x1, y1, img_w, img_h)
    return crop_box, edge_pad, (tw, th)


def crop_for_inpaint(
    image: torch.Tensor,
    mask: torch.Tensor,
    *,
    mode: str = DEFAULT_MODE,
    context: int = 50,
    target_size: str = DEFAULT_TARGET_SIZE,
    context_mask: torch.Tensor | None = None,
    min_crop_size: int = 384,
    resize_method: str = DEFAULT_RESIZE_METHOD,
    edge_fill: str = DEFAULT_EDGE_FILL,
    batch_mode: str = DEFAULT_BATCH_MODE,
    bbox_threshold: float = 0.05,
    multiple_of: str | int = DEFAULT_MULTIPLE_OF,
    on_empty_mask: str = DEFAULT_ON_EMPTY_MASK,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any], torch.Tensor]:
    """Crop & scale ``image`` and ``mask`` for SDXL inpainting.

    Returns ``(cropped_image, cropped_mask, stitch_payload, preview)``.
    """
    if mode not in MODES:
        raise ValueError(f"{LOG_PREFIX} unknown mode {mode!r}. Choose one of: {', '.join(MODES)}.")
    if resize_method not in RESIZE_METHODS:
        raise ValueError(
            f"{LOG_PREFIX} unknown resize_method {resize_method!r}. "
            f"Choose one of: {', '.join(RESIZE_METHODS)}."
        )
    if edge_fill not in EDGE_FILLS:
        raise ValueError(
            f"{LOG_PREFIX} unknown edge_fill {edge_fill!r}. Choose one of: {', '.join(EDGE_FILLS)}."
        )
    if batch_mode not in BATCH_MODES:
        raise ValueError(
            f"{LOG_PREFIX} unknown batch_mode {batch_mode!r}. Choose one of: {', '.join(BATCH_MODES)}."
        )
    if on_empty_mask not in ON_EMPTY_MASK_OPTIONS:
        raise ValueError(
            f"{LOG_PREFIX} unknown on_empty_mask {on_empty_mask!r}. "
            f"Choose one of: {', '.join(ON_EMPTY_MASK_OPTIONS)}."
        )
    if not (0 <= context <= 400):
        raise ValueError(f"{LOG_PREFIX} context must be in [0, 400], got {context}.")
    if not (64 <= min_crop_size <= 2048):
        raise ValueError(f"{LOG_PREFIX} min_crop_size must be in [64, 2048], got {min_crop_size}.")
    if not (0.0 <= bbox_threshold <= 1.0):
        raise ValueError(f"{LOG_PREFIX} bbox_threshold must be in [0.0, 1.0], got {bbox_threshold}.")

    mult = _parse_multiple_of(multiple_of)
    _parse_target_size(target_size)

    img = normalize_image(image, "image", LOG_PREFIX)
    msk = normalize_mask(mask, "mask", LOG_PREFIX)
    named: dict[str, torch.Tensor] = {"image": img, "mask": msk}
    ctx_msk = None
    if context_mask is not None:
        ctx_msk = normalize_mask(context_mask, "context_mask", LOG_PREFIX)
        named["context_mask"] = ctx_msk

    batch = _resolve_batch(named, LOG_PREFIX)
    img = _broadcast(img, batch)
    msk = _broadcast(msk, batch)
    if ctx_msk is not None:
        ctx_msk = _broadcast(ctx_msk, batch)

    _, img_h, img_w, _ = img.shape
    msk = _match_mask_to_image(msk, "mask", img_h, img_w)
    if ctx_msk is not None:
        ctx_msk = _match_mask_to_image(ctx_msk, "context_mask", img_h, img_w)

    effective_batch_mode = "shared box" if (batch > 1 and target_size == "Keep size") else batch_mode

    # Compute per-frame boxes or shared box
    frame_boxes: list[tuple[int, int, int, int] | None] = []
    for b in range(batch):
        if mode == "Full Canvas":
            if not torch.any(msk[b] > bbox_threshold):
                logging.warning("%s frame %d mask is empty in Full Canvas mode.", LOG_PREFIX, b)
            frame_boxes.append(None)
            continue

        box = _mask_bbox(msk[b], bbox_threshold)
        if box is None:
            if on_empty_mask == "error":
                raise ValueError(
                    f"{LOG_PREFIX} frame {b} mask has no pixels above bbox_threshold={bbox_threshold}. "
                    "Check the mask wiring, lower bbox_threshold, or set on_empty_mask='full canvas'."
                )
            logging.warning(
                "%s frame %d mask is empty; falling back to Full Canvas for this frame.",
                LOG_PREFIX, b,
            )
            frame_boxes.append(None)
            continue

        if ctx_msk is not None:
            ctx_box = _mask_bbox(ctx_msk[b], bbox_threshold)
            box = _union_boxes(box, ctx_box)
        frame_boxes.append(box)

    if effective_batch_mode == "shared box" and mode == "Crop & Stitch":
        shared: tuple[int, int, int, int] | None = None
        for box in frame_boxes:
            shared = _union_boxes(shared, box)
        frame_boxes = [shared for _ in range(batch)]

    # Determine output target size (tw, th) shared across the batch so tensors stack cleanly
    fixed = _parse_target_size(target_size)
    full_canvas_size = (
        fixed
        if fixed is not None
        else (
            (_round_up_multiple(img_w, mult), _round_up_multiple(img_h, mult))
            if target_size == "Keep size"
            else sdxl_target_size(img_w, img_h, multiple_of=mult)
        )
    )

    frame_specs: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int], bool]] = []
    candidate_sizes: list[tuple[int, int]] = []
    for b in range(batch):
        box = frame_boxes[b]
        if box is None:
            frame_specs.append(((0, 0, img_w, img_h), (0, 0, 0, 0), True))
            candidate_sizes.append(full_canvas_size)
        else:
            crop_box, edge_pad, size = _compute_crop_box(
                box, img_w, img_h, context, min_crop_size, target_size, mult
            )
            frame_specs.append((crop_box, edge_pad, False))
            candidate_sizes.append(size)

    if len(set(candidate_sizes)) == 1:
        out_w, out_h = candidate_sizes[0]
    else:
        # Per-image batch with mixed aspect ratios in SDXL (auto): pick bucket closest to mean ratio
        avg_ar = sum(w / h for w, h in candidate_sizes) / len(candidate_sizes)
        out_w, out_h = min(
            SDXL_BUCKETS,
            key=lambda wh: abs(math.log(avg_ar / (wh[0] / wh[1]))),
        )
        # Re-fit non-full-canvas boxes to the shared batch target aspect ratio
        for b in range(batch):
            box = frame_boxes[b]
            if box is not None:
                crop_box, edge_pad, _ = _compute_crop_box(
                    box, img_w, img_h, context, min_crop_size, f"{out_w}x{out_h}", mult
                )
                frame_specs[b] = (crop_box, edge_pad, False)

    cropped_imgs: list[torch.Tensor] = []
    cropped_msks: list[torch.Tensor] = []
    previews: list[torch.Tensor] = []
    stitch_frames: list[dict[str, Any]] = []

    for b in range(batch):
        (x0, y0, x1, y1), edge_pad, is_full = frame_specs[b]
        sub_img = img[b : b + 1, y0:y1, x0:x1, :].permute(0, 3, 1, 2)
        sub_msk = msk[b : b + 1, y0:y1, x0:x1].unsqueeze(1)

        padded_img = _pad_nchw(sub_img, edge_pad, edge_fill, is_mask=False)
        padded_msk = _pad_nchw(sub_msk, edge_pad, edge_fill, is_mask=True)

        scaled_img = resize_nchw(padded_img, out_h, out_w, method=resize_method).clamp(0.0, 1.0)
        scaled_msk = resize_nchw(padded_msk, out_h, out_w, method="bilinear").clamp(0.0, 1.0)

        stretch = (padded_img.shape[3] / padded_img.shape[2]) / (out_w / out_h)
        if abs(stretch - 1.0) > _STRETCH_WARNING:
            logging.warning(
                "%s frame %d: the crop is stretched %d%% to reach %dx%d. The stitch undoes it, "
                "but detail may suffer; use 'SDXL (auto)' or a size closer to the box shape.",
                LOG_PREFIX, b, round((max(stretch, 1.0 / stretch) - 1.0) * 100), out_w, out_h,
            )
        cropped_imgs.append(scaled_img.permute(0, 2, 3, 1).squeeze(0))
        cropped_msks.append(scaled_msk.squeeze(0).squeeze(0))
        previews.append(_draw_preview_frame(img[b], msk[b], (x0, y0, x1, y1), is_full))

        stitch_frames.append({
            "box": (x0, y0, x1, y1),
            "pad": edge_pad,
            "padded_size": (padded_img.shape[3], padded_img.shape[2]),
            "crop_size": (out_w, out_h),
            "orig_size": (img_w, img_h),
            "resize_method": resize_method,
            "is_full_canvas": is_full,
        })

    out_image = torch.stack(cropped_imgs, dim=0)
    out_mask = torch.stack(cropped_msks, dim=0)
    preview = torch.stack(previews, dim=0)

    stitch_payload: dict[str, Any] = {
        "version": STITCH_VERSION,
        "original_image": img,
        "full_mask": msk,
        "frames": stitch_frames,
    }
    return out_image, out_mask, stitch_payload, preview
