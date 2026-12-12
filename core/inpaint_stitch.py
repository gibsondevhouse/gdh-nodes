"""Pure PyTorch stitch-back logic for GDH_InpaintStitch."""

from __future__ import annotations

import logging
from typing import Any

import torch

from .inpaint_crop import STITCH_VERSION, resize_nchw
from .mask_prep import _broadcast, normalize_image

LOG_PREFIX = "GDH Inpaint Stitch:"
_ASPECT_TOLERANCE = 0.05


def _validate_stitch_payload(stitch: Any) -> dict[str, Any]:
    if not isinstance(stitch, dict):
        raise ValueError(
            f"{LOG_PREFIX} stitch input must come from GDH Inpaint Crop (got {type(stitch).__name__})."
        )
    version = stitch.get("version")
    if version != STITCH_VERSION:
        raise ValueError(
            f"{LOG_PREFIX} unsupported stitch payload version {version!r} (expected {STITCH_VERSION})."
        )
    for key in ("original_image", "full_mask", "frames"):
        if key not in stitch:
            raise ValueError(f"{LOG_PREFIX} stitch payload is missing {key!r}.")
    if not stitch["frames"]:
        raise ValueError(f"{LOG_PREFIX} stitch payload has no frames.")
    return stitch


def stitch_inpaint(
    image: torch.Tensor,
    stitch: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Paste ``image`` back into ``stitch['original_image']`` using ``stitch['full_mask']``.

    Never mutates ``image``, ``stitch['original_image']``, or ``stitch['full_mask']``.
    Returns ``(stitched_image, full_mask)``.
    """
    payload = _validate_stitch_payload(stitch)
    orig: torch.Tensor = payload["original_image"]
    full_mask: torch.Tensor = payload["full_mask"]
    frames: list[dict[str, Any]] = payload["frames"]

    in_img = normalize_image(image, "image", LOG_PREFIX)
    expected_b = len(frames)
    if in_img.shape[0] == 1 and expected_b > 1:
        in_img = _broadcast(in_img, expected_b)
    elif in_img.shape[0] != expected_b:
        raise ValueError(
            f"{LOG_PREFIX} image batch size ({in_img.shape[0]}) does not match stitch batch "
            f"size ({expected_b}). Make sure the sampler did not drop or add batch frames."
        )

    out = orig.clone()
    mask_out = full_mask.clone()

    for b, frame in enumerate(frames):
        cw, ch = frame["crop_size"]
        pw, ph = frame["padded_size"]
        x0, y0, x1, y1 = frame["box"]
        pad_left, pad_top, pad_right, pad_bottom = frame["pad"]
        method = frame.get("resize_method", "lanczos")

        cur = in_img[b : b + 1].to(device=out.device, dtype=out.dtype).permute(0, 3, 1, 2)
        _, _, in_h, in_w = cur.shape

        if (in_w, in_h) != (cw, ch):
            crop_ar = cw / ch
            in_ar = in_w / in_h
            if abs(in_ar - crop_ar) / crop_ar > _ASPECT_TOLERANCE:
                raise ValueError(
                    f"{LOG_PREFIX} image size {in_w}x{in_h} does not match crop size {cw}x{ch} "
                    f"(aspect ratio differs by more than 5%). Ensure the sampler kept the crop's "
                    "aspect ratio or wire the matching GDH Inpaint Crop."
                )
            logging.warning(
                "%s image size %dx%d differs from crop size %dx%d; resizing to match.",
                LOG_PREFIX, in_w, in_h, cw, ch,
            )
            cur = resize_nchw(cur, ch, cw, method=method)

        # Scale back to padded box size, then strip edge padding
        unscaled = resize_nchw(cur, ph, pw, method=method)
        unpadded = unscaled[
            :,
            :,
            pad_top : ph - pad_bottom,
            pad_left : pw - pad_right,
        ]
        # Convert to [box_h, box_w, C]
        patch = unpadded.squeeze(0).permute(1, 2, 0)

        box_h = y1 - y0
        box_w = x1 - x0
        if patch.shape[0] != box_h or patch.shape[1] != box_w:
            patch = (
                resize_nchw(patch.permute(2, 0, 1).unsqueeze(0), box_h, box_w, method=method)
                .squeeze(0)
                .permute(1, 2, 0)
            )

        m = mask_out[b, y0:y1, x0:x1].unsqueeze(-1).clamp(0.0, 1.0)
        orig_slice = out[b, y0:y1, x0:x1, :]
        blended_rgb = orig_slice[..., :3] * (1.0 - m) + patch[..., :3] * m
        out[b, y0:y1, x0:x1, :3] = blended_rgb.clamp(0.0, 1.0)
        # Preserve original alpha channel untouched when RGBA

    return out, mask_out
