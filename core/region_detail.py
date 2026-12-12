"""Masked detail pass: redraw selected subject parts one crop at a time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from .inpaint_crop import crop_for_inpaint
from .inpaint_stitch import stitch_inpaint
from .mask_prep import ASPECT_TOLERANCE, FEATHER_OUTWARD, feather_op, grow_shrink_op, normalize_mask

PARTS = ("clothes", "hair", "face", "eyes", "mouth")
"""Input order on the node. New parts are appended so saved widget values keep their place."""

RUN_ORDER = ("clothes", "hair", "face", "mouth", "eyes")
"""Large parts first, so mouth and eyes get the last word."""

_SEED_STRIDE = 8

DEFAULT_ON = {"clothes": False, "hair": True, "face": True, "eyes": True, "mouth": True}
DEFAULT_STRENGTH = {"clothes": 0.4, "hair": 0.35, "face": 0.35, "eyes": 0.3, "mouth": 0.35}
STRENGTH_MIN = 0.05
STRENGTH_MAX = 1.0

_PRESENT = 0.05
_CONTEXT = 50
_MIN_CROP = 256
_TINTS = {
    "clothes": (0.2, 0.6, 1.0),
    "hair": (1.0, 0.7, 0.1),
    "face": (1.0, 0.2, 0.5),
    "eyes": (0.2, 1.0, 0.5),
    "mouth": (1.0, 1.0, 0.2),
}


@dataclass(frozen=True)
class Job:
    """One part of one image that will be redrawn."""

    frame: int
    part: str


def _frame_mask(mask: torch.Tensor, frame: int) -> torch.Tensor:
    return mask[frame if mask.shape[0] > 1 else 0 :][:1]


def job_seed_offset(job: Job) -> int:
    """Fixed per image and part, so switching one part off leaves the others' results alone."""
    return job.frame * _SEED_STRIDE + PARTS.index(job.part)


def plan_jobs(
    batch: int,
    on: dict[str, bool],
    masks: dict[str, torch.Tensor | None],
    size: tuple[int, int] | None = None,
) -> tuple[list[Job], dict[str, torch.Tensor], list[str]]:
    """Decide what runs. Returns ``(jobs, normalized_masks, report_lines)``."""
    ready: dict[str, torch.Tensor] = {}
    notes: list[str] = []
    for part in RUN_ORDER:
        if not on.get(part):
            notes.append(f"{part}: off")
            continue
        mask = masks.get(part)
        if mask is None:
            notes.append(f"{part}: skipped, no mask connected")
            continue
        mask = normalize_mask(mask, f"{part}_mask", "GDH Region Detail:")
        if mask.shape[0] not in (1, batch):
            raise ValueError(
                f"{part}_mask: has {mask.shape[0]} frames but image has {batch}. "
                "Wire the mask made from this image."
            )
        if size is not None and float(mask.max()) > _PRESENT:
            image_aspect = size[1] / size[0]
            if abs(mask.shape[2] / mask.shape[1] - image_aspect) / image_aspect > ASPECT_TOLERANCE:
                raise ValueError(
                    f"{part}_mask: its shape {mask.shape[2]}x{mask.shape[1]} does not match the "
                    f"image {size[1]}x{size[0]}. Wire the mask made from this image."
                )
        ready[part] = mask

    jobs: list[Job] = []
    for frame in range(batch):
        label = f" (image {frame + 1})" if batch > 1 else ""
        for part in RUN_ORDER:
            if part not in ready:
                continue
            if float(_frame_mask(ready[part], frame).max()) <= _PRESENT:
                notes.append(f"{part}{label}: skipped, mask is empty")
                continue
            jobs.append(Job(frame, part))
    return jobs, ready, notes


def detail_parts(
    image: torch.Tensor,
    jobs: list[Job],
    masks: dict[str, torch.Tensor],
    notes: list[str],
    *,
    grow: int,
    feather: int,
    redraw: Callable[[torch.Tensor, torch.Tensor, Job, int], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Run every job. ``redraw(crop_rgb, crop_mask, job, index)`` returns the new crop.

    Returns ``(image, preview, report)``. The input tensor is never modified and pixels
    outside the grown, feathered masks keep their values.
    """
    out = image.clone()
    preview = image[..., :3].clone()
    touched: list[tuple[Job, torch.Tensor]] = []
    for index, job in enumerate(jobs):
        frame = out[job.frame : job.frame + 1]
        mask = _frame_mask(masks[job.part], job.frame).to(out.device)
        if mask.shape[1:] != frame.shape[1:3]:
            mask = torch.nn.functional.interpolate(
                mask.unsqueeze(1), size=frame.shape[1:3], mode="bilinear", align_corners=False
            ).squeeze(1)
        mask = feather_op(grow_shrink_op(mask, grow), feather, FEATHER_OUTWARD)
        crop, crop_mask, stitch, _ = crop_for_inpaint(
            frame[..., :3], mask, context=_CONTEXT, min_crop_size=_MIN_CROP
        )
        new_crop = redraw(crop, crop_mask, job, index)
        stitched, full_mask = stitch_inpaint(new_crop, stitch)
        out[job.frame : job.frame + 1, ..., :3] = stitched.to(out.device, out.dtype)
        touched.append((job, full_mask.to(preview.device, preview.dtype)))
        height, width = crop.shape[1:3]
        label = f" (image {job.frame + 1})" if image.shape[0] > 1 else ""
        notes.append(f"{job.part}{label}: redrawn at {width}x{height}")

    preview = out[..., :3].clone()
    for job, full_mask in touched:
        alpha = full_mask[0].unsqueeze(-1) * 0.45
        tint = torch.tensor(_TINTS[job.part], device=preview.device, dtype=preview.dtype)
        preview[job.frame] = preview[job.frame] * (1.0 - alpha) + tint * alpha
    return out, preview, "\n".join(notes)
