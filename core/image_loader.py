"""Image loading for GDH Nodes: open safely, rotate upright, split mask, optional SDXL resize.

Pillow + PyTorch only. No ComfyUI imports: ``nodes/loader_nodes.py`` resolves
the file name with ``folder_paths`` and passes a plain path and the allowed
folders in. See ``docs/image-loader.md``.

Pipeline::

    open (path must be inside an allowed folder) -> first frame -> EXIF rotate
         -> straight RGB + alpha -> mask = 1 - alpha -> optional resize
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import posixpath
import re
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps

_LOG_PREFIX = "GDH Image Loader:"

RESIZE_OFF = "Off"
RESIZE_SDXL = "SDXL (~1 MP)"
RESIZE_MODES = (RESIZE_OFF, RESIZE_SDXL)
DEFAULT_RESIZE = RESIZE_OFF

MULTIPLES = ("8", "16", "32", "64")
DEFAULT_MULTIPLE = "64"

SDXL_PIXELS = 1024 * 1024

# Modes whose alpha (or lack of it) Pillow converts to RGBA correctly.
_RGBA_SAFE_MODES = {"RGBA", "LA", "PA", "RGBa", "La", "P", "RGB", "L", "1"}
_INT_MODES = {"I", "I;16", "I;16L", "I;16B", "I;16N"}
_ANNOTATION = re.compile(r" \[(?:input|output|temp)\]$")


@dataclass(frozen=True)
class LoadedImage:
    """Everything the node returns for one photo."""

    image: torch.Tensor  # [1, H, W, 3] float32, resized when requested
    mask: torch.Tensor  # [1, H, W] float32, 1 - alpha, same size as image
    width: int
    height: int
    original_image: torch.Tensor  # [1, H0, W0, 3]; the same object as image when not resized


def display_stem(name: str) -> str:
    """File name without folder, ``[input]`` style annotation or extension."""
    name = _ANNOTATION.sub("", name.replace("\\", "/"))
    return os.path.splitext(posixpath.basename(name))[0]


def ensure_inside(path: str, allowed_dirs: Sequence[str]) -> str:
    """Return the real path of ``path``, or raise if it is outside every allowed folder."""
    real = os.path.realpath(path)
    for directory in allowed_dirs:
        base = os.path.realpath(directory)
        try:
            if os.path.commonpath([real, base]) == base:
                return real
        except ValueError:  # different drives on Windows
            continue
    raise ValueError(
        "Image path is outside ComfyUI's input, temp and output folders. "
        "Pick an image from the list or upload one."
    )


def file_fingerprint(path: str) -> str:
    """SHA-256 of the file contents, used as the cache key."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sdxl_target_size(width: int, height: int, multiple_of: int = 64) -> tuple[int, int]:
    """Scale to about 1 megapixel, then round each side to ``multiple_of`` (never below it)."""
    if width < 1 or height < 1:
        raise ValueError(f"Image has no size ({width}x{height}).")
    scale = math.sqrt(SDXL_PIXELS / (width * height))

    def snap(side: int) -> int:
        return max(multiple_of, int(math.floor(side * scale / multiple_of + 0.5)) * multiple_of)

    return snap(width), snap(height)


def read_upright(path: str) -> tuple[Image.Image, Image.Image]:
    """Open frame 0, rotate it upright, and return straight RGB plus an alpha channel.

    The alpha is ``L`` mode, 255 = opaque. A file without transparency returns an
    all-255 alpha. The EXIF rotation happens before the split so both stay aligned.
    """
    try:
        with Image.open(path) as opened:
            opened.seek(0)  # animated GIF/WebP and phone multi-picture JPEG: first frame only
            opened.load()
            img = ImageOps.exif_transpose(opened)
            if img is opened:
                img = opened.copy()
    except Exception as exc:  # Pillow raises many types for bad files
        raise ValueError(
            f"Could not read image '{os.path.basename(path)}': {exc}. Pick another file."
        ) from exc

    if img.mode in _INT_MODES:
        values = np.asarray(img, dtype=np.float32)
        sixteen = img.mode.startswith("I;16") or float(values.max(initial=0.0)) > 255.0
        top = 65535.0 if sixteen else 255.0
        gray = np.clip(values / top, 0.0, 1.0)
        img = Image.fromarray((gray * 255.0 + 0.5).astype(np.uint8), mode="L")
    elif img.mode not in _RGBA_SAFE_MODES:  # CMYK, YCbCr, LAB, HSV, F ...
        img = img.convert("RGB")

    rgba = img.convert("RGBA")
    return rgba.convert("RGB"), rgba.getchannel("A")


def _resize(rgb: Image.Image, alpha: Image.Image, size: tuple[int, int]):
    """Lanczos for colour, antialiased bilinear for the mask so soft edges stay soft."""
    return (
        rgb.resize(size, Image.Resampling.LANCZOS),
        alpha.resize(size, Image.Resampling.BILINEAR),
    )


def _to_image_tensor(rgb: Image.Image) -> torch.Tensor:
    array = np.asarray(rgb, dtype=np.uint8).astype(np.float32)
    array /= 255.0
    return torch.from_numpy(array).unsqueeze(0).contiguous()


def _to_mask_tensor(alpha: Image.Image) -> torch.Tensor:
    array = np.asarray(alpha, dtype=np.uint8).astype(np.float32)
    array /= -255.0
    array += 1.0
    return torch.from_numpy(np.clip(array, 0.0, 1.0, out=array)).unsqueeze(0).contiguous()


def load_image_file(
    path: str,
    resize: str = DEFAULT_RESIZE,
    multiple_of: int | str = DEFAULT_MULTIPLE,
    allowed_dirs: Optional[Sequence[str]] = None,
) -> LoadedImage:
    """Load one photo. ``allowed_dirs`` (when given) must contain the file."""
    if resize not in RESIZE_MODES:
        raise ValueError(f"resize must be one of {list(RESIZE_MODES)}, got {resize!r}.")
    multiple = int(multiple_of)
    if str(multiple) not in MULTIPLES:
        raise ValueError(f"multiple_of must be one of {list(MULTIPLES)}, got {multiple_of!r}.")

    real = ensure_inside(path, allowed_dirs) if allowed_dirs is not None else path
    rgb, alpha = read_upright(real)
    width, height = rgb.size

    if alpha.getextrema()[0] == 255:
        logging.info("%s no transparent or painted area in the file; mask is empty.", _LOG_PREFIX)

    original = _to_image_tensor(rgb)

    if resize == RESIZE_SDXL:
        target = sdxl_target_size(width, height, multiple)
        if target != (width, height):
            small_rgb, small_alpha = _resize(rgb, alpha, target)
            return LoadedImage(
                image=_to_image_tensor(small_rgb),
                mask=_to_mask_tensor(small_alpha),
                width=target[0],
                height=target[1],
                original_image=original,
            )

    return LoadedImage(
        image=original,
        mask=_to_mask_tensor(alpha),
        width=width,
        height=height,
        original_image=original,
    )
