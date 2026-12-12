"""Subject segmentation core: turn a human-parsing model's output into named masks.

Pure PyTorch apart from :func:`load_parser`, which lazily imports ``transformers``
(already bundled with ComfyUI). Everything model-specific goes through a ``forward``
callable so the mask logic can be tested with fake model outputs.

The Segmenter only *finds regions*. Growing, feathering and cleanup belong to Mask Prep.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import os
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Mapping

import torch
import torch.nn.functional as F

LOG_PREFIX = "GDH Subject Segmenter:"

MODEL_FOLDER_NAME = "gdh_segmentation"
NO_MODEL_LABEL = "(no model installed - see docs/subject-segmenter.md)"

# Mask names in output order. ``person`` and ``background`` are soft; the rest are
# probability sums passed through a narrow soft threshold ("hard-ish").
ROLES = ("person", "background", "clothes", "face", "hair", "skin", "eyes")
PART_ROLES = ("clothes", "face", "hair", "skin", "eyes")
# Appended after ``preview`` on the node, so it stays out of ROLES (saved workflows).
MOUTH_ROLE = "mouth"

THRESHOLD_DEFAULT = 0.5
LONG_EDGE_DEFAULT = 768
LONG_EDGE_MIN = 256
LONG_EDGE_MAX = 2048
OPACITY_DEFAULT = 0.45
_RAMP = 0.1  # half-width of the soft threshold around ``threshold``

_BACKGROUND = {"background", "bg", "backgroud"}
_CLOTHES = {
    "top", "dress", "skirt", "pants", "belt", "scarf", "upper_clothes", "upperclothes",
    "clothes", "cloth", "clothing", "coat", "jacket", "shirt", "trousers", "shorts",
    "outer", "upper_cloth", "lower_cloth",
}
_FACE = {
    "face", "nose", "mouth", "lips", "u_lip", "l_lip", "upper_lip", "lower_lip",
    "l_brow", "r_brow", "left_eyebrow", "right_eyebrow", "l_ear", "r_ear", "ear",
    "left_ear", "right_ear",
}
_EYES = {"l_eye", "r_eye", "left_eye", "right_eye", "eye", "eyes"}
_MOUTH = {"mouth", "lips", "u_lip", "l_lip", "upper_lip", "lower_lip"}
_HAIR = {"hair"}
_BODY_SKIN = {
    "neck", "arms", "arm", "left_arm", "right_arm", "hands", "hand", "left_hand",
    "right_hand", "legs", "leg", "left_leg", "right_leg", "torso",
}
# Face-only parsers (CelebAMask-HQ) call facial skin just "skin".
_BODY_MARKERS = {"arms", "arm", "left_arm", "right_arm", "hands", "hand", "legs", "leg",
                 "left_leg", "right_leg", "torso"}

# Painting order for the preview (later paints on top) and its colors (RGB 0..1).
PREVIEW_ORDER = ("background", "person", "clothes", "skin", "face", "hair", "eyes")
PREVIEW_COLORS = {
    "background": (0.20, 0.45, 1.00),
    "person": (1.00, 0.75, 0.10),
    "clothes": (1.00, 0.25, 0.25),
    "skin": (1.00, 0.60, 0.40),
    "face": (0.20, 0.90, 0.40),
    "hair": (0.70, 0.30, 1.00),
    "eyes": (0.10, 0.95, 0.95),
    "mouth": (1.00, 1.00, 0.20),
}

# Room for the parser's activations on top of its weights.
_PARSER_HEADROOM = 2 * 1024**3
_ROLE_CACHE_MAX = 2
_ROLE_CACHE_MAX_BYTES = 512 * 1024 * 1024
_role_cache: "OrderedDict[tuple, tuple[dict[str, torch.Tensor], list[str]]]" = OrderedDict()
_model_cache: dict[str, tuple] = {}


# --------------------------------------------------------------------------- labels


def normalize_label(name: str) -> str:
    """Lowercase a class name and unify separators (``Upper-clothes`` -> ``upper_clothes``)."""
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def classify_labels(id2label: Mapping[int, str]) -> dict[str, list[int]]:
    """Map each role to the class ids of a parsing model, by label name.

    ``person`` is not listed; it is ``1 - P(background)``. A role with no matching label
    maps to an empty list (the node returns an empty mask and logs a warning).
    """
    names = {int(i): normalize_label(n) for i, n in id2label.items()}
    has_body = any(n in _BODY_MARKERS for n in names.values())
    roles: dict[str, list[int]] = {role: [] for role in (*ROLES, MOUTH_ROLE)}
    for idx, name in names.items():
        if name in _BACKGROUND:
            roles["background"].append(idx)
        if name in _CLOTHES:
            roles["clothes"].append(idx)
        if name in _MOUTH:
            roles[MOUTH_ROLE].append(idx)
        if name in _HAIR:
            roles["hair"].append(idx)
        if name in _EYES:
            roles["eyes"].append(idx)
        face_like = name in _FACE or name in _EYES or (name == "skin" and not has_body)
        if face_like:
            roles["face"].append(idx)
        if face_like or name == "skin" or name in _BODY_SKIN:
            roles["skin"].append(idx)
    return roles


# --------------------------------------------------------------------------- masks


def soft_threshold(prob: torch.Tensor, threshold: float, ramp: float = _RAMP) -> torch.Tensor:
    """Smoothstep from 0 to 1 across ``threshold +/- ramp``: near-binary with a thin soft edge."""
    low = threshold - ramp
    t = ((prob - low) / (2.0 * ramp)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def predict_role_probs(
    image: torch.Tensor,
    forward: Callable[[torch.Tensor], torch.Tensor],
    id2label: Mapping[int, str],
    long_edge: int = LONG_EDGE_DEFAULT,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Run ``forward`` per frame and return soft role probabilities ``[B, H, W]`` on CPU.

    ``forward`` takes a normalized ``[1, 3, h, w]`` tensor and returns logits ``[1, C, h', w']``.
    Probabilities are summed per role at logit resolution and only then upsampled, so memory
    stays small on large photos.
    """
    if image.ndim != 4 or image.shape[-1] < 3:
        raise ValueError(
            f"image must be [B, H, W, 3 or 4], got {tuple(image.shape)}. Wire an IMAGE output."
        )
    roles = classify_labels(id2label)
    bg_ids = roles["background"]
    if not bg_ids:
        raise ValueError(
            "This parsing model has no 'background' class, so person and background masks "
            "cannot be made. Pick a human-parsing model such as segformer_b2_clothes."
        )
    batch, height, width, _ = image.shape
    scale = long_edge / float(max(height, width))
    new_h = max(32, int(round(height * scale / 32.0)) * 32)
    new_w = max(32, int(round(width * scale / 32.0)) * 32)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    out: dict[str, list[torch.Tensor]] = {r: [] for r in ("person", *PART_ROLES, MOUTH_ROLE)}
    for b in range(batch):
        rgb = image[b : b + 1, :, :, :3].detach().float().permute(0, 3, 1, 2)
        if image.shape[-1] == 4:  # composite RGBA over mid grey so transparent areas are neutral
            alpha = image[b : b + 1, :, :, 3:4].detach().float().permute(0, 3, 1, 2)
            rgb = rgb * alpha + 0.5 * (1.0 - alpha)
        rgb = F.interpolate(rgb, size=(new_h, new_w), mode="bilinear", align_corners=False,
                            antialias=True)
        x = ((rgb - mean) / std).to(device=device, dtype=dtype) if device is not None else (
            (rgb - mean) / std
        )
        with torch.no_grad():
            logits = forward(x)
        probs = torch.softmax(logits.float(), dim=1)  # [1, C, h', w']
        maps = {"person": 1.0 - probs[:, bg_ids].sum(dim=1, keepdim=True)}
        for role in (*PART_ROLES, MOUTH_ROLE):
            ids = roles[role]
            maps[role] = (
                probs[:, ids].sum(dim=1, keepdim=True) if ids else torch.zeros_like(maps["person"])
            )
        for role, m in maps.items():
            m = F.interpolate(m, size=(height, width), mode="bilinear", align_corners=False)
            out[role].append(m[:, 0].clamp(0.0, 1.0).half().cpu())  # half the RAM when cached
    return {role: torch.cat(frames, dim=0) for role, frames in out.items()}


def missing_roles(id2label: Mapping[int, str]) -> list[str]:
    """Part roles this model has no class for (their outputs will be empty)."""
    roles = classify_labels(id2label)
    return [r for r in (*PART_ROLES, MOUTH_ROLE) if not roles[r]]


def build_masks(
    role_probs: Mapping[str, torch.Tensor],
    include: Mapping[str, bool],
    threshold: float = THRESHOLD_DEFAULT,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Return ``(outputs, raw)``.

    ``raw`` holds every mask regardless of ticks (used by the preview). ``outputs`` holds the
    ticked masks, with unticked ones as all-zero masks of the same shape, plus ``face_hair``
    and ``selected``. New tensors are always created; inputs are never mutated.
    """
    person = role_probs["person"].float().clamp(0.0, 1.0)
    raw: dict[str, torch.Tensor] = {
        "person": person,
        "background": 1.0 - person,
    }
    for role in PART_ROLES:
        raw[role] = soft_threshold(role_probs[role].float().clamp(0.0, 1.0), threshold)

    zeros = torch.zeros_like(person)
    mouth = role_probs.get(MOUTH_ROLE, zeros).float().clamp(0.0, 1.0)
    raw[MOUTH_ROLE] = soft_threshold(mouth, threshold) if MOUTH_ROLE in role_probs else mouth
    outputs = {role: (raw[role].clone() if include.get(role, False) else zeros.clone())
               for role in ROLES}
    outputs["face_hair"] = torch.maximum(outputs["face"], outputs["hair"])
    selected = zeros.clone()
    for role in ROLES:
        if include.get(role, False):
            selected = torch.maximum(selected, raw[role])
    outputs[MOUTH_ROLE] = raw[MOUTH_ROLE].clone() if include.get(MOUTH_ROLE) else zeros.clone()
    outputs["selected"] = torch.maximum(selected, outputs[MOUTH_ROLE])
    return outputs, raw


def render_preview(
    image: torch.Tensor,
    raw: Mapping[str, torch.Tensor],
    include: Mapping[str, bool],
    opacity: float = OPACITY_DEFAULT,
) -> torch.Tensor:
    """Color-coded overlay ``[B, H, W, 3]``: ticked masks in color, unticked masks greyed out."""
    rgb = image[..., :3].detach().float().clone()
    if image.shape[-1] == 4:
        alpha = image[..., 3:4].detach().float()
        rgb = rgb * alpha + 0.2 * (1.0 - alpha)
    gray = (0.299 * rgb[..., 0:1] + 0.587 * rgb[..., 1:2] + 0.114 * rgb[..., 2:3]).expand_as(rgb)

    grey_amount = torch.zeros_like(raw["person"])
    for role in ROLES:
        if not include.get(role, False):
            grey_amount = torch.maximum(grey_amount, raw[role])
    grey_amount = (grey_amount * 0.85).unsqueeze(-1)
    out = rgb * (1.0 - grey_amount) + gray * grey_amount

    for role in PREVIEW_ORDER:
        if not include.get(role, False):
            continue
        color = torch.tensor(PREVIEW_COLORS[role], dtype=out.dtype, device=out.device)
        weight = (raw[role] * opacity).unsqueeze(-1)
        out = out * (1.0 - weight) + color * weight
    if include.get(MOUTH_ROLE) and MOUTH_ROLE in raw:
        color = torch.tensor(PREVIEW_COLORS[MOUTH_ROLE], dtype=out.dtype, device=out.device)
        weight = (raw[MOUTH_ROLE] * opacity).unsqueeze(-1)
        out = out * (1.0 - weight) + color * weight
    return out.clamp(0.0, 1.0)


# --------------------------------------------------------------------------- caching


def image_digest(image: torch.Tensor) -> str:
    """Content hash of an IMAGE batch (cache key; ComfyUI hands us the same tensor every run)."""
    data = image.detach().cpu().contiguous().numpy()
    digest = hashlib.blake2b(f"{data.shape}{data.dtype}".encode(), digest_size=16)
    digest.update(data)
    return digest.hexdigest()


def _bytes_of(roles: Mapping[str, torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in roles.values())


def cache_get(key: tuple) -> tuple[dict[str, torch.Tensor], list[str]] | None:
    hit = _role_cache.get(key)
    if hit is not None:
        _role_cache.move_to_end(key)
    return hit


def cache_put(key: tuple, roles: dict[str, torch.Tensor], gaps: list[str]) -> None:
    if _bytes_of(roles) > _ROLE_CACHE_MAX_BYTES:
        return
    _role_cache[key] = (roles, gaps)
    _role_cache.move_to_end(key)
    while len(_role_cache) > _ROLE_CACHE_MAX:
        _role_cache.popitem(last=False)


def clear_caches() -> None:
    _role_cache.clear()
    _model_cache.clear()


# --------------------------------------------------------------------------- models


def model_folders() -> list[Path]:
    """Folders searched for parsing models (``models/gdh_segmentation`` plus extra paths)."""
    import folder_paths

    default = os.path.join(folder_paths.models_dir, MODEL_FOLDER_NAME)
    try:
        folder_paths.add_model_folder_path(MODEL_FOLDER_NAME, default)
        paths = folder_paths.get_folder_paths(MODEL_FOLDER_NAME)
    except Exception:  # older ComfyUI: fall back to the default folder
        paths = [default]
    try:
        os.makedirs(default, exist_ok=True)
    except OSError:
        pass
    return [Path(p) for p in paths]


def list_parser_models() -> list[str]:
    """Names of installed model folders (each holds ``config.json`` + weights)."""
    names: set[str] = set()
    try:
        for root in model_folders():
            if root.is_dir():
                names.update(p.name for p in root.iterdir() if (p / "config.json").is_file())
    except Exception as exc:  # never break node registration over a folder problem
        logging.warning("%s could not list models: %s", LOG_PREFIX, exc)
    return sorted(names)


def resolve_model_path(name: str) -> Path:
    """Folder of the named model, or a ``ValueError`` that says exactly how to install one."""
    roots = model_folders()
    for root in roots:
        candidate = root / name
        if (candidate / "config.json").is_file():
            return candidate
    where = roots[0] if roots else MODEL_FOLDER_NAME
    raise ValueError(
        f"Parsing model '{name}' was not found. Download a SegFormer human-parsing model "
        f"(for example 'mattmdjaga/segformer_b2_clothes' from huggingface.co) so its folder, "
        f"containing config.json and the .safetensors file, is at {where}{os.sep}<model name>, "
        f"then restart ComfyUI and pick it in 'parsing_model'."
    )


def _torch_device() -> torch.device:
    try:
        import comfy.model_management as mm

        return mm.get_torch_device()
    except Exception:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_room(model, device: torch.device) -> None:
    """Ask ComfyUI to move its own models aside before the parser takes GPU memory."""
    try:
        import comfy.model_management as mm

        mm.free_memory(mm.module_size(model) + _PARSER_HEADROOM, device)
    except Exception:
        logging.debug("[GDH Subject Segmenter] could not ask ComfyUI to free memory", exc_info=True)


def load_parser(name: str, keep_loaded: bool):
    """Load a SegFormer parser. Returns ``(model, id2label, device, dtype)``."""
    device = _torch_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    cached = _model_cache.get(name)
    if cached is not None:
        model, id2label = cached
    else:
        path = resolve_model_path(name)
        try:
            from transformers import SegformerForSemanticSegmentation
        except ImportError as exc:
            raise RuntimeError(
                "The 'transformers' package is missing from ComfyUI's Python environment, "
                "which this node needs. Ask before installing anything; see "
                "docs/subject-segmenter.md."
            ) from exc
        try:
            model = SegformerForSemanticSegmentation.from_pretrained(
                str(path), local_files_only=True
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load parsing model '{name}' as a SegFormer model: {exc}. "
                f"Pick another model folder in 'parsing_model'."
            ) from exc
        id2label = {int(k): v for k, v in model.config.id2label.items()}
        model.eval()
        if keep_loaded:
            unload_parsers(keep=name)
            _model_cache[name] = (model, id2label)
    if device.type != "cpu":
        _make_room(model, device)
    model.to(device=device, dtype=dtype)
    return model, id2label, device, dtype


def unload_parsers(keep: str | None = None) -> None:
    """Drop every cached parser except ``keep`` and move it off the GPU."""
    for name in [n for n in _model_cache if n != keep]:
        model, _ = _model_cache.pop(name)
        release_parser(name, model, keep_loaded=False)


def release_parser(name: str, model, keep_loaded: bool) -> None:
    """Move the model off the GPU unless the creator asked to keep it loaded."""
    if keep_loaded:
        return
    _model_cache.pop(name, None)
    try:
        model.to("cpu")
    finally:
        del model
        gc.collect()
        try:
            import comfy.model_management as mm

            mm.soft_empty_cache()
        except Exception:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def segment(
    image: torch.Tensor,
    model_name: str,
    long_edge: int,
    keep_loaded: bool,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Soft role probabilities for ``image`` (cached) plus part roles the model cannot fill."""
    if not keep_loaded:
        unload_parsers()
    key = (image_digest(image), model_name, int(long_edge))
    cached = cache_get(key)
    if cached is not None:
        return cached[0], cached[1]
    model, id2label, device, dtype = load_parser(model_name, keep_loaded)
    try:
        roles = predict_role_probs(
            image, lambda x: model(pixel_values=x).logits, id2label, long_edge, device, dtype
        )
    finally:
        release_parser(model_name, model, keep_loaded)
    gaps = missing_roles(id2label)
    cache_put(key, roles, gaps)
    return roles, gaps
