"""Pure helpers for the GDH SDXL Loader (checkpoint + multi-LoRA stack).

Nothing in here touches ComfyUI runtime state: the node wrapper in
``nodes/loader_nodes.py`` reads ``folder_paths`` and passes plain values in, so
every branch below is unit-testable without a running server.

The one shared piece of state is ``GraphBuilder``'s class-level prefix counter
(used by ComfyUI to namespace expanded nodes); tests pass an explicit
``prefix`` so they never depend on it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from comfy_execution.graph_utils import GraphBuilder

MAX_LORAS = 5
"""Number of LoRA slots exposed by the loader."""

NONE_LORA = "None"
"""Combo sentinel meaning "no LoRA in this slot"."""

NOOP_CLIP_SKIP = -1
"""``clip_skip`` value that leaves the CLIP untouched (no CLIPSetLastLayer)."""

CLIP_SKIP_MIN = -24
"""Lowest ``clip_skip`` ComfyUI's CLIPSetLastLayer accepts."""

STRENGTH_MIN = -2.0
STRENGTH_MAX = 2.0
STRENGTH_STEP = 0.05

_ZERO_EPSILON = 1e-9


@dataclass(frozen=True)
class LoraEntry:
    """One active LoRA slot, ready to become a ``LoraLoader`` node."""

    slot: int
    name: str
    strength_model: float = 1.0
    strength_clip: float = 1.0


def lora_input_id(slot: int, field: str) -> str:
    """Build a slot widget id, e.g. ``lora_2_strength_model``."""
    return f"lora_{slot}_{field}"


def is_missing_value(value: Any) -> bool:
    """True for values ComfyUI passes instead of an unresolved/linked input.

    During prompt validation ``execution.get_input_data`` records a linked input
    as ``(None,)``; a plain ``None`` covers API prompts that send null.
    """
    if value is None:
        return True
    return isinstance(value, tuple) and len(value) == 1 and value[0] is None


def clamp_lora_count(lora_count: Any, *, default: int = MAX_LORAS) -> int:
    """Coerce a widget value into the supported ``0..MAX_LORAS`` range."""
    if is_missing_value(lora_count):
        return max(0, min(MAX_LORAS, default))
    try:
        count = int(lora_count)
    except (TypeError, ValueError):
        return max(0, min(MAX_LORAS, default))
    return max(0, min(MAX_LORAS, count))


def coerce_strength(value: Any, default: float = 1.0) -> float:
    """Best-effort float for a strength widget; missing values use ``default``."""
    if is_missing_value(value):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _is_zero_strength(entry: LoraEntry) -> bool:
    """A slot is a no-op only when *both* strengths are zero.

    Text-encoder-only (model 0.0, clip 0.8) and model-only LoRAs are valid
    setups, so a single zero strength must never drop the slot.
    """
    return (
        abs(float(entry.strength_model)) < _ZERO_EPSILON
        and abs(float(entry.strength_clip)) < _ZERO_EPSILON
    )


def _strength_error(slot: int, label: str, value: Any) -> str | None:
    """Validate one strength value; ``None`` for valid or unresolved inputs."""
    if is_missing_value(value):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return f"LoRA slot {slot} {label} must be a number."
    if not math.isfinite(numeric) or not (STRENGTH_MIN <= numeric <= STRENGTH_MAX):
        return (
            f"LoRA slot {slot} {label} ({numeric}) must be between "
            f"{STRENGTH_MIN} and {STRENGTH_MAX}."
        )
    return None


def extract_active_loras(
    values: Mapping[str, Any],
    lora_count: Any = MAX_LORAS,
) -> list[LoraEntry]:
    """Return the active LoRA slots in slot order.

    Skips slots that are past ``lora_count``, toggled off, left at ``"None"``,
    or whose model and clip strengths are both zero.
    """
    if not isinstance(values, Mapping):
        return []

    entries: list[LoraEntry] = []
    for slot in range(1, clamp_lora_count(lora_count) + 1):
        if not bool(values.get(lora_input_id(slot, "enabled"), True)):
            continue

        name = values.get(lora_input_id(slot, "name"), NONE_LORA)
        if not isinstance(name, str) or not name or name == NONE_LORA:
            continue

        entry = LoraEntry(
            slot=slot,
            name=name,
            strength_model=coerce_strength(values.get(lora_input_id(slot, "strength_model"), 1.0)),
            strength_clip=coerce_strength(values.get(lora_input_id(slot, "strength_clip"), 1.0)),
        )
        if _is_zero_strength(entry):
            continue
        entries.append(entry)

    return entries


def validate_lora_slots(
    values: Mapping[str, Any],
    lora_count: Any,
    lora_names: Sequence[str],
) -> bool | str:
    """Validate the LoRA widgets before a render starts.

    Checks the visible-slot count, the active slot files, and the strength
    ranges (declaring these inputs in ``validate_inputs`` bypasses ComfyUI's
    built-in min/max and combo checks, so they must be enforced here).
    Inactive or ``"None"`` slots are never validated, and unresolved (linked)
    values are skipped rather than treated as errors.
    """
    if not isinstance(values, Mapping):
        return True

    count = clamp_lora_count(lora_count, default=1)
    if not is_missing_value(lora_count):
        try:
            raw_count = int(lora_count)
        except (TypeError, ValueError):
            return f"LoRA count must be a whole number between 0 and {MAX_LORAS}."
        if not 0 <= raw_count <= MAX_LORAS:
            return f"LoRA count must be between 0 and {MAX_LORAS} (got {raw_count})."

    available_loras = set(lora_names or ())
    for slot in range(1, count + 1):
        if not bool(values.get(lora_input_id(slot, "enabled"), True)):
            continue

        name = values.get(lora_input_id(slot, "name"), NONE_LORA)
        if is_missing_value(name):
            continue
        if not isinstance(name, str):
            return f"LoRA slot {slot} must name a LoRA file or '{NONE_LORA}'."
        if not name or name == NONE_LORA:
            continue

        raw_model = values.get(lora_input_id(slot, "strength_model"), 1.0)
        raw_clip = values.get(lora_input_id(slot, "strength_clip"), 1.0)
        for label, raw in (("model strength", raw_model), ("CLIP strength", raw_clip)):
            problem = _strength_error(slot, label, raw)
            if problem is not None:
                return problem

        # A slot with both strengths at 0.0 never loads, so a stale filename in
        # it must not block the render.
        if (
            not is_missing_value(raw_model)
            and not is_missing_value(raw_clip)
            and abs(coerce_strength(raw_model)) < _ZERO_EPSILON
            and abs(coerce_strength(raw_clip)) < _ZERO_EPSILON
        ):
            continue

        if name not in available_loras:
            return (
                f"LoRA '{name}' (slot {slot}) was not found in models/loras. "
                "Refresh node definitions (R) or clear that slot."
            )

    return True


def build_sdxl_loader_graph(
    ckpt_name: str,
    loras: Iterable[LoraEntry] = (),
    clip_skip: int = NOOP_CLIP_SKIP,
    vae: Any = None,
    *,
    prefix: str | None = None,
) -> tuple[dict[str, Any], tuple[Any, Any, Any]]:
    """Expand the loader into a checkpoint -> optional clip-skip -> LoRA chain.

    Node ids are deterministic (``ckpt``, ``clip_skip``, ``lora_<slot>``) so
    ComfyUI's subcache can reuse the checkpoint and every unchanged LoRA when a
    downstream slider changes.

    Returns ``(graph, (model, clip, vae))`` where ``model``/``clip`` are
    subgraph links and ``vae`` is either the checkpoint's baked-in VAE link or
    the caller-supplied external VAE object (passed through untouched).
    """
    graph = GraphBuilder(prefix=prefix)
    ckpt = graph.node("CheckpointLoaderSimple", id="ckpt", ckpt_name=ckpt_name)
    model, clip = ckpt.out(0), ckpt.out(1)

    if clip_skip is not None and int(clip_skip) < NOOP_CLIP_SKIP:
        clip = graph.node(
            "CLIPSetLastLayer",
            id="clip_skip",
            clip=clip,
            stop_at_clip_layer=int(clip_skip),
        ).out(0)

    for entry in sorted(loras, key=lambda item: item.slot):
        lora = graph.node(
            "LoraLoader",
            id=f"lora_{entry.slot}",
            model=model,
            clip=clip,
            lora_name=entry.name,
            strength_model=float(entry.strength_model),
            strength_clip=float(entry.strength_clip),
        )
        model, clip = lora.out(0), lora.out(1)

    vae_out = ckpt.out(2) if vae is None else vae
    return graph.finalize(), (model, clip, vae_out)
