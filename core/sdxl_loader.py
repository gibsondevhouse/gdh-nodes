"""Pure helpers for the GDH SDXL Loader (checkpoint + multi-LoRA stack).

Nothing in here touches ComfyUI runtime state: the node wrapper in
``nodes/loader_nodes.py`` reads ``folder_paths`` and passes plain values in, so
every branch below is unit-testable without a running server.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from comfy_execution.graph_utils import GraphBuilder

MAX_LORAS = 5
"""Number of LoRA slots exposed by the loader."""

NONE_LORA = "None"
"""Combo sentinel meaning "no LoRA in this slot"."""

NOOP_CLIP_SKIP = -1
"""``clip_skip`` value that leaves the CLIP untouched (no CLIPSetLastLayer)."""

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


def clamp_lora_count(lora_count: Any) -> int:
    """Coerce a widget value into the supported ``0..MAX_LORAS`` range."""
    try:
        count = int(lora_count)
    except (TypeError, ValueError):
        return MAX_LORAS
    return max(0, min(MAX_LORAS, count))


def _is_zero_strength(entry: LoraEntry) -> bool:
    """A slot is a no-op only when *both* strengths are zero.

    Text-encoder-only (model 0.0, clip 0.8) and model-only LoRAs are valid
    setups, so a single zero strength must never drop the slot.
    """
    return (
        abs(float(entry.strength_model)) < _ZERO_EPSILON
        and abs(float(entry.strength_clip)) < _ZERO_EPSILON
    )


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
            strength_model=float(values.get(lora_input_id(slot, "strength_model"), 1.0)),
            strength_clip=float(values.get(lora_input_id(slot, "strength_clip"), 1.0)),
        )
        if _is_zero_strength(entry):
            continue
        entries.append(entry)

    return entries


def validate_loader_inputs(
    ckpt_name: str | None,
    loras: Iterable[LoraEntry],
    checkpoint_names: Sequence[str],
    lora_names: Sequence[str],
) -> bool | str:
    """Check the checkpoint and every *active* LoRA exists on disk.

    Returns ``True`` when valid, otherwise a human-readable error message.
    Inactive slots are intentionally never validated.
    """
    if not ckpt_name:
        return "No checkpoint selected; pick one from models/checkpoints."

    if ckpt_name not in set(checkpoint_names or ()):
        return (
            f"Checkpoint '{ckpt_name}' was not found in models/checkpoints. "
            "Refresh the node (R) or re-select the checkpoint."
        )

    available_loras = set(lora_names or ())
    for entry in loras:
        if entry.name not in available_loras:
            return (
                f"LoRA '{entry.name}' (slot {entry.slot}) was not found in "
                "models/loras. Refresh the node (R) or clear that slot."
            )

    return True


def build_sdxl_loader_graph(
    ckpt_name: str,
    loras: Iterable[LoraEntry] = (),
    clip_skip: int = NOOP_CLIP_SKIP,
    vae: Any = None,
) -> tuple[dict[str, Any], tuple[Any, Any, Any]]:
    """Expand the loader into a checkpoint -> optional clip-skip -> LoRA chain.

    Node ids are deterministic (``ckpt``, ``clip_skip``, ``lora_<slot>``) so
    ComfyUI's subcache can reuse the checkpoint and every unchanged LoRA when a
    downstream slider changes.

    Returns ``(graph, (model, clip, vae))`` where ``model``/``clip`` are
    subgraph links and ``vae`` is either the checkpoint's baked-in VAE link or
    the caller-supplied external VAE object (passed through untouched).
    """
    graph = GraphBuilder()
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
