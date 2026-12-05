"""Pure helpers for GDH SDXL Prompt: presets, prompt composition, warnings and size conditioning.

Nothing in here imports ComfyUI, so every rule can be unit-tested without a CLIP
model. The node in ``nodes/prompt_nodes.py`` only tokenizes and encodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

PresetPosition = Literal["start", "end"]


@dataclass(frozen=True)
class PromptPreset:
    """Preset text plus where it goes relative to the user's text."""

    text: str
    position: PresetPosition = "end"


NO_PRESET = "None"
"""Option name for "add nothing" in both preset combos."""

QUALITY_PRESETS: dict[str, PromptPreset] = {
    NO_PRESET: PromptPreset(""),
    "Photo": PromptPreset("high quality photo, natural lighting, sharp focus, fine detail", "end"),
    # Pony and Illustrious finetunes are trained with their quality tags first.
    "Pony": PromptPreset("score_9, score_8_up, score_7_up", "start"),
    "Illustrious": PromptPreset("masterpiece, best quality, very aesthetic, absurdres", "start"),
}
"""Quality presets in combo order (name -> preset)."""

_STANDARD_NEGATIVE = (
    "lowres, blurry, jpeg artifacts, watermark, signature, text, logo, worst quality, low quality"
)

NEGATIVE_PRESETS: dict[str, PromptPreset] = {
    NO_PRESET: PromptPreset(""),
    "Standard": PromptPreset(_STANDARD_NEGATIVE, "end"),
    "Photo": PromptPreset(
        _STANDARD_NEGATIVE
        + ", cartoon, anime, illustration, painting, 3d render, cgi, plastic skin, oversaturated",
        "end",
    ),
    "Pony": PromptPreset("score_4, score_5, score_6, lowres, blurry, watermark, text", "start"),
    "Illustrious": PromptPreset(
        "worst quality, low quality, lowres, bad anatomy, bad hands, jpeg artifacts, watermark, signature",
        "end",
    ),
}
"""Negative presets in combo order (name -> preset)."""

DEFAULT_QUALITY_PRESET = NO_PRESET
DEFAULT_NEGATIVE_PRESET = "Standard"

PRESET_ALIASES: dict[str, str] = {}
"""Old preset name -> current name. Add an entry whenever a shipped preset is renamed,
so saved workflows that still hold the old name keep loading."""


def canonical_preset_name(
    name: object,
    presets: Mapping[str, PromptPreset],
    *,
    input_name: str,
    aliases: Mapping[str, str] | None = None,
) -> str:
    """Return the current option name for ``name``, following renamed-preset aliases.

    Raises ``ValueError`` naming ``input_name`` and listing the valid options when
    the name is unknown.
    """
    if not isinstance(name, str):
        raise ValueError(f"{input_name}: expected a preset name, got {type(name).__name__}.")
    if name in presets:
        return name
    target = (PRESET_ALIASES if aliases is None else aliases).get(name)
    if target is not None and target in presets:
        return target
    raise ValueError(
        f"{input_name}: '{name}' no longer exists. Pick one of: {', '.join(presets)}."
    )


def resolve_preset(
    name: object,
    presets: Mapping[str, PromptPreset],
    *,
    input_name: str,
    aliases: Mapping[str, str] | None = None,
) -> PromptPreset:
    """Look up a preset by name (or old alias). Unknown names raise ``ValueError``."""
    return presets[canonical_preset_name(name, presets, input_name=input_name, aliases=aliases)]
