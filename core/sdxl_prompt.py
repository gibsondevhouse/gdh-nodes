"""Pure helpers for GDH SDXL Prompt: presets, prompt composition, warnings and size conditioning.

Nothing in here imports ComfyUI, so every rule can be unit-tested without a CLIP
model. The node in ``nodes/prompt_nodes.py`` only tokenizes and encodes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Literal, Mapping, Sequence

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


# --- Composition -------------------------------------------------------------

PART_SEPARATOR = ", "
"""Joins non-empty parts. The space keeps a following ``embedding:name`` recognized."""

_EDGE_CHARS = " ,\t\r\n"


@dataclass(frozen=True)
class ComposedPrompt:
    """Final text plus the non-empty ``(field, text)`` parts it was built from, in order."""

    text: str
    parts: tuple[tuple[str, str], ...]


def clean_part(text: object, field: str = "text") -> str:
    """Trim whitespace and stray leading/trailing commas. Interior text is never changed.

    Non-string input raises ``ValueError`` naming ``field``.
    """
    if not isinstance(text, str):
        raise ValueError(f"{field}: expected text, got {type(text).__name__}.")
    return text.strip(_EDGE_CHARS)


def _compose(
    user_parts: list[tuple[str, object]],
    preset: PromptPreset,
    preset_field: str,
) -> ComposedPrompt:
    preset_part = (preset_field, clean_part(preset.text, preset_field))
    ordered: list[tuple[str, str]] = []
    if preset.position == "start":
        ordered.append(preset_part)
    ordered.extend((field, clean_part(value, field)) for field, value in user_parts)
    if preset.position != "start":
        ordered.append(preset_part)
    parts = tuple((field, text) for field, text in ordered if text)
    return ComposedPrompt(PART_SEPARATOR.join(text for _, text in parts), parts)


def compose_positive(
    prompt: object,
    scene: object,
    style: object,
    quality: PromptPreset,
) -> ComposedPrompt:
    """Positive = [quality if start], prompt, scene, style, [quality if end]."""
    return _compose(
        [("prompt", prompt), ("scene", scene), ("style", style)],
        quality,
        "quality_preset",
    )


def compose_negative(negative_prompt: object, preset: PromptPreset) -> ComposedPrompt:
    """Negative = [preset if start], negative_prompt, [preset if end]."""
    return _compose([("negative_prompt", negative_prompt)], preset, "negative_preset")


# --- Warnings ----------------------------------------------------------------

_FIRST_WORD = re.compile(r"[^\s(),:]+")


def find_unbalanced_parens(text: str) -> str | None:
    """Describe the first unbalanced, unescaped parenthesis in ``text``, or return ``None``.

    Mirrors ComfyUI's weight parser (``comfy/sd1_clip.py`` ``escape_important`` and
    ``parse_parentheses``): a backslash directly before ``(`` or ``)`` escapes it. A stray
    ``)`` makes every later weight in the prompt silently ignored; an unclosed ``(`` turns
    the rest of the prompt into literal text.
    """
    open_positions: list[int] = []
    i = 0
    while i < len(text):
        char = text[i]
        if char == "\\" and i + 1 < len(text) and text[i + 1] in "()":
            i += 2
            continue
        if char == "(":
            open_positions.append(i)
        elif char == ")":
            if not open_positions:
                return f"stray ')' at position {i}"
            open_positions.pop()
        i += 1
    if open_positions:
        return f"unclosed '(' at position {open_positions[0]}"
    return None


def spill_report(
    parts: Sequence[tuple[str, str]],
    count_chunks: Callable[[str], int],
) -> list[str]:
    """Return the fields whose text starts after the first 75-token chunk.

    ``parts`` are a ``ComposedPrompt.parts`` tuple. ``count_chunks(text)`` returns how many
    77-token chunks the tokenizer makes for ``text`` (the node passes the CLIP-G chunk
    count). A part starts after chunk 1 when the text before it plus its first word no
    longer fits in one chunk. ComfyUI moves a whole short word to the next chunk rather
    than splitting it, so probing with the first word matches where the part really lands.
    Call it only when the full text has more than one chunk.
    """
    spilled: list[str] = []
    for index in range(1, len(parts)):
        field, text = parts[index]
        match = _FIRST_WORD.search(text)
        first_word = match.group(0) if match else text
        prefix = PART_SEPARATOR.join(part_text for _, part_text in parts[:index])
        if count_chunks(prefix + PART_SEPARATOR + first_word) > 1:
            spilled.append(field)
    return spilled
