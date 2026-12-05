"""GDH prompt nodes: SDXL positive + negative conditioning in one node."""

from __future__ import annotations

from typing import Any

from comfy_api.latest import io

from ..core.sdxl_ksampler import RESOLUTION_STEP
from ..core.sdxl_prompt import (
    CUSTOM_SIZE_FIELDS,
    DEFAULT_NEGATIVE_PRESET,
    DEFAULT_QUALITY_PRESET,
    NEGATIVE_PRESETS,
    QUALITY_PRESETS,
    SIZE_AUTO,
    SIZE_CUSTOM,
    build_size_cond,
    compose_negative,
    compose_positive,
    resolve_preset,
)

_CUSTOM_SIZE_TOOLTIPS = {
    "original_width": (
        "Width SDXL should believe the source image had. Higher than the target nudges "
        "toward high-resolution detail."
    ),
    "original_height": "Height SDXL should believe the source image had.",
    "crop_left": "Crop offset from the left. Keep 0 for centered, uncropped-looking subjects.",
    "crop_top": "Crop offset from the top. Keep 0 to avoid heads cut off at the top edge.",
    "target_width": "Width of the image being generated. Set it to your latent width, or use Auto instead.",
    "target_height": "Height of the image being generated. Set it to your latent height, or use Auto instead.",
}


def _custom_size_inputs() -> list[io.Int.Input]:
    return [
        io.Int.Input(
            input_id,
            default=default,
            min=low,
            max=high,
            step=RESOLUTION_STEP,
            tooltip=_CUSTOM_SIZE_TOOLTIPS[input_id],
        )
        for input_id, _, default, low, high in CUSTOM_SIZE_FIELDS
    ]


def _zero_out(conditioning: Any) -> Any:
    """Lazily run core ``ConditioningZeroOut`` (copies every entry's dict, zeros its tensors)."""
    import nodes as comfy_nodes

    return comfy_nodes.ConditioningZeroOut().zero_out(conditioning)[0]


def _encode(clip: Any, text: str, size_cond: dict[str, int]) -> Any:
    """Tokenize and encode ``text``; each call gets its own copy of the size keys."""
    return clip.encode_from_tokens_scheduled(clip.tokenize(text), add_dict=dict(size_cond))


class GDHSDXLPrompt(io.ComfyNode):
    """SDXL positive + negative conditioning with scene/style parts, presets and auto size."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define V3 inputs, outputs, and metadata for ComfyUI."""
        return io.Schema(
            node_id="GDH_SDXLPrompt",
            display_name="GDH SDXL Prompt",
            category="GDH/Conditioning",
            description=(
                "SDXL positive + negative conditioning in one node: your prompt, optional scene "
                "and style suffixes, quality and negative presets, and size conditioning that "
                "automatically matches the latent being sampled. Replaces two CLIPTextEncodeSDXL "
                "nodes and negative-prompt boilerplate."
            ),
            search_aliases=[
                "sdxl prompt",
                "gdh prompt",
                "clip text encode sdxl",
                "cliptextencodesdxl",
                "text encode",
                "positive negative prompt",
                "negative prompt",
                "prompt presets",
                "quality tags",
                "sdxl conditioning",
            ],
            inputs=[
                io.Clip.Input(
                    "clip",
                    tooltip=(
                        "CLIP from GDH SDXL Loader. CLIP skip and LoRAs are already applied there; "
                        "this node does not apply them again."
                    ),
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    dynamic_prompts=True,
                    default="",
                    placeholder="What this pass should create, e.g. woman in a red silk evening dress",
                    tooltip=(
                        "Main positive prompt for this pass. Put the most important words first: "
                        "SDXL takes its overall look from roughly the first 75 tokens. Supports "
                        "(word:1.2) weights and {a|b} choices."
                    ),
                ),
                io.String.Input(
                    "scene",
                    dynamic_prompts=True,
                    default="",
                    placeholder="optional, e.g. on a beach at golden hour",
                    tooltip=(
                        "Optional scene or background text added after the prompt. Wire the same "
                        "scene into every pass so all passes agree on the setting."
                    ),
                ),
                io.String.Input(
                    "style",
                    dynamic_prompts=True,
                    default="",
                    placeholder="optional, e.g. cinematic film photo",
                    tooltip=(
                        "Optional style text added after the scene. Wire one style into every "
                        "pass for a consistent look."
                    ),
                ),
                io.Combo.Input(
                    "quality_preset",
                    options=list(QUALITY_PRESETS),
                    default=DEFAULT_QUALITY_PRESET,
                    tooltip=(
                        "Adds quality tags to the positive. Choose None for SDXL base and most "
                        "photo models, Pony or Illustrious for those model families (their tags "
                        "are placed at the start, where those models expect them)."
                    ),
                ),
                io.String.Input(
                    "negative_prompt",
                    multiline=True,
                    dynamic_prompts=True,
                    default="",
                    placeholder="Things to avoid in this pass (optional)",
                    tooltip=(
                        "Things to avoid in this pass, placed before the negative preset. Leave "
                        "empty to use the preset alone."
                    ),
                ),
                io.Combo.Input(
                    "negative_preset",
                    options=list(NEGATIVE_PRESETS),
                    default=DEFAULT_NEGATIVE_PRESET,
                    tooltip=(
                        "Adds a ready-made negative. Standard suits most SDXL models; Photo also "
                        "pushes away from drawn and CGI looks; None uses only your text."
                    ),
                ),
                io.DynamicCombo.Input(
                    "size_conditioning",
                    options=[
                        io.DynamicCombo.Option(SIZE_AUTO, []),
                        io.DynamicCombo.Option(SIZE_CUSTOM, _custom_size_inputs()),
                    ],
                    tooltip=(
                        "Leave on Auto: SDXL's size conditioning then matches whatever latent the "
                        "sampler gets, including crops and preset changes. Custom writes fixed "
                        "sizes that go stale when the latent size changes."
                    ),
                    # DynamicCombo.Input has no ``advanced`` argument in this ComfyUI version;
                    # Input.as_dict merges extra_dict, giving the same "advanced": true key.
                    extra_dict={"advanced": True},
                ),
                io.Boolean.Input(
                    "zero_empty_negative",
                    default=False,
                    label_on="zero out",
                    label_off="encode empty",
                    advanced=True,
                    tooltip=(
                        "Only matters when the final negative text is empty. Off: encode empty "
                        "text (ComfyUI's usual behavior). On: send all-zero negative conditioning "
                        "(what the diffusers SDXL pipeline does when no negative is given)."
                    ),
                ),
            ],
            outputs=[
                io.Conditioning.Output(
                    display_name="positive",
                    tooltip="Positive conditioning. Wire to the sampler's positive input.",
                ),
                io.Conditioning.Output(
                    display_name="negative",
                    tooltip="Negative conditioning. Wire to the sampler's negative input.",
                ),
                io.String.Output(
                    display_name="positive_text",
                    tooltip=(
                        "The exact positive text that was encoded (prompt + scene + style + "
                        "preset). Use it for labels or to check the composition."
                    ),
                ),
                io.String.Output(
                    display_name="negative_text",
                    tooltip="The exact negative text that was encoded (empty if the negative was empty).",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        prompt,
        scene,
        style,
        quality_preset,
        negative_prompt,
        negative_preset,
        size_conditioning,
        zero_empty_negative,
    ) -> io.NodeOutput:
        """Compose both prompts, encode them with the size keys, and return conditioning + text."""
        if clip is None:
            raise ValueError(
                "clip: no text encoder in this checkpoint. "
                "Pick a full SDXL checkpoint in GDH SDXL Loader."
            )
        quality = resolve_preset(quality_preset, QUALITY_PRESETS, input_name="quality_preset")
        negative_extra = resolve_preset(negative_preset, NEGATIVE_PRESETS, input_name="negative_preset")
        positive_prompt = compose_positive(prompt, scene, style, quality)
        negative_prompt_final = compose_negative(negative_prompt, negative_extra)
        size_cond = build_size_cond(size_conditioning)

        positive = _encode(clip, positive_prompt.text, size_cond)
        negative = _encode(clip, negative_prompt_final.text, size_cond)
        if zero_empty_negative and not negative_prompt_final.text:
            negative = _zero_out(negative)

        return io.NodeOutput(positive, negative, positive_prompt.text, negative_prompt_final.text)
