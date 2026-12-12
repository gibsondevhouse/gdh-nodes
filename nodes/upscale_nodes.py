"""GDH upscale loader: upscale model plus the prompt used only while upscaling."""

from __future__ import annotations

from typing import Any

import folder_paths
from comfy_api.latest import io

from ..core.sdxl_prompt import clean_part
from ..core.upscale_loader import (
    DEFAULT_NEGATIVE,
    DEFAULT_PROMPT,
    build_upscale_loader_graph,
    compose_upscale_prompt,
)


def _upscale_model_names() -> list[str]:
    """Every file in models/upscale_models."""
    return folder_paths.get_filename_list("upscale_models")


class GDHUpscaleLoader(io.ComfyNode):
    """Load an upscale model and encode the prompts for a tiled redraw."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define V3 inputs, outputs, and metadata for ComfyUI."""
        return io.Schema(
            node_id="GDH_UpscaleLoader",
            display_name="GDH Upscale Loader",
            category="GDH/Loaders",
            description=(
                "Loads an upscale model and holds a prompt used only while upscaling. Wire the "
                "three outputs into GDH Tiled Finish. The prompts steer the redraw, so they do "
                "nothing when redraw_strength is 0."
            ),
            search_aliases=[
                "upscale model loader",
                "load upscale model",
                "upscaler",
                "upscale prompt",
                "tiled upscale prompt",
                "esrgan",
                "gdh upscale",
            ],
            enable_expand=True,
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=_upscale_model_names(),
                    tooltip="Upscale model file from models/upscale_models.",
                ),
                io.Clip.Input(
                    "clip", tooltip="CLIP from the same checkpoint that does the redraw."
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default=DEFAULT_PROMPT,
                    tooltip=(
                        "Describe texture and quality. Every tile gets this text, so subject "
                        "words such as 'woman' can paint extra faces."
                    ),
                ),
                io.String.Input(
                    "negative_prompt",
                    multiline=True,
                    default=DEFAULT_NEGATIVE,
                    tooltip="What the redrawn tiles should avoid.",
                ),
                io.String.Input(
                    "base_text",
                    optional=True,
                    force_input=True,
                    tooltip=(
                        "Optional: wire the base prompt's positive_text to keep its mood. It is "
                        "added after prompt and can bring subject words into tiles."
                    ),
                ),
            ],
            outputs=[
                io.UpscaleModel.Output(display_name="upscale_model"),
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.String.Output(
                    display_name="positive_text", tooltip="The positive text that was encoded."
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        model_name: str,
        clip: Any,
        prompt: str,
        negative_prompt: str,
        base_text: str | None = None,
    ) -> io.NodeOutput:
        """Expand into the core loader and two text encodes."""
        if model_name not in _upscale_model_names():
            raise ValueError(
                f"model_name: '{model_name}' is not in models/upscale_models. Put an upscale "
                "model in that folder and pick it."
            )
        if clip is None:
            raise ValueError("clip: connect the CLIP from your checkpoint loader.")
        positive_text = compose_upscale_prompt(prompt, base_text)
        outputs, graph = build_upscale_loader_graph(
            model_name, clip, positive_text, clean_part(negative_prompt, "negative_prompt")
        )
        return io.NodeOutput(*outputs, positive_text, expand=graph)
