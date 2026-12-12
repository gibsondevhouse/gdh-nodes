"""Prompt text and graph expansion for GDH Upscale Loader."""

from __future__ import annotations

from typing import Any

from comfy_execution.graph_utils import GraphBuilder

from .sdxl_prompt import PART_SEPARATOR, clean_part

DEFAULT_PROMPT = "sharp focus, fine natural texture, detailed skin, fabric and foliage detail"
DEFAULT_NEGATIVE = (
    "blurry, soft, noise, jpeg artifacts, oversharpened, extra face, extra person"
)


def compose_upscale_prompt(prompt: object, base_text: object = None) -> str:
    """``prompt`` followed by the optional ``base_text``; empty parts are dropped."""
    parts = [
        clean_part(prompt, "prompt"),
        "" if base_text is None else clean_part(base_text, "base_text"),
    ]
    return PART_SEPARATOR.join(part for part in parts if part)


def build_upscale_loader_graph(
    model_name: str,
    clip: Any,
    positive_text: str,
    negative_text: str,
    prefix: str | None = None,
) -> tuple[tuple[Any, Any, Any], dict]:
    """Core loader plus two text encodes, with fixed ids so each caches on its own.

    Editing a prompt re-encodes text only; the upscale model file is not read again.
    """
    graph = GraphBuilder(prefix=prefix)
    model = graph.node("UpscaleModelLoader", id="upscale_model", model_name=model_name)
    positive = graph.node("CLIPTextEncode", id="positive", clip=clip, text=positive_text)
    negative = graph.node("CLIPTextEncode", id="negative", clip=clip, text=negative_text)
    return (model.out(0), positive.out(0), negative.out(0)), graph.finalize()
