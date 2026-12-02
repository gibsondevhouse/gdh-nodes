"""GDH loader nodes: SDXL checkpoint + multi-LoRA loader."""

from __future__ import annotations

import folder_paths
from comfy_api.latest import io

from ..core.sdxl_loader import (
    MAX_LORAS,
    NONE_LORA,
    NOOP_CLIP_SKIP,
    STRENGTH_MAX,
    STRENGTH_MIN,
    STRENGTH_STEP,
    build_sdxl_loader_graph,
    extract_active_loras,
    validate_loader_inputs,
)

_HIDDEN = {"hidden": True}


def _checkpoint_names() -> list[str]:
    """Every checkpoint filename from models/checkpoints."""
    return folder_paths.get_filename_list("checkpoints")


def _lora_names() -> list[str]:
    """``None`` plus every LoRA filename from models/loras."""
    return [NONE_LORA, *folder_paths.get_filename_list("loras")]


def _lora_slot_inputs(slot: int) -> list[io.Input]:
    """The four per-slot widgets; slots above 1 start hidden in the UI."""
    extra = _HIDDEN if slot > 1 else None
    return [
        io.Boolean.Input(
            f"lora_{slot}_enabled",
            default=True,
            label_on="On",
            label_off="Off",
            socketless=True,
            extra_dict=extra,
            tooltip=f"Bypass LoRA slot {slot} without losing its file or strengths.",
        ),
        io.Combo.Input(
            f"lora_{slot}_name",
            options=_lora_names(),
            default=NONE_LORA,
            socketless=True,
            extra_dict=extra,
            tooltip=f"LoRA file for slot {slot} ('None' leaves the slot empty).",
        ),
        io.Float.Input(
            f"lora_{slot}_strength_model",
            default=1.0,
            min=STRENGTH_MIN,
            max=STRENGTH_MAX,
            step=STRENGTH_STEP,
            display_mode=io.NumberDisplay.slider,
            extra_dict=extra,
            tooltip=f"UNet strength for slot {slot}; 0.0 leaves the model untouched.",
        ),
        io.Float.Input(
            f"lora_{slot}_strength_clip",
            default=1.0,
            min=STRENGTH_MIN,
            max=STRENGTH_MAX,
            step=STRENGTH_STEP,
            display_mode=io.NumberDisplay.slider,
            extra_dict=extra,
            tooltip=f"CLIP strength for slot {slot}; 0.0 leaves the text encoder untouched.",
        ),
    ]


class GDHSDXLLoader(io.ComfyNode):
    """All-in-one SDXL loader: checkpoint, up to 5 LoRAs, CLIP skip, VAE."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        checkpoints = _checkpoint_names()
        inputs: list[io.Input] = [
            io.Combo.Input(
                "ckpt_name",
                options=checkpoints,
                default=checkpoints[0] if checkpoints else None,
                tooltip="SDXL checkpoint loaded from models/checkpoints.",
            ),
            io.Vae.Input(
                "vae",
                optional=True,
                tooltip=(
                    "Optional external VAE. Leave unplugged to use the "
                    "checkpoint's baked-in VAE."
                ),
            ),
            io.Int.Input(
                "clip_skip",
                default=NOOP_CLIP_SKIP,
                min=-24,
                max=-1,
                step=1,
                advanced=True,
                tooltip=(
                    "-1 disables CLIP skip (recommended for base SDXL). "
                    "Use -2 for Pony / Illustrious style models."
                ),
            ),
            io.Int.Input(
                "lora_count",
                default=1,
                min=0,
                max=MAX_LORAS,
                step=1,
                socketless=True,
                extra_dict=_HIDDEN,
                tooltip="Visible LoRA slot count, driven by the +/- buttons.",
            ),
        ]
        for slot in range(1, MAX_LORAS + 1):
            inputs.extend(_lora_slot_inputs(slot))

        return io.Schema(
            node_id="GDH_SDXLLoader",
            display_name="GDH SDXL Loader",
            category="GDH/Loaders",
            description=(
                "Loads an SDXL checkpoint with up to five LoRAs, optional CLIP "
                "skip, and automatic baked-in VAE fallback."
            ),
            search_aliases=[
                "sdxl loader",
                "checkpoint lora loader",
                "sdxl lora stack",
                "multi lora",
            ],
            inputs=inputs,
            outputs=[
                io.Model.Output(display_name="MODEL"),
                io.Clip.Output(display_name="CLIP"),
                io.Vae.Output(display_name="VAE"),
            ],
            enable_expand=True,
        )

    @classmethod
    def validate_inputs(cls, **kwargs) -> bool | str:
        """Fail fast when the checkpoint or an active LoRA is missing."""
        loras = extract_active_loras(kwargs, kwargs.get("lora_count", 1))
        return validate_loader_inputs(
            kwargs.get("ckpt_name"),
            loras,
            _checkpoint_names(),
            _lora_names(),
        )

    @classmethod
    def execute(
        cls,
        ckpt_name: str,
        vae=None,
        clip_skip: int = NOOP_CLIP_SKIP,
        lora_count: int = 1,
        **lora_values,
    ) -> io.NodeOutput:
        """Expand into native loader nodes and return MODEL/CLIP/VAE."""
        loras = extract_active_loras(lora_values, lora_count)
        graph, outputs = build_sdxl_loader_graph(
            ckpt_name,
            loras,
            clip_skip=clip_skip,
            vae=vae,
        )
        return io.NodeOutput(*outputs, expand=graph)
