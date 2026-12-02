"""GDH loader nodes: SDXL checkpoint + multi-LoRA loader."""

from __future__ import annotations

from typing import Any

import folder_paths
from comfy_api.latest import io

from ..core.sdxl_loader import (
    CLIP_SKIP_MIN,
    MAX_LORAS,
    NONE_LORA,
    NOOP_CLIP_SKIP,
    STRENGTH_MAX,
    STRENGTH_MIN,
    STRENGTH_STEP,
    build_sdxl_loader_graph,
    extract_active_loras,
    lora_input_id,
    validate_lora_slots,
)


def _hidden_extra() -> dict[str, bool]:
    """Fresh hidden hint per input (``io.Input`` keeps the dict by reference)."""
    return {"hidden": True}


def _checkpoint_names() -> list[str]:
    """Every checkpoint filename from models/checkpoints."""
    return folder_paths.get_filename_list("checkpoints")


def _lora_names() -> list[str]:
    """``None`` plus every LoRA filename from models/loras."""
    return [NONE_LORA, *folder_paths.get_filename_list("loras")]


def _lora_slot_inputs(slot: int, lora_options: list[str]) -> list[io.Input]:
    """The four per-slot widgets; slots above 1 start hidden in the UI.

    All four are ``socketless``: they are widget-only controls, so hiding a
    slot can never leave a dangling link on a hidden widget.
    """
    def hidden() -> dict[str, bool] | None:
        return _hidden_extra() if slot > 1 else None

    return [
        io.Boolean.Input(
            lora_input_id(slot, "enabled"),
            default=True,
            label_on="On",
            label_off="Off",
            socketless=True,
            extra_dict=hidden(),
            tooltip=f"Bypass LoRA slot {slot} without losing its file or strengths.",
        ),
        io.Combo.Input(
            lora_input_id(slot, "name"),
            options=lora_options,
            default=NONE_LORA,
            socketless=True,
            extra_dict=hidden(),
            tooltip=f"LoRA file for slot {slot} ('None' leaves the slot empty).",
        ),
        io.Float.Input(
            lora_input_id(slot, "strength_model"),
            default=1.0,
            min=STRENGTH_MIN,
            max=STRENGTH_MAX,
            step=STRENGTH_STEP,
            display_mode=io.NumberDisplay.slider,
            socketless=True,
            extra_dict=hidden(),
            tooltip=f"UNet strength for slot {slot}; 0.0 leaves the model untouched.",
        ),
        io.Float.Input(
            lora_input_id(slot, "strength_clip"),
            default=1.0,
            min=STRENGTH_MIN,
            max=STRENGTH_MAX,
            step=STRENGTH_STEP,
            display_mode=io.NumberDisplay.slider,
            socketless=True,
            extra_dict=hidden(),
            tooltip=f"CLIP strength for slot {slot}; 0.0 leaves the text encoder untouched.",
        ),
    ]


class GDHSDXLLoader(io.ComfyNode):
    """All-in-one SDXL loader: checkpoint, up to 5 LoRAs, CLIP skip, VAE."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        checkpoints = _checkpoint_names()
        lora_options = _lora_names()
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
                min=CLIP_SKIP_MIN,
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
                extra_dict=_hidden_extra(),
                tooltip="Visible LoRA slot count, driven by the +/- buttons.",
            ),
        ]
        for slot in range(1, MAX_LORAS + 1):
            inputs.extend(_lora_slot_inputs(slot, lora_options))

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
    def validate_inputs(
        cls,
        lora_count: int = 1,
        lora_1_enabled: bool = True,
        lora_1_name: str = NONE_LORA,
        lora_1_strength_model: float | None = 1.0,
        lora_1_strength_clip: float | None = 1.0,
        lora_2_enabled: bool = True,
        lora_2_name: str = NONE_LORA,
        lora_2_strength_model: float | None = 1.0,
        lora_2_strength_clip: float | None = 1.0,
        lora_3_enabled: bool = True,
        lora_3_name: str = NONE_LORA,
        lora_3_strength_model: float | None = 1.0,
        lora_3_strength_clip: float | None = 1.0,
        lora_4_enabled: bool = True,
        lora_4_name: str = NONE_LORA,
        lora_4_strength_model: float | None = 1.0,
        lora_4_strength_clip: float | None = 1.0,
        lora_5_enabled: bool = True,
        lora_5_name: str = NONE_LORA,
        lora_5_strength_model: float | None = 1.0,
        lora_5_strength_clip: float | None = 1.0,
    ) -> bool | str:
        """Validate only the LoRA widgets.

        ``ckpt_name``, ``vae`` and ``clip_skip`` are deliberately absent: any
        input named here loses ComfyUI's built-in combo/min/max checks, so those
        three stay native (which also lets a linked ``ckpt_name`` validate).
        """
        values = {
            name: value
            for name, value in locals().items()
            if name != "cls" and name != "lora_count"
        }
        return validate_lora_slots(values, lora_count, _lora_names())

    @classmethod
    def execute(
        cls,
        ckpt_name: str,
        vae: Any = None,
        clip_skip: int = NOOP_CLIP_SKIP,
        lora_count: int = 1,
        **lora_values: Any,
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
