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


def _hidden_extra(hidden: bool = True) -> dict[str, bool] | None:
    """Fresh hidden hint per input (``io.Input`` keeps the dict by reference)."""
    return {"hidden": True} if hidden else None


def _checkpoint_names() -> list[str]:
    """Every checkpoint filename from models/checkpoints."""
    return folder_paths.get_filename_list("checkpoints")


def _lora_names() -> list[str]:
    """``None`` plus every LoRA filename from models/loras."""
    return [NONE_LORA, *folder_paths.get_filename_list("loras")]


def _strength_input(slot: int, field: str, tooltip: str, *, hidden: bool) -> io.Float.Input:
    """Build a numeric strength field for one LoRA slot."""
    return io.Float.Input(
        lora_input_id(slot, field),
        default=1.0,
        min=STRENGTH_MIN,
        max=STRENGTH_MAX,
        step=STRENGTH_STEP,
        display_mode=io.NumberDisplay.number,
        socketless=True,
        extra_dict=_hidden_extra(hidden),
        tooltip=tooltip,
    )


def _lora_slot_inputs(slot: int, lora_options: list[str]) -> list[io.Input]:
    """The four per-slot widgets; slots above 1 start hidden in the UI.

    All four are ``socketless``: they are widget-only controls, so hiding a
    slot can never leave a dangling link on a hidden widget.
    """
    hidden = slot > 1
    return [
        io.Boolean.Input(
            lora_input_id(slot, "enabled"),
            default=True,
            label_on="On",
            label_off="Off",
            socketless=True,
            extra_dict=_hidden_extra(hidden),
            tooltip=f"Bypass LoRA slot {slot} without losing its file or strengths.",
        ),
        io.Combo.Input(
            lora_input_id(slot, "name"),
            options=lora_options,
            default=NONE_LORA,
            socketless=True,
            extra_dict=_hidden_extra(hidden),
            tooltip=f"LoRA file for slot {slot} ('None' leaves the slot empty).",
        ),
        _strength_input(
            slot,
            "strength_model",
            f"UNet strength for slot {slot}; 0.0 leaves the model untouched.",
            hidden=hidden,
        ),
        _strength_input(
            slot,
            "strength_clip",
            f"CLIP strength for slot {slot}; 0.0 leaves the text encoder untouched.",
            hidden=hidden,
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
                max=NOOP_CLIP_SKIP,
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
        lora_1_name: str = NONE_LORA,
        lora_2_name: str = NONE_LORA,
        lora_3_name: str = NONE_LORA,
        lora_4_name: str = NONE_LORA,
        lora_5_name: str = NONE_LORA,
    ) -> bool:
        """Opt only the five LoRA dropdowns out of ComfyUI's eager combo check.

        ComfyUI checks every combo value in the prompt, including slots that are
        hidden or disabled, so a removed file would block the queue even for a
        bypassed slot. Naming the ``*_name`` widgets here suppresses that native
        check for them (inputs named in a validator skip it), and returning
        ``True`` attaches no error to any of them. Ranges stay native, and the
        slots that actually load are validated in ``execute`` with one clear
        error naming the file and slot.
        """
        return True

    @classmethod
    def execute(
        cls,
        ckpt_name: str,
        vae: Any = None,
        clip_skip: int = NOOP_CLIP_SKIP,
        lora_count: int = 1,
        **lora_values: Any,
    ) -> io.NodeOutput:
        """Expand into native loader nodes and return MODEL/CLIP/VAE.

        The five dropdowns are opted out of ComfyUI's eager combo check in
        ``validate_inputs`` so bypassed slots cannot block a queue. The slots
        that really load are checked here (file exists, finite strengths) and
        fail with one error naming the file and slot, before this node's loader
        subgraph runs.
        """
        problem = validate_lora_slots(lora_values, lora_count, _lora_names)
        if problem is not True:
            raise ValueError(problem)

        loras = extract_active_loras(lora_values, lora_count)
        graph, outputs = build_sdxl_loader_graph(
            ckpt_name,
            loras,
            clip_skip=clip_skip,
            vae=vae,
        )
        return io.NodeOutput(*outputs, expand=graph)
