"""V3 subject segmentation node for GDH Nodes: checkbox auto-masking."""

import logging

from comfy_api.latest import io, ui

from ..core.segmentation import (
    LONG_EDGE_DEFAULT,
    LONG_EDGE_MAX,
    LONG_EDGE_MIN,
    LOG_PREFIX,
    NO_MODEL_LABEL,
    OPACITY_DEFAULT,
    ROLES,
    THRESHOLD_DEFAULT,
    build_masks,
    list_parser_models,
    render_preview,
    segment,
)

_INCLUDE_TOOLTIPS = {
    "person": "Tick to output the soft mask of everyone in the photo. Unticked outputs an empty mask.",
    "background": "Tick to output everything that is not a person (exactly 1 - person). Unticked outputs an empty mask.",
    "clothes": "Tick to output garments of everyone, with face, hair and hands already cut out. Unticked outputs an empty mask.",
    "face": "Tick to output the face area. Unticked outputs an empty mask.",
    "hair": "Tick to output hair. Unticked outputs an empty mask.",
    "skin": "Tick to output visible skin (face, neck, arms, hands, legs) where the model has those classes. Unticked outputs an empty mask.",
    "eyes": "Tick to output the eyes. Needs a parsing model with an eye class (such as a face-parsing model); otherwise the output is empty and a warning is logged.",
}

_OUTPUT_TOOLTIPS = {
    "person": "Everyone in the photo, soft edges [B, H, W]. One mask per image, not per person.",
    "background": "Everything that is not a person, soft edges [B, H, W].",
    "clothes": "Garments of everyone with face, hair and hands excluded [B, H, W].",
    "face": "Face area [B, H, W].",
    "hair": "Hair [B, H, W].",
    "skin": "Visible skin [B, H, W].",
    "eyes": "Eyes [B, H, W]. Empty unless the parsing model has an eye class.",
}


def _common_inputs() -> list:
    models = list_parser_models() or [NO_MODEL_LABEL]
    return [
        io.Image.Input(
            "image",
            tooltip="The original, untouched photo. Run on the original so masks never drift after edits.",
        ),
        io.Combo.Input(
            "parsing_model",
            options=models,
            tooltip=(
                "Human-parsing model folder in models/gdh_segmentation. It decides which "
                "masks can be made. Restart ComfyUI after adding a model folder."
            ),
        ),
        *[
            io.Boolean.Input(
                f"include_{role}",
                default=role != "background",
                label_on="on",
                label_off="off",
                tooltip=_INCLUDE_TOOLTIPS[role],
            )
            for role in ROLES
        ],
        io.Float.Input(
            "threshold",
            default=THRESHOLD_DEFAULT,
            min=0.05,
            max=0.95,
            step=0.01,
            round=0.01,
            display_mode=io.NumberDisplay.number,
            advanced=True,
            tooltip=(
                "How sure the model must be before a pixel counts as clothes, face, hair, "
                "skin or eyes. Lower grows the masks, higher shrinks them. person and "
                "background are soft and ignore this."
            ),
        ),
        io.Int.Input(
            "analysis_long_edge",
            default=LONG_EDGE_DEFAULT,
            min=LONG_EDGE_MIN,
            max=LONG_EDGE_MAX,
            step=32,
            advanced=True,
            tooltip=(
                "Size in pixels the photo is shrunk or enlarged to for analysis (long edge). "
                "Masks are scaled back to the photo size. Raise for groups or small faces; "
                "most parsing models were trained at 512 to 768."
            ),
        ),
        io.Float.Input(
            "preview_opacity",
            default=OPACITY_DEFAULT,
            min=0.0,
            max=1.0,
            step=0.05,
            round=0.01,
            display_mode=io.NumberDisplay.number,
            advanced=True,
            tooltip="Tint strength of the color-coded preview. Unticked masks are shown greyed out.",
        ),
        io.Boolean.Input(
            "keep_loaded",
            default=False,
            label_on="keep loaded",
            label_off="free memory",
            advanced=True,
            tooltip=(
                "Keep the model in memory between runs. Leave off unless you segment many "
                "different photos in a row and have VRAM to spare."
            ),
        ),
    ]


def _common_outputs(*, include_face_hair: bool) -> list:
    outputs = [
        *[
            io.Mask.Output(display_name=role, tooltip=_OUTPUT_TOOLTIPS[role])
            for role in ROLES
        ],
    ]
    if include_face_hair:
        outputs.append(
            io.Mask.Output(
                display_name="face_hair",
                tooltip="Face and hair combined, for protecting them in later passes [B, H, W].",
            )
        )
    outputs.extend([
        io.Mask.Output(
            display_name="selected",
            tooltip="Everything you ticked, merged into one mask [B, H, W]. Person plus "
            "background is the whole picture.",
        ),
        io.Image.Output(
            display_name="preview",
            tooltip=(
                "Color-coded overlay [B, H, W, 3]: ticked masks in color, unticked areas greyed out."
            ),
        ),
    ])
    return outputs


def _run_segmenter(
    image,
    parsing_model,
    include_person,
    include_background,
    include_clothes,
    include_face,
    include_hair,
    include_skin,
    include_eyes,
    threshold,
    analysis_long_edge,
    preview_opacity,
    keep_loaded,
    *,
    include_face_hair: bool,
    include_mouth: bool | None = None,
) -> io.NodeOutput:
    include = {
        "person": include_person,
        "background": include_background,
        "clothes": include_clothes,
        "face": include_face,
        "hair": include_hair,
        "skin": include_skin,
        "eyes": include_eyes,
        "mouth": bool(include_mouth),
    }
    role_probs, gaps = segment(image, parsing_model, analysis_long_edge, keep_loaded)
    for role in gaps:
        if include.get(role):
            logging.warning(
                "%s '%s' has no %s class, so the %s output is empty. Pick a model that "
                "has one, or untick %s.",
                LOG_PREFIX, parsing_model, role, role, role,
            )
    outputs, raw = build_masks(role_probs, include, threshold)
    device = image.device
    preview = render_preview(image.cpu(), raw, include, preview_opacity)
    result = [outputs[role].to(device) for role in ROLES]
    if include_face_hair:
        result.append(outputs["face_hair"].to(device))
    result.append(outputs["selected"].to(device))
    result.append(preview.to(device))
    if include_mouth is not None:  # V2 only; V1 has no mouth socket
        result.append(outputs["mouth"].to(device))
    return io.NodeOutput(*result)


_SEARCH_ALIASES = [
    "auto mask",
    "automask",
    "automatic mask",
    "auto masking",
    "segment",
    "segmentation",
    "subject mask",
    "person mask",
    "background mask",
    "remove background",
    "rmbg",
    "clothes mask",
    "face mask",
    "hair mask",
    "eye mask",
    "skin mask",
    "human parsing",
    "segformer",
    "face parsing",
    "mask checkboxes",
    "gdh segmenter",
]

_DESCRIPTION = (
    "Automatic masks from a photo: person, background, clothes (face, hair and "
    "hands cut out), face, hair, skin and eyes. Tick the masks you want; unticked "
    "ones come out empty and greyed in the preview. Run once on the original photo, "
    "then feed the masks to GDH Mask Prep."
)


class GDHSubjectSegmenter(io.ComfyNode):
    """Deprecated V1 schema of GDH Subject Segmenter (kept for saved workflows)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define V3 inputs, outputs, and metadata for ComfyUI."""
        return io.Schema(
            node_id="GDH_SubjectSegmenter",
            display_name="GDH Subject Segmenter (Deprecated)",
            category="GDH/Masking",
            description=_DESCRIPTION,
            search_aliases=_SEARCH_ALIASES,
            is_output_node=False,
            is_deprecated=True,
            enable_expand=False,
            inputs=_common_inputs(),
            outputs=_common_outputs(include_face_hair=True),
        )

    @classmethod
    def execute(
        cls,
        image,
        parsing_model,
        include_person,
        include_background,
        include_clothes,
        include_face,
        include_hair,
        include_skin,
        include_eyes,
        threshold,
        analysis_long_edge,
        preview_opacity,
        keep_loaded,
    ) -> io.NodeOutput:
        """Segment the photo (cached), apply the ticks, and return every mask and the preview."""
        return _run_segmenter(
            image, parsing_model, include_person, include_background,
            include_clothes, include_face, include_hair, include_skin, include_eyes,
            threshold, analysis_long_edge, preview_opacity, keep_loaded,
            include_face_hair=True,
        )


class GDHSubjectSegmenterV2(io.ComfyNode):
    """Tick the masks you want; get one output per mask plus a combined mask and a preview."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define V3 inputs, outputs, and metadata for ComfyUI."""
        return io.Schema(
            node_id="GDH_SubjectSegmenterV2",
            display_name="GDH Subject Segmenter",
            category="GDH/Masking",
            description=f"{_DESCRIPTION} Also a mouth and teeth mask with a face-parsing model.",
            search_aliases=[*_SEARCH_ALIASES, "mouth mask", "teeth mask"],
            is_output_node=False,
            enable_expand=False,
            inputs=[
                *_common_inputs(),
                io.Boolean.Input(
                    "include_mouth",
                    optional=True,
                    default=False,
                    label_on="on",
                    label_off="off",
                    tooltip=(
                        "Tick to output the mouth: teeth area and lips. Needs a face-parsing "
                        "model; use analysis_long_edge 1536 when the face is small."
                    ),
                ),
            ],
            outputs=[
                *_common_outputs(include_face_hair=False),
                io.Mask.Output(
                    display_name="mouth",
                    tooltip="Teeth area and lips [B, H, W]. Needs a face-parsing model.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        image,
        parsing_model,
        include_person,
        include_background,
        include_clothes,
        include_face,
        include_hair,
        include_skin,
        include_eyes,
        threshold,
        analysis_long_edge,
        preview_opacity,
        keep_loaded,
        include_mouth=False,
    ) -> io.NodeOutput:
        """Segment the photo (cached), apply the ticks, and return every mask and the preview."""
        result = _run_segmenter(
            image, parsing_model, include_person, include_background,
            include_clothes, include_face, include_hair, include_skin, include_eyes,
            threshold, analysis_long_edge, preview_opacity, keep_loaded,
            include_face_hair=False,
            include_mouth=include_mouth,
        )
        if cls.hidden is None:  # called outside ComfyUI: nowhere to show it
            return result
        preview = result.args[8]
        return io.NodeOutput(*result.args, ui=ui.PreviewImage(preview, cls=cls))
