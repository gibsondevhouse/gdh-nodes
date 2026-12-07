"""V3 mask preparation node for GDH Nodes."""

from comfy_api.latest import io

from ..core.mask_prep import (
    AREA_MAX,
    AREA_MIN,
    DEFAULT_FEATHER_MODE,
    FEATHER_MAX,
    FEATHER_MIN,
    FEATHER_MODES,
    GROW_MAX,
    GROW_MIN,
    HALO_MAX,
    HALO_MIN,
    OPACITY_DEFAULT,
    SOLIDIFY_DEFAULT,
    prepare_mask,
)


class GDHMaskPrep(io.ComfyNode):
    """Clean, refine, protect and preview a mask in one deterministic step."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define V3 inputs, outputs, and metadata for ComfyUI."""
        return io.Schema(
            node_id="GDH_MaskPrep",
            display_name="GDH Mask Prep",
            category="GDH/Masking",
            description=(
                "Prepares a mask in one step: invert, speck removal, solidify, small-hole fill, "
                "smooth grow/shrink, outward contour feather, optional protected area (with "
                "halo), and tinted overlay preview. Replaces GrowMask + FeatherMask + "
                "InvertMask + MaskComposite chains."
            ),
            search_aliases=[
                "grow mask",
                "expand mask",
                "shrink mask",
                "erode mask",
                "dilate mask",
                "feather mask",
                "blur mask",
                "gaussian blur mask",
                "invert mask",
                "subtract mask",
                "protect mask",
                "mask preview",
                "mask overlay",
                "mask prep",
                "gdh mask",
                "GrowMask",
                "FeatherMask",
                "InvertMask",
                "MaskComposite",
                "fill holes",
                "remove specks",
                "despeckle",
                "clean mask",
                "mask cleanup",
                "inpaint mask",
            ],
            is_output_node=False,
            enable_expand=False,
            inputs=[
                io.Mask.Input(
                    "mask",
                    tooltip=(
                        "Input mask [B, H, W] (binary or soft hair-aware matte) to clean, "
                        "feather, and protect."
                    ),
                ),
                io.Mask.Input(
                    "protect_mask",
                    optional=True,
                    tooltip=(
                        "Optional area that must stay untouched (such as face_hair_mask). "
                        "Applied last, after grow and feather."
                    ),
                ),
                io.Image.Input(
                    "image",
                    optional=True,
                    tooltip=(
                        "Optional image for the tinted preview overlay. Leave unplugged to "
                        "preview the mask as grayscale."
                    ),
                ),
                io.Int.Input(
                    "grow_shrink",
                    default=0,
                    min=GROW_MIN,
                    max=GROW_MAX,
                    step=1,
                    tooltip=(
                        "Expand (>0) or shrink (<0) the active mask in pixels with smooth rounded "
                        "corners. Try +8 to +20 for clothes swap seams, +4 to +12 for background swap."
                    ),
                ),
                io.Int.Input(
                    "feather",
                    default=0,
                    min=FEATHER_MIN,
                    max=FEATHER_MAX,
                    step=1,
                    tooltip=(
                        "Width in pixels of the soft edge. Try 8 to 16 for seamless blending, "
                        "2 to 6 for crisp edges, 64 to 200 for a long background falloff."
                    ),
                ),
                io.Boolean.Input(
                    "invert",
                    default=False,
                    label_on="invert",
                    label_off="normal",
                    tooltip=(
                        "Flip white and black before all other steps. Turn on when wiring a "
                        "person_mask to target the background."
                    ),
                ),
                io.Combo.Input(
                    "feather_mode",
                    options=list(FEATHER_MODES),
                    default=DEFAULT_FEATHER_MODE,
                    advanced=True,
                    tooltip=(
                        "Where the soft edge sits. outward keeps the mask solid and fades only "
                        "outside it. centered blurs across the edge. inward fades only inside."
                    ),
                ),
                io.Int.Input(
                    "protect_halo",
                    default=0,
                    min=HALO_MIN,
                    max=HALO_MAX,
                    step=1,
                    advanced=True,
                    tooltip=(
                        "Grow (>0) or shrink (<0) protect_mask before it is applied. Keep at 0 "
                        "unless the face edge gets repainted; a halo can leave an old collar visible."
                    ),
                ),
                io.Int.Input(
                    "fill_holes_max_area",
                    default=0,
                    min=AREA_MIN,
                    max=AREA_MAX,
                    step=1,
                    advanced=True,
                    tooltip=(
                        "Fill enclosed empty regions up to this many pixels (buttons, buckles). "
                        "Try 400. Larger gaps, like a hand on a hip, stay open, and so does any gap touching "
                        "the image edge. 0 is off."
                    ),
                ),
                io.Int.Input(
                    "remove_specks",
                    default=0,
                    min=AREA_MIN,
                    max=AREA_MAX,
                    step=1,
                    advanced=True,
                    tooltip="Delete isolated blobs smaller than this many pixels. Try 150. 0 is off.",
                ),
                io.Float.Input(
                    "solidify",
                    default=SOLIDIFY_DEFAULT,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    round=0.01,
                    display_mode=io.NumberDisplay.number,
                    advanced=True,
                    tooltip=(
                        "Values at or above this become fully white, so a 0.9 mask interior "
                        "repaints fully. Try 0.9 and stay at 0.8 to 1.0, since low values turn faint haze solid. "
                        "1.0 leaves values untouched."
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
                    tooltip=(
                        "Tint strength on the preview: red is the final mask, cyan is "
                        "protect_mask. With no image wired, only the cyan protect tint changes. Raise to 0.65 "
                        "over bright scenes."
                    ),
                ),
            ],
            outputs=[
                io.Mask.Output(
                    display_name="mask",
                    tooltip="Refined mask [B, H, W], values 0..1. Wire it to the inpaint conditioning or sampler.",
                ),
                io.Image.Output(
                    display_name="preview",
                    tooltip=(
                        "RGB inspection image [B, H, W, 3]: red/cyan overlay on the input image, "
                        "or grayscale mask when image is unplugged. Empty frames get a red border "
                        "and EMPTY label."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        mask,
        grow_shrink,
        feather,
        invert,
        feather_mode,
        protect_halo,
        fill_holes_max_area,
        remove_specks,
        solidify,
        preview_opacity,
        protect_mask=None,
        image=None,
    ) -> io.NodeOutput:
        """Run the mask preparation pipeline and return the mask and its preview."""
        out_mask, out_preview = prepare_mask(
            mask,
            protect_mask=protect_mask,
            image=image,
            grow_shrink=grow_shrink,
            feather=feather,
            invert=invert,
            feather_mode=feather_mode,
            protect_halo=protect_halo,
            fill_holes_max_area=fill_holes_max_area,
            remove_specks=remove_specks,
            solidify=solidify,
            preview_opacity=preview_opacity,
        )
        return io.NodeOutput(out_mask, out_preview)
