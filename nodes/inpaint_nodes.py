"""V3 inpaint crop and stitch nodes for GDH Nodes."""

from comfy_api.latest import io

from ..core.inpaint_crop import (
    BATCH_MODES,
    DEFAULT_BATCH_MODE,
    DEFAULT_EDGE_FILL,
    DEFAULT_MODE,
    DEFAULT_MULTIPLE_OF,
    DEFAULT_ON_EMPTY_MASK,
    DEFAULT_RESIZE_METHOD,
    DEFAULT_TARGET_SIZE,
    EDGE_FILLS,
    MODES,
    MULTIPLE_OF_OPTIONS,
    ON_EMPTY_MASK_OPTIONS,
    RESIZE_METHODS,
    TARGET_SIZES,
    crop_for_inpaint,
)
from ..core.inpaint_stitch import stitch_inpaint

_STITCH_TYPE = io.Custom("GDH_STITCH")


class GDHInpaintCrop(io.ComfyNode):
    """Crop & scale an image + mask to an SDXL size, saving a stitch payload to paste back."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define V3 inputs, outputs, and metadata for ComfyUI."""
        return io.Schema(
            node_id="GDH_InpaintCrop",
            display_name="GDH Inpaint Crop",
            category="GDH/Inpaint",
            description=(
                "Crop around a mask (or use Full Canvas), scale to an SDXL-friendly size, and "
                "hand a typed stitch wire to GDH Inpaint Stitch so unmasked pixels stay untouched. "
                "Mask shape (grow, feather, protect) stays in GDH Mask Prep."
            ),
            search_aliases=[
                "inpaint crop",
                "crop and stitch",
                "inpaint crop and stitch",
                "full canvas inpaint",
                "gdh crop",
                "clothes swap crop",
                "background swap crop",
            ],
            is_output_node=False,
            enable_expand=False,
            inputs=[
                io.Image.Input(
                    "image",
                    tooltip="Photo to paste back into. Wire original_image from GDH Image Loader, or Step 1's stitched output.",
                ),
                io.Mask.Input(
                    "mask",
                    tooltip="Finished mask from GDH Mask Prep. Used as-is for the paste alpha.",
                ),
                io.Combo.Input(
                    "mode",
                    options=list(MODES),
                    default=DEFAULT_MODE,
                    tooltip="Crop & Stitch crops around the mask (clothes swap). Full Canvas keeps the whole photo (background swap).",
                ),
                io.Int.Input(
                    "context",
                    default=50,
                    min=0,
                    max=400,
                    step=5,
                    tooltip="Extra surroundings on every side as a percent of the mask (or mask + context_mask) box size. Ignored in Full Canvas.",
                ),
                io.Combo.Input(
                    "target_size",
                    options=list(TARGET_SIZES),
                    default=DEFAULT_TARGET_SIZE,
                    tooltip=(
                        "SDXL (auto) picks the closest SDXL bucket in Crop & Stitch, or ~1 MP keeping "
                        "shape in Full Canvas. Keep size rounds to multiple_of without rescaling."
                    ),
                ),
                io.Mask.Input(
                    "context_mask",
                    optional=True,
                    tooltip="Optional region (such as face or hair) that stays inside the crop box without being repainted.",
                ),
                io.Int.Input(
                    "min_crop_size",
                    default=384,
                    min=64,
                    max=2048,
                    step=8,
                    advanced=True,
                    tooltip="Smallest crop box side in photo pixels. Stops tiny masks from being blown up too far.",
                ),
                io.Combo.Input(
                    "resize_method",
                    options=list(RESIZE_METHODS),
                    default=DEFAULT_RESIZE_METHOD,
                    advanced=True,
                    tooltip="Resampler used when scaling up (scaling down always uses area averaging).",
                ),
                io.Combo.Input(
                    "edge_fill",
                    options=list(EDGE_FILLS),
                    default=DEFAULT_EDGE_FILL,
                    advanced=True,
                    tooltip="How to fill strips when the crop box overhangs the photo edge (never pasted back).",
                ),
                io.Combo.Input(
                    "batch_mode",
                    options=list(BATCH_MODES),
                    default=DEFAULT_BATCH_MODE,
                    advanced=True,
                    tooltip=(
                        "per image crops each frame around its own mask; shared box uses one union "
                        "box across the batch (forced when target_size is Keep size)."
                    ),
                ),
                io.Float.Input(
                    "bbox_threshold",
                    default=0.05,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    round=0.01,
                    display_mode=io.NumberDisplay.number,
                    advanced=True,
                    tooltip="Mask values at or below this are ignored when finding the crop box (never alters the mask).",
                ),
                io.Combo.Input(
                    "multiple_of",
                    options=list(MULTIPLE_OF_OPTIONS),
                    default=DEFAULT_MULTIPLE_OF,
                    advanced=True,
                    tooltip="Rounds output sides when target_size is Keep size or in Full Canvas mode.",
                ),
                io.Combo.Input(
                    "on_empty_mask",
                    options=list(ON_EMPTY_MASK_OPTIONS),
                    default=DEFAULT_ON_EMPTY_MASK,
                    advanced=True,
                    tooltip="What to do if a frame has no mask above bbox_threshold: error or fall back to Full Canvas.",
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="cropped_image",
                    tooltip="Cropped and scaled image ready for the sampler [B, h, w, C].",
                ),
                io.Mask.Output(
                    display_name="cropped_mask",
                    tooltip="Cropped and scaled mask matching cropped_image [B, h, w].",
                ),
                _STITCH_TYPE.Output(
                    display_name="stitch",
                    tooltip="Stitch payload carrying the original photo, full mask, and box metadata.",
                ),
                io.Image.Output(
                    display_name="preview",
                    tooltip="Full photo with the mask tinted and the crop box outlined [B, H, W, 3].",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        image,
        mask,
        mode,
        context,
        target_size,
        min_crop_size,
        resize_method,
        edge_fill,
        batch_mode,
        bbox_threshold,
        multiple_of,
        on_empty_mask,
        context_mask=None,
    ) -> io.NodeOutput:
        """Crop & scale image and mask, returning the stitch payload and preview."""
        cropped_img, cropped_msk, stitch, preview = crop_for_inpaint(
            image,
            mask,
            mode=mode,
            context=context,
            target_size=target_size,
            context_mask=context_mask,
            min_crop_size=min_crop_size,
            resize_method=resize_method,
            edge_fill=edge_fill,
            batch_mode=batch_mode,
            bbox_threshold=bbox_threshold,
            multiple_of=multiple_of,
            on_empty_mask=on_empty_mask,
        )
        return io.NodeOutput(cropped_img, cropped_msk, stitch, preview)


class GDHInpaintStitch(io.ComfyNode):
    """Paste a sampled crop back into the untouched full-resolution original photo."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define V3 inputs, outputs, and metadata for ComfyUI."""
        return io.Schema(
            node_id="GDH_InpaintStitch",
            display_name="GDH Inpaint Stitch",
            category="GDH/Inpaint",
            description=(
                "Paste the sampler result back into the full-resolution original photo using the "
                "stitch wire from GDH Inpaint Crop. Pixels outside the mask stay bit-for-bit identical."
            ),
            search_aliases=[
                "inpaint stitch",
                "stitch",
                "paste back",
                "crop and stitch",
                "gdh stitch",
            ],
            is_output_node=False,
            enable_expand=False,
            inputs=[
                io.Image.Input(
                    "image",
                    tooltip="Decoded sampler output at the crop size.",
                ),
                _STITCH_TYPE.Input(
                    "stitch",
                    tooltip="Stitch wire from GDH Inpaint Crop.",
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="image",
                    tooltip="Full-resolution photo with the inpainted region pasted back [B, H, W, C].",
                ),
                io.Mask.Output(
                    display_name="mask",
                    tooltip="Full-size paste mask for chaining or comparison [B, H, W].",
                ),
            ],
        )

    @classmethod
    def execute(cls, image, stitch) -> io.NodeOutput:
        """Paste the sampled image back into the original photo."""
        stitched, full_mask = stitch_inpaint(image, stitch)
        return io.NodeOutput(stitched, full_mask)
