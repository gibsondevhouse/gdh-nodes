"""V3 image loader node for GDH Nodes."""

from __future__ import annotations

import os

import folder_paths
from comfy_api.latest import io

from ..core.image_loader import (
    DEFAULT_MULTIPLE,
    DEFAULT_RESIZE,
    MULTIPLES,
    RESIZE_MODES,
    display_stem,
    file_fingerprint,
    load_image_file,
)


def _to_intermediate(tensor):
    """Follow ComfyUI's intermediate device and dtype, as core Load Image does."""
    import comfy.model_management as mm

    return tensor.to(device=mm.intermediate_device(), dtype=mm.intermediate_dtype())


def _allowed_dirs() -> list[str]:
    """Folders an image may be read from (the same three ComfyUI's own loader uses)."""
    return [
        folder_paths.get_input_directory(),
        folder_paths.get_temp_directory(),
        folder_paths.get_output_directory(),
    ]


def _image_files() -> list[str]:
    """Image files in the input folder, as ComfyUI's own loader lists them."""
    input_dir = folder_paths.get_input_directory()
    files = [name for name in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, name))]
    return sorted(folder_paths.filter_files_content_types(files, ["image"]))


class GDHImageLoader(io.ComfyNode):
    """Load a photo upright, with a size-matched mask and an optional SDXL resize."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define V3 inputs, outputs, and metadata for ComfyUI."""
        return io.Schema(
            node_id="GDH_ImageLoader",
            display_name="GDH Image Loader",
            category="GDH/Loaders",
            description=(
                "Loads a photo rotated upright (EXIF) with a mask from its transparent or "
                "MaskEditor-painted area that always matches the image size. Outputs width, "
                "height and filename, with an optional SDXL resize (about 1 MP, sides in "
                "multiples of 64) that keeps the original image for paste-back."
            ),
            search_aliases=[
                "load image",
                "LoadImage",
                "image loader",
                "open image",
                "upload image",
                "load photo",
                "photo",
                "input image",
                "load mask",
                "LoadImageMask",
                "mask editor",
                "painted mask",
                "exif rotate",
                "resize sdxl",
                "scale to megapixels",
                "ImageScaleToTotalPixels",
                "image size",
                "gdh image",
            ],
            is_output_node=False,
            enable_expand=False,
            inputs=[
                io.Combo.Input(
                    "image",
                    options=_image_files(),
                    upload=io.UploadType.image,
                    image_folder=io.FolderType.input,
                    tooltip=(
                        "Photo to load. Upload one, or right-click the node and open it in the "
                        "MaskEditor to paint the area you want repainted."
                    ),
                ),
                io.Combo.Input(
                    "resize",
                    options=list(RESIZE_MODES),
                    default=DEFAULT_RESIZE,
                    tooltip=(
                        "Off keeps the photo's own size. SDXL (~1 MP) scales to about one "
                        "megapixel, the size SDXL works best at; original_image keeps the full "
                        "size for paste-back."
                    ),
                ),
                io.Combo.Input(
                    "multiple_of",
                    options=list(MULTIPLES),
                    default=DEFAULT_MULTIPLE,
                    advanced=True,
                    tooltip=(
                        "Round each side to a multiple of this when resizing. Keep 64 for SDXL. "
                        "Only used when resize is on."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="image",
                    tooltip="Upright RGB photo [1, H, W, 3], at the SDXL size when resize is on.",
                ),
                io.Mask.Output(
                    display_name="mask",
                    tooltip=(
                        "Transparent or painted area as a mask [1, H, W], same size as image. "
                        "All zeros when nothing is painted. Wire it to Mask Prep."
                    ),
                ),
                io.Int.Output(display_name="width", tooltip="Width of image in pixels."),
                io.Int.Output(display_name="height", tooltip="Height of image in pixels."),
                io.String.Output(
                    display_name="filename",
                    tooltip="File name without folder or extension. Use it as a Save Image prefix.",
                ),
                io.Image.Output(
                    display_name="original_image",
                    tooltip=(
                        "Upright photo at its original size, for paste-back. Same as image when "
                        "resize is off."
                    ),
                ),
            ],
        )

    @classmethod
    def validate_inputs(cls, image=None) -> bool | str:
        """Accept ComfyUI's ``name [input]`` form and name the input when the file is gone.

        Naming ``image`` here skips ComfyUI's own "Value not in list" check, which
        rejects MaskEditor's annotated file names. A linked value is ``None`` here and
        is checked again in ``execute``.
        """
        if image is None:
            return True
        if not folder_paths.exists_annotated_filepath(image):
            return f"image: file not found: {image}. Pick an image from the list or upload one."
        return True

    @classmethod
    def fingerprint_inputs(cls, image=None, **kwargs) -> str:
        """Cache key is the file's content, so a MaskEditor repaint re-runs and nothing else does."""
        if image is None or not folder_paths.exists_annotated_filepath(image):
            return "missing"
        return file_fingerprint(folder_paths.get_annotated_filepath(image))

    @classmethod
    def execute(cls, image, resize=DEFAULT_RESIZE, multiple_of=DEFAULT_MULTIPLE) -> io.NodeOutput:
        """Load, rotate, split the mask, and optionally resize."""
        if not folder_paths.exists_annotated_filepath(image):
            raise ValueError(f"image: file not found: {image}. Pick an image from the list or upload one.")
        loaded = load_image_file(
            folder_paths.get_annotated_filepath(image),
            resize=resize,
            multiple_of=multiple_of,
            allowed_dirs=_allowed_dirs(),
        )
        place = _to_intermediate
        return io.NodeOutput(
            place(loaded.image),
            place(loaded.mask),
            loaded.width,
            loaded.height,
            display_stem(image),
            place(loaded.original_image),
        )
