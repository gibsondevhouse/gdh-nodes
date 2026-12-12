"""Starter example V3 nodes for GDH Nodes."""

from comfy_api.latest import io

from ..core.image_ops import invert_image


class GDHExampleInvert(io.ComfyNode):
    """Starter example node that blends an image with its inverted colors."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define inputs, outputs, and metadata for ComfyUI."""
        return io.Schema(
            node_id="GDH_ExampleInvert",
            display_name="GDH Example Invert",
            category="GDH/Examples",
            is_dev_only=True,
            is_deprecated=True,
            description=(
                "Starter example node that blends an image with its inverted colors "
                "(preserving alpha on RGBA images)."
            ),
            search_aliases=["gdh invert", "example invert"],
            inputs=[
                io.Image.Input(
                    "image",
                    tooltip="Input image batch [B, H, W, C] in range 0..1.",
                ),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="0.0 = original image, 1.0 = fully inverted.",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
            ],
        )

    @classmethod
    def execute(cls, image, strength) -> io.NodeOutput:
        """Run the image inversion helper and return the result."""
        result = invert_image(image, strength)
        return io.NodeOutput(result)
