"""Image tensor operations for GDH Nodes."""

import torch


def invert_image(image: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Blend an image batch with its color-inverted version without mutating the input.

    Expects a ComfyUI IMAGE tensor of shape ``[B, H, W, C]`` with values in ``[0.0, 1.0]``.
    For 4-channel RGBA images, only the RGB channels are inverted; alpha is preserved.
    """
    if image.ndim != 4:
        raise ValueError(
            f"Expected 4D IMAGE tensor [B, H, W, C], got shape {tuple(image.shape)}"
        )

    alpha = max(0.0, min(1.0, float(strength)))
    if alpha == 0.0:
        return image.clamp(0.0, 1.0).clone()

    channels = image.shape[-1]
    if channels == 4:
        rgb = image[..., :3]
        inverted_rgb = 1.0 - rgb
        blended_rgb = rgb * (1.0 - alpha) + inverted_rgb * alpha
        result = torch.cat([blended_rgb, image[..., 3:4]], dim=-1)
    else:
        inverted = 1.0 - image
        result = image * (1.0 - alpha) + inverted * alpha

    return result.clamp(0.0, 1.0)
