# ComfyUI Tensor & Data Contracts

Follow these exact shapes, dtypes, and mutation rules in every `core/` helper and `nodes/` wrapper.

## 1. `IMAGE`

- **Type:** `torch.Tensor`
- **Shape:** `[B, H, W, C]` (Batch, Height, Width, Channels)
- **Dtype & Range:** `torch.float32`, normalized to `[0.0, 1.0]`
- **Channels (`C`):** Usually `3` (RGB), sometimes `4` (RGBA) — always check `image.shape[-1]` and preserve alpha (`[..., 3:4]`) when doing color adjustments unless intentionally editing alpha.
- **Batch rule:** `B` can be `1` or `> 1` (animations, batched generations). Always operate across the `B` dimension or loop cleanly over `B`, and always test with `B >= 2`.
- **Resizing pattern (ComfyUI standard):**
  ```python
  import comfy.utils

  # [B, H, W, C] -> [B, C, H, W] -> upscale -> [B, H, W, C]
  samples = image.movedim(-1, 1)
  resized = comfy.utils.common_upscale(samples, width, height, "bilinear", "disabled")
  out = resized.movedim(1, -1)
  ```

## 2. `MASK`

- **Type:** `torch.Tensor`
- **Shape:** `[B, H, W]` (3D — **always keep the leading batch dimension**, even when `B == 1`)
- **Dtype & Range:** `torch.float32`, values in `[0.0, 1.0]`
- **Common trap:** Do not call `.squeeze()` with no arguments on a `[1, H, W]` mask—it drops `B` and turns it into `[H, W]`, which breaks downstream nodes expecting `[B, H, W]`. Use `reshape` or `unsqueeze(0)` if needed.
- **Converting `IMAGE` <-> `MASK`:**
  - `MASK` `[B, H, W]` -> grayscale `IMAGE` `[B, H, W, 3]`: `mask.unsqueeze(-1).repeat(1, 1, 1, 3)`
  - `IMAGE` `[B, H, W, C]` -> `MASK` `[B, H, W]`: extract channel or luminance while keeping `[B, H, W]` shape.

## 3. `LATENT`

- **Type:** `dict`
- **Required key:** `"samples"` (`torch.Tensor` of shape `[B, C, H, W]`, e.g., 4 or 16 channels at 1/8th spatial resolution)
- **Optional keys:** `"noise_mask"`, `"batch_index"`, etc.
- **CRITICAL RULE — Never mutate in place:**
  ```python
  out = latent.copy()
  out["samples"] = new_samples
  return io.NodeOutput(out)
  ```
  Mutating `latent["samples"] = ...` directly corrupts ComfyUI's execution cache for upstream nodes.

## 4. PIL / NumPy Interop & Device Safety

- ComfyUI tensors may live on CPU or CUDA depending on the node. Keep pure PyTorch ops on `image.device` (`torch.zeros_like(image)`, `tensor.to(image.device)`).
- If you must move to CPU/NumPy/PIL (e.g., for Pillow filters):
  1. Remember ComfyUI `IMAGE` is **RGB**, whereas OpenCV is **BGR**.
  2. Loop over each item in batch `B` (`for i in range(image.shape[0]):`).
  3. Clamp to `[0.0, 1.0]`, scale `* 255.0`, convert to `uint8` on CPU for PIL, then convert back to `float32 / 255.0` and `.to(image.device, dtype=torch.float32)`.
