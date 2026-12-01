# ComfyUI V3 API Cheatsheet (`comfy_api.latest`)

Verified against ComfyUI Desktop (`resources/ComfyUI/comfy_api/latest/_io.py`, `_ui.py`, `__init__.py`).

## Imports

```python
from typing_extensions import override
from comfy_api.latest import ComfyExtension, ComfyAPI, io, ui
```

(`IO` and `UI` are uppercase aliases for `io` and `ui`.)

## Node Lifecycle (`io.ComfyNode`)

All methods are `@classmethod` — nodes are stateless and cloned per execution:

- `define_schema(cls) -> io.Schema` *(required)*
- `execute(cls, **kwargs) -> io.NodeOutput` *(required; may be `def` or `async def`)*
- `validate_inputs(cls, **kwargs) -> bool | str` *(optional; return `True` if valid or a human-readable error `str`; runs before `check_lazy_status`)*
- `fingerprint_inputs(cls, **kwargs) -> Any` *(optional; V3 replacement for `IS_CHANGED`; identical return value = cache hit)*
- `check_lazy_status(cls, **kwargs) -> list[str]` *(optional; return list of lazy input IDs that must be evaluated; connected-but-unevaluated inputs arrive as `None`. Use `MISSING = object()` as default to tell unconnected inputs apart from unevaluated `None`)*
- `cls.hidden` *(populated at runtime when `hidden=[...]` is declared in `Schema`)*

## `io.Schema(...)` Fields

- **Identity & Discovery:**
  - `node_id: str` — Globally unique ID (use `"GDH_..."`).
  - `display_name: str = None`
  - `category: str = "sd"` (use `"GDH/..."`).
  - `description: str = ""`
  - `search_aliases: list[str]`
  - `essentials_category: str | None = None`
- **Ports & Hidden:**
  - `inputs: list[Input]`
  - `outputs: list[Output]`
  - `hidden: list[io.Hidden]` (`unique_id`, `prompt`, `extra_pnginfo`, `dynprompt`, `auth_token_comfy_org`, `api_key_comfy_org`)
- **Behavior Flags:**
  - `is_output_node: bool = False` *(required for Save/Preview output nodes; automatically adds `Hidden.prompt` and `Hidden.extra_pnginfo`)*
  - `is_input_list: bool = False`
  - `not_idempotent: bool = False` *(disables caching across calls)*
  - `enable_expand: bool = False` *(allows returning `NodeOutput(..., expand=...)`)*
  - `accept_all_inputs: bool = False`
  - `is_deprecated: bool = False`
  - `is_experimental: bool = False`
  - `is_dev_only: bool = False`

## `io.NodeOutput(...)`

```python
return io.NodeOutput(out1, out2)
return io.NodeOutput(img, ui=ui.PreviewImage(img, cls=cls))
return io.NodeOutput(block_execution="Skipped because mask was empty.")
```

## Verified `io` Input / Output Types

Use `io.<Type>.Input("id", ...)` and `io.<Type>.Output(display_name="...")`:

- **Primitives & Widgets:**
  - `io.Boolean.Input("flag", default=True, label_on="Enabled", label_off="Disabled")`
  - `io.Int.Input("count", default=1, min=0, max=4096, step=1, display_mode=io.NumberDisplay.number, control_after_generate=False)`
  - `io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.01, round=0.001, display_mode=io.NumberDisplay.slider)`
  - `io.String.Input("text", default="", multiline=False, placeholder="...", dynamic_prompts=True)`
  - `io.Combo.Input("mode", options=["a", "b"], default="a")` *(also accepts `Enum` subclasses, `upload=io.UploadType.image|audio|video`, `image_folder=io.FolderType.input`)*
  - `io.Color.Input(...)`, `io.BoundingBox.Input(...)`, `io.Curve.Input(...)`
  - Common input kwargs: `display_name`, `optional`, `tooltip`, `lazy`, `default`, `socketless`, `force_input`, `raw_link`, `advanced`.
- **ComfyUI Pipeline Types:**
  - `io.Image`, `io.Mask`, `io.Latent`, `io.Conditioning`, `io.Model`, `io.Clip`, `io.Vae`
  - `io.ControlNet`, `io.Sampler`, `io.Sigmas`, `io.Noise`, `io.Guider`
  - `io.ClipVision`, `io.ClipVisionOutput`, `io.StyleModel`, `io.Gligen`, `io.UpscaleModel`, `io.LatentUpscaleModel`
  - `io.Audio`, `io.Video`, `io.SVG`, `io.LoraModel`, `io.Hooks`, `io.HookKeyframes`
  - `io.Mesh`, `io.Voxel`, `io.File3DAny`, `io.AnyType` (`"*"`), `io.Custom("MY_CUSTOM_TYPE")`
- **Dynamic & Polymorphic Inputs:**
  - `io.MultiType.Input("input_id", types=[io.Image, io.Mask])`
  - `io.MatchType` with `template = io.MatchType.Template("t", allowed_types=io.MatchType.Template.ANY)`
  - `io.Autogrow.Input("items", template=io.Autogrow.TemplatePrefix(io.Image.Input("image"), prefix="image_", min=1, max=8))` *(received in `execute` as `dict[str, Any]`)*
  - `io.DynamicCombo.Input("mode", options=[io.DynamicCombo.Option("a", inputs=[...])])` *(received in `execute` as a `dict`)*

## `ui` Output Helpers (`comfy_api.latest.ui`)

- `ui.PreviewImage(images, cls=cls)` / `ui.PreviewMask(mask, cls=cls)` / `ui.PreviewText(text)`
- `ui.PreviewAudio(audio, cls=cls)` / `ui.PreviewVideo(video)` / `ui.PreviewUI3D(...)`
- `ui.ImageSaveHelper.get_save_images_ui(images, filename_prefix=..., cls=cls)` *(with `is_output_node=True`)*

## Progress Reporting

```python
ComfyAPI().execution.set_progress(value=step, max_value=total)
```
