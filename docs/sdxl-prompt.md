# GDH SDXL Prompt

`GDH_SDXLPrompt` — category `GDH/Conditioning`

Turns one pass's prompt into SDXL **positive and negative** conditioning in a single node. It handles optional scene and style suffixes and ready-made quality and negative presets. Its size conditioning **automatically matches the latent being sampled**, so it stays correct when you change resolution presets, feed an external latent, or sample a crop. Replaces two `CLIP Text Encode (SDXL)` nodes and negative-prompt boilerplate.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `clip` | `CLIP` | — | From `GDH SDXL Loader`. CLIP skip and LoRAs are already applied there and are not applied again. |
| `prompt` | text (multiline) | empty | What this pass should create. Put the most important words first. Supports `(word:1.2)` weights, `\(` `\)` escapes, `embedding:name` and `{a\|b}` choices. |
| `scene` | text (single line) | empty | Optional scene or background text, added after `prompt`. |
| `style` | text (single line) | empty | Optional style text, added after `scene`. |
| `quality_preset` | combo | `None` | `None`, `Photo`, `Pony`, `Illustrious`. See [Presets](#presets). |
| `negative_prompt` | text (multiline) | empty | Things to avoid, placed before the negative preset. |
| `negative_preset` | combo | `Standard` | `None`, `Standard`, `Photo`, `Pony`, `Illustrious`. |
| `size_conditioning` *(advanced)* | dynamic combo | `Auto (match latent)` | `Auto (match latent)` or `Custom` (reveals the six inputs below). |
| `original_width` *(Custom only)* | int, `16`..`16384`, step `8` | `1024` | Source width. Higher than the target nudges toward high-resolution detail. |
| `original_height` *(Custom only)* | int, `16`..`16384`, step `8` | `1024` | Source height. Higher than the target nudges toward high-resolution detail. |
| `crop_left` *(Custom only)* | int, `0`..`16384`, step `8` | `0` | Must be smaller than `original_width`. |
| `crop_top` *(Custom only)* | int, `0`..`16384`, step `8` | `0` | Must be smaller than `original_height`. |
| `target_width` *(Custom only)* | int, `16`..`16384`, step `8` | `1024` | Should equal your latent width. |
| `target_height` *(Custom only)* | int, `16`..`16384`, step `8` | `1024` | Should equal your latent height. |
| `zero_empty_negative` *(advanced)* | boolean (`zero out`/`encode empty`) | `encode empty` (`false`) | Only matters when `negative_preset` is `None` and `negative_prompt` is empty (does nothing with the default `Standard` preset). |

*(advanced)* inputs sit in the node's advanced section. They are always visible if the ComfyUI setting **Always show advanced widgets** is on.

## Outputs

| Output | Meaning |
| --- | --- |
| `positive` | Positive `CONDITIONING`. Wire to the sampler's `positive`. |
| `negative` | Negative `CONDITIONING`. Wire to the sampler's `negative`. |
| `positive_text` | The exact positive text that was encoded. |
| `negative_text` | The exact negative text that was encoded (empty if none). |

## How the text is put together

```
positive = [quality tags if Pony/Illustrious] , prompt , scene , style , [quality tags if Photo]
negative = [preset if Pony] , negative_prompt , [preset otherwise]
```

- Each part is trimmed of surrounding spaces and stray leading or trailing commas. Empty parts are skipped, and parts are joined with `, `.
- Nothing **inside** your text is changed: weights, parentheses, escapes, embeddings and line breaks stay exactly as typed. Tags are never de-duplicated.
- Check `positive_text` / `negative_text` to see the final result.

### Why order matters

SDXL takes its overall look (the "pooled" vector) from the **first ~75 tokens** of the positive, from its larger text encoder only. Text after that still guides details but no longer shapes the overall image. So:

- `prompt` comes first, followed by the shared `scene` and `style`.
- If the positive runs past ~75 tokens, the console shows a warning naming which parts (`scene`, `style`, quality tags) start after that point. Shorten the prompt or move key words earlier. A long `prompt` with nothing after it does not warn.

### Parentheses warning

ComfyUI's weight syntax breaks quietly on a stray `)`: every weight **after** it is ignored, including weights in text this node appends. If any part has unbalanced parentheses, the console warns and names the field. Escape literal parentheses as `\(` and `\)`.

The check runs on each field separately, so a weight that opens in one field and closes in another (for example `(red dress` in `prompt` and `on a beach:1.2)` in `scene`) is reported as unbalanced even though the joined text is fine. Keep each weight inside a single field to avoid the warning.

## Presets

All preset text is original to this pack and contains no weights or parentheses.

| Quality preset | Placed | Use with | Text added |
| --- | --- | --- | --- |
| `None` | — | SDXL base and most photo models (default). | — |
| `Photo` | end | Photographic models when you want a little extra crispness. | `high quality photo, natural lighting, sharp focus, fine detail` |
| `Pony` | start | Pony-family models (score tags). | `score_9, score_8_up, score_7_up` |
| `Illustrious` | start | Illustrious / NoobAI-family models. | `masterpiece, best quality, very aesthetic, absurdres` |

| Negative preset | Placed | Use with | Text added |
| --- | --- | --- | --- |
| `None` | — | Only your own `negative_prompt`. | — |
| `Standard` | end | Most SDXL models (default). | `lowres, blurry, jpeg artifacts, watermark, signature, text, logo, worst quality, low quality` |
| `Photo` | end | Photo restyles: also avoids drawn, anime and CGI looks. | Standard + `cartoon, anime, illustration, painting, 3d render, cgi, plastic skin, oversaturated` |
| `Pony` | start | Pony-family models. | `score_4, score_5, score_6, lowres, blurry, watermark, text` |
| `Illustrious` | end | Illustrious / NoobAI-family models. | `worst quality, low quality, lowres, bad anatomy, bad hands, jpeg artifacts, watermark, signature` |

If a future pack update renames a preset, saved workflows keep working through an alias table. A removed name gives a clear error naming the input, not "Value not in list".

## Size conditioning

SDXL is trained with the image's original size, crop offset and target size as extra signals.

- **`Auto (match latent)` (default, recommended):** the node writes no size values. ComfyUI then fills them in at sampling time from the latent actually being sampled: original = target = latent size, crop = 0. This stays correct when you switch `GDH SDXL KSampler` presets, wire in an external latent, or sample a **crop** in an inpaint crop-and-stitch workflow.
- **`Custom`:** writes your six numbers to **both** positive and negative. Use it only on purpose, for example an `original` size larger than the target to nudge toward high-resolution detail. Fixed numbers go stale when the latent size changes, and they are **wrong for crop-and-stitch inpainting**, where the sampled latent is the crop, not the full image.

> Core `CLIP Text Encode (SDXL)` always writes 1024×1024 by default. On a portrait 832×1216 latent that tells SDXL the wrong shape. `Auto` avoids this without any wiring.

## Empty negative

When the final negative text is empty (negative preset `None` and an empty `negative_prompt`):

- `encode empty` (default) encodes empty text, the same as ComfyUI's text-encode nodes.
- `zero out` sends all-zero negative conditioning (same shape, size values kept). This is what the diffusers SDXL pipeline does when no negative prompt is given. Try it with a fixed seed; it can change contrast and saturation.

## Recipes

### Plain txt2img

1. `GDH SDXL Loader` → `CLIP` → `GDH SDXL Prompt` → `positive` / `negative` → `GDH SDXL KSampler`.
2. Type a `prompt`, leave everything else at its defaults, and pick any resolution preset on the sampler. Size conditioning follows automatically.

### Three-pass photo restyle (Background → Clothes → Style)

Use **one `GDH SDXL Prompt` per pass**, all fed by the same `CLIP`:

| Pass | `prompt` | `scene` | `style` |
| --- | --- | --- | --- |
| Background | short pass instruction (or empty) | the new background | shared style |
| Clothes | the new outfit | same scene | same style |
| Style | optional extra detail | same scene | same style |

Wire the **same** scene text and the **same** style text into all three nodes (for example from one primitive or text node) so the passes agree. Keep each `prompt` short so `scene` and `style` stay within the first ~75 tokens.

### Pony / Illustrious models

Set `quality_preset` and `negative_preset` to the matching family. Quality tags are placed at the start of the positive, where these models expect them (Pony negative tags also go at the start; Illustrious negative tags go at the end). Set CLIP skip on `GDH SDXL Loader` (usually `-2`), not here.

## Bypass and API use

- The node has no conditioning input, so **bypassing** it leaves the sampler without `positive`/`negative`. To turn presets off, set them to `None` instead.
- In API prompts, `size_conditioning` takes the option key (`"Auto (match latent)"` or `"Custom"`). With `Custom`, the six nested values are supplied alongside it, the same way `GDH SDXL KSampler`'s `latent_resolution` works.
- `{a|b}` choices are expanded by the ComfyUI frontend in typed widget text only. Text wired in from another node is used as-is.
