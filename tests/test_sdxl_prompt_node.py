"""Unit tests for the GDH SDXL Prompt V3 node (schema, execute, validation)."""

import importlib.util
import os
import sys
import unittest
from unittest.mock import patch

import torch
from comfy_api.latest import io

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.sdxl_ksampler import (  # noqa: E402
    MAX_RESOLUTION,
    MIN_RESOLUTION,
    RESOLUTION_STEP,
)
from gdh_nodes.core.sdxl_prompt import (  # noqa: E402
    NEGATIVE_PRESETS,
    QUALITY_PRESETS,
    SIZE_AUTO,
    SIZE_CUSTOM,
)
from gdh_nodes.nodes import ALL_NODES  # noqa: E402
from gdh_nodes.nodes.prompt_nodes import GDHSDXLPrompt  # noqa: E402


def _input_by_id(schema, input_id):
    for schema_input in schema.inputs:
        if schema_input.id == input_id:
            return schema_input
    raise AssertionError(f"input {input_id!r} not found in schema")


class TestSDXLPromptSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = GDHSDXLPrompt.GET_SCHEMA()

    def test_registered(self):
        self.assertIn(GDHSDXLPrompt, ALL_NODES)

    def test_identity(self):
        self.assertEqual(self.schema.node_id, "GDH_SDXLPrompt")
        self.assertEqual(self.schema.display_name, "GDH SDXL Prompt")
        self.assertEqual(self.schema.category, "GDH/Conditioning")
        self.assertTrue(self.schema.description)
        for alias in ("cliptextencodesdxl", "clip text encode sdxl", "negative prompt", "sdxl prompt"):
            self.assertIn(alias, self.schema.search_aliases)
        self.assertFalse(self.schema.is_output_node)

    def test_input_order_is_stable(self):
        self.assertEqual(
            [inp.id for inp in self.schema.inputs],
            [
                "clip",
                "prompt",
                "scene",
                "style",
                "quality_preset",
                "negative_prompt",
                "negative_preset",
                "size_conditioning",
                "zero_empty_negative",
            ],
        )

    def test_outputs(self):
        self.assertEqual(
            [output.display_name for output in self.schema.outputs],
            ["positive", "negative", "positive_text", "negative_text"],
        )
        self.assertEqual(
            [output.get_io_type() for output in self.schema.outputs],
            ["CONDITIONING", "CONDITIONING", "STRING", "STRING"],
        )
        for output in self.schema.outputs:
            self.assertTrue(output.tooltip, output.display_name)

    def test_text_inputs(self):
        for input_id, multiline in (
            ("prompt", True),
            ("scene", False),
            ("style", False),
            ("negative_prompt", True),
        ):
            with self.subTest(input=input_id):
                inp = _input_by_id(self.schema, input_id)
                self.assertIsInstance(inp, io.String.Input)
                self.assertEqual(bool(inp.multiline), multiline)
                self.assertTrue(inp.dynamic_prompts)
                self.assertEqual(inp.default, "")
                self.assertTrue(inp.placeholder)
                self.assertFalse(inp.advanced)

    def test_preset_combos(self):
        quality = _input_by_id(self.schema, "quality_preset")
        self.assertEqual(quality.options, list(QUALITY_PRESETS))
        self.assertEqual(quality.default, "None")
        negative = _input_by_id(self.schema, "negative_preset")
        self.assertEqual(negative.options, list(NEGATIVE_PRESETS))
        self.assertEqual(negative.default, "Standard")

    def test_size_conditioning_dynamic_combo(self):
        size = _input_by_id(self.schema, "size_conditioning")
        self.assertIsInstance(size, io.DynamicCombo.Input)
        self.assertEqual([opt.key for opt in size.options], [SIZE_AUTO, SIZE_CUSTOM])
        self.assertEqual(size.options[0].inputs, [])
        custom = size.options[1].inputs
        self.assertEqual(
            [inp.id for inp in custom],
            ["original_width", "original_height", "crop_left", "crop_top", "target_width", "target_height"],
        )
        for inp in custom:
            with self.subTest(input=inp.id):
                self.assertTrue(inp.tooltip)
                self.assertEqual(inp.max, MAX_RESOLUTION)
                self.assertEqual(inp.step, RESOLUTION_STEP)
                if inp.id.startswith("crop_"):
                    self.assertEqual((inp.default, inp.min), (0, 0))
                else:
                    self.assertEqual((inp.default, inp.min), (1024, MIN_RESOLUTION))

    def test_advanced_flags(self):
        self.assertTrue(_input_by_id(self.schema, "size_conditioning").as_dict().get("advanced"))
        zero = _input_by_id(self.schema, "zero_empty_negative")
        self.assertTrue(zero.advanced)
        self.assertIs(zero.default, False)
        for input_id in ("clip", "prompt", "scene", "style", "quality_preset", "negative_prompt", "negative_preset"):
            self.assertFalse(_input_by_id(self.schema, input_id).as_dict().get("advanced"), input_id)

    def test_every_input_has_tooltip(self):
        for inp in self.schema.inputs:
            self.assertTrue(inp.tooltip, f"{inp.id} is missing a tooltip")

    def test_preset_tooltips_name_every_option(self):
        for input_id, presets in (("quality_preset", QUALITY_PRESETS), ("negative_preset", NEGATIVE_PRESETS)):
            tooltip = _input_by_id(self.schema, input_id).tooltip
            for name in presets:
                self.assertIn(name, tooltip, f"{input_id} tooltip never mentions {name}")

    def test_zero_out_tooltip_names_when_it_applies(self):
        tooltip = _input_by_id(self.schema, "zero_empty_negative").tooltip
        self.assertIn("negative_preset None", tooltip)
        self.assertIn("empty negative_prompt", tooltip)

    def test_v1_serialization_smoke(self):
        input_types = GDHSDXLPrompt.INPUT_TYPES()
        self.assertIn("size_conditioning", input_types["required"])
        self.assertEqual(input_types["required"]["size_conditioning"][1].get("advanced"), True)
        self.assertIn("clip", input_types["required"])


class FakeClip:
    """Stands in for ComfyUI's CLIP: 10 words per 77-token chunk, fresh tensors per encode."""

    WORDS_PER_CHUNK = 10

    def __init__(self, scheduled_entries=1):
        self.scheduled_entries = scheduled_entries
        self.tokenized = []
        self.add_dicts = []

    def tokenize(self, text):
        self.tokenized.append(text)
        words = [w for w in text.replace(",", " ").split() if w]
        chunks = max(1, -(-len(words) // self.WORDS_PER_CHUNK))
        return {"g": [[text]] * chunks, "l": [[text]] * chunks}

    def encode_from_tokens_scheduled(self, tokens, add_dict={}):  # noqa: B006 - mirrors ComfyUI
        self.add_dicts.append(add_dict)
        chunks = len(tokens["g"])
        out = []
        for index in range(self.scheduled_entries):
            extra = {} if self.scheduled_entries == 1 else {"clip_start_percent": index / self.scheduled_entries}
            pooled = {"pooled_output": torch.randn(1, 1280, dtype=torch.float16), **extra}
            pooled.update(add_dict)
            out.append([torch.randn(1, 77 * chunks, 2048, dtype=torch.float16), pooled])
        return out


SIZE_KEYS = {"width", "height", "crop_w", "crop_h", "target_width", "target_height"}


def _run(clip=None, **overrides):
    kwargs = {
        "clip": FakeClip() if clip is None else clip,
        "prompt": "woman in a red dress",
        "scene": "on a beach",
        "style": "film photo",
        "quality_preset": "None",
        "negative_prompt": "",
        "negative_preset": "Standard",
        "size_conditioning": {"size_conditioning": SIZE_AUTO},
        "zero_empty_negative": False,
    }
    kwargs.update(overrides)
    return GDHSDXLPrompt.execute(**kwargs)


_CORE_NODES = None


def _comfy_core_nodes():
    """Load ComfyUI's own ``nodes.py`` by path.

    Under unittest, ``import nodes`` finds this pack's ``nodes/`` package (the repo root is
    on ``sys.path``); inside ComfyUI it finds core ``nodes.py``. Tests swap the real module
    into ``sys.modules["nodes"]`` so ``_zero_out`` runs core ``ConditioningZeroOut``.
    """
    global _CORE_NODES
    if _CORE_NODES is None:
        for root in os.environ.get("PYTHONPATH", "").split(os.pathsep):
            path = os.path.join(root, "nodes.py")
            if root and os.path.isfile(path):
                spec = importlib.util.spec_from_file_location("comfy_core_nodes", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                _CORE_NODES = module
                break
        else:
            raise unittest.SkipTest("ComfyUI nodes.py not found on PYTHONPATH")
    return _CORE_NODES


CUSTOM_PAYLOAD = {
    "size_conditioning": SIZE_CUSTOM,
    "original_width": 1664,
    "original_height": 2432,
    "crop_left": 0,
    "crop_top": 0,
    "target_width": 832,
    "target_height": 1216,
}


class TestSDXLPromptExecute(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(sys.modules, {"nodes": _comfy_core_nodes()})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_outputs_in_order_with_texts(self):
        result = _run(quality_preset="Photo", negative_prompt="hats")
        positive, negative, positive_text, negative_text = result.args
        self.assertEqual(
            positive_text, "woman in a red dress, on a beach, film photo, " + QUALITY_PRESETS["Photo"].text
        )
        self.assertEqual(negative_text, "hats, " + NEGATIVE_PRESETS["Standard"].text)
        self.assertEqual(len(positive), 1)
        self.assertEqual(len(negative), 1)

    def test_encodes_the_composed_text(self):
        clip = FakeClip()
        result = _run(clip=clip, negative_prompt="hats")
        self.assertEqual(clip.tokenized[:2], [result.args[2], result.args[3]])

    def test_auto_writes_no_size_keys(self):
        positive, negative, *_ = _run().args
        for branch in (positive, negative):
            self.assertFalse(SIZE_KEYS & set(branch[0][1]))

    def test_custom_writes_six_keys_to_both_branches(self):
        positive, negative, *_ = _run(size_conditioning=CUSTOM_PAYLOAD).args
        for branch in (positive, negative):
            cond = branch[0][1]
            self.assertEqual(SIZE_KEYS & set(cond), SIZE_KEYS)
            self.assertEqual((cond["width"], cond["height"]), (1664, 2432))
            self.assertEqual((cond["target_width"], cond["target_height"]), (832, 1216))

    def test_branches_get_distinct_dicts(self):
        clip = FakeClip()
        positive, negative, *_ = _run(clip=clip, size_conditioning=CUSTOM_PAYLOAD).args
        self.assertIsNot(clip.add_dicts[0], clip.add_dicts[1])
        self.assertIsNot(positive[0][1], negative[0][1])
        positive[0][1]["width"] = 1
        self.assertEqual(negative[0][1]["width"], 1664)

    def test_zero_out_empty_negative(self):
        clip = FakeClip()
        _, negative, _, negative_text = _run(
            clip=clip, negative_preset="None", zero_empty_negative=True, size_conditioning=CUSTOM_PAYLOAD
        ).args
        self.assertEqual(negative_text, "")
        self.assertIn("", clip.tokenized)
        cond, extra = negative[0]
        self.assertEqual(tuple(cond.shape), (1, 77, 2048))
        self.assertEqual(cond.dtype, torch.float16)
        self.assertFalse(cond.any())
        self.assertEqual(tuple(extra["pooled_output"].shape), (1, 1280))
        self.assertFalse(extra["pooled_output"].any())
        self.assertEqual(SIZE_KEYS & set(extra), SIZE_KEYS)

    def test_zero_out_handles_scheduled_entries(self):
        _, negative, *_ = _run(
            clip=FakeClip(scheduled_entries=2), negative_preset="None", zero_empty_negative=True
        ).args
        self.assertEqual(len(negative), 2)
        for cond, extra in negative:
            self.assertFalse(cond.any())
            self.assertFalse(extra["pooled_output"].any())
            self.assertIn("clip_start_percent", extra)

    def test_zero_out_ignored_when_negative_has_text(self):
        _, negative, *_ = _run(negative_prompt="hats", negative_preset="None", zero_empty_negative=True).args
        self.assertTrue(negative[0][0].any())
        _, negative, *_ = _run(negative_preset="Standard", zero_empty_negative=True).args
        self.assertTrue(negative[0][0].any())

    def test_empty_negative_encoded_when_zero_out_off(self):
        clip = FakeClip()
        _, negative, *_ = _run(clip=clip, negative_preset="None").args
        self.assertEqual(clip.tokenized[1], "")
        self.assertTrue(negative[0][0].any())

    def test_scheduled_positive_passthrough(self):
        positive, *_ = _run(clip=FakeClip(scheduled_entries=2), size_conditioning=CUSTOM_PAYLOAD).args
        self.assertEqual(len(positive), 2)
        for _, extra in positive:
            self.assertEqual(extra["width"], 1664)

    def test_missing_clip(self):
        with self.assertRaises(ValueError) as ctx:
            GDHSDXLPrompt.execute(
                clip=None,
                prompt="a",
                scene="",
                style="",
                quality_preset="None",
                negative_prompt="",
                negative_preset="None",
                size_conditioning=SIZE_AUTO,
                zero_empty_negative=False,
            )
        self.assertTrue(str(ctx.exception).startswith("clip:"))

    def test_bad_inputs_name_the_field(self):
        cases = {
            "scene": {"scene": ["list", "of", "text"]},
            "negative_preset": {"negative_preset": "Gone"},
            "crop_left": {"size_conditioning": dict(CUSTOM_PAYLOAD, crop_left=1664)},
        }
        for field, overrides in cases.items():
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as ctx:
                    _run(**overrides)
                self.assertIn(field, str(ctx.exception))


class TestSDXLPromptValidation(unittest.TestCase):
    def test_known_and_unlinked_presets_pass(self):
        self.assertIs(GDHSDXLPrompt.validate_inputs(quality_preset="Pony", negative_preset="Photo"), True)
        self.assertIs(GDHSDXLPrompt.validate_inputs(), True)
        self.assertIs(GDHSDXLPrompt.validate_inputs(quality_preset=None, negative_preset="None"), True)

    def test_unknown_preset_names_input(self):
        message = GDHSDXLPrompt.validate_inputs(quality_preset="None", negative_preset="Old Name")
        self.assertIsInstance(message, str)
        self.assertTrue(message.startswith("negative_preset: 'Old Name' no longer exists."))
        message = GDHSDXLPrompt.validate_inputs(quality_preset="Gone")
        self.assertIn("quality_preset", message)

    def test_alias_accepted_in_validate_and_execute(self):
        from gdh_nodes.core import sdxl_prompt

        with patch.dict(sdxl_prompt.PRESET_ALIASES, {"Old Standard": "Standard"}):
            self.assertIs(GDHSDXLPrompt.validate_inputs(negative_preset="Old Standard"), True)
            result = _run(negative_preset="Old Standard")
        self.assertEqual(result.args[3], NEGATIVE_PRESETS["Standard"].text)


class TestSDXLPromptWarnings(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(sys.modules, {"nodes": _comfy_core_nodes()})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_clean_prompt_logs_nothing(self):
        with self.assertNoLogs(level="WARNING"):
            _run(prompt="(red dress:1.2), \\(logo\\)", quality_preset="Photo")

    def test_stray_paren_warning_names_field(self):
        with self.assertLogs(level="WARNING") as logs:
            _run(scene="beach :)")
        self.assertEqual(len(logs.output), 1)
        self.assertIn("GDH SDXL Prompt: scene: stray ')' at position 7", logs.output[0])
        self.assertIn("\\( or \\)", logs.output[0])

    def test_unclosed_paren_in_negative_warns(self):
        with self.assertLogs(level="WARNING") as logs:
            _run(negative_prompt="(blurry")
        self.assertIn("negative_prompt: unclosed '('", logs.output[0])

    def test_spill_warning_names_late_fields(self):
        prompt = " ".join(f"w{i}" for i in range(9))  # FakeClip: 10 words per chunk
        with self.assertLogs(level="WARNING") as logs:
            _run(prompt=prompt, scene="beach sand", style="film photo", quality_preset="Photo")
        self.assertEqual(len(logs.output), 1)
        self.assertIn("positive is 3 chunks", logs.output[0])
        self.assertIn("'style' and quality tags start after token 75", logs.output[0])

    def test_single_late_field_uses_singular(self):
        prompt = " ".join(f"w{i}" for i in range(10))
        with self.assertLogs(level="WARNING") as logs:
            _run(prompt=prompt, scene="beach", style="")
        self.assertIn("'scene' starts after token 75", logs.output[0])

    def test_long_prompt_alone_does_not_warn(self):
        prompt = " ".join(f"w{i}" for i in range(25))
        with self.assertNoLogs(level="WARNING"):
            _run(prompt=prompt, scene="", style="")

    def test_long_negative_does_not_warn(self):
        negative = " ".join(f"w{i}" for i in range(25))
        with self.assertNoLogs(level="WARNING"):
            _run(negative_prompt=negative)

    def test_everything_empty_logs_info(self):
        with self.assertLogs(level="INFO") as logs:
            _run(prompt="", scene="", style="", negative_preset="None")
        self.assertIn("both empty", logs.output[0])


if __name__ == "__main__":
    unittest.main()
