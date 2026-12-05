"""Unit tests for the GDH SDXL Prompt V3 node (schema, execute, validation)."""

import unittest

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

    def test_v1_serialization_smoke(self):
        input_types = GDHSDXLPrompt.INPUT_TYPES()
        self.assertIn("size_conditioning", input_types["required"])
        self.assertEqual(input_types["required"]["size_conditioning"][1].get("advanced"), True)
        self.assertIn("clip", input_types["required"])


if __name__ == "__main__":
    unittest.main()
