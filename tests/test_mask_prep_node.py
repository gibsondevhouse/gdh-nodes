"""Unit tests for the GDH Mask Prep V3 node (schema and execute)."""

import json
import unittest
from pathlib import Path

import torch
from comfy_api.latest import io

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.nodes import ALL_NODES  # noqa: E402
from gdh_nodes.nodes.mask_nodes import GDHMaskPrep  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

INPUT_IDS = [
    "mask",
    "protect_mask",
    "image",
    "grow_shrink",
    "feather",
    "invert",
    "feather_mode",
    "protect_halo",
    "fill_holes_max_area",
    "remove_specks",
    "solidify",
    "preview_opacity",
]


def _input(schema, input_id):
    for item in schema.inputs:
        if item.id == input_id:
            return item
    raise AssertionError(f"input {input_id!r} not found")


class TestMaskPrepSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = GDHMaskPrep.GET_SCHEMA()

    def test_registered_and_identity(self):
        self.assertIn(GDHMaskPrep, ALL_NODES)
        self.assertEqual(self.schema.node_id, "GDH_MaskPrep")
        self.assertEqual(self.schema.display_name, "GDH Mask Prep")
        self.assertEqual(self.schema.category, "GDH/Masking")
        self.assertTrue(self.schema.description)
        self.assertFalse(self.schema.is_output_node)
        self.assertFalse(self.schema.enable_expand)
        for alias in ("grow mask", "feather mask", "protect mask", "mask prep", "gdh mask"):
            self.assertIn(alias, self.schema.search_aliases)

    def test_input_order_and_types(self):
        self.assertEqual([item.id for item in self.schema.inputs], INPUT_IDS)
        self.assertEqual(
            [item.get_io_type() for item in self.schema.inputs],
            ["MASK", "MASK", "IMAGE", "INT", "INT", "BOOLEAN", "COMBO", "INT", "INT", "INT", "FLOAT", "FLOAT"],
        )

    def test_optional_and_advanced_flags(self):
        for input_id in ("protect_mask", "image"):
            self.assertTrue(_input(self.schema, input_id).as_dict().get("optional"), input_id)
        for input_id in INPUT_IDS[:6]:
            self.assertFalse(_input(self.schema, input_id).as_dict().get("advanced"), input_id)
        for input_id in INPUT_IDS[6:]:
            self.assertTrue(_input(self.schema, input_id).as_dict().get("advanced"), input_id)

    def test_defaults_and_ranges(self):
        self.assertEqual(_input(self.schema, "feather_mode").default, "outward")
        self.assertEqual(_input(self.schema, "feather_mode").options, ["outward", "centered", "inward"])
        self.assertEqual(_input(self.schema, "protect_halo").default, 0)
        self.assertEqual(_input(self.schema, "solidify").default, 1.0)
        self.assertEqual(_input(self.schema, "preview_opacity").default, 0.45)
        self.assertEqual((_input(self.schema, "grow_shrink").min, _input(self.schema, "grow_shrink").max), (-256, 256))
        self.assertEqual((_input(self.schema, "feather").min, _input(self.schema, "feather").max), (0, 256))
        self.assertEqual((_input(self.schema, "protect_halo").min, _input(self.schema, "protect_halo").max), (-128, 128))
        self.assertEqual(_input(self.schema, "fill_holes_max_area").max, 100000)
        for input_id in ("solidify", "preview_opacity"):
            self.assertEqual(_input(self.schema, input_id).display_mode, io.NumberDisplay.number)
        self.assertFalse(_input(self.schema, "invert").default)

    def test_tooltips(self):
        for item in self.schema.inputs:
            self.assertTrue(item.tooltip, item.id)
        for output in self.schema.outputs:
            self.assertTrue(output.tooltip, output.display_name)

    def test_outputs_are_bypass_aligned(self):
        self.assertEqual([o.display_name for o in self.schema.outputs], ["mask", "preview"])
        self.assertEqual([o.get_io_type() for o in self.schema.outputs], ["MASK", "IMAGE"])

    def test_manifest_locks_the_node(self):
        manifest = json.loads((REPO_ROOT / "node-manifest.json").read_text(encoding="utf-8"))
        entry = manifest["nodes"]["GDH_MaskPrep"]
        self.assertEqual(entry["category"], "GDH/Masking")
        self.assertEqual([item["id"] for item in entry["inputs"]], INPUT_IDS)
        self.assertEqual([out["display_name"] for out in entry["outputs"]], ["mask", "preview"])


class TestMaskPrepExecute(unittest.TestCase):
    def _run(self, **kwargs):
        defaults = dict(
            grow_shrink=0,
            feather=0,
            invert=False,
            feather_mode="outward",
            protect_halo=0,
            fill_holes_max_area=0,
            remove_specks=0,
            solidify=1.0,
            preview_opacity=0.45,
        )
        defaults.update(kwargs)
        return GDHMaskPrep.execute(**defaults)

    def test_execute_returns_mask_and_preview(self):
        mask = torch.zeros(2, 32, 32)
        mask[:, 8:24, 8:24] = 1.0
        image = torch.rand(2, 32, 32, 3)
        original = mask.clone()
        result = self._run(mask=mask, image=image, grow_shrink=3, feather=4)
        out_mask, preview = result.args
        self.assertEqual(out_mask.shape, (2, 32, 32))
        self.assertEqual(preview.shape, (2, 32, 32, 3))
        self.assertGreater(float(out_mask.sum()), float(mask.sum()))
        self.assertTrue(torch.equal(mask, original))
        self.assertEqual(out_mask.device, mask.device)

    def test_optional_inputs_default_to_none(self):
        out_mask, preview = self._run(mask=torch.ones(1, 8, 8)).args
        self.assertEqual(out_mask.shape, (1, 8, 8))
        self.assertEqual(preview.shape, (1, 8, 8, 3))

    def test_node_has_no_model_management_import(self):
        source = (REPO_ROOT / "nodes" / "mask_nodes.py").read_text(encoding="utf-8")
        self.assertNotIn("model_management", source)


if __name__ == "__main__":
    unittest.main()
