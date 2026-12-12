"""Unit tests for the GDH Subject Segmenter V3 node (schema and execute)."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core import segmentation as seg  # noqa: E402
from gdh_nodes.nodes import ALL_NODES  # noqa: E402
from gdh_nodes.nodes.segmentation_nodes import (  # noqa: E402
    GDHSubjectSegmenter,
    GDHSubjectSegmenterV2,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

INPUT_IDS = [
    "image", "parsing_model",
    "include_person", "include_background", "include_clothes", "include_face",
    "include_hair", "include_skin", "include_eyes",
    "threshold", "analysis_long_edge", "preview_opacity", "keep_loaded",
]
OUTPUT_NAMES_V1 = ["person", "background", "clothes", "face", "hair", "skin", "eyes",
                   "face_hair", "selected", "preview"]
OUTPUT_NAMES_V2 = ["person", "background", "clothes", "face", "hair", "skin", "eyes",
                   "selected", "preview"]


def _input(schema, input_id):
    for item in schema.inputs:
        if item.id == input_id:
            return item
    raise AssertionError(f"input {input_id!r} not found")


def _fake_segment(image, model_name, long_edge, keep_loaded):
    b, h, w, _ = image.shape
    probs = {role: torch.zeros(b, h, w) for role in ("person", *seg.PART_ROLES)}
    probs["person"][:, :, w // 2:] = 1.0
    probs["clothes"][:, h // 2:, w // 2:] = 1.0
    probs["face"][:, : h // 2, w // 2:] = 1.0
    return probs, ["eyes"]


class TestSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = GDHSubjectSegmenterV2.GET_SCHEMA()
        cls.schema_v1 = GDHSubjectSegmenter.GET_SCHEMA()

    def test_registered_and_identity(self):
        self.assertIn(GDHSubjectSegmenterV2, ALL_NODES)
        self.assertIn(GDHSubjectSegmenter, ALL_NODES)
        self.assertEqual(self.schema.node_id, "GDH_SubjectSegmenterV2")
        self.assertEqual(self.schema.display_name, "GDH Subject Segmenter")
        self.assertFalse(self.schema.is_deprecated)
        self.assertEqual(self.schema_v1.node_id, "GDH_SubjectSegmenter")
        self.assertTrue(self.schema_v1.is_deprecated)
        self.assertEqual(self.schema.category, "GDH/Masking")
        self.assertTrue(self.schema.description)
        self.assertFalse(self.schema.is_output_node)
        for alias in ("auto mask", "person mask", "clothes mask", "rmbg"):
            self.assertIn(alias, self.schema.search_aliases)

    def test_input_order_and_types(self):
        self.assertEqual([i.id for i in self.schema.inputs], [*INPUT_IDS, "include_mouth"])
        types = [i.get_io_type() for i in self.schema.inputs]
        self.assertEqual(types[:2], ["IMAGE", "COMBO"])
        self.assertEqual(types[2:9], ["BOOLEAN"] * 7)

    def test_checkbox_defaults_and_tooltips(self):
        for input_id in INPUT_IDS[2:9]:
            item = _input(self.schema, input_id)
            self.assertEqual(item.default, input_id != "include_background", input_id)
            self.assertTrue(item.tooltip, input_id)

    def test_advanced_flags(self):
        for input_id in INPUT_IDS[:9]:
            self.assertFalse(_input(self.schema, input_id).as_dict().get("advanced"), input_id)
        for input_id in INPUT_IDS[9:]:
            self.assertTrue(_input(self.schema, input_id).as_dict().get("advanced"), input_id)

    def test_every_input_has_a_tooltip(self):
        for item in self.schema.inputs:
            self.assertTrue(item.tooltip, item.id)

    def test_outputs(self):
        self.assertEqual([o.display_name for o in self.schema.outputs], [*OUTPUT_NAMES_V2, "mouth"])
        self.assertEqual([o.get_io_type() for o in self.schema.outputs], ["MASK"] * 8 + ["IMAGE", "MASK"])
        self.assertEqual([o.display_name for o in self.schema_v1.outputs], OUTPUT_NAMES_V1)
        self.assertEqual([o.get_io_type() for o in self.schema_v1.outputs], ["MASK"] * 9 + ["IMAGE"])

    def test_manifest_locks_the_node(self):
        manifest = json.loads((REPO_ROOT / "node-manifest.json").read_text(encoding="utf-8"))
        for node_id, expected_outputs in (
            ("GDH_SubjectSegmenter", OUTPUT_NAMES_V1),
            ("GDH_SubjectSegmenterV2", OUTPUT_NAMES_V2),
        ):
            entry = manifest["nodes"][node_id]
            v2 = node_id.endswith("V2")
            self.assertEqual(
                [i["id"] for i in entry["inputs"]],
                [*INPUT_IDS, "include_mouth"] if v2 else INPUT_IDS,
            )
            self.assertEqual(
                [o["display_name"] for o in entry["outputs"]],
                [*expected_outputs, "mouth"] if v2 else expected_outputs,
            )


class TestExecute(unittest.TestCase):
    def _run(self, node_cls=GDHSubjectSegmenterV2, **kwargs):
        args = dict(
            image=torch.rand(2, 32, 48, 3), parsing_model="toy",
            include_person=True, include_background=True, include_clothes=True,
            include_face=True, include_hair=True, include_skin=True, include_eyes=True,
            threshold=0.5, analysis_long_edge=768, preview_opacity=0.45, keep_loaded=False,
        )
        args.update(kwargs)
        with patch("gdh_nodes.nodes.segmentation_nodes.segment", side_effect=_fake_segment):
            return node_cls.execute(**args).args

    def test_returns_every_output_with_right_shapes(self):
        out = self._run()
        self.assertEqual(len(out), 10)
        self.assertEqual(out[9].shape, (2, 32, 48))
        for mask in out[:8]:
            self.assertEqual(mask.shape, (2, 32, 48))
            self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(out[8].shape, (2, 32, 48, 3))

    def test_deprecated_v1_still_returns_ten_outputs(self):
        out = self._run(node_cls=GDHSubjectSegmenter)
        self.assertEqual(len(out), 10)

    def test_unticked_output_is_empty(self):
        out = self._run(include_clothes=False)
        self.assertEqual(float(out[2].sum()), 0.0)
        self.assertGreater(float(out[3].sum()), 0.0)

    def test_empty_eyes_logs_warning(self):
        with self.assertLogs(level="WARNING") as logs:
            self._run()
        self.assertTrue(any("eyes" in line for line in logs.output))

    def test_no_warning_when_eyes_unticked(self):
        with patch("logging.warning") as warn:
            self._run(include_eyes=False)
        warn.assert_not_called()

    def test_input_image_not_mutated(self):
        image = torch.rand(1, 32, 48, 3)
        before = image.clone()
        self._run(image=image)
        self.assertTrue(torch.equal(image, before))


if __name__ == "__main__":
    unittest.main()
