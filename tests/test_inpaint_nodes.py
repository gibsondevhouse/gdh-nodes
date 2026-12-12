"""Unit tests for GDH_InpaintCrop and GDH_InpaintStitch V3 nodes (Phase 3 of Stage 07)."""

import json
import unittest
from pathlib import Path

import torch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.nodes import ALL_NODES  # noqa: E402
from gdh_nodes.nodes.inpaint_nodes import GDHInpaintCrop, GDHInpaintStitch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

CROP_INPUT_IDS = [
    "image",
    "mask",
    "mode",
    "context",
    "target_size",
    "context_mask",
    "min_crop_size",
    "resize_method",
    "edge_fill",
    "batch_mode",
    "bbox_threshold",
    "multiple_of",
    "on_empty_mask",
]
CROP_OUTPUT_NAMES = ["cropped_image", "cropped_mask", "stitch", "preview"]
STITCH_INPUT_IDS = ["image", "stitch"]
STITCH_OUTPUT_NAMES = ["image", "mask"]


class TestInpaintNodesSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.crop_schema = GDHInpaintCrop.GET_SCHEMA()
        cls.stitch_schema = GDHInpaintStitch.GET_SCHEMA()

    def test_registered_and_identity(self):
        self.assertIn(GDHInpaintCrop, ALL_NODES)
        self.assertIn(GDHInpaintStitch, ALL_NODES)
        self.assertEqual(self.crop_schema.node_id, "GDH_InpaintCrop")
        self.assertEqual(self.stitch_schema.node_id, "GDH_InpaintStitch")
        self.assertEqual(self.crop_schema.category, "GDH/Inpaint")
        self.assertEqual(self.stitch_schema.category, "GDH/Inpaint")
        self.assertTrue(self.crop_schema.description)
        self.assertTrue(self.stitch_schema.description)

    def test_input_and_output_order(self):
        self.assertEqual([i.id for i in self.crop_schema.inputs], CROP_INPUT_IDS)
        self.assertEqual([o.display_name for o in self.crop_schema.outputs], CROP_OUTPUT_NAMES)
        self.assertEqual([i.id for i in self.stitch_schema.inputs], STITCH_INPUT_IDS)
        self.assertEqual([o.display_name for o in self.stitch_schema.outputs], STITCH_OUTPUT_NAMES)

    def test_every_input_has_tooltip_and_advanced_flags(self):
        for schema in (self.crop_schema, self.stitch_schema):
            for item in schema.inputs:
                self.assertTrue(item.tooltip, item.id)
        for item in self.crop_schema.inputs[:6]:
            self.assertFalse(item.as_dict().get("advanced"), item.id)
        for item in self.crop_schema.inputs[6:]:
            self.assertTrue(item.as_dict().get("advanced"), item.id)

    def test_manifest_locks_both_nodes(self):
        manifest = json.loads((REPO_ROOT / "node-manifest.json").read_text(encoding="utf-8"))
        crop_entry = manifest["nodes"]["GDH_InpaintCrop"]
        stitch_entry = manifest["nodes"]["GDH_InpaintStitch"]
        self.assertEqual([i["id"] for i in crop_entry["inputs"]], CROP_INPUT_IDS)
        self.assertEqual([o["display_name"] for o in crop_entry["outputs"]], CROP_OUTPUT_NAMES)
        self.assertEqual([i["id"] for i in stitch_entry["inputs"]], STITCH_INPUT_IDS)
        self.assertEqual([o["display_name"] for o in stitch_entry["outputs"]], STITCH_OUTPUT_NAMES)


class TestInpaintNodesExecute(unittest.TestCase):
    def test_crop_then_stitch_execute(self):
        img = torch.rand((1, 600, 800, 3), dtype=torch.float32)
        msk = torch.zeros((1, 600, 800), dtype=torch.float32)
        msk[:, 150:400, 200:500] = 1.0

        cropped_img, cropped_msk, stitch, preview = GDHInpaintCrop.execute(
            image=img,
            mask=msk,
            mode="Crop & Stitch",
            context=50,
            target_size="SDXL (auto)",
            min_crop_size=384,
            resize_method="lanczos",
            edge_fill="edge",
            batch_mode="per image",
            bbox_threshold=0.05,
            multiple_of="64",
            on_empty_mask="error",
        ).args

        self.assertEqual(cropped_img.shape[:3], cropped_msk.shape[:3])
        self.assertEqual(preview.shape, (1, 600, 800, 3))

        stitched, out_mask = GDHInpaintStitch.execute(image=cropped_img, stitch=stitch).args
        self.assertEqual(stitched.shape, img.shape)
        self.assertEqual(out_mask.shape, msk.shape)
        self.assertTrue(torch.equal(stitched[msk == 0.0], img[msk == 0.0]))


if __name__ == "__main__":
    unittest.main()
