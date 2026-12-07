"""Unit tests for the GDH Image Loader V3 node (schema, validation, execute)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import folder_paths
import torch
from comfy_api.latest import io
from PIL import Image

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.nodes import ALL_NODES  # noqa: E402
from gdh_nodes.nodes.image_nodes import GDHImageLoader  # noqa: E402
from gdh_nodes.nodes.mask_nodes import GDHMaskPrep  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

INPUT_IDS = ["image", "resize", "multiple_of"]
OUTPUT_NAMES = ["image", "mask", "width", "height", "filename", "original_image"]
OUTPUT_TYPES = ["IMAGE", "MASK", "INT", "INT", "STRING", "IMAGE"]


def _input(schema, input_id):
    for item in schema.inputs:
        if item.id == input_id:
            return item
    raise AssertionError(f"input {input_id!r} not found")


class TestImageLoaderSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = GDHImageLoader.GET_SCHEMA()

    def test_registered_and_identity(self):
        self.assertIn(GDHImageLoader, ALL_NODES)
        self.assertEqual(self.schema.node_id, "GDH_ImageLoader")
        self.assertEqual(self.schema.display_name, "GDH Image Loader")
        self.assertEqual(self.schema.category, "GDH/Loaders")
        self.assertTrue(self.schema.description)
        self.assertFalse(self.schema.is_output_node)
        for alias in ("load image", "LoadImage", "image loader", "mask editor"):
            self.assertIn(alias, self.schema.search_aliases)

    def test_input_order_types_and_defaults(self):
        self.assertEqual([item.id for item in self.schema.inputs], INPUT_IDS)
        self.assertEqual([item.get_io_type() for item in self.schema.inputs], ["COMBO"] * 3)
        self.assertEqual(_input(self.schema, "resize").default, "Off")
        self.assertEqual(_input(self.schema, "resize").options, ["Off", "SDXL (~1 MP)"])
        self.assertEqual(_input(self.schema, "multiple_of").default, "64")
        self.assertEqual(_input(self.schema, "multiple_of").options, ["8", "16", "32", "64"])
        self.assertTrue(_input(self.schema, "multiple_of").as_dict().get("advanced"))
        self.assertFalse(_input(self.schema, "resize").as_dict().get("advanced"))

    def test_image_input_is_an_upload_widget(self):
        item = _input(self.schema, "image")
        # The V3 Combo stores the upload hint under one of these names; either proves it is wired.
        self.assertTrue(
            item.as_dict().get("image_upload") or getattr(item, "upload", None) == io.UploadType.image
        )

    def test_tooltips(self):
        for item in self.schema.inputs:
            self.assertTrue(item.tooltip, item.id)
        for output in self.schema.outputs:
            self.assertTrue(output.tooltip, output.display_name)

    def test_outputs(self):
        self.assertEqual([o.display_name for o in self.schema.outputs], OUTPUT_NAMES)
        self.assertEqual([o.get_io_type() for o in self.schema.outputs], OUTPUT_TYPES)

    def test_manifest_locks_the_node(self):
        manifest = json.loads((REPO_ROOT / "node-manifest.json").read_text(encoding="utf-8"))
        entry = manifest["nodes"]["GDH_ImageLoader"]
        self.assertEqual(entry["category"], "GDH/Loaders")
        self.assertEqual([item["id"] for item in entry["inputs"]], INPUT_IDS)
        self.assertEqual([out["display_name"] for out in entry["outputs"]], OUTPUT_NAMES)
        self.assertEqual([out["type"] for out in entry["outputs"]], OUTPUT_TYPES)


class TestImageLoaderExecute(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        (self.dir / "sub").mkdir()
        self.outside = tempfile.TemporaryDirectory()
        self.addCleanup(self.outside.cleanup)

        def annotated(name, default_dir=None):
            return str(self.dir / name.replace(" [input]", ""))

        def exists(name):
            return Path(annotated(name)).is_file()

        for target, value in (
            ("get_input_directory", lambda: str(self.dir)),
            ("get_temp_directory", lambda: str(self.dir / "tmp")),
            ("get_output_directory", lambda: str(self.dir / "out")),
            ("get_annotated_filepath", annotated),
            ("exists_annotated_filepath", exists),
        ):
            patcher = mock.patch.object(folder_paths, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _save(self, name, size=(300, 200), mode="RGB", color=(10, 20, 30)):
        path = self.dir / name
        Image.new(mode, size, color).save(path)
        return name

    def test_outputs_and_filename(self):
        name = self._save("sub/beach_01.png")
        result = GDHImageLoader.execute(image=name)
        image, mask, width, height, filename, original = result.args
        self.assertEqual(image.shape, (1, 200, 300, 3))
        self.assertEqual(mask.shape, (1, 200, 300))
        self.assertEqual((width, height), (300, 200))
        self.assertEqual(filename, "beach_01")
        self.assertIs(original, image)

    def test_annotated_name_from_maskeditor(self):
        self._save("clipspace.png")
        result = GDHImageLoader.execute(image="clipspace.png [input]")
        self.assertEqual(result.args[4], "clipspace")

    def test_resize_sdxl(self):
        name = self._save("a.png")
        image, mask, width, height, _, original = GDHImageLoader.execute(
            image=name, resize="SDXL (~1 MP)", multiple_of="64"
        ).args
        self.assertEqual((width % 64, height % 64), (0, 0))
        self.assertEqual(tuple(image.shape), (1, height, width, 3))
        self.assertEqual(tuple(mask.shape), (1, height, width))
        self.assertEqual(tuple(original.shape), (1, 200, 300, 3))

    def test_validate_inputs_names_the_input(self):
        self.assertTrue(GDHImageLoader.validate_inputs(image=None))
        name = self._save("ok.png")
        self.assertTrue(GDHImageLoader.validate_inputs(image=name))
        message = GDHImageLoader.validate_inputs(image="gone.png")
        self.assertIsInstance(message, str)
        self.assertIn("image", message)
        self.assertIn("gone.png", message)

    def test_missing_file_raises_with_fix(self):
        with self.assertRaises(ValueError) as ctx:
            GDHImageLoader.execute(image="gone.png")
        self.assertIn("Pick an image", str(ctx.exception))

    def test_path_traversal_is_rejected(self):
        outside_file = Path(self.outside.name) / "evil.png"
        Image.new("RGB", (8, 8)).save(outside_file)
        # Make ComfyUI's resolver find a real file outside the allowed folders, so the
        # containment check (not "file not found") is what has to stop it.
        with mock.patch.object(
            folder_paths, "get_annotated_filepath", lambda name, default_dir=None: str(outside_file)
        ), mock.patch.object(folder_paths, "exists_annotated_filepath", lambda name: True):
            with self.assertRaises(ValueError) as ctx:
                GDHImageLoader.execute(image="../evil.png")
        self.assertIn("outside", str(ctx.exception))
        # And when the resolver does not find it, the name is refused as missing.
        with self.assertRaises(ValueError):
            GDHImageLoader.execute(image="../evil.png")

    def test_fingerprint_follows_file_content(self):
        name = self._save("a.png", color=(1, 1, 1))
        first = GDHImageLoader.fingerprint_inputs(image=name)
        self.assertEqual(first, GDHImageLoader.fingerprint_inputs(image=name, resize="Off"))
        self._save("a.png", color=(200, 1, 1))
        self.assertNotEqual(first, GDHImageLoader.fingerprint_inputs(image=name))
        self.assertEqual(GDHImageLoader.fingerprint_inputs(image="gone.png"), "missing")

    def test_loader_feeds_mask_prep_without_size_error(self):
        """The reason the node exists: a photo with no alpha still gives Mask Prep a matching mask."""
        name = self._save("plain.png")
        image, mask = GDHImageLoader.execute(image=name).args[:2]
        out_mask, preview = GDHMaskPrep.execute(
            mask=mask,
            image=image,
            grow_shrink=0,
            feather=0,
            invert=False,
            feather_mode="outward",
            protect_halo=0,
            fill_holes_max_area=0,
            remove_specks=0,
            solidify=1.0,
            preview_opacity=0.45,
        ).args
        self.assertEqual(tuple(out_mask.shape), (1, 200, 300))
        self.assertEqual(tuple(preview.shape), (1, 200, 300, 3))

    def test_painted_mask_flows_through_mask_prep(self):
        rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 255))
        for x in range(20, 40):
            for y in range(20, 40):
                rgba.putpixel((x, y), (0, 0, 0, 0))
        rgba.save(self.dir / "painted.png")
        image, mask = GDHImageLoader.execute(image="painted.png").args[:2]
        out_mask, _ = GDHMaskPrep.execute(
            mask=mask,
            image=image,
            grow_shrink=4,
            feather=0,
            invert=False,
            feather_mode="outward",
            protect_halo=0,
            fill_holes_max_area=0,
            remove_specks=0,
            solidify=1.0,
            preview_opacity=0.45,
        ).args
        self.assertGreater(float(out_mask.sum()), float(mask.sum()))
        self.assertTrue(torch.all(out_mask[:, 30, 30] == 1.0))


if __name__ == "__main__":
    unittest.main()
