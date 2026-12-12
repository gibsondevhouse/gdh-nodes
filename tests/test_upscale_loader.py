"""Unit tests for GDH Upscale Loader."""

import unittest
from unittest import mock

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.upscale_loader import (  # noqa: E402
    DEFAULT_NEGATIVE,
    DEFAULT_PROMPT,
    build_upscale_loader_graph,
    compose_upscale_prompt,
)
from gdh_nodes.nodes import upscale_nodes  # noqa: E402
from gdh_nodes.nodes.upscale_nodes import GDHUpscaleLoader  # noqa: E402


class TestText(unittest.TestCase):
    def test_base_text_goes_after_prompt(self):
        self.assertEqual(compose_upscale_prompt("sharp, ", " neon forest "), "sharp, neon forest")

    def test_empty_parts_are_dropped(self):
        self.assertEqual(compose_upscale_prompt("sharp"), "sharp")
        self.assertEqual(compose_upscale_prompt("", "forest"), "forest")


class TestGraph(unittest.TestCase):
    def test_fixed_ids_keep_the_model_cached(self):
        clip = object()
        _, first = build_upscale_loader_graph("a.pt", clip, "one", "no", prefix="t.")
        _, second = build_upscale_loader_graph("a.pt", clip, "two", "no", prefix="t.")
        self.assertEqual(set(first), {"t.upscale_model", "t.positive", "t.negative"})
        self.assertEqual(first["t.upscale_model"], second["t.upscale_model"])
        self.assertNotEqual(first["t.positive"], second["t.positive"])


class TestNode(unittest.TestCase):
    def _run(self, **kwargs):
        settings = dict(
            model_name="a.pt", clip=object(), prompt=DEFAULT_PROMPT,
            negative_prompt=DEFAULT_NEGATIVE,
        )
        settings.update(kwargs)
        with mock.patch.object(upscale_nodes, "_upscale_model_names", return_value=["a.pt"]):
            return GDHUpscaleLoader.execute(**settings)

    def test_schema_order(self):
        with mock.patch.object(upscale_nodes, "_upscale_model_names", return_value=["a.pt"]):
            schema = GDHUpscaleLoader.define_schema()
        self.assertEqual(
            [i.id for i in schema.inputs],
            ["model_name", "clip", "prompt", "negative_prompt", "base_text"],
        )
        self.assertEqual(
            [o.display_name for o in schema.outputs],
            ["upscale_model", "positive", "negative", "positive_text"],
        )

    def test_returns_expansion_and_text(self):
        output = self._run(base_text="neon forest")
        self.assertEqual(len(output.args), 4)
        self.assertEqual(output.args[3], f"{DEFAULT_PROMPT}, neon forest")
        classes = sorted(node["class_type"] for node in output.expand.values())
        self.assertEqual(classes, ["CLIPTextEncode", "CLIPTextEncode", "UpscaleModelLoader"])

    def test_missing_file_names_the_folder(self):
        with self.assertRaisesRegex(ValueError, "models/upscale_models"):
            self._run(model_name="gone.pt")

    def test_missing_clip(self):
        with self.assertRaisesRegex(ValueError, "clip"):
            self._run(clip=None)


if __name__ == "__main__":
    unittest.main()
