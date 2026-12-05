"""Unit tests for the starter example image invert helper and node."""

import unittest

import torch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.image_ops import invert_image  # noqa: E402
from gdh_nodes.nodes.example_nodes import GDHExampleInvert  # noqa: E402


class TestExampleInvert(unittest.TestCase):
    """Verify batch handling, RGBA preservation, and non-mutation."""

    def test_rgb_batch_strengths(self):
        image = torch.rand(2, 8, 8, 3, dtype=torch.float32)
        original = image.clone()

        out_zero = invert_image(image, strength=0.0)
        self.assertEqual(out_zero.shape, image.shape)
        self.assertTrue(torch.allclose(out_zero, original, atol=1e-6))

        out_half = invert_image(image, strength=0.5)
        self.assertTrue(torch.allclose(out_half, torch.full_like(image, 0.5), atol=1e-6))

        out_full = invert_image(image, strength=1.0)
        self.assertTrue(torch.allclose(out_full, 1.0 - original, atol=1e-6))

        # Input tensor must never be mutated in place.
        self.assertTrue(torch.equal(image, original))

    def test_rgba_preserves_alpha_and_node_execute(self):
        image = torch.rand(2, 8, 8, 4, dtype=torch.float32)
        original = image.clone()

        node_output = GDHExampleInvert.execute(image=image, strength=1.0)
        result = node_output.args[0]

        self.assertEqual(result.shape, (2, 8, 8, 4))
        self.assertTrue(torch.allclose(result[..., :3], 1.0 - original[..., :3], atol=1e-6))
        self.assertTrue(torch.equal(result[..., 3], original[..., 3]))
        self.assertTrue(torch.equal(image, original))

    def test_schema_is_marked_dev_only(self):
        self.assertTrue(GDHExampleInvert.GET_SCHEMA().is_dev_only)


if __name__ == "__main__":
    unittest.main()
