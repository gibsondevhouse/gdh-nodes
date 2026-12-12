"""Unit tests for GDH Tiled Finish (tile math, sharpening, node with stubbed sampling)."""

import unittest

import torch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.tiled_finish import (  # noqa: E402
    apply_tiled,
    sharpen_image,
    fit_axis,
    target_size,
    tile_boxes,
    validate_settings,
)


class TestTiles(unittest.TestCase):
    def test_tiles_cover_length_with_minimum_overlap(self):
        for tile_size, overlap in ((1024, 128), (512, 255), (768, 0)):
            for length in (512, 1024, 1032, 1920, 2048, 2432, 4096):
                tile, starts = fit_axis(length, tile_size, overlap)
                self.assertLessEqual(tile, tile_size + tile_size // 8)
                self.assertEqual(starts[0], 0)
                self.assertEqual(starts[-1] + tile, length)
                for a, b in zip(starts, starts[1:]):
                    self.assertGreaterEqual(a + tile - b, overlap)

    def test_doubling_1024_is_four_tiles(self):
        self.assertEqual(fit_axis(2048, 1024, 128), (1088, [0, 960]))
        self.assertEqual(len(tile_boxes(2048, 2048, 1024, 128)), 4)

    def test_blend_spans_the_whole_shared_band(self):
        # 2432 with 512 tiles leaves more shared pixels than the minimum asked for.
        tile, starts = fit_axis(1000, 512, 64)
        shared = starts[0] + tile - starts[1]
        self.assertGreater(shared, 64)
        image = torch.zeros(1, 512, 1000, 3)
        out = apply_tiled(image, 512, 64, lambda piece, i: piece + float(i))
        band = out[0, 0, starts[1] : starts[0] + tile, 0]
        self.assertTrue(bool((band[1:] > band[:-1]).all()))

    def test_small_image_is_one_tile(self):
        self.assertEqual(tile_boxes(600, 800, 1024, 128), [(0, 0, 600, 800)])

    def test_identity_process_reassembles_exactly(self):
        image = torch.rand(1, 1100, 1300, 3)
        before = image.clone()
        out = apply_tiled(image, 512, 64, lambda piece, _i: piece)
        self.assertTrue(torch.allclose(out, image, atol=1e-5))
        self.assertTrue(torch.equal(image, before))

    def test_seam_is_a_smooth_ramp(self):
        image = torch.zeros(1, 512, 960, 3)
        out = apply_tiled(image, 512, 64, lambda piece, i: piece + float(i))
        row = out[0, 0, :, 0]
        self.assertEqual(float(row[0]), 0.0)
        self.assertAlmostEqual(float(row[-1]), 1.0, places=5)
        self.assertLess(float((row[1:] - row[:-1]).abs().max()), 0.02)

    def test_wrong_tile_shape_raises(self):
        with self.assertRaises(ValueError):
            apply_tiled(torch.zeros(1, 512, 512, 3), 512, 64, lambda p, _i: p[:, :-8])


class TestSettings(unittest.TestCase):
    def test_target_size_snaps_to_eight(self):
        self.assertEqual(target_size(1024, 1024, 2.0), (2048, 2048))
        self.assertEqual(target_size(1001, 835, 1.5), (1504, 1256))

    def test_overlap_too_large(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_settings(2.0, 0.2, 0.2, 512, 256)

    def test_tile_size_multiple(self):
        with self.assertRaisesRegex(ValueError, "tile_size"):
            validate_settings(2.0, 0.2, 0.2, 1000, 64)


class TestSharpen(unittest.TestCase):
    def test_zero_is_identity_and_flat_stays_flat(self):
        image = torch.rand(2, 16, 16, 3)
        self.assertIs(sharpen_image(image, 0.0), image)
        flat = torch.full((1, 16, 16, 3), 0.5)
        self.assertTrue(torch.allclose(sharpen_image(flat, 1.0), flat, atol=1e-6))

    def test_edge_contrast_increases_without_mutation(self):
        image = torch.full((1, 16, 16, 3), 0.25)
        image[:, :, 8:] = 0.75
        before = image.clone()
        out = sharpen_image(image, 1.0)
        self.assertLess(float(out.min()), 0.25)
        self.assertGreater(float(out.max()), 0.75)
        self.assertTrue(torch.equal(image, before))


if __name__ == "__main__":
    unittest.main()
