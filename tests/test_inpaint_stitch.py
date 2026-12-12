"""Unit tests for core/inpaint_stitch.py (Phase 2 of Stage 07)."""

import unittest

import torch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.inpaint_crop import crop_for_inpaint  # noqa: E402
from gdh_nodes.core.inpaint_stitch import stitch_inpaint  # noqa: E402


class TestInpaintStitch(unittest.TestCase):
    def test_round_trip_preserves_outside_pixels_bit_for_bit(self):
        img = torch.rand((1, 700, 900, 3), dtype=torch.float32)
        msk = torch.zeros((1, 700, 900), dtype=torch.float32)
        msk[:, 200:400, 300:500] = 1.0

        c_img, _, stitch, _ = crop_for_inpaint(img, msk, context=25, target_size="Keep size", multiple_of=8)
        # Paint bright green inside the cropped image
        painted = torch.zeros_like(c_img)
        painted[..., 1] = 1.0

        stitched, out_mask = stitch_inpaint(painted, stitch)
        self.assertEqual(stitched.shape, img.shape)
        self.assertEqual(out_mask.shape, msk.shape)

        outside = msk == 0.0
        self.assertTrue(torch.equal(stitched[outside], img[outside]))
        inside = msk == 1.0
        self.assertTrue(torch.allclose(stitched[inside][..., 1], torch.ones_like(stitched[inside][..., 1]), atol=1e-4))

    def test_soft_mask_blends_smoothly(self):
        img = torch.zeros((1, 256, 256, 3), dtype=torch.float32)
        msk = torch.zeros((1, 256, 256), dtype=torch.float32)
        msk[:, 64:192, 64:192] = 0.5

        c_img, _, stitch, _ = crop_for_inpaint(img, msk, target_size="Keep size", multiple_of=8)
        white = torch.ones_like(c_img)
        stitched, _ = stitch_inpaint(white, stitch)
        self.assertTrue(torch.allclose(stitched[:, 100, 100, :], torch.full((1, 3), 0.5), atol=1e-3))

    def test_rgba_preserves_original_alpha(self):
        img = torch.rand((1, 400, 400, 4), dtype=torch.float32)
        alpha_before = img[..., 3].clone()
        msk = torch.zeros((1, 400, 400), dtype=torch.float32)
        msk[:, 100:250, 100:250] = 1.0

        c_img, _, stitch, _ = crop_for_inpaint(img, msk)
        edited = torch.zeros_like(c_img)
        edited[..., 0] = 1.0
        edited[..., 3] = 0.0  # attempt to zero alpha in sampler result

        stitched, _ = stitch_inpaint(edited, stitch)
        self.assertEqual(stitched.shape, (1, 400, 400, 4))
        self.assertTrue(torch.equal(stitched[..., 3], alpha_before))

    def test_oversized_edge_padded_crop_round_trips(self):
        img = torch.rand((1, 200, 200, 3), dtype=torch.float32)
        msk = torch.zeros((1, 200, 200), dtype=torch.float32)
        msk[:, 0:150, 0:150] = 1.0

        c_img, _, stitch, _ = crop_for_inpaint(
            img, msk, min_crop_size=320, edge_fill="reflect", target_size="1024x1024"
        )
        stitched, _ = stitch_inpaint(c_img, stitch)
        self.assertEqual(stitched.shape, img.shape)
        self.assertTrue(torch.equal(stitched[msk == 0.0], img[msk == 0.0]))

    def test_sampler_upscale_within_aspect_warns_and_wrong_aspect_errors(self):
        img = torch.rand((1, 600, 600, 3), dtype=torch.float32)
        msk = torch.zeros((1, 600, 600), dtype=torch.float32)
        msk[:, 150:450, 150:450] = 1.0
        c_img, _, stitch, _ = crop_for_inpaint(img, msk, target_size="1024x1024")

        upscaled = torch.ones((1, 1536, 1536, 3), dtype=torch.float32)
        with self.assertLogs(level="WARNING"):
            stitched, _ = stitch_inpaint(upscaled, stitch)
        self.assertEqual(stitched.shape, img.shape)

        wrong_ar = torch.ones((1, 512, 1024, 3), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            stitch_inpaint(wrong_ar, stitch)


if __name__ == "__main__":
    unittest.main()
