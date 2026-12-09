"""Unit tests for core/inpaint_crop.py (Phase 1 of Stage 07)."""

import unittest

import torch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.inpaint_crop import (  # noqa: E402
    STITCH_VERSION,
    crop_for_inpaint,
    pick_sdxl_bucket,
)


def _rect_mask(b: int, h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> torch.Tensor:
    m = torch.zeros((b, h, w), dtype=torch.float32)
    m[:, y0:y1, x0:x1] = 1.0
    return m


class TestBucketSelection(unittest.TestCase):
    def test_square_landscape_and_portrait(self):
        self.assertEqual(pick_sdxl_bucket(500, 500), (1024, 1024))
        self.assertEqual(pick_sdxl_bucket(1600, 900), (1344, 768))
        self.assertEqual(pick_sdxl_bucket(900, 1600), (768, 1344))
        self.assertEqual(pick_sdxl_bucket(2400, 1000), (1536, 640))


class TestCropForInpaint(unittest.TestCase):
    def test_basic_crop_and_stitch_payload(self):
        img = torch.rand((1, 800, 1200, 3), dtype=torch.float32)
        img_before = img.clone()
        msk = _rect_mask(1, 800, 1200, 200, 450, 400, 650)
        msk_before = msk.clone()

        c_img, c_msk, stitch, preview = crop_for_inpaint(img, msk)

        self.assertEqual(c_img.shape, (1, 1024, 1024, 3))
        self.assertEqual(c_msk.shape, (1, 1024, 1024))
        self.assertEqual(preview.shape, (1, 800, 1200, 3))
        self.assertEqual(stitch["version"], STITCH_VERSION)
        self.assertEqual(len(stitch["frames"]), 1)
        self.assertFalse(stitch["frames"][0]["is_full_canvas"])
        self.assertTrue(torch.equal(img, img_before))
        self.assertTrue(torch.equal(msk, msk_before))

    def test_context_mask_widens_box_without_entering_mask(self):
        img = torch.rand((1, 1000, 1000, 3), dtype=torch.float32)
        clothes = _rect_mask(1, 1000, 1000, 500, 750, 400, 600)
        face = _rect_mask(1, 1000, 1000, 100, 250, 420, 580)

        _, _, stitch_no_ctx, _ = crop_for_inpaint(img, clothes, context=10, min_crop_size=128)
        _, c_msk, stitch_with_ctx, _ = crop_for_inpaint(
            img, clothes, context=10, context_mask=face, min_crop_size=128
        )
        y0_no = stitch_no_ctx["frames"][0]["box"][1]
        y0_ctx = stitch_with_ctx["frames"][0]["box"][1]
        self.assertLess(y0_ctx, y0_no)
        self.assertLessEqual(y0_ctx, 100)
        # context_mask must not be painted into cropped_mask
        self.assertEqual(float(c_msk[:, :200, :].max()), 0.0)

    def test_min_crop_size_prevents_tiny_blowup(self):
        img = torch.rand((1, 1000, 1000, 3), dtype=torch.float32)
        button = _rect_mask(1, 1000, 1000, 490, 510, 490, 510)
        _, _, stitch, _ = crop_for_inpaint(
            img, button, context=0, min_crop_size=400, target_size="Keep size", multiple_of=8
        )
        x0, y0, x1, y1 = stitch["frames"][0]["box"]
        self.assertGreaterEqual(x1 - x0, 400)
        self.assertGreaterEqual(y1 - y0, 400)

    def test_large_context_clamps_to_photo_without_edge_streaks(self):
        img = torch.rand((1, 1000, 1500, 3), dtype=torch.float32)
        torso = _rect_mask(1, 1000, 1500, 300, 950, 350, 1150)
        _, _, stitch, _ = crop_for_inpaint(img, torso, context=50, min_crop_size=384)
        self.assertEqual(stitch["frames"][0]["pad"], (0, 0, 0, 0))

    def test_edge_mask_shifts_and_oversized_box_pads(self):
        img = torch.ones((1, 300, 300, 3), dtype=torch.float32) * 0.5
        msk = _rect_mask(1, 300, 300, 0, 250, 0, 250)
        c_img, _, stitch, _ = crop_for_inpaint(
            img, msk, context=50, min_crop_size=512, edge_fill="black", target_size="1024x1024"
        )
        pad = stitch["frames"][0]["pad"]
        self.assertGreater(sum(pad), 0)
        # Black edge fill should introduce 0.0 pixels at corners of cropped_image
        self.assertEqual(float(c_img[0, 0, 0, 0]), 0.0)

    def test_full_canvas_mode_and_empty_mask_warning(self):
        img = torch.rand((1, 1600, 2400, 3), dtype=torch.float32)
        empty = torch.zeros((1, 1600, 2400), dtype=torch.float32)
        with self.assertLogs(level="WARNING") as logs:
            c_img, c_msk, stitch, _ = crop_for_inpaint(img, empty, mode="Full Canvas")
        self.assertTrue(any("Full Canvas" in line for line in logs.output))
        self.assertEqual(c_img.shape, (1, 832, 1280, 3))
        self.assertEqual(c_msk.shape, (1, 832, 1280))
        self.assertTrue(stitch["frames"][0]["is_full_canvas"])

    def test_empty_mask_error_vs_fallback(self):
        img = torch.rand((1, 512, 512, 3), dtype=torch.float32)
        empty = torch.zeros((1, 512, 512), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "frame 0"):
            crop_for_inpaint(img, empty, on_empty_mask="error")

        with self.assertLogs(level="WARNING"):
            c_img, _, stitch, _ = crop_for_inpaint(img, empty, on_empty_mask="full canvas")
        self.assertEqual(c_img.shape, (1, 1024, 1024, 3))
        self.assertTrue(stitch["frames"][0]["is_full_canvas"])

    def test_mask_aspect_mismatch_warns_or_errors(self):
        img = torch.rand((1, 1000, 1000, 3), dtype=torch.float32)
        # Within 5% (500x510 -> 2% off)
        small_ok = _rect_mask(1, 500, 510, 100, 300, 100, 300)
        with self.assertLogs(level="WARNING"):
            c_img, _, _, _ = crop_for_inpaint(img, small_ok)
        self.assertEqual(c_img.shape[0], 1)

        # >5% off
        bad = _rect_mask(1, 500, 800, 100, 300, 100, 300)
        with self.assertRaisesRegex(ValueError, "5%"):
            crop_for_inpaint(img, bad)

    def test_batch_broadcast_shared_and_rgba(self):
        img = torch.rand((2, 600, 800, 4), dtype=torch.float32)
        msk = torch.zeros((2, 600, 800), dtype=torch.float32)
        msk[0, 50:200, 50:200] = 1.0
        msk[1, 350:500, 550:700] = 1.0

        c_img, c_msk, stitch, preview = crop_for_inpaint(
            img, msk, batch_mode="shared box", target_size="Keep size", multiple_of="64"
        )
        self.assertEqual(c_img.shape[0], 2)
        self.assertEqual(c_img.shape[3], 4)
        self.assertEqual(c_msk.shape[:3], c_img.shape[:3])
        self.assertEqual(preview.shape, (2, 600, 800, 3))
        self.assertEqual(stitch["frames"][0]["box"], stitch["frames"][1]["box"])

        # B=2 vs B=3 mismatch errors
        bad_msk = torch.ones((3, 600, 800), dtype=torch.float32)
        with self.assertRaises(ValueError):
            crop_for_inpaint(img, bad_msk)


if __name__ == "__main__":
    unittest.main()
