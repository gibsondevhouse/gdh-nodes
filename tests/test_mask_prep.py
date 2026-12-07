"""Unit tests for the GDH Mask Prep core (pure PyTorch, no ComfyUI runtime)."""

import unittest

import torch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.mask_prep import (  # noqa: E402
    build_preview,
    normalize_image,
    normalize_mask,
    prepare_mask,
)


def block(h=64, w=64, top=20, left=20, bottom=44, right=44, value=1.0, batch=1):
    mask = torch.zeros(batch, h, w, dtype=torch.float32)
    mask[:, top:bottom, left:right] = value
    return mask


class TestNormalization(unittest.TestCase):
    def test_2d_promoted_and_batch_preserved(self):
        self.assertEqual(normalize_mask(torch.zeros(8, 8)).shape, (1, 8, 8))
        self.assertEqual(normalize_mask(torch.zeros(3, 8, 8)).shape, (3, 8, 8))

    def test_dtypes_become_float32_in_range(self):
        for dtype in (torch.uint8, torch.bool, torch.float16, torch.float64):
            out = normalize_mask(torch.ones(1, 4, 4, dtype=dtype))
            self.assertEqual(out.dtype, torch.float32)
            self.assertTrue(float(out.max()) <= 1.0 and float(out.min()) >= 0.0)
        self.assertAlmostEqual(float(normalize_mask(torch.full((1, 2, 2), 255, dtype=torch.uint8)).max()), 1.0)

    def test_out_of_range_is_clamped_and_fresh(self):
        source = torch.full((1, 4, 4), 3.0)
        out = normalize_mask(source)
        self.assertEqual(float(out.max()), 1.0)
        self.assertEqual(float(source.max()), 3.0)

    def test_bad_values_and_shapes_name_the_input(self):
        with self.assertRaisesRegex(ValueError, "'mask'.*NaN"):
            normalize_mask(torch.tensor([[[float("nan")]]]))
        with self.assertRaisesRegex(ValueError, "'protect_mask'.*Inf"):
            normalize_mask(torch.tensor([[[float("inf")]]]), "protect_mask")
        with self.assertRaisesRegex(ValueError, "'mask'"):
            normalize_mask(torch.zeros(1, 2, 2, 2))
        with self.assertRaisesRegex(ValueError, "'mask'"):
            normalize_mask(torch.zeros(1, 0, 4))
        with self.assertRaisesRegex(ValueError, "'image'"):
            normalize_image(torch.zeros(1, 4, 4, 2))

    def test_bad_scalars_rejected(self):
        mask = block()
        for kwargs in (
            {"grow_shrink": True},
            {"grow_shrink": 257},
            {"feather": -1},
            {"feather": 1.5},
            {"protect_halo": 129},
            {"remove_specks": 100001},
            {"fill_holes_max_area": -1},
            {"solidify": float("nan")},
            {"solidify": 1.5},
            {"preview_opacity": -0.1},
            {"preview_opacity": True},
            {"invert": 1},
            {"feather_mode": "sideways"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                prepare_mask(mask, **kwargs)


class TestAlignment(unittest.TestCase):
    def test_single_frame_broadcasts_both_ways(self):
        out, preview = prepare_mask(block(batch=3), protect_mask=block(batch=1, top=0, bottom=4))
        self.assertEqual(out.shape, (3, 64, 64))
        self.assertEqual(preview.shape, (3, 64, 64, 3))
        out, _ = prepare_mask(block(batch=1), image=torch.rand(3, 64, 64, 3))
        self.assertEqual(out.shape, (3, 64, 64))

    def test_mismatched_batches_name_both(self):
        with self.assertRaisesRegex(ValueError, "'mask'.*'protect_mask'"):
            prepare_mask(block(batch=2), protect_mask=block(batch=3))

    def test_same_ratio_resizes_with_warning(self):
        with self.assertLogs(level="WARNING") as logs:
            out, _ = prepare_mask(block(), protect_mask=block(h=32, w=32, top=0, bottom=2, left=0, right=2))
        self.assertTrue(any("resized protect_mask" in line for line in logs.output))
        self.assertEqual(out.shape, (1, 64, 64))
        with self.assertLogs(level="WARNING") as logs:
            prepare_mask(block(), image=torch.rand(1, 128, 128, 3))
        self.assertTrue(any("resized image" in line for line in logs.output))

    def test_different_ratio_raises_naming_both(self):
        with self.assertRaisesRegex(ValueError, r"'protect_mask' is 64x32 but 'mask' is 64x64"):
            prepare_mask(block(), protect_mask=torch.zeros(1, 32, 64))
        with self.assertRaisesRegex(ValueError, r"'image' is 32x64 but 'mask' is 64x64"):
            prepare_mask(block(), image=torch.rand(1, 64, 32, 3))


class TestImmutability(unittest.TestCase):
    def test_noop_returns_fresh_tensor_and_inputs_unchanged(self):
        mask, protect, image = block(), block(top=0, bottom=8), torch.rand(1, 64, 64, 3)
        copies = (mask.clone(), protect.clone(), image.clone())
        out, _ = prepare_mask(mask, protect_mask=protect, image=image, protect_halo=3)
        self.assertNotEqual(out.data_ptr(), mask.data_ptr())
        for tensor, original in zip((mask, protect, image), copies):
            self.assertTrue(torch.equal(tensor, original))
        out, _ = prepare_mask(mask)
        self.assertTrue(torch.equal(out, mask))
        self.assertNotEqual(out.data_ptr(), mask.data_ptr())


class TestOrderAndMath(unittest.TestCase):
    def test_invert_runs_first_then_grow(self):
        mask = block()  # white square, 24x24
        out, _ = prepare_mask(mask, invert=True, grow_shrink=4)
        # inverted: white background. Growing it eats into the square by 4 px.
        self.assertEqual(float(out[0, 32, 32]), 0.0)
        self.assertEqual(float(out[0, 32, 17]), 1.0)  # 3px inside the old edge
        self.assertEqual(float(out[0, 32, 10]), 1.0)

    def test_invert_with_protect_keeps_protected_zero(self):
        protect = block(top=0, bottom=10, left=0, right=64)
        out, _ = prepare_mask(block(), invert=True, protect_mask=protect, grow_shrink=6, feather=4)
        self.assertEqual(float(out[0, :10].max()), 0.0)

    def test_remove_specks(self):
        mask = block(top=10, bottom=30, left=10, right=30) .clone()  # 400 px region
        mask[0, 50:54, 50:55] = 1.0  # 20 px speck
        mask[0, 49, 50:55] = 0.3  # soft fringe
        out, _ = prepare_mask(mask, remove_specks=100)
        self.assertEqual(float(out[0, 50:54, 50:55].max()), 0.0)
        self.assertEqual(float(out[0, 49, 50:55].max()), 0.0)
        self.assertEqual(float(out[0, 15, 15]), 1.0)
        kept, _ = prepare_mask(mask, remove_specks=0)
        self.assertEqual(float(kept[0, 50, 50]), 1.0)

    def test_solidify(self):
        mask = block(value=0.9)
        mask[0, 0, 0] = 0.4
        out, _ = prepare_mask(mask, solidify=0.9)
        self.assertEqual(float(out[0, 30, 30]), 1.0)
        self.assertAlmostEqual(float(out[0, 0, 0]), 0.4, places=6)
        same, _ = prepare_mask(mask, solidify=1.0)
        self.assertTrue(torch.equal(same, mask))

    def test_fill_holes_small_closes_large_stays_and_border_never(self):
        mask = block(top=5, bottom=60, left=5, right=60)
        mask[0, 20:23, 20:23] = 0.0  # 9 px hole
        mask[0, 30:50, 30:50] = 0.0  # 400 px hand-on-hip gap
        mask[0, 5:8, 5:8] = 0.0  # still enclosed? no: touches nothing outside; keep as 9 px hole
        mask[0, 0:3, 0:3] = 0.0  # background corner, touches border
        out, _ = prepare_mask(mask, fill_holes_max_area=50)
        self.assertEqual(float(out[0, 21, 21]), 1.0)
        self.assertEqual(float(out[0, 40, 40]), 0.0)
        self.assertEqual(float(out[0, 1, 1]), 0.0)
        # the outer background (touches border) is never filled
        self.assertEqual(float(out[0, 62, 62]), 0.0)
        # off by default
        untouched, _ = prepare_mask(mask)
        self.assertEqual(float(untouched[0, 21, 21]), 0.0)

    def test_fill_holes_keeps_soft_fringe(self):
        mask = block(top=10, bottom=50, left=10, right=50)
        mask[0, 9, 10:50] = 0.4
        mask[0, 30:32, 30:32] = 0.0
        out, _ = prepare_mask(mask, fill_holes_max_area=20)
        self.assertAlmostEqual(float(out[0, 9, 20]), 0.4, places=6)
        self.assertEqual(float(out[0, 30, 30]), 1.0)

    def test_grow_is_rounded_and_border_safe(self):
        mask = block(top=30, bottom=34, left=30, right=34)
        out, _ = prepare_mask(mask, grow_shrink=6)
        self.assertEqual(float(out[0, 32, 24]), 1.0)  # straight edge grew 6
        self.assertEqual(float(out[0, 32, 23]), 0.0)
        self.assertEqual(float(out[0, 24, 24]), 0.0)  # corner is rounded, not square
        edge = torch.zeros(1, 16, 16)
        edge[:, :, 8:] = 1.0
        shrunk, _ = prepare_mask(edge, grow_shrink=-3)
        self.assertEqual(float(shrunk[0, 8, 15]), 1.0)  # touching the frame edge stays white
        self.assertEqual(float(shrunk[0, 8, 8]), 0.0)
        self.assertTrue(0.0 <= float(shrunk.min()) and float(shrunk.max()) <= 1.0)

    def test_feather_modes(self):
        strap = torch.zeros(1, 48, 48)
        strap[:, :, 22:26] = 1.0
        outward, _ = prepare_mask(strap, feather=8, feather_mode="outward")
        self.assertEqual(float(outward[0, 24, 23]), 1.0)  # core stays solid
        self.assertTrue(0.0 < float(outward[0, 24, 30]) < 1.0)  # fades outside
        inward, _ = prepare_mask(strap, feather=8, feather_mode="inward")
        self.assertTrue(bool((inward <= strap + 1e-6).all()))
        centered, _ = prepare_mask(strap, feather=8, feather_mode="centered")
        self.assertLess(float(centered[0, 24, 23]), 1.0)
        self.assertEqual(float(centered[0, 24, 23]), float(centered[0, 24, 24]))

    def test_feather_larger_than_image(self):
        out, _ = prepare_mask(block(h=16, w=16, top=4, bottom=12, left=4, right=12), feather=64)
        self.assertEqual(out.shape, (1, 16, 16))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_protect_applied_last_with_halo(self):
        protect = block(top=0, bottom=30, left=0, right=64)
        out, _ = prepare_mask(block(top=20, bottom=50), protect_mask=protect, grow_shrink=10, feather=8)
        self.assertEqual(float(out[0, :30].max()), 0.0)
        self.assertGreater(float(out[0, 35, 30]), 0.5)
        halo, _ = prepare_mask(block(top=20, bottom=50), protect_mask=protect, protect_halo=5)
        self.assertEqual(float(halo[0, 33, 30]), 0.0)
        self.assertEqual(float(prepare_mask(block(top=20, bottom=50), protect_mask=protect)[0][0, 33, 30]), 1.0)

    def test_soft_protect_attenuates(self):
        out, _ = prepare_mask(block(value=1.0), protect_mask=block(value=0.5))
        self.assertAlmostEqual(float(out[0, 30, 30]), 0.5, places=6)


class TestPreview(unittest.TestCase):
    def test_grayscale_when_no_image(self):
        _, preview = prepare_mask(block())
        self.assertEqual(preview.shape, (1, 64, 64, 3))
        self.assertEqual(preview.dtype, torch.float32)
        self.assertEqual(float(preview[0, 30, 30, 0]), 1.0)
        self.assertEqual(float(preview[0, 30, 30, 1]), 1.0)
        _, with_protect = prepare_mask(block(), protect_mask=block(top=0, bottom=10, value=1.0))
        self.assertGreater(float(with_protect[0, 5, 30, 2]), float(with_protect[0, 5, 30, 0]))

    def test_rgb_overlay_scales_with_opacity(self):
        image = torch.full((1, 64, 64, 3), 0.5)
        _, preview = prepare_mask(block(), image=image, preview_opacity=0.5)
        self.assertGreater(float(preview[0, 30, 30, 0]), 0.5)  # red up
        self.assertLess(float(preview[0, 30, 30, 1]), 0.5)
        self.assertAlmostEqual(float(preview[0, 2, 2, 0]), 0.5, places=6)  # outside unchanged
        _, off = prepare_mask(block(), image=image, preview_opacity=0.0)
        self.assertTrue(torch.allclose(off, image))

    def test_rgba_composites_over_charcoal(self):
        image = torch.zeros(1, 64, 64, 4)
        image[..., :3] = 1.0  # white, fully transparent
        _, preview = prepare_mask(block(), image=image, preview_opacity=0.0)
        self.assertEqual(preview.shape[-1], 3)
        self.assertAlmostEqual(float(preview[0, 2, 2, 0]), 0.12, places=5)

    def test_empty_frame_marked_others_unchanged(self):
        mask = torch.cat([block(), torch.zeros(1, 64, 64)])
        image = torch.full((2, 64, 64, 3), 0.5)
        with self.assertLogs(level="WARNING") as logs:
            out, preview = prepare_mask(mask, image=image)
        self.assertTrue(any("frame 1 is empty" in line for line in logs.output))
        self.assertAlmostEqual(float(preview[1, 0, 32, 0]), 1.0, places=5)  # red border
        self.assertAlmostEqual(float(preview[1, 0, 32, 1]), 0.0, places=5)
        self.assertAlmostEqual(float(preview[1, 32, 32, 0]), 0.5, places=5)  # centre untouched
        _, solo = prepare_mask(block(), image=image[:1])
        self.assertTrue(torch.equal(preview[0], solo[0]))

    def test_label_pixels_drawn_on_empty_frame(self):
        preview = build_preview(torch.zeros(1, 128, 128), None, None, 0.45)
        inner = preview[0, 10:40, 10:100]
        self.assertTrue(bool((inner[..., 0] > inner[..., 1]).any()))

    def test_full_frame_logs_info(self):
        with self.assertLogs(level="INFO") as logs:
            prepare_mask(torch.ones(1, 8, 8))
        self.assertTrue(any("completely full" in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()
