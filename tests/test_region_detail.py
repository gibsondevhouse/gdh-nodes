"""Unit tests for the masked detail core loop."""

import unittest

import torch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.region_detail import (  # noqa: E402
    Job,
    detail_parts,
    job_seed_offset,
    plan_jobs,
)

ALL_ON = {"clothes": True, "hair": True, "face": True, "eyes": True, "mouth": True}


def _mask(y0, y1, x0, x1, batch=1, size=512):
    mask = torch.zeros(batch, size, size)
    mask[:, y0:y1, x0:x1] = 1.0
    return mask


def _white(crop, crop_mask, job, index):
    return torch.ones_like(crop)


def _run(image, masks, on=ALL_ON, grow=0, feather=0, redraw=_white):
    jobs, ready, notes = plan_jobs(image.shape[0], on, masks)
    return detail_parts(image, jobs, ready, notes, grow=grow, feather=feather, redraw=redraw)


class TestPlan(unittest.TestCase):
    def test_order_is_fixed_and_off_parts_do_not_run(self):
        masks = {p: _mask(0, 10, 0, 10) for p in ALL_ON}
        jobs, _, notes = plan_jobs(1, {**ALL_ON, "clothes": False}, masks)
        self.assertEqual([j.part for j in jobs], ["hair", "face", "mouth", "eyes"])
        self.assertIn("clothes: off", notes)

    def test_missing_and_empty_masks_are_skipped_with_a_reason(self):
        jobs, _, notes = plan_jobs(1, ALL_ON, {"face": torch.zeros(1, 64, 64)})
        self.assertEqual(jobs, [])
        self.assertIn("face: skipped, mask is empty", notes)
        self.assertIn("eyes: skipped, no mask connected", notes)

    def test_mask_from_another_shape_is_refused(self):
        with self.assertRaisesRegex(ValueError, "face_mask"):
            plan_jobs(1, ALL_ON, {"face": _mask(0, 9, 0, 9, size=64)}, (64, 128))

    def test_adding_mouth_did_not_move_other_seeds(self):
        parts = ("clothes", "hair", "face", "eyes", "mouth")
        self.assertEqual([job_seed_offset(Job(0, p)) for p in parts], [0, 1, 2, 3, 4])

    def test_wrong_batch_names_the_input(self):
        with self.assertRaisesRegex(ValueError, "face_mask"):
            plan_jobs(2, ALL_ON, {"face": torch.zeros(3, 8, 8)})


class TestDetail(unittest.TestCase):
    def test_only_masked_pixels_change(self):
        image = torch.zeros(1, 512, 512, 3)
        out, preview, report = _run(image, {"face": _mask(100, 200, 100, 200)})
        self.assertGreater(float(out[0, 150, 150, 0]), 0.99)
        self.assertEqual(float(out[0, 400, 400].sum()), 0.0)
        self.assertEqual(float(image.sum()), 0.0)
        self.assertEqual(preview.shape, (1, 512, 512, 3))
        self.assertIn("face: redrawn at", report)

    def test_later_parts_see_earlier_results(self):
        seen = []

        def record(crop, crop_mask, job, index):
            seen.append(float(crop.max()))
            return torch.ones_like(crop)

        mask = _mask(100, 200, 100, 200)
        _run(torch.zeros(1, 512, 512, 3), {"face": mask, "eyes": mask}, redraw=record)
        self.assertEqual(seen[0], 0.0)
        self.assertGreater(seen[1], 0.99)

    def test_batch_and_alpha(self):
        image = torch.zeros(2, 512, 512, 4)
        image[..., 3] = 0.5
        out, _, _ = _run(image, {"face": _mask(10, 90, 10, 90)})
        self.assertGreater(float(out[1, 50, 50, 0]), 0.99)
        self.assertTrue(torch.equal(out[..., 3], image[..., 3]))

    def test_nothing_to_run_returns_the_image(self):
        image = torch.rand(1, 64, 64, 3)
        out, _, _ = _run(image, {})
        self.assertTrue(torch.equal(out, image))
        self.assertIsNot(out, image)


if __name__ == "__main__":
    unittest.main()
