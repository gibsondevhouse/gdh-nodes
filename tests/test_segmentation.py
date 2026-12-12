"""Unit tests for core/segmentation.py (fake model outputs, no weights needed)."""

import unittest

import torch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core import segmentation as seg  # noqa: E402

ATR = {0: "Background", 1: "Hat", 2: "Hair", 3: "Sunglasses", 4: "Upper-clothes", 5: "Skirt",
       6: "Pants", 7: "Dress", 8: "Belt", 9: "Left-shoe", 10: "Right-shoe", 11: "Face",
       12: "Left-leg", 13: "Right-leg", 14: "Left-arm", 15: "Right-arm", 16: "Bag", 17: "Scarf"}
FASHN = {0: "background", 1: "face", 2: "hair", 3: "top", 4: "dress", 5: "skirt", 6: "pants",
         7: "belt", 8: "bag", 9: "hat", 10: "scarf", 11: "glasses", 12: "arms", 13: "hands",
         14: "legs", 15: "feet", 16: "torso", 17: "jewelry"}
CELEB = {0: "background", 1: "skin", 2: "nose", 3: "eye_g", 4: "l_eye", 5: "r_eye", 6: "l_brow",
         7: "r_brow", 8: "l_ear", 9: "r_ear", 10: "mouth", 11: "u_lip", 12: "l_lip", 13: "hair",
         14: "hat", 15: "ear_r", 16: "neck_l", 17: "neck", 18: "cloth"}
TOY = {0: "background", 1: "hair", 2: "upper-clothes", 3: "face"}


def _toy_forward(x):
    """Logits that put class k in the k-th quarter of the image width."""
    _, _, h, w = x.shape
    lh, lw = max(h // 4, 1), max(w // 4, 4)
    logits = torch.full((1, 4, lh, lw), -10.0)
    for k in range(4):
        logits[:, k, :, k * lw // 4:(k + 1) * lw // 4] = 10.0
    return logits


class TestClassifyLabels(unittest.TestCase):
    def test_atr_model(self):
        roles = seg.classify_labels(ATR)
        self.assertEqual(roles["background"], [0])
        self.assertEqual(roles["hair"], [2])
        self.assertEqual(roles["face"], [11])
        self.assertEqual(sorted(roles["clothes"]), [4, 5, 6, 7, 8, 17])
        self.assertEqual(roles["eyes"], [])

    def test_hands_are_skin_not_clothes(self):
        roles = seg.classify_labels(FASHN)
        self.assertIn(13, roles["skin"])
        self.assertNotIn(13, roles["clothes"])
        self.assertEqual(roles["face"], [1])
        self.assertEqual(roles["eyes"], [])

    def test_face_parsing_model_has_eyes(self):
        roles = seg.classify_labels(CELEB)
        self.assertEqual(sorted(roles["eyes"]), [4, 5])
        self.assertIn(1, roles["face"])  # facial skin counts as face when no body classes exist
        self.assertIn(4, roles["face"])
        self.assertEqual(roles["clothes"], [18])

    def test_skin_is_face_only_for_body_models(self):
        roles = seg.classify_labels(FASHN)
        self.assertEqual(roles["face"], [1])
        self.assertIn(1, roles["skin"])

    def test_missing_roles(self):
        self.assertEqual(seg.missing_roles(ATR), ["eyes", "mouth"])
        self.assertEqual(seg.missing_roles(CELEB), [])


class TestSoftThreshold(unittest.TestCase):
    def test_curve(self):
        out = seg.soft_threshold(torch.tensor([0.0, 0.3, 0.5, 0.7, 1.0]), 0.5)
        self.assertEqual(float(out[0]), 0.0)
        self.assertEqual(float(out[1]), 0.0)
        self.assertAlmostEqual(float(out[2]), 0.5, places=5)
        self.assertEqual(float(out[3]), 1.0)
        self.assertEqual(float(out[4]), 1.0)


class TestPredict(unittest.TestCase):
    def setUp(self):
        self.image = torch.rand(2, 64, 96, 3)
        self.probs = seg.predict_role_probs(self.image, _toy_forward, TOY, long_edge=96)

    def test_shapes_and_range(self):
        for role, tensor in self.probs.items():
            self.assertEqual(tensor.shape, (2, 64, 96), role)
            self.assertEqual(tensor.dtype, torch.float16)  # kept half in RAM; build_masks widens it
            self.assertGreaterEqual(float(tensor.min()), 0.0)
            self.assertLessEqual(float(tensor.max()), 1.0)

    def test_regions(self):
        p = self.probs
        self.assertLess(float(p["person"][0, 32, 4]), 0.05)  # background quarter
        self.assertGreater(float(p["person"][0, 32, 36]), 0.95)
        self.assertGreater(float(p["hair"][0, 32, 36]), 0.95)
        self.assertGreater(float(p["clothes"][1, 32, 60]), 0.95)
        self.assertGreater(float(p["face"][1, 32, 84]), 0.95)
        self.assertLess(float(p["eyes"].max()), 0.01)

    def test_rgba_and_input_untouched(self):
        rgba = torch.rand(1, 64, 96, 4)
        before = rgba.clone()
        out = seg.predict_role_probs(rgba, _toy_forward, TOY, long_edge=96)
        self.assertEqual(out["person"].shape, (1, 64, 96))
        self.assertTrue(torch.equal(rgba, before))

    def test_model_without_background_is_rejected(self):
        with self.assertRaises(ValueError):
            seg.predict_role_probs(self.image, _toy_forward, {0: "hair", 1: "face"})

    def test_bad_image_shape(self):
        with self.assertRaises(ValueError):
            seg.predict_role_probs(torch.rand(64, 96, 3), _toy_forward, TOY)


class TestBuildMasks(unittest.TestCase):
    def setUp(self):
        image = torch.rand(2, 64, 96, 3)
        self.probs = seg.predict_role_probs(image, _toy_forward, TOY, long_edge=96)
        self.all_on = {r: True for r in seg.ROLES}

    def test_background_is_inverse_of_person(self):
        out, _ = seg.build_masks(self.probs, self.all_on)
        self.assertTrue(torch.allclose(out["background"], 1.0 - out["person"]))

    def test_unticked_masks_are_zero_but_same_shape(self):
        include = dict(self.all_on, clothes=False, hair=False)
        out, raw = seg.build_masks(self.probs, include)
        self.assertEqual(out["clothes"].shape, (2, 64, 96))
        self.assertEqual(float(out["clothes"].sum()), 0.0)
        self.assertGreater(float(raw["clothes"].sum()), 0.0)  # raw keeps it for the preview
        self.assertEqual(float(out["face_hair"][0, 32, 36]), 0.0)  # hair unticked
        self.assertGreater(float(out["face_hair"][0, 32, 84]), 0.9)  # face ticked

    def test_selected_is_union_of_ticked(self):
        include = {r: False for r in seg.ROLES}
        include.update(clothes=True, hair=True)
        out, _ = seg.build_masks(self.probs, include)
        self.assertGreater(float(out["selected"][0, 32, 36]), 0.9)  # hair
        self.assertGreater(float(out["selected"][0, 32, 60]), 0.9)  # clothes
        self.assertLess(float(out["selected"][0, 32, 84]), 0.05)  # face, not ticked
        self.assertLess(float(out["selected"][0, 32, 4]), 0.05)

    def test_nothing_ticked_gives_all_empty(self):
        out, _ = seg.build_masks(self.probs, {r: False for r in seg.ROLES})
        for name, tensor in out.items():
            self.assertEqual(float(tensor.sum()), 0.0, name)

    def test_inputs_not_mutated(self):
        before = {k: v.clone() for k, v in self.probs.items()}
        out, _ = seg.build_masks(self.probs, self.all_on)
        out["person"].zero_()
        for k, v in self.probs.items():
            self.assertTrue(torch.equal(v, before[k]), k)

    def test_threshold_moves_the_masks(self):
        probs = {k: torch.full((1, 8, 8), 0.4) for k in ("person", *seg.PART_ROLES)}
        low, _ = seg.build_masks(probs, self.all_on, threshold=0.3)
        high, _ = seg.build_masks(probs, self.all_on, threshold=0.7)
        self.assertGreater(float(low["clothes"].sum()), float(high["clothes"].sum()))


class TestPreview(unittest.TestCase):
    def setUp(self):
        self.image = torch.rand(2, 64, 96, 3)
        probs = seg.predict_role_probs(self.image, _toy_forward, TOY, long_edge=96)
        self.include = {r: True for r in seg.ROLES}
        _, self.raw = seg.build_masks(probs, self.include)

    def test_shape_range_and_input_untouched(self):
        before = self.image.clone()
        preview = seg.render_preview(self.image, self.raw, self.include)
        self.assertEqual(preview.shape, (2, 64, 96, 3))
        self.assertGreaterEqual(float(preview.min()), 0.0)
        self.assertLessEqual(float(preview.max()), 1.0)
        self.assertTrue(torch.equal(self.image, before))

    def test_unticked_area_is_greyed(self):
        image = torch.zeros(1, 64, 96, 3)
        image[..., 0] = 1.0  # pure red photo
        include = {r: False for r in seg.ROLES}
        include["face"] = True
        probs = seg.predict_role_probs(image, _toy_forward, TOY, long_edge=96)
        _, raw = seg.build_masks(probs, include)
        preview = seg.render_preview(image, raw, include)
        grey_px = preview[0, 32, 60]  # clothes quarter, unticked: less saturated than pure red
        self.assertLess(float(grey_px[0] - grey_px[1]), 0.5)

    def test_rgba_ok(self):
        rgba = torch.rand(1, 64, 96, 4)
        preview = seg.render_preview(rgba, {k: v[:1] for k, v in self.raw.items()}, self.include)
        self.assertEqual(preview.shape, (1, 64, 96, 3))


class TestCache(unittest.TestCase):
    def setUp(self):
        seg.clear_caches()

    def test_digest_is_stable_and_content_based(self):
        a = torch.rand(1, 8, 8, 3)
        self.assertEqual(seg.image_digest(a), seg.image_digest(a.clone()))
        self.assertNotEqual(seg.image_digest(a), seg.image_digest(a + 0.1))

    def test_lru_evicts_oldest(self):
        roles = {"person": torch.zeros(1, 2, 2)}
        for i in range(3):
            seg.cache_put(("k", i), roles, [])
        self.assertIsNone(seg.cache_get(("k", 0)))
        self.assertIsNotNone(seg.cache_get(("k", 2)))




class TestMouth(unittest.TestCase):
    LABELS = {0: "background", 1: "skin", 2: "mouth", 3: "u_lip", 4: "l_lip"}

    def test_mouth_is_inner_mouth_and_lips_and_stays_part_of_face(self):
        roles = seg.classify_labels(self.LABELS)
        self.assertEqual(roles["mouth"], [2, 3, 4])
        self.assertTrue(set(roles["mouth"]) <= set(roles["face"]))

    def test_mouth_output_only_when_ticked(self):
        probs = {r: torch.zeros(1, 8, 8) for r in ("person", *seg.PART_ROLES)}
        probs["mouth"] = torch.ones(1, 8, 8)
        on, _ = seg.build_masks(probs, {"mouth": True})
        off, _ = seg.build_masks(probs, {})
        self.assertEqual(float(on["mouth"].min()), 1.0)
        self.assertEqual(float(on["selected"].min()), 1.0)
        self.assertEqual(float(off["mouth"].max()), 0.0)


if __name__ == "__main__":
    unittest.main()
