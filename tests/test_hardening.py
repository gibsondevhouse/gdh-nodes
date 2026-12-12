"""Stage 21 hardening: one test per wrong or silent result."""

import logging
import os
import tempfile
import json
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
import torch
from PIL import Image

from helpers import load_gdh_package

load_gdh_package()


class TestSolidifyZero(unittest.TestCase):
    def test_zero_threshold_keeps_black_black(self):
        from gdh_nodes.core.mask_prep import solidify_op

        mask = torch.zeros(1, 4, 4)
        mask[:, 0, 0] = 0.3
        out = solidify_op(mask, 0.0)
        self.assertEqual(float(out[0, 0, 0]), 1.0)
        self.assertEqual(float(out.sum()), 1.0)


class TestAspectTolerance(unittest.TestCase):
    def test_loader_resize_of_1642x1000_photo_pairs_with_the_photo(self):
        from gdh_nodes.core import inpaint_crop, mask_prep
        from gdh_nodes.core.image_loader import sdxl_target_size

        width, height = sdxl_target_size(1642, 1000)
        self.assertEqual((width, height), (1344, 768))
        photo = torch.zeros(1, 1000, 1642, 3)
        out = mask_prep._match_size(photo, "image", (height, width), channels_last=True)
        self.assertEqual(out.shape[1:3], (768, 1344))
        mask = inpaint_crop._match_mask_to_image(torch.zeros(1, height, width), "mask", 1000, 1642)
        self.assertEqual(mask.shape[1:], (1000, 1642))


class TestErrorNamesItsNode(unittest.TestCase):
    def test_inpaint_errors_name_the_inpaint_nodes(self):
        from gdh_nodes.core.inpaint_crop import crop_for_inpaint
        from gdh_nodes.core.inpaint_stitch import stitch_inpaint

        with self.assertRaisesRegex(ValueError, "^GDH Inpaint Crop:"):
            crop_for_inpaint(torch.zeros(4, 4), torch.zeros(1, 4, 4))
        mask = torch.zeros(1, 64, 64)
        mask[:, 16:48, 16:48] = 1.0
        payload = crop_for_inpaint(torch.zeros(1, 64, 64, 3), mask)[2]
        with self.assertRaisesRegex(ValueError, "^GDH Inpaint Stitch:"):
            stitch_inpaint(torch.zeros(4, 4), payload)


class TestCacheKeyShape(unittest.TestCase):
    def test_same_bytes_different_shape_do_not_collide(self):
        from gdh_nodes.core.segmentation import image_digest

        self.assertNotEqual(
            image_digest(torch.zeros(1, 64, 96, 3)), image_digest(torch.zeros(1, 96, 64, 3))
        )


class _FakeParser:
    def __init__(self):
        self.moves = []

    def to(self, *args, **kwargs):
        self.moves.append((args, kwargs))
        return self


class TestParserUnload(unittest.TestCase):
    def test_keep_loaded_off_unloads_even_on_a_cached_result(self):
        from gdh_nodes.core import segmentation as seg

        seg.clear_caches()
        self.addCleanup(seg.clear_caches)
        model = _FakeParser()
        seg._model_cache["m"] = (model, {})
        image = torch.zeros(1, 8, 8, 3)
        seg.cache_put((seg.image_digest(image), "m", 768), {}, [])
        seg.segment(image, "m", 768, keep_loaded=False)
        self.assertNotIn("m", seg._model_cache)
        self.assertIn((("cpu",), {}), model.moves)


class TestCropInRange(unittest.TestCase):
    def test_lanczos_upscale_stays_in_0_1(self):
        from gdh_nodes.core.inpaint_crop import crop_for_inpaint

        image = torch.zeros(1, 64, 64, 3)
        image[:, :, 32:] = 1.0
        mask = torch.zeros(1, 64, 64)
        mask[:, 16:48, 16:48] = 1.0
        cropped = crop_for_inpaint(image, mask)[0]
        self.assertGreaterEqual(float(cropped.min()), 0.0)
        self.assertLessEqual(float(cropped.max()), 1.0)


class TestStretchIsSaid(unittest.TestCase):
    def test_stretched_crop_is_logged(self):
        from gdh_nodes.core.inpaint_crop import crop_for_inpaint

        image = torch.zeros(1, 512, 512, 3)
        mask = torch.zeros(1, 512, 512)
        mask[:, 32:480, 32:480] = 1.0
        with self.assertLogs(level=logging.WARNING) as logs:
            crop_for_inpaint(image, mask, target_size="1536x640")
        self.assertIn("stretched", "\n".join(logs.output))


class TestZeroSteps(unittest.TestCase):
    def test_no_steps_to_run_is_an_error(self):
        from gdh_nodes.core.sdxl_ksampler import validate_sampling_params

        for start, end, steps in ((20, 10000, 20), (30, 10000, 20), (5, 5, 20)):
            with self.assertRaisesRegex(ValueError, "no steps would run"):
                validate_sampling_params(steps=steps, cfg=5.0, start_at_step=start, end_at_step=end)
        validate_sampling_params(steps=20, cfg=5.0, start_at_step=19, end_at_step=10000)


class TestNoNoiseNeedsLatent(unittest.TestCase):
    def test_add_noise_off_without_latent_is_an_error(self):
        from gdh_nodes.nodes.sampler_nodes import GDHSDXLKSampler

        with self.assertRaisesRegex(ValueError, "needs a latent_image"):
            GDHSDXLKSampler.execute(
                model=None, positive=None, negative=None,
                latent_resolution={"latent_resolution": "1024x1024 (1:1 Square)"}, batch_size=1,
                seed=0, steps=20, cfg=5.0, sampler_name="euler", scheduler="normal",
                add_noise=False, start_at_step=0, end_at_step=20,
                return_with_leftover_noise=False,
            )


class TestFloatResize(unittest.TestCase):
    def test_lanczos_resize_does_not_quantise(self):
        from gdh_nodes.nodes.finish_nodes import _resize

        out = _resize(torch.full((1, 8, 8, 3), 0.5004), 16, 16, "lanczos")
        self.assertLess(float((out - 0.5004).abs().max()), 1e-4)


class TestDark16Bit(unittest.TestCase):
    def test_dark_16_bit_png_stays_dark(self):
        from gdh_nodes.core.image_loader import read_upright

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "dark.png")
            Image.fromarray(np.full((4, 4), 200, dtype=np.uint16)).save(path)
            rgb, _ = read_upright(path)
        self.assertLessEqual(max(rgb.getextrema()[0]), 1)


class TestRegionNothingToDo(unittest.TestCase):
    def test_nothing_to_redraw_is_logged(self):
        from gdh_nodes.nodes.detail_nodes import GDHRegionDetail

        with self.assertLogs(level=logging.WARNING) as logs:
            GDHRegionDetail.execute(
                image=torch.zeros(1, 16, 16, 3), seed=0, steps=1, cfg=1.0, sampler_name="euler",
                scheduler="normal", grow=0, feather=0, face_on=True,
            )
        self.assertIn("nothing to redraw", "\n".join(logs.output))


class TestSeedStartsFixed(unittest.TestCase):
    def test_finish_and_detail_seed_control_starts_on_fixed(self):
        from comfy_api.latest import io as comfy_io

        from gdh_nodes.nodes.detail_nodes import GDHRegionDetail
        from gdh_nodes.nodes.finish_nodes import GDHTiledFinish

        for node in (GDHTiledFinish, GDHRegionDetail):
            seed = next(i for i in node.GET_SCHEMA().inputs if i.id == "seed")
            self.assertEqual(seed.control_after_generate, comfy_io.ControlAfterGenerate.fixed)


class TestInvertDeprecated(unittest.TestCase):
    def test_example_invert_and_segmenter_v1_are_deprecated(self):
        from gdh_nodes.nodes.example_nodes import GDHExampleInvert
        from gdh_nodes.nodes.segmentation_nodes import GDHSubjectSegmenter

        self.assertTrue(GDHExampleInvert.GET_SCHEMA().is_deprecated)
        self.assertTrue(GDHSubjectSegmenter.GET_SCHEMA().is_deprecated)


class TestLanczosTaps(unittest.TestCase):
    def test_lanczos_resamples_tap_by_tap_with_the_same_result(self):
        from gdh_nodes.core import inpaint_crop as ic

        x = torch.rand(2, 3, 20, 30)
        out = ic.resize_nchw(x, 50, 45, "lanczos")
        idx_h, w_h = ic._lanczos_1d_weights(20, 50, x.device, x.dtype)
        tmp = (x[:, :, idx_h, :] * w_h.view(1, 1, 50, -1, 1)).sum(dim=3)
        idx_w, w_w = ic._lanczos_1d_weights(30, 45, x.device, x.dtype)
        whole = (tmp[:, :, :, idx_w] * w_w.view(1, 1, 1, 45, -1)).sum(dim=4)
        torch.testing.assert_close(out, whole, atol=1e-5, rtol=0)
        self.assertTrue(callable(ic._weighted_taps))


class TestFinishOneFrameAtATime(unittest.TestCase):
    def test_upscale_model_gets_one_image_at_a_time(self):
        from gdh_nodes.nodes import finish_nodes

        seen = []

        def fake_upscale(model, image):
            seen.append(image.shape[0])
            return image.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)

        image = torch.rand(3, 16, 24, 3)
        with mock.patch.object(finish_nodes, "_model_upscale", fake_upscale):
            out = finish_nodes.GDHTiledFinish.execute(
                image=image, scale_by=2.0, redraw_strength=0.0, sharpen=0.0, seed=0, steps=1,
                cfg=1.0, sampler_name="euler", scheduler="normal", tile_size=1024, overlap=128,
                upscale_model="m",
            ).args[0]
        self.assertEqual(seen, [1, 1, 1])
        self.assertEqual(tuple(out.shape), (3, 32, 48, 3))
        self.assertFalse(torch.equal(out[0], out[1]))


class TestRoleMapsAreHalf(unittest.TestCase):
    def test_role_maps_are_kept_in_half_precision(self):
        from gdh_nodes.core.segmentation import predict_role_probs

        labels = {0: "background", 1: "hair"}
        roles = predict_role_probs(
            torch.rand(1, 64, 64, 3), lambda x: torch.zeros(1, 2, 16, 16), labels, long_edge=64
        )
        self.assertEqual({t.dtype for t in roles.values()}, {torch.float16})


class TestParserAsksForRoom(unittest.TestCase):
    def test_comfy_is_asked_to_free_memory_before_the_gpu_move(self):
        import comfy.model_management as mm

        from gdh_nodes.core import segmentation as seg

        seg.clear_caches()
        self.addCleanup(seg.clear_caches)
        order = []

        class Model:
            def to(self, *args, **kwargs):
                order.append("move")
                return self

        seg._model_cache["m"] = (Model(), {})
        with mock.patch.object(seg, "_torch_device", lambda: torch.device("cuda")), \
                mock.patch.object(mm, "module_size", lambda model: 10), \
                mock.patch.object(mm, "free_memory", lambda *a, **k: order.append("free")):
            seg.load_parser("m", True)
        self.assertEqual(order, ["free", "move"])


class TestNoNeedlessCopies(unittest.TestCase):
    def test_broadcast_does_not_copy_and_results_are_unchanged(self):
        from gdh_nodes.core.image_loader import _to_mask_tensor
        from gdh_nodes.core.mask_prep import _broadcast, prepare_mask

        one = torch.rand(1, 8, 8)
        many = _broadcast(one, 4)
        self.assertEqual(many.data_ptr(), one.data_ptr())
        image = torch.rand(1, 8, 8, 3)
        mask, preview = prepare_mask(torch.zeros(2, 8, 8), image=image)
        self.assertEqual((tuple(mask.shape), tuple(preview.shape)), ((2, 8, 8), (2, 8, 8, 3)))
        out = _to_mask_tensor(Image.new("L", (4, 4), 51))
        self.assertAlmostEqual(float(out[0, 0, 0]), 0.8, places=5)


class TestTooltipsSayTheTruth(unittest.TestCase):
    def test_step_and_crop_tooltips(self):
        from gdh_nodes.nodes.detail_nodes import GDHRegionDetail
        from gdh_nodes.nodes.sampler_nodes import GDHSDXLKSampler

        def tip(node, name):
            return next(i for i in node.GET_SCHEMA().inputs if i.id == name).tooltip

        self.assertIn("not included", tip(GDHSDXLKSampler, "end_at_step"))
        self.assertIn("start_at_step", tip(GDHSDXLKSampler, "latent_image"))
        self.assertIn("ControlNet", tip(GDHRegionDetail, "positive"))


class TestResultsShownOnNode(unittest.TestCase):
    def test_region_detail_report_and_segmenter_preview_are_shown(self):
        from gdh_nodes.core import segmentation as seg
        from gdh_nodes.nodes import segmentation_nodes
        from gdh_nodes.nodes.detail_nodes import GDHRegionDetail

        out = GDHRegionDetail.execute(
            image=torch.zeros(1, 16, 16, 3), seed=0, steps=1, cfg=1.0, sampler_name="euler",
            scheduler="normal", grow=0, feather=0, face_on=True,
        )
        self.assertIn("face", out.ui.as_dict()["text"][0])

        roles = {r: torch.zeros(1, 8, 8) for r in ("person", *seg.PART_ROLES, seg.MOUTH_ROLE)}
        node = segmentation_nodes.GDHSubjectSegmenterV2
        shown = []
        kwargs = dict(
            image=torch.zeros(1, 8, 8, 3), parsing_model="m", include_person=True,
            include_background=False, include_clothes=False, include_face=False,
            include_hair=False, include_skin=False, include_eyes=False, threshold=0.5,
            analysis_long_edge=768, preview_opacity=0.45, keep_loaded=False,
        )
        with mock.patch.object(segmentation_nodes, "segment", lambda *a: (roles, [])), \
                mock.patch.object(node, "hidden", object(), create=True), \
                mock.patch.object(segmentation_nodes.ui, "PreviewImage",
                                  lambda image, cls=None: shown.append(tuple(image.shape)) or {"images": []}):
            node.execute(**kwargs)
        self.assertEqual(shown, [(1, 8, 8, 3)])


class TestLoaderFollowsComfyDtype(unittest.TestCase):
    def test_outputs_use_the_intermediate_dtype(self):
        import comfy.model_management as mm
        import folder_paths

        from gdh_nodes.nodes import image_nodes

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.png")
            Image.new("RGB", (64, 64)).save(path)
            with mock.patch.object(folder_paths, "exists_annotated_filepath", lambda name: True), \
                    mock.patch.object(folder_paths, "get_annotated_filepath", lambda name: path), \
                    mock.patch.object(image_nodes, "_allowed_dirs", lambda: [folder]), \
                    mock.patch.object(mm, "intermediate_dtype", lambda: torch.float16):
                out = image_nodes.GDHImageLoader.execute(image="a.png").args
        self.assertEqual({out[0].dtype, out[1].dtype, out[5].dtype}, {torch.float16})

class TestExamplesAndMessagesAgree(unittest.TestCase):
    def test_example_workflows_keep_the_fixed_seed(self):
        root = Path(__file__).resolve().parent.parent / "workflows"
        for name, node_type in (("tiled-finish-basic", "GDH_TiledFinish"), ("region-detail-basic", "GDH_RegionDetail")):
            data = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
            for node in data["nodes"]:
                if node["type"] == node_type:
                    self.assertNotIn("randomize", json.dumps(node), name)

    def test_zero_step_error_says_which_setting_to_change(self):
        from gdh_nodes.core.sdxl_ksampler import validate_sampling_params as check

        with self.assertRaisesRegex(ValueError, "Raise end_at_step"):
            check(steps=30, cfg=5.0, start_at_step=20, end_at_step=10)
        with self.assertRaisesRegex(ValueError, "Raise steps or lower start_at_step"):
            check(steps=20, cfg=5.0, start_at_step=20, end_at_step=10000)


class TestFeatherIsSmooth(unittest.TestCase):
    def test_outward_and_inward_have_no_step_at_the_edge(self):
        from gdh_nodes.core.mask_prep import feather_op

        mask = torch.zeros(1, 64, 64)
        mask[:, 16:48, 16:48] = 1.0
        for mode in ("outward", "inward"):
            line = feather_op(mask, 12, mode)[0, 32]
            self.assertLessEqual(float(line.diff().abs().max()), 0.22, mode)
        out = feather_op(mask, 12, "outward")
        self.assertTrue(bool((out >= mask).all()))
        self.assertLess(float(out[0, 32, 2]), 0.01)
        self.assertTrue(bool((feather_op(mask, 12, "inward") <= mask).all()))

    def test_local_max_matches_a_plain_max_pool(self):
        from gdh_nodes.core.mask_prep import _local_max

        mask = torch.rand(2, 40, 33)
        for radius in (1, 2, 7, 64):
            size = 2 * radius + 1
            plain = torch.nn.functional.max_pool2d(mask.unsqueeze(1), size, stride=1, padding=radius)
            torch.testing.assert_close(_local_max(mask, radius), plain.squeeze(1), rtol=0, atol=0)

    def test_a_soft_mask_keeps_its_strength(self):
        from gdh_nodes.core.mask_prep import feather_op

        soft = torch.zeros(1, 64, 64)
        soft[:, 8:56, 8:56] = 0.5
        for mode in ("outward", "inward"):
            out = feather_op(soft, 8, mode)
            self.assertLessEqual(float(out.max()), 0.5 + 1e-6, mode)
            self.assertAlmostEqual(float(out[0, 32, 32]), 0.5, places=5)


class TestNewSegmenterDoesNotSelectEverything(unittest.TestCase):
    def test_background_starts_unticked(self):
        from gdh_nodes.nodes.segmentation_nodes import GDHSubjectSegmenterV2

        inputs = {i.id: i for i in GDHSubjectSegmenterV2.GET_SCHEMA().inputs}
        self.assertFalse(inputs["include_background"].default)
        self.assertTrue(inputs["include_person"].default)


if __name__ == "__main__":
    unittest.main()
