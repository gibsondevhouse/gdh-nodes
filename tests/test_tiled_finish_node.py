"""Unit tests for the GDH Tiled Finish node (stubbed sampling)."""

import unittest
from unittest import mock

import torch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.nodes import finish_nodes  # noqa: E402
from gdh_nodes.nodes.finish_nodes import GDHTiledFinish  # noqa: E402


class _FakeVae:
    def encode(self, pixels):
        return pixels

    def decode(self, samples):
        return samples


_WIRED = dict(model="model", positive="positive", negative="negative", vae=_FakeVae())


class TestNode(unittest.TestCase):
    def _run(self, image, **kwargs):
        settings = dict(
            scale_by=2.0,
            redraw_strength=0.0, sharpen=0.0, seed=7, steps=4, cfg=5.0,
            sampler_name="euler", scheduler="normal", tile_size=512, overlap=64,
        )
        settings.update(kwargs)
        return GDHTiledFinish.execute(image, **settings).args[0]

    def test_schema_order(self):
        schema = GDHTiledFinish.GET_SCHEMA()
        self.assertEqual(schema.node_id, "GDH_TiledFinish")
        self.assertEqual(
            [i.id for i in schema.inputs],
            ["image", "model", "positive", "negative", "vae", "scale_by", "redraw_strength",
             "sharpen", "seed", "steps", "cfg", "sampler_name", "scheduler", "tile_size",
              "overlap", "upscale_model"],
        )
        optional = [i.id for i in schema.inputs if i.optional]
        self.assertEqual(optional, ["model", "positive", "negative", "vae", "upscale_model"])

    def test_resize_only_batch_and_rgba(self):
        image = torch.rand(2, 64, 96, 4)
        before = image.clone()
        with mock.patch.object(finish_nodes, "_sample") as sample:
            out = self._run(image)
        sample.assert_not_called()
        self.assertEqual(out.shape, (2, 128, 192, 4))
        self.assertTrue(torch.equal(image, before))

    def test_redraw_runs_each_tile_with_its_own_seed(self):
        seeds = []

        def fake(model, seed, steps, cfg, sampler, scheduler, pos, neg, latent, denoise, callback):
            seeds.append(seed)
            self.assertEqual(denoise, 0.2)
            for step in range(steps):
                callback(step, None, None, steps)
            return latent

        bar = mock.Mock()
        with mock.patch.object(finish_nodes, "_sample", fake), mock.patch.object(
            finish_nodes, "_progress_bar", return_value=bar
        ) as make_bar:
            out = self._run(torch.rand(2, 512, 512, 3), redraw_strength=0.2, **_WIRED)
        self.assertEqual(out.shape, (2, 1024, 1024, 3))
        self.assertEqual(seeds, list(range(7, 7 + 8)))
        make_bar.assert_called_once_with(2 * 4 * 4)
        values = [call.args[0] for call in bar.update_absolute.call_args_list]
        self.assertEqual(values, list(range(1, 33)))

    def test_redraw_without_model_names_the_missing_inputs(self):
        with self.assertRaisesRegex(ValueError, "model, positive, negative.*redraw_strength to 0"):
            self._run(torch.rand(1, 64, 64, 3), redraw_strength=0.2)

    def test_lazy_inputs_only_requested_for_redraw(self):
        unloaded = dict(model=None, positive=None, negative=None, vae=None)
        self.assertEqual(GDHTiledFinish.check_lazy_status(redraw_strength=0.0, **unloaded), [])
        self.assertEqual(
            GDHTiledFinish.check_lazy_status(redraw_strength=0.2, **unloaded),
            ["model", "positive", "negative", "vae"],
        )
        self.assertEqual(GDHTiledFinish.check_lazy_status(redraw_strength=0.2), [])

    def test_all_off_output_does_not_share_memory_with_input(self):
        image = torch.rand(1, 64, 64, 3)
        out = self._run(image, scale_by=1.0)
        out += 1.0
        self.assertLessEqual(float(image.max()), 1.0)

    def test_upscale_model_is_used_then_resized_to_target(self):
        def fake(_model, image):
            return image.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)

        with mock.patch.object(finish_nodes, "_model_upscale", side_effect=fake) as upscale:
            out = self._run(torch.rand(1, 64, 64, 3), upscale_model=object())
        upscale.assert_called_once()
        self.assertEqual(out.shape, (1, 128, 128, 3))

    def test_scale_one_keeps_input_untouched(self):
        image = torch.rand(1, 64, 64, 3)
        out = self._run(image, scale_by=1.0)
        self.assertTrue(torch.equal(out, image))
        self.assertIsNot(out, image)


if __name__ == "__main__":
    unittest.main()
