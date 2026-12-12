"""Unit tests for the GDH Region Detail node (stubbed sampling)."""

import unittest
from unittest import mock

import torch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.nodes import detail_nodes  # noqa: E402
from gdh_nodes.nodes.detail_nodes import GDHRegionDetail  # noqa: E402


class _FakeVae:
    def encode(self, pixels):
        return pixels

    def decode(self, samples):
        return samples


class _FakeClip:
    def tokenize(self, text):
        return text

    def encode_from_tokens_scheduled(self, tokens):
        return f"cond:{tokens}"


def _mask():
    mask = torch.zeros(1, 512, 512)
    mask[:, 100:200, 100:200] = 1.0
    return mask


def _settings(**kwargs):
    settings = dict(
        seed=1, steps=4, cfg=5.0, sampler_name="euler", scheduler="normal", grow=0, feather=0,
        model="model", clip=_FakeClip(), vae=_FakeVae(), positive="base", negative="neg",
    )
    for part in ("clothes", "hair", "face", "eyes", "mouth"):
        settings.update({f"{part}_on": True, f"{part}_prompt": "", f"{part}_strength": 0.4})
    settings.update(kwargs)
    return settings


class TestNode(unittest.TestCase):
    def test_schema_order(self):
        ids = [i.id for i in GDHRegionDetail.GET_SCHEMA().inputs]
        self.assertEqual(ids[:6], ["image", "model", "clip", "vae", "positive", "negative"])
        self.assertEqual(ids[13:17], ["clothes_on", "clothes_mask", "clothes_prompt", "clothes_strength"])
        self.assertEqual(ids[-4:], ["mouth_on", "mouth_mask", "mouth_prompt", "mouth_strength"])

    def test_part_prompt_overrides_positive_and_strength_is_used(self):
        calls = []

        def fake(model, seed, steps, cfg, sampler, scheduler, positive, negative, samples,
                 denoise, noise_mask, callback):
            calls.append((seed, positive, denoise, noise_mask.shape[1]))
            callback(0)
            return samples

        with mock.patch.object(detail_nodes, "_sample", fake), \
                mock.patch.object(detail_nodes, "_progress_bar"):
            output = GDHRegionDetail.execute(
                torch.zeros(1, 512, 512, 3),
                **_settings(hair_mask=_mask(), face_mask=_mask(), face_prompt=" pores ",
                            face_strength=0.25),
            )
        self.assertEqual(calls, [(2, "base", 0.4, 1), (3, "cond:pores", 0.25, 1)])
        self.assertIn("face: redrawn", output.args[2])

    def test_lazy_skips_checkpoint_when_nothing_runs(self):
        image = torch.zeros(1, 64, 64, 3)
        kwargs = {"model": None, "vae": None, "face_on": True, "face_mask": torch.zeros(1, 64, 64)}
        self.assertEqual(GDHRegionDetail.check_lazy_status(image=image, **kwargs), [])

    def test_lazy_asks_only_for_what_the_prompts_need(self):
        image = torch.zeros(1, 512, 512, 3)
        kwargs = dict(model=None, clip=None, vae=None, positive=None, negative=None,
                      face_on=True, face_mask=_mask(), face_prompt="skin")
        self.assertEqual(
            GDHRegionDetail.check_lazy_status(image=image, **kwargs),
            ["model", "vae", "negative", "clip"],
        )

    def test_missing_wire_is_named(self):
        with self.assertRaisesRegex(ValueError, "model"):
            GDHRegionDetail.execute(
                torch.zeros(1, 512, 512, 3), **_settings(face_mask=_mask(), model=None)
            )


if __name__ == "__main__":
    unittest.main()
