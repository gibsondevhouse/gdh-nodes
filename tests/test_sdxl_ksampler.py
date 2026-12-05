"""Unit tests for the GDH SDXL KSampler core helpers and V3 node."""

import math
import unittest
from unittest.mock import patch

import torch
from comfy_api.latest import io

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.sdxl_ksampler import (  # noqa: E402
    CUSTOM_RESOLUTION,
    DEFAULT_CFG,
    DEFAULT_RESOLUTION,
    DEFAULT_STEPS,
    MAX_BATCH_SIZE,
    MAX_RESOLUTION,
    MAX_STEPS,
    MIN_RESOLUTION,
    RESOLUTION_STEP,
    SDXL_DOWNSCALE_RATIO,
    SDXL_LATENT_CHANNELS,
    SDXL_RESOLUTION_PRESETS,
    HandoverConfig,
    build_handover_config,
    create_empty_sdxl_latent,
    resolve_latent_dimensions,
    resolve_latent_input,
    validate_sampling_params,
)
from gdh_nodes.nodes import sampler_nodes  # noqa: E402
from gdh_nodes.nodes.sampler_nodes import GDHSDXLKSampler  # noqa: E402


def _input_by_id(schema, input_id):
    for schema_input in schema.inputs:
        if schema_input.id == input_id:
            return schema_input
    raise AssertionError(f"input {input_id!r} not found in schema")


class TestSDXLKSamplerSchema(unittest.TestCase):
    """Schema contract: ids, DynamicCombo presets, handover visibility, tooltips."""

    @classmethod
    def setUpClass(cls):
        cls.schema = GDHSDXLKSampler.GET_SCHEMA()

    def test_identity_and_output(self):
        self.assertEqual(self.schema.node_id, "GDH_SDXLKSampler")
        self.assertEqual(self.schema.display_name, "GDH SDXL KSampler")
        self.assertEqual(self.schema.category, "GDH/Sampling")
        self.assertEqual(
            [output.get_io_type() for output in self.schema.outputs],
            ["LATENT"],
        )

    def test_input_order_is_stable(self):
        expected = [
            "model",
            "positive",
            "negative",
            "latent_image",
            "latent_resolution",
            "batch_size",
            "seed",
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "add_noise",
            "start_at_step",
            "end_at_step",
            "return_with_leftover_noise",
        ]
        self.assertEqual([inp.id for inp in self.schema.inputs], expected)

    def test_latent_image_is_optional(self):
        self.assertTrue(_input_by_id(self.schema, "latent_image").optional)

    def test_latent_resolution_dynamic_combo(self):
        res_input = _input_by_id(self.schema, "latent_resolution")
        self.assertIsInstance(res_input, io.DynamicCombo.Input)
        option_keys = [opt.key for opt in res_input.options]
        self.assertEqual(option_keys, [*SDXL_RESOLUTION_PRESETS.keys(), CUSTOM_RESOLUTION])

        for opt in res_input.options[:-1]:
            self.assertEqual(opt.inputs, [])

        custom_opt = res_input.options[-1]
        self.assertEqual(custom_opt.key, CUSTOM_RESOLUTION)
        self.assertEqual([inp.id for inp in custom_opt.inputs], ["width", "height"])
        for dim_input in custom_opt.inputs:
            self.assertEqual(
                (dim_input.default, dim_input.min, dim_input.max, dim_input.step),
                (1024, MIN_RESOLUTION, MAX_RESOLUTION, RESOLUTION_STEP),
            )
            self.assertTrue(dim_input.tooltip)

    def test_widget_options_and_handover_visibility(self):
        seed_input = _input_by_id(self.schema, "seed")
        self.assertTrue(seed_input.control_after_generate)

        cfg_input = _input_by_id(self.schema, "cfg")
        self.assertEqual(cfg_input.default, DEFAULT_CFG)
        self.assertEqual(cfg_input.display_mode, io.NumberDisplay.number)

        for handover_id in (
            "add_noise",
            "start_at_step",
            "end_at_step",
            "return_with_leftover_noise",
        ):
            self.assertFalse(bool(_input_by_id(self.schema, handover_id).advanced))

    def test_every_input_has_tooltip(self):
        for inp in self.schema.inputs:
            self.assertTrue(inp.tooltip, f"{inp.id} is missing a tooltip")

    def test_v1_serialization_smoke(self):
        v1_info = self.schema.get_v1_info(GDHSDXLKSampler)
        self.assertEqual(v1_info.name, "GDH_SDXLKSampler")
        input_types = GDHSDXLKSampler.INPUT_TYPES()
        self.assertIn("required", input_types)
        self.assertIn("optional", input_types)
        self.assertIn("latent_image", input_types["optional"])
        self.assertIn("latent_resolution", input_types["required"])


class TestLatentSelection(unittest.TestCase):
    """Pure helpers for presets, custom WxH, batch sizing, and external LATENT override."""

    def test_all_nine_presets_resolve_and_allocate(self):
        self.assertEqual(len(SDXL_RESOLUTION_PRESETS), 9)
        for label, (expected_w, expected_h) in SDXL_RESOLUTION_PRESETS.items():
            with self.subTest(preset=label):
                self.assertEqual(resolve_latent_dimensions({"latent_resolution": label}), (expected_w, expected_h))
                self.assertEqual(resolve_latent_dimensions(label), (expected_w, expected_h))
                latent = resolve_latent_input(None, {"latent_resolution": label}, batch_size=1)
                self.assertEqual(
                    tuple(latent["samples"].shape),
                    (1, SDXL_LATENT_CHANNELS, expected_h // SDXL_DOWNSCALE_RATIO, expected_w // SDXL_DOWNSCALE_RATIO),
                )
                self.assertEqual(latent["downscale_ratio_spacial"], SDXL_DOWNSCALE_RATIO)
                self.assertTrue(torch.all(latent["samples"] == 0))

    def test_batch_size_gt_one(self):
        latent = resolve_latent_input(None, {"latent_resolution": DEFAULT_RESOLUTION}, batch_size=3)
        self.assertEqual(tuple(latent["samples"].shape), (3, 4, 128, 128))

    def test_custom_dimensions_and_flooring(self):
        w, h = resolve_latent_dimensions(
            {"latent_resolution": CUSTOM_RESOLUTION, "width": 1005, "height": 773}
        )
        self.assertEqual((w, h), (1005, 773))
        latent = create_empty_sdxl_latent(w, h, batch_size=2)
        self.assertEqual(tuple(latent["samples"].shape), (2, 4, 773 // 8, 1005 // 8))

    def test_invalid_dimensions_and_presets_raise(self):
        invalid_cases = [
            {"latent_resolution": "Unknown Preset"},
            {"latent_resolution": CUSTOM_RESOLUTION, "width": 8, "height": 1024},
            {"latent_resolution": CUSTOM_RESOLUTION, "width": 1024, "height": MAX_RESOLUTION + 8},
            {"latent_resolution": CUSTOM_RESOLUTION, "width": True, "height": 1024},
            {"latent_resolution": 123},
            123,
        ]
        for case in invalid_cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    resolve_latent_dimensions(case)

        for bad_batch in (0, -1, MAX_BATCH_SIZE + 1, True, 1.5):
            with self.subTest(batch_size=bad_batch):
                with self.assertRaises(ValueError):
                    create_empty_sdxl_latent(1024, 1024, batch_size=bad_batch)

    def test_external_latent_overrides_preset_and_does_not_mutate(self):
        samples = torch.randn(2, 4, 96, 128)
        noise_mask = torch.ones(2, 1, 96, 128)
        batch_index = [0, 1]
        external = {
            "samples": samples,
            "noise_mask": noise_mask,
            "batch_index": batch_index,
        }

        resolved = resolve_latent_input(
            external,
            {"latent_resolution": CUSTOM_RESOLUTION, "width": 512, "height": 512},
            batch_size=4,
        )
        self.assertIsNot(resolved, external)
        self.assertIs(resolved["samples"], samples)
        self.assertIs(resolved["noise_mask"], noise_mask)
        self.assertEqual(resolved["batch_index"], [0, 1])

        resolved["samples"] = torch.zeros_like(samples)
        self.assertIs(external["samples"], samples)

    def test_invalid_external_latent_raises(self):
        for bad in (
            "not-a-dict",
            {},
            {"samples": "not-a-tensor"},
            {"samples": torch.zeros(4, 128, 128)},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    resolve_latent_input(bad, DEFAULT_RESOLUTION)


class TestHandoverAndValidation(unittest.TestCase):
    """Handover mapping and scalar parameter validation."""

    def test_single_pass_and_handover_passes(self):
        self.assertEqual(
            build_handover_config(),
            HandoverConfig(
                disable_noise=False,
                start_step=0,
                last_step=MAX_STEPS,
                force_full_denoise=True,
            ),
        )
        pass1 = build_handover_config(
            add_noise=True,
            start_at_step=0,
            end_at_step=20,
            return_with_leftover_noise=True,
        )
        self.assertEqual(
            pass1,
            HandoverConfig(
                disable_noise=False,
                start_step=0,
                last_step=20,
                force_full_denoise=False,
            ),
        )
        pass2 = build_handover_config(
            add_noise=False,
            start_at_step=20,
            end_at_step=10000,
            return_with_leftover_noise=False,
        )
        self.assertEqual(
            pass2,
            HandoverConfig(
                disable_noise=True,
                start_step=20,
                last_step=10000,
                force_full_denoise=True,
            ),
        )

    def test_validation_rejects_bad_params(self):
        validate_sampling_params(steps=DEFAULT_STEPS, cfg=DEFAULT_CFG, start_at_step=0, end_at_step=20)

        for kwargs in (
            dict(steps=0, cfg=7.0, start_at_step=0, end_at_step=20),
            dict(steps=True, cfg=7.0, start_at_step=0, end_at_step=20),
            dict(steps=20, cfg=math.nan, start_at_step=0, end_at_step=20),
            dict(steps=20, cfg=math.inf, start_at_step=0, end_at_step=20),
            dict(steps=20, cfg=-0.5, start_at_step=0, end_at_step=20),
            dict(steps=20, cfg=True, start_at_step=0, end_at_step=20),
            dict(steps=20, cfg=7.0, start_at_step=-1, end_at_step=20),
            dict(steps=20, cfg=7.0, start_at_step=0, end_at_step=-1),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    validate_sampling_params(**kwargs)


class TestSDXLKSamplerExecute(unittest.TestCase):
    """Node execute() wiring with mocked ComfyUI runtime helpers."""

    def test_unplugged_latent_builds_empty_batch_and_calls_sampler(self):
        fake_model = object()
        fake_pos = object()
        fake_neg = object()
        fake_result = {"samples": torch.ones(2, 4, 104, 152)}

        with (
            patch.object(
                sampler_nodes,
                "_intermediate_device_and_dtype",
                return_value=(torch.device("cpu"), torch.float32),
            ) as dev_mock,
            patch.object(
                sampler_nodes,
                "_run_common_ksampler",
                return_value=fake_result,
            ) as sampler_mock,
        ):
            out = GDHSDXLKSampler.execute(
                model=fake_model,
                positive=fake_pos,
                negative=fake_neg,
                latent_resolution={"latent_resolution": "1216x832 (Landscape ~3:2)"},
                batch_size=2,
                seed=42,
                steps=30,
                cfg=6.5,
                sampler_name="dpmpp_2m",
                scheduler="karras",
                add_noise=True,
                start_at_step=0,
                end_at_step=20,
                return_with_leftover_noise=True,
                latent_image=None,
            )

        dev_mock.assert_called_once()
        sampler_mock.assert_called_once()
        args, kwargs = sampler_mock.call_args
        self.assertEqual(args[:8], (fake_model, 42, 30, 6.5, "dpmpp_2m", "karras", fake_pos, fake_neg))
        passed_latent = args[8]
        self.assertEqual(tuple(passed_latent["samples"].shape), (2, 4, 832 // 8, 1216 // 8))
        self.assertEqual(passed_latent["downscale_ratio_spacial"], 8)
        self.assertEqual(
            kwargs,
            {
                "disable_noise": False,
                "start_step": 0,
                "last_step": 20,
                "force_full_denoise": False,
            },
        )
        self.assertIs(out.result[0], fake_result)

    def test_connected_latent_skips_device_lookup_and_preserves_keys(self):
        external_samples = torch.randn(2, 4, 128, 128)
        noise_mask = torch.ones(2, 1, 128, 128)
        external = {"samples": external_samples, "noise_mask": noise_mask}
        fake_result = {"samples": torch.zeros(2, 4, 128, 128)}

        with (
            patch.object(sampler_nodes, "_intermediate_device_and_dtype") as dev_mock,
            patch.object(
                sampler_nodes,
                "_run_common_ksampler",
                return_value=fake_result,
            ) as sampler_mock,
        ):
            out = GDHSDXLKSampler.execute(
                model="m",
                positive="p",
                negative="n",
                latent_resolution={"latent_resolution": CUSTOM_RESOLUTION, "width": 512, "height": 512},
                batch_size=4,
                seed=7,
                steps=30,
                cfg=5.0,
                sampler_name="euler",
                scheduler="normal",
                add_noise=False,
                start_at_step=20,
                end_at_step=10000,
                return_with_leftover_noise=False,
                latent_image=external,
            )

        dev_mock.assert_not_called()
        sampler_mock.assert_called_once()
        args, kwargs = sampler_mock.call_args
        passed_latent = args[8]
        self.assertIsNot(passed_latent, external)
        self.assertIs(passed_latent["samples"], external_samples)
        self.assertIs(passed_latent["noise_mask"], noise_mask)
        self.assertEqual(
            kwargs,
            {
                "disable_noise": True,
                "start_step": 20,
                "last_step": 10000,
                "force_full_denoise": True,
            },
        )
        self.assertIs(out.result[0], fake_result)


if __name__ == "__main__":
    unittest.main()
