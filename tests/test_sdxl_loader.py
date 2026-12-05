"""Unit tests for the GDH SDXL loader core helpers and V3 node."""

import inspect
import math
import unittest
from pathlib import Path
from unittest.mock import patch

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.sdxl_loader import (  # noqa: E402
    MAX_LORAS,
    NONE_LORA,
    LoraEntry,
    build_sdxl_loader_graph,
    clamp_lora_count,
    extract_active_loras,
    validate_lora_slots,
)
from gdh_nodes.nodes import loader_nodes  # noqa: E402
from gdh_nodes.nodes.loader_nodes import GDHSDXLLoader  # noqa: E402

_FAKE_LORAS = ["None", "a.safetensors", "b.safetensors", "c.safetensors"]


def _input_by_id(schema, input_id):
    for schema_input in schema.inputs:
        if schema_input.id == input_id:
            return schema_input
    raise AssertionError(f"input {input_id!r} not found in schema")


def _graph_ids(graph):
    """Sorted deterministic id suffixes, ignoring ComfyUI's expansion prefix."""
    return sorted(node_id.rsplit(".", 1)[-1] for node_id in graph)


def _slot_values(slot, enabled=True, name="a.safetensors", model=1.0, clip=1.0):
    return {
        f"lora_{slot}_enabled": enabled,
        f"lora_{slot}_name": name,
        f"lora_{slot}_strength_model": model,
        f"lora_{slot}_strength_clip": clip,
    }


class TestSDXLLoaderSchema(unittest.TestCase):
    """Schema contract: ids, ordering, visibility flags and widget ranges."""

    @classmethod
    def setUpClass(cls):
        cls.schema = GDHSDXLLoader.GET_SCHEMA()

    def test_identity_and_outputs(self):
        self.assertEqual(self.schema.node_id, "GDH_SDXLLoader")
        self.assertEqual(self.schema.display_name, "GDH SDXL Loader")
        self.assertTrue(self.schema.category.startswith("GDH/"))
        self.assertTrue(self.schema.enable_expand)
        self.assertEqual(
            [output.get_io_type() for output in self.schema.outputs],
            ["MODEL", "CLIP", "VAE"],
        )

    def test_input_order_is_stable(self):
        expected = ["ckpt_name", "vae", "clip_skip", "lora_count"]
        for slot in range(1, MAX_LORAS + 1):
            expected.extend(
                [
                    f"lora_{slot}_enabled",
                    f"lora_{slot}_name",
                    f"lora_{slot}_strength_model",
                    f"lora_{slot}_strength_clip",
                ]
            )
        self.assertEqual([schema_input.id for schema_input in self.schema.inputs], expected)

    def test_vae_is_optional_and_clip_skip_defaults_to_noop(self):
        self.assertTrue(_input_by_id(self.schema, "vae").optional)
        clip_skip = _input_by_id(self.schema, "clip_skip")
        self.assertEqual((clip_skip.default, clip_skip.min, clip_skip.max), (-1, -24, -1))

    def test_hidden_flags(self):
        # lora_count is a state carrier and must never be shown to the user.
        self.assertEqual(_input_by_id(self.schema, "lora_count").extra_dict, {"hidden": True})
        # Slot 1 starts visible; slots 2..5 start hidden (zero-flicker init).
        for field in ("enabled", "name", "strength_model", "strength_clip"):
            self.assertFalse(_input_by_id(self.schema, f"lora_1_{field}").extra_dict)
            for slot in range(2, MAX_LORAS + 1):
                self.assertEqual(
                    _input_by_id(self.schema, f"lora_{slot}_{field}").extra_dict,
                    {"hidden": True},
                )

    def test_hidden_extra_dicts_are_not_shared(self):
        first = _input_by_id(self.schema, "lora_2_name").extra_dict
        second = _input_by_id(self.schema, "lora_2_strength_model").extra_dict
        self.assertEqual(first, second)
        self.assertIsNot(first, second)

    def test_lora_count_bounds(self):
        lora_count = _input_by_id(self.schema, "lora_count")
        self.assertEqual((lora_count.default, lora_count.min, lora_count.max), (1, 0, 5))

    def test_strength_range_and_step_match(self):
        for slot in (1, 5):
            for field in ("strength_model", "strength_clip"):
                strength = _input_by_id(self.schema, f"lora_{slot}_{field}")
                self.assertEqual((strength.min, strength.max, strength.step), (-2.0, 2.0, 0.05))
                # No finer rounding than the step, so typed == dragged values.
                self.assertIn(strength.round, (None, 0.05))

    def test_strengths_use_the_scrubbable_number_widget(self):
        # A slider display is a track plus a plain number field in Nodes 2.0,
        # which has no drag-to-scrub; the number widget is what KSampler uses
        # and supports the gesture in both canvases.
        for slot in range(1, MAX_LORAS + 1):
            for field in ("strength_model", "strength_clip"):
                strength = _input_by_id(self.schema, f"lora_{slot}_{field}")
                self.assertEqual(strength.display_mode, "number")

    def test_all_slot_widgets_are_socketless(self):
        self.assertTrue(_input_by_id(self.schema, "lora_count").socketless)
        for slot in range(1, MAX_LORAS + 1):
            for field in ("enabled", "name", "strength_model", "strength_clip"):
                widget = _input_by_id(self.schema, f"lora_{slot}_{field}")
                self.assertTrue(widget.socketless, f"lora_{slot}_{field} must be socketless")


class TestExtractActiveLoras(unittest.TestCase):
    """Slot parsing: ordering, clamping and skip rules."""

    def test_clamp_lora_count(self):
        self.assertEqual(clamp_lora_count(-3), 0)
        self.assertEqual(clamp_lora_count(99), MAX_LORAS)
        self.assertEqual(clamp_lora_count("3"), 3)
        self.assertEqual(clamp_lora_count(None), MAX_LORAS)

    def test_skips_disabled_none_and_slots_past_count(self):
        values = {
            **_slot_values(1, name="keep.safetensors"),
            **_slot_values(2, enabled=False),
            **_slot_values(3, name=NONE_LORA),
            **_slot_values(4, name="beyond-count.safetensors"),
        }
        entries = extract_active_loras(values, lora_count=3)
        self.assertEqual([entry.name for entry in entries], ["keep.safetensors"])

    def test_zero_strength_rules(self):
        # Both strengths zero -> no-op, skipped.
        both_zero = extract_active_loras(_slot_values(1, model=0.0, clip=0.0), lora_count=1)
        self.assertEqual(both_zero, [])

        # Text-encoder-only LoRA (model 0.0) must still load.
        clip_only = extract_active_loras(_slot_values(1, model=0.0, clip=0.8), lora_count=1)
        self.assertEqual(len(clip_only), 1)
        self.assertEqual((clip_only[0].strength_model, clip_only[0].strength_clip), (0.0, 0.8))

        # Model-only LoRA must still load.
        model_only = extract_active_loras(_slot_values(1, model=0.6, clip=0.0), lora_count=1)
        self.assertEqual(len(model_only), 1)

    def test_slot_order_and_preserved_strengths(self):
        values = {
            **_slot_values(3, name="c.safetensors", model=-1.5, clip=0.25),
            **_slot_values(1, name="a.safetensors", model=1.0, clip=1.0),
        }
        entries = extract_active_loras(values, lora_count=5)
        self.assertEqual([entry.slot for entry in entries], [1, 3])
        self.assertEqual(entries[1], LoraEntry(3, "c.safetensors", -1.5, 0.25))

    def test_tolerates_non_mapping(self):
        self.assertEqual(extract_active_loras(None, lora_count=2), [])

    def test_missing_strength_values_fall_back_to_defaults(self):
        values = {
            "lora_1_name": "a.safetensors",
            "lora_1_strength_model": None,
            "lora_1_strength_clip": None,
        }
        entries = extract_active_loras(values, lora_count=1)
        self.assertEqual(entries, [LoraEntry(1, "a.safetensors", 1.0, 1.0)])


class TestValidateLoraSlots(unittest.TestCase):
    """Validation messages for slot counts, missing LoRAs and bad strengths."""

    def test_valid_inputs(self):
        self.assertIs(
            validate_lora_slots(
                _slot_values(1, name="a.safetensors"),
                1,
                ["None", "a.safetensors"],
            ),
            True,
        )

    def test_missing_active_lora(self):
        message = validate_lora_slots(_slot_values(2, name="gone.safetensors"), 2, ["None"])
        self.assertIsInstance(message, str)
        self.assertIn("gone.safetensors", message)
        self.assertIn("slot 2", message)

    def test_inactive_missing_lora_is_ignored(self):
        self.assertIs(validate_lora_slots(_slot_values(1, enabled=False), 1, ["None"]), True)
        self.assertIs(validate_lora_slots(_slot_values(1, name=NONE_LORA), 1, ["None"]), True)

    def test_slot_past_count_is_ignored(self):
        values = _slot_values(3, name="gone.safetensors")
        self.assertIs(validate_lora_slots(values, 2, ["None"]), True)

    def test_count_is_clamped_here_because_native_checks_bounds(self):
        self.assertIs(validate_lora_slots({}, 99, ["None"]), True)
        self.assertIs(validate_lora_slots({}, -1, ["None"]), True)
        self.assertIs(validate_lora_slots({}, "many", ["None"]), True)

    def test_count_none_matches_execution(self):
        # extract_active_loras treats a missing count as MAX_LORAS, so validation
        # must look at those same slots rather than only slot 1.
        self.assertIsInstance(validate_lora_slots(_slot_values(1, name="gone.safetensors"), None, ["None"]), str)
        message = validate_lora_slots(_slot_values(3, name="gone.safetensors"), None, ["None"])
        self.assertIsInstance(message, str)
        self.assertIn("slot 3", message)

    def test_non_finite_strengths_rejected(self):
        # Range bounds are native; only NaN/infinity slip through its comparisons.
        for bad in (math.nan, math.inf, -math.inf):
            message = validate_lora_slots(
                {**_slot_values(1, name="a.safetensors"), "lora_1_strength_model": bad},
                1,
                ["None", "a.safetensors"],
            )
            self.assertIsInstance(message, str, f"{bad!r} should be rejected")
            self.assertIn("model strength", message)

    def test_out_of_range_strength_is_native_not_ours(self):
        self.assertIs(
            validate_lora_slots(
                {**_slot_values(1, name="a.safetensors"), "lora_1_strength_model": 2.5},
                1,
                ["None", "a.safetensors"],
            ),
            True,
        )

    def test_non_numeric_strength(self):
        message = validate_lora_slots(
            {**_slot_values(1, name="a.safetensors"), "lora_1_strength_clip": "oops"},
            1,
            ["None", "a.safetensors"],
        )
        self.assertIsInstance(message, str)
        self.assertIn("must be a number", message)

    def test_unset_strengths_are_skipped_not_errors(self):
        values = {
            "lora_1_name": "a.safetensors",
            "lora_1_strength_model": None,
            "lora_1_strength_clip": None,
        }
        self.assertIs(validate_lora_slots(values, 1, ["None", "a.safetensors"]), True)

    def test_non_string_name(self):
        message = validate_lora_slots({"lora_1_name": 5}, 1, ["None"])
        self.assertIsInstance(message, str)
        self.assertIn("must name a LoRA file", message)

    def test_both_zero_ignores_missing_file(self):
        self.assertIs(
            validate_lora_slots(_slot_values(1, name="gone.safetensors", model=0.0, clip=0.0), 1, ["None"]),
            True,
        )


class TestExecuteValidation(unittest.TestCase):
    """Only dropdowns are opted out; slot checks run once in execute."""

    def test_validate_inputs_only_opts_out_the_five_dropdowns(self):
        parameters = inspect.signature(GDHSDXLLoader.validate_inputs).parameters
        self.assertEqual(
            list(parameters),
            [f"lora_{slot}_name" for slot in range(1, MAX_LORAS + 1)],
        )
        self.assertFalse(
            any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values())
        )
        # A stale value must never produce a validation error, hidden or not.
        self.assertIs(GDHSDXLLoader.validate_inputs(lora_1_name="gone.safetensors"), True)

    def test_defaults_pass(self):
        output = GDHSDXLLoader.execute(ckpt_name="sdxl.safetensors")
        self.assertEqual(_graph_ids(output.expand), ["ckpt"])

    def test_no_active_loras_skips_lora_directory_lookup(self):
        with patch.object(
            loader_nodes,
            "_lora_names",
            side_effect=AssertionError("should not inspect models/loras"),
        ):
            out_zero_count = GDHSDXLLoader.execute(ckpt_name="sdxl.safetensors", lora_count=0)
            out_disabled = GDHSDXLLoader.execute(
                ckpt_name="sdxl.safetensors",
                lora_count=1,
                lora_1_enabled=False,
                lora_1_name="gone.safetensors",
            )
            out_zero_strengths = GDHSDXLLoader.execute(
                ckpt_name="sdxl.safetensors",
                lora_count=1,
                lora_1_name="gone.safetensors",
                lora_1_strength_model=0.0,
                lora_1_strength_clip=0.0,
            )

        self.assertEqual(_graph_ids(out_zero_count.expand), ["ckpt"])
        self.assertEqual(_graph_ids(out_disabled.expand), ["ckpt"])
        self.assertEqual(_graph_ids(out_zero_strengths.expand), ["ckpt"])

    def test_linked_values_do_not_crash(self):
        output = GDHSDXLLoader.execute(
            ckpt_name="sdxl.safetensors",
            lora_count=1,
            lora_1_name=NONE_LORA,
            lora_1_strength_model=None,
            lora_1_strength_clip=None,
        )
        self.assertEqual(_graph_ids(output.expand), ["ckpt"])

    def test_hidden_slot_with_missing_file_does_not_block(self):
        with patch.object(loader_nodes, "_lora_names", return_value=list(_FAKE_LORAS)):
            output = GDHSDXLLoader.execute(
                ckpt_name="sdxl.safetensors",
                lora_count=1,
                lora_1_name="a.safetensors",
                lora_2_name="gone.safetensors",
                lora_2_enabled=True,
            )
        self.assertEqual(_graph_ids(output.expand), ["ckpt", "lora_1"])

    def test_disabled_slot_with_missing_file_does_not_block(self):
        with patch.object(loader_nodes, "_lora_names", return_value=list(_FAKE_LORAS)):
            output = GDHSDXLLoader.execute(
                ckpt_name="sdxl.safetensors",
                lora_count=2,
                lora_1_name="a.safetensors",
                lora_2_name="gone.safetensors",
                lora_2_enabled=False,
            )
        self.assertEqual(_graph_ids(output.expand), ["ckpt", "lora_1"])

    def test_missing_lora_reports_slot_once(self):
        with patch.object(loader_nodes, "_lora_names", return_value=list(_FAKE_LORAS)):
            with self.assertRaises(ValueError) as caught:
                GDHSDXLLoader.execute(
                    ckpt_name="sdxl.safetensors",
                    lora_count=1,
                    lora_1_name="gdh_missing_test_lora.safetensors",
                )
        self.assertIn("slot 1", str(caught.exception))
        self.assertIn("gdh_missing_test_lora.safetensors", str(caught.exception))

    def test_non_finite_strength_raises(self):
        with patch.object(loader_nodes, "_lora_names", return_value=list(_FAKE_LORAS)):
            with self.assertRaises(ValueError) as caught:
                GDHSDXLLoader.execute(
                    ckpt_name="sdxl.safetensors",
                    lora_count=1,
                    lora_1_name="a.safetensors",
                    lora_1_strength_model=math.nan,
                )
        self.assertIn("model strength", str(caught.exception))


class TestBuildGraph(unittest.TestCase):
    """Subgraph expansion: deterministic ids, chaining, VAE fallback."""

    def test_clip_skip_noop_adds_no_node(self):
        graph, _ = build_sdxl_loader_graph("sdxl.safetensors", clip_skip=-1, prefix="")
        self.assertEqual(list(graph), ["ckpt"])
        self.assertEqual(graph["ckpt"]["class_type"], "CheckpointLoaderSimple")

    def test_clip_skip_applies_before_loras(self):
        graph, outputs = build_sdxl_loader_graph(
            "sdxl.safetensors",
            [LoraEntry(1, "a.safetensors")],
            clip_skip=-2,
            prefix="",
        )
        self.assertEqual(list(graph), ["ckpt", "clip_skip", "lora_1"])
        self.assertEqual(graph["clip_skip"]["class_type"], "CLIPSetLastLayer")
        self.assertEqual(graph["clip_skip"]["inputs"]["stop_at_clip_layer"], -2)
        self.assertEqual(graph["clip_skip"]["inputs"]["clip"], ["ckpt", 1])
        # LoRA reads CLIP from the clip-skip node.
        self.assertEqual(graph["lora_1"]["inputs"]["clip"], ["clip_skip", 0])
        self.assertEqual(outputs[1], ["lora_1", 1])

    def test_lora_chain_is_deterministic_and_ordered(self):
        graph, outputs = build_sdxl_loader_graph(
            "sdxl.safetensors",
            [LoraEntry(3, "c.safetensors", 0.5, 0.25), LoraEntry(1, "a.safetensors")],
            prefix="",
        )
        self.assertEqual(list(graph), ["ckpt", "lora_1", "lora_3"])
        self.assertEqual(graph["lora_1"]["inputs"]["model"], ["ckpt", 0])
        self.assertEqual(graph["lora_3"]["inputs"]["model"], ["lora_1", 0])
        self.assertEqual(graph["lora_3"]["inputs"]["clip"], ["lora_1", 1])
        self.assertEqual(graph["lora_3"]["inputs"]["strength_model"], 0.5)
        self.assertEqual(graph["lora_3"]["inputs"]["strength_clip"], 0.25)
        self.assertEqual(outputs[0], ["lora_3", 0])
        self.assertEqual(outputs[1], ["lora_3", 1])

    def test_baked_vae_fallback(self):
        _, outputs = build_sdxl_loader_graph("sdxl.safetensors", prefix="")
        self.assertEqual(outputs[2], ["ckpt", 2])

    def test_external_vae_passthrough(self):
        external_vae = object()
        _, outputs = build_sdxl_loader_graph("sdxl.safetensors", vae=external_vae, prefix="")
        self.assertIs(outputs[2], external_vae)


class TestNodeExecute(unittest.TestCase):
    """The node returns three outputs plus one expanded subgraph."""

    def test_execute_expands_and_skips_disabled_slot(self):
        with patch.object(loader_nodes, "_lora_names", return_value=list(_FAKE_LORAS)):
            node_output = GDHSDXLLoader.execute(
                ckpt_name="sdxl.safetensors",
                vae=None,
                clip_skip=-1,
                lora_count=2,
                **_slot_values(1, name="a.safetensors"),
                **_slot_values(2, enabled=False, name="b.safetensors"),
            )

        self.assertEqual(len(node_output.args), 3)
        self.assertEqual(_graph_ids(node_output.expand), ["ckpt", "lora_1"])
        vae_link = node_output.args[2]
        self.assertTrue(vae_link[0].endswith("ckpt"))
        self.assertEqual(vae_link[1], 2)

    def test_execute_passes_external_vae_through(self):
        external_vae = object()
        node_output = GDHSDXLLoader.execute(
            ckpt_name="sdxl.safetensors",
            vae=external_vae,
            clip_skip=-2,
            lora_count=0,
        )
        self.assertIs(node_output.args[2], external_vae)
        self.assertIn("clip_skip", _graph_ids(node_output.expand))


class TestFrontendExtension(unittest.TestCase):
    """The shipped UI scripts must keep their prompt-safe, both-canvas contract.

    Behavioural coverage lives in tests/frontend/sdxl_loader_ui.test.mjs; these
    checks only guard the wiring that file cannot see.
    """

    @classmethod
    def setUpClass(cls):
        cls.web = Path(__file__).resolve().parent.parent / "web"

    def test_glue_wiring(self):
        glue = self.web / "sdxl_loader.js"
        self.assertTrue(glue.is_file(), f"missing {glue}")

        source = glue.read_text(encoding="utf-8")
        for token in (
            "./sdxl_loader_ui.js",
            "beforeRegisterNodeDef",
            "onConfigure",
            "getExtraMenuOptions",
            "appendReorderItems",
        ):
            self.assertIn(token, source)

    def test_ui_contract_tokens(self):
        ui = self.web / "sdxl_loader_ui.js"
        self.assertTrue(ui.is_file(), f"missing {ui}")

        source = ui.read_text(encoding="utf-8")
        for token in (
            '"+ Add LoRA"',
            '"- Remove LoRA"',
            '"lora_count"',
            '"Lock model/clip"',
            "Swap LoRA",
            "serialize: false",
            "options.serialize",
            "beforeChange",
            "afterChange",
            "LOCK_PROPERTY",
        ):
            self.assertIn(token, source)


if __name__ == "__main__":
    unittest.main()
