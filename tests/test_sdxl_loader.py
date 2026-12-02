"""Unit tests for the GDH SDXL loader core helpers and V3 node."""

import unittest

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.sdxl_loader import (  # noqa: E402
    MAX_LORAS,
    NONE_LORA,
    LoraEntry,
    build_sdxl_loader_graph,
    clamp_lora_count,
    extract_active_loras,
    validate_loader_inputs,
)
from gdh_nodes.nodes.loader_nodes import GDHSDXLLoader  # noqa: E402


def _input_by_id(schema, input_id):
    for schema_input in schema.inputs:
        if schema_input.id == input_id:
            return schema_input
    raise AssertionError(f"input {input_id!r} not found in schema")


def _slot_values(slot, enabled=True, name="a.safetensors", model=1.0, clip=1.0):
    return {
        f"lora_{slot}_enabled": enabled,
        f"lora_{slot}_name": name,
        f"lora_{slot}_strength_model": model,
        f"lora_{slot}_strength_clip": clip,
    }


def _node_ids(graph):
    """Map the deterministic graph id suffix back to the full (prefixed) id."""
    return {node_id.rsplit(".", 1)[-1]: node_id for node_id in graph}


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


class TestValidateLoaderInputs(unittest.TestCase):
    """Validation messages for missing checkpoints and LoRAs."""

    def test_valid_inputs(self):
        self.assertIs(
            validate_loader_inputs("sdxl.safetensors", [LoraEntry(1, "a.safetensors")],
                                   ["sdxl.safetensors"], ["None", "a.safetensors"]),
            True,
        )

    def test_missing_checkpoint(self):
        message = validate_loader_inputs("gone.safetensors", [], ["sdxl.safetensors"], ["None"])
        self.assertIsInstance(message, str)
        self.assertIn("gone.safetensors", message)

    def test_missing_active_lora(self):
        message = validate_loader_inputs("sdxl.safetensors", [LoraEntry(2, "gone.safetensors")],
                                         ["sdxl.safetensors"], ["None"])
        self.assertIsInstance(message, str)
        self.assertIn("gone.safetensors", message)
        self.assertIn("slot 2", message)

    def test_inactive_missing_lora_is_ignored(self):
        self.assertIs(
            validate_loader_inputs("sdxl.safetensors", [], ["sdxl.safetensors"], ["None"]),
            True,
        )


class TestBuildGraph(unittest.TestCase):
    """Subgraph expansion: deterministic ids, chaining, VAE fallback."""

    def test_clip_skip_noop_adds_no_node(self):
        graph, _ = build_sdxl_loader_graph("sdxl.safetensors", clip_skip=-1)
        self.assertEqual(
            [node["class_type"] for node in graph.values()],
            ["CheckpointLoaderSimple"],
        )

    def test_clip_skip_applies_before_loras(self):
        graph, outputs = build_sdxl_loader_graph(
            "sdxl.safetensors",
            [LoraEntry(1, "a.safetensors")],
            clip_skip=-2,
        )
        ids = _node_ids(graph)
        clip_skip_node = graph[ids["clip_skip"]]
        self.assertEqual(clip_skip_node["class_type"], "CLIPSetLastLayer")
        self.assertEqual(clip_skip_node["inputs"]["stop_at_clip_layer"], -2)
        self.assertEqual(clip_skip_node["inputs"]["clip"], [ids["ckpt"], 1])
        # LoRA reads CLIP from the clip-skip node.
        self.assertEqual(graph[ids["lora_1"]]["inputs"]["clip"], [ids["clip_skip"], 0])
        self.assertEqual(outputs[1], [ids["lora_1"], 1])

    def test_lora_chain_is_deterministic_and_ordered(self):
        graph, outputs = build_sdxl_loader_graph(
            "sdxl.safetensors",
            [LoraEntry(3, "c.safetensors", 0.5, 0.25), LoraEntry(1, "a.safetensors")],
        )
        ids = _node_ids(graph)
        self.assertEqual(
            sorted(ids),
            ["ckpt", "lora_1", "lora_3"],
        )
        self.assertEqual(graph[ids["lora_1"]]["inputs"]["model"], [ids["ckpt"], 0])
        self.assertEqual(graph[ids["lora_3"]]["inputs"]["model"], [ids["lora_1"], 0])
        self.assertEqual(graph[ids["lora_3"]]["inputs"]["clip"], [ids["lora_1"], 1])
        self.assertEqual(graph[ids["lora_3"]]["inputs"]["strength_model"], 0.5)
        self.assertEqual(graph[ids["lora_3"]]["inputs"]["strength_clip"], 0.25)
        self.assertEqual(outputs[0], [ids["lora_3"], 0])
        self.assertEqual(outputs[1], [ids["lora_3"], 1])

    def test_baked_vae_fallback(self):
        graph, outputs = build_sdxl_loader_graph("sdxl.safetensors")
        ids = _node_ids(graph)
        self.assertEqual(outputs[2], [ids["ckpt"], 2])

    def test_external_vae_passthrough(self):
        external_vae = object()
        _, outputs = build_sdxl_loader_graph("sdxl.safetensors", vae=external_vae)
        self.assertIs(outputs[2], external_vae)


class TestNodeExecute(unittest.TestCase):
    """The node returns three outputs plus one expanded subgraph."""

    def test_execute_expands_and_skips_disabled_slot(self):
        node_output = GDHSDXLLoader.execute(
            ckpt_name="sdxl.safetensors",
            vae=None,
            clip_skip=-1,
            lora_count=2,
            **_slot_values(1, name="a.safetensors"),
            **_slot_values(2, enabled=False, name="b.safetensors"),
        )

        self.assertEqual(len(node_output.args), 3)
        ids = _node_ids(node_output.expand)
        self.assertEqual(sorted(ids), ["ckpt", "lora_1"])
        self.assertEqual(node_output.args[2], [ids["ckpt"], 2])

    def test_execute_passes_external_vae_through(self):
        external_vae = object()
        node_output = GDHSDXLLoader.execute(
            ckpt_name="sdxl.safetensors",
            vae=external_vae,
            clip_skip=-2,
            lora_count=0,
        )
        self.assertIs(node_output.args[2], external_vae)
        self.assertIn("clip_skip", _node_ids(node_output.expand))


if __name__ == "__main__":
    unittest.main()
