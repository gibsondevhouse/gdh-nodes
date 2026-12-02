"""Tests that GDH Nodes loads cleanly as a ComfyUI V3 extension."""

import asyncio
import unittest
from pathlib import Path

from comfy_api.latest import ComfyExtension, io

from helpers import load_gdh_package


class TestExtensionEntrypoint(unittest.TestCase):
    """Verify V3 extension registration and node schema invariants."""

    def test_v3_entrypoint_and_schemas(self):
        module = load_gdh_package()

        # Critical V3 rule: NODE_CLASS_MAPPINGS must never exist alongside comfy_entrypoint.
        self.assertFalse(hasattr(module, "NODE_CLASS_MAPPINGS"))
        self.assertTrue(callable(getattr(module, "comfy_entrypoint", None)))

        async def _load():
            extension = await module.comfy_entrypoint()
            self.assertIsInstance(extension, ComfyExtension)
            await extension.on_load()
            return await extension.get_node_list()

        node_list = asyncio.run(_load())
        self.assertGreater(len(node_list), 0)

        seen_ids = set()
        for node_cls in node_list:
            self.assertTrue(issubclass(node_cls, io.ComfyNode))
            schema = node_cls.GET_SCHEMA()
            self.assertTrue(schema.node_id.startswith("GDH_"), schema.node_id)
            self.assertNotIn(schema.node_id, seen_ids)
            seen_ids.add(schema.node_id)


class TestFrontendAssets(unittest.TestCase):
    """Verify the SDXL loader frontend extension is wired up and shipped."""

    def test_web_directory_and_sdxl_loader_script(self):
        module = load_gdh_package()
        self.assertEqual(module.WEB_DIRECTORY, "./web")

        script = Path(__file__).resolve().parent.parent / "web" / "sdxl_loader.js"
        self.assertTrue(script.is_file(), f"missing {script}")

        source = script.read_text(encoding="utf-8")
        for token in (
            '"GDH_SDXLLoader"',
            '"+ Add LoRA"',
            '"- Remove LoRA"',
            '"lora_count"',
            "onConfigure",
            "serialize = false",
        ):
            self.assertIn(token, source)


if __name__ == "__main__":
    unittest.main()
