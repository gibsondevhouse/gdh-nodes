"""Tests that GDH Nodes loads cleanly as a ComfyUI V3 extension."""

import asyncio
import unittest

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
    """Pack-level frontend wiring (node-specific assets live in node tests)."""

    def test_web_directory(self):
        module = load_gdh_package()
        self.assertEqual(module.WEB_DIRECTORY, "./web")


if __name__ == "__main__":
    unittest.main()
