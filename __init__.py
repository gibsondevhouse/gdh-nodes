"""GDH Nodes custom node extension for ComfyUI (V3 API)."""

from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .nodes import ALL_NODES

# IMPORTANT: Never define NODE_CLASS_MAPPINGS (not even `{}`) in this file.
# ComfyUI's nodes.py checks `if hasattr(module, "NODE_CLASS_MAPPINGS")` first
# and only checks `elif hasattr(module, "comfy_entrypoint")` when it is absent.
# Defining NODE_CLASS_MAPPINGS here silently skips V3 extension loading.

# Frontend extensions live in ./web and load as /extensions/<pack>/<file>.js.
WEB_DIRECTORY = "./web"


class GDHNodesExtension(ComfyExtension):
    """ComfyUI V3 extension entrypoint for GDH Nodes."""

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        """Return all V3 node classes registered by this pack."""
        return list(ALL_NODES)


async def comfy_entrypoint() -> GDHNodesExtension:
    """Create and return the GDH Nodes extension instance."""
    return GDHNodesExtension()
