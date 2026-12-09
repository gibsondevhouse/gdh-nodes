"""GDH Nodes custom node extension for ComfyUI (V3 API)."""

import sys
from typing_extensions import override

from comfy_api.latest import ComfyAPI, ComfyExtension, io

from .nodes import ALL_NODES

# IMPORTANT: Never define NODE_CLASS_MAPPINGS (not even `{}`) in this file.
# ComfyUI's nodes.py checks `if hasattr(module, "NODE_CLASS_MAPPINGS")` first
# and only checks `elif hasattr(module, "comfy_entrypoint")` when it is absent.
# Defining NODE_CLASS_MAPPINGS here silently skips V3 extension loading.

# Frontend extensions live in ./web and load as /extensions/<pack>/<file>.js.
WEB_DIRECTORY = "./web"

_SEGMENTER_INPUT_IDS = [
    "image",
    "parsing_model",
    "include_person",
    "include_background",
    "include_clothes",
    "include_face",
    "include_hair",
    "include_skin",
    "include_eyes",
    "threshold",
    "analysis_long_edge",
    "preview_opacity",
    "keep_loaded",
]


class GDHNodesExtension(ComfyExtension):
    """ComfyUI V3 extension entrypoint for GDH Nodes."""

    @override
    async def on_load(self) -> None:
        """Register V3 node replacements for migrated schemas when ComfyUI server is active."""
        server_mod = sys.modules.get("server")
        prompt_server = getattr(server_mod, "PromptServer", None)
        if getattr(prompt_server, "instance", None) is None:
            return
        await ComfyAPI().node_replacement.register(
            io.NodeReplace(
                new_node_id="GDH_SubjectSegmenterV2",
                old_node_id="GDH_SubjectSegmenter",
                old_widget_ids=_SEGMENTER_INPUT_IDS[1:],
                input_mapping=[
                    {"new_id": input_id, "old_id": input_id}
                    for input_id in _SEGMENTER_INPUT_IDS
                ],
                output_mapping=[
                    *[{"new_idx": i, "old_idx": i} for i in range(7)],
                    {"new_idx": 7, "old_idx": 8},
                    {"new_idx": 8, "old_idx": 9},
                ],
            )
        )

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        """Return all V3 node classes registered by this pack."""
        return list(ALL_NODES)


async def comfy_entrypoint() -> GDHNodesExtension:
    """Create and return the GDH Nodes extension instance."""
    return GDHNodesExtension()
