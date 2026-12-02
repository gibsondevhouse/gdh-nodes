# GDH Nodes

Custom node pack for ComfyUI built with the **ComfyUI V3 API** (`comfy_api.latest`).

## Workspace Layout

```text
gdh-nodes/
├── __init__.py          # ComfyUI V3 entrypoint (comfy_entrypoint)
├── core/                # Pure Python/PyTorch logic (easy to unit test)
├── nodes/               # Thin ComfyUI V3 node wrappers (io.ComfyNode)
├── tests/               # Fast 1-second unittest checks
├── workflows/           # Saved ComfyUI .json test workflows
├── scripts/
│   ├── setup_links.ps1  # Links ComfyUI custom_nodes\gdh-nodes & .claude\skills
│   └── test.ps1         # Runs unit tests via ComfyUI's .venv
├── AGENTS.md            # Canonical AI coding guardrails (Antigravity + Claude Code)
├── CLAUDE.md            # Imports AGENTS.md for Claude Code
├── .agents/skills/      # Shared workspace skills (Antigravity + Claude Code via junction)
└── pyproject.toml       # Pack metadata
```

## First-Time Setup (Junctions)

Run the link setup script once to connect this folder to ComfyUI and mirror `.agents/skills` for Claude Code:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_links.ps1
```

This creates two NTFS junctions:
1. `C:\Users\chris\Documents\ComfyUI\custom_nodes\gdh-nodes` -> `Z:\z-dev\tools\gdh-nodes`
2. `Z:\z-dev\tools\gdh-nodes\.claude\skills` -> `Z:\z-dev\tools\gdh-nodes\.agents\skills`

## Daily Vibe-Coding Loop

1. Ask Antigravity or Claude Code to build/update a node in `core/` + `nodes/` + `tests/`.
2. Run the 1-second test suite before restarting ComfyUI:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\test.ps1
   ```
3. Restart ComfyUI Desktop to load new Python changes and test your node in a workflow.
4. Commit working milestones in Git so you always have a clean rollback point.

## Temporarily Disabling the Pack

Rename the junction in ComfyUI (`C:\Users\chris\Documents\ComfyUI\custom_nodes\gdh-nodes`) to `gdh-nodes.disabled`. To remove the junction safely without touching your source files in `Z:\z-dev\tools\gdh-nodes`, delete the junction in File Explorer or run:

```cmd
rmdir "C:\Users\chris\Documents\ComfyUI\custom_nodes\gdh-nodes"
```

## Nodes

- **`GDH Example Invert`** (`GDH_ExampleInvert`, category `GDH/Examples`): Blends an input image batch with its color-inverted version while preserving the alpha channel on RGBA images.
- **`GDH SDXL Loader`** (`GDH_SDXLLoader`, category `GDH/Loaders`): SDXL checkpoint plus up to five LoRAs, optional CLIP skip, and automatic baked-in VAE fallback. See [docs/sdxl-loader.md](docs/sdxl-loader.md).
