# Stack Standards (`gdh-nodes`)

Settled engineering choices that every `gdh-nodes` node inherits **automatically** during `design` and `build`. Do not waste brainstorming rounds re-debating these—assume them by default unless a design explicitly deviates with a written reason.

## Inherit Automatically vs. Brainstorm Per Node

| Always Inherited (Standard Stack) | Brainstorm & Research Per Node |
|---|---|
| ComfyUI V3 (`comfy_api.latest`, `io.ComfyNode`, stateless `@classmethod`, no `NODE_CLASS_MAPPINGS`) | Does this node earn its place, or do core/installed nodes or a subgraph already cover it? |
| `core/<topic>.py` pure logic + `nodes/<topic>_nodes.py` wrapper + `nodes/__init__.py` (`ALL_NODES`) | The real workflow job, target model families (SDXL, Flux, video), and adjacent nodes |
| `GDH_` `node_id` prefix, `GDH/...` category, `description`, `search_aliases`, input `tooltip`s, `advanced=True` on rare knobs | Which presets, ranges, step sizes, and defaults make untouched runs succeed |
| `IMAGE` `[B,H,W,C]` (`B>=2`, RGB+RGBA alpha preserved), `MASK` `[B,H,W]` (keep `B`), `LATENT` dict shallow-copy + unknown keys kept | What to **leave out** or split into a separate node (scope discipline) |
| Zero extra `pip` dependencies (ComfyUI bundled stack only); `try..finally` cleanup; never mutate cached inputs | Caching / `enable_expand` / `check_lazy_status` strategy for *this* node's expensive work |
| Early validation naming the input & fix; disabled/hidden/zero-strength slots never block | Failure modes, bypass/mute behavior, and optional-input fallback behavior |
| Works 100% without JavaScript (API, Legacy Canvas, Nodes 2.0); UI state stored in real hidden input | Whether optional `web/*.js` ergonomics add real value in "Worth sharing" |
| Shipped IDs/order locked in `node-manifest.json`; `io.NodeReplace` for migrations; `scripts\test.ps1` + `node_craft.py lint` | Exact `docs/<node>.md` contract, recipes, and `workflows/` example |
| Integration-branch workflow (`plans/stage-NN-<slug>/{STAGE.md, research.md, phase-MM-*.md}`) | Exact phase breakdown so each phase is small, testable, and cleanly scoped |
