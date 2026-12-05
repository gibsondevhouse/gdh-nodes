# Node Floor (`gdh-nodes`)

Read this **immediately before any edit** to `nodes/`, `core/`, `web/`, or `__init__.py`. It carries the non-negotiable V3 bans, tensor contracts, the 10-point worth-using bar, and evidence-backed judgment calls from real ComfyUI repos. Inherit settled conventions from [stack-standards.md](stack-standards.md) automatically, and never one-shot a new node or feature before [design.md](design.md) docs are settled.

---

## 1. Absolute Bans (Enforced by `node_craft.py lint` & `test.ps1`)

1. **V3 API only (`comfy_api.latest`):** Never write V1 `INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, or `NODE_CLASS_MAPPINGS`.
2. **Never define `NODE_CLASS_MAPPINGS` in `__init__.py`** (not even `{}`). ComfyUI's `nodes.py` checks `hasattr(module, "NODE_CLASS_MAPPINGS")` first and silently skips `comfy_entrypoint`.
3. **Stateless `@classmethod` only:** Every lifecycle method (`define_schema`, `execute`, `validate_inputs`, `fingerprint_inputs`, `check_lazy_status`) uses `@classmethod` and `cls`. Never store mutable state on `self`.
4. **Keep `core/` separate from `nodes/`:** Pure Python/PyTorch math, tensor, mask, latent, and graph-expansion logic lives in `core/`; `nodes/` holds thin `io.ComfyNode` wrappers registered in `nodes/__init__.py` (`ALL_NODES`).
5. **Naming & discoverability:** Every `node_id` starts with `GDH_`, every `category` starts with `GDH/`, every node has a clear `description` and `search_aliases`, and every input has a helpful `tooltip`.
6. **Never mutate cached inputs in place:** ComfyUI hands the same cached `LATENT` dict, `IMAGE`/`MASK` tensor, or list to multiple downstream nodes and later prompts (`ComfyUI-Impact-Pack` commit `4c878bb8`). Always copy (`out = latent.copy()`) and return new tensors; clean up any temporary state in `try ... finally`.
7. **Never break saved workflows:** Never rename a shipped `node_id`, rename input IDs, or reorder inputs/outputs without `io.NodeReplace` + `is_deprecated=True`. **Never regenerate `node-manifest.json` to silence a failing check** (`ComfyUI-Impact-Pack` `AGENTS.md` lines 18-22).
8. **Zero new dependencies by default:** Never run `pip install` without explicit user approval. Never pin or override `torch`, `torchvision`, `torchaudio`, or `numpy`.

---

## 2. Tensor Contracts (Summary — full detail in [tensor-contracts.md](tensor-contracts.md))

- **`IMAGE`:** `torch.Tensor`, shape `[B, H, W, C]`, `float32` in `[0.0, 1.0]`. Handle `B >= 2` and both RGB (`C=3`) and RGBA (`C=4`, preserve alpha `[..., 3:4]`).
- **`MASK`:** `torch.Tensor`, shape `[B, H, W]`, `float32` in `[0.0, 1.0]`. Always preserve the leading `B` dimension even when `B == 1` (never bare `.squeeze()`).
- **`LATENT`:** `dict` with `"samples"` (`[B, C, H, W]`) and optional `"noise_mask"` / `"batch_index"`. Always shallow-copy (`out = latent.copy()`) and preserve unknown keys.
- **Device safety:** Keep PyTorch ops on `tensor.device`; only move to CPU when PIL/NumPy requires it, then move back to `tensor.device`.

---

## 3. The 10-Point Worth-Using Bar

A "creator" is someone building ComfyUI workflows who has never met the author and gives a new node about one minute.

1. **It earns its place:** Replaces a repeated 3+ node chain (`GDH_SDXLLoader`), removes a recurring mistake (`GDH_SDXLKSampler` presets), or does something no core node/popular pack does. *Not worth making* if a core node or subgraph already does it, or it's a one-off.
2. **It fits the workflow around it:** Speaks standard types (`MODEL`, `CLIP`, `VAE`, `LATENT`, `IMAGE`, `MASK`, `CONDITIONING`); passes through `noise_mask`/`batch_index`; optional inputs have sensible fallbacks (e.g., baked-in VAE); a wired input overrides a widget without asking.
3. **It works on the first run:** Defaults produce a good result untouched; ranges and steps match usage (e.g. LoRA strength `-2.0..2.0`, step `0.05`); rare controls marked `advanced=True`; presets provided for values people look up, with `Custom` as the escape hatch.
4. **It is fast the second time:** Changing one thing does not redo everything (e.g., `enable_expand=True` with fixed internal node names so LoRA sliders don't reload checkpoints); never defeat cache in `fingerprint_inputs`; use `check_lazy_status` to skip unused branches.
5. **It fails early and says what to do:** Validate before expensive work; error names the input and the fix ("LoRA 2: file not found: X. Pick another file or turn the slot off."); disabled, `None`, zero-strength, or hidden slots never block execution.
6. **It gets along with everything else:** Builds on core nodes so patching packs (`comfyui-multigpu`) keep working; handles `B >= 2` and RGBA; works fully without JavaScript (API, Legacy Canvas, Nodes 2.0); aligns first input/output of each type for bypass/mute; zero extra installs.
7. **Saved workflows keep working:** IDs and input/output order are permanent once shipped; leave room for likely future slots; persist UI state in a real (hidden) input like `lora_count`.
8. **A creator can find it and understand it:** Named for what it does to the workflow; `search_aliases` cover replaced core nodes, tasks, and misspellings; tooltips tell creators *what to choose* ("-2 for Pony and Illustrious models" beats "The CLIP skip value"); output names match core order.
9. **It is ready to share:** Docs page in `docs/` with inputs, behavior, and a real recipe; example workflow in `workflows/`; one-line README entry explaining why to use it over core nodes; unit tests covering schema, batches, and every documented behavior.
10. **It knows when to stop:** One job per node; combine steps that always go together, expose steps people swap; say no to one-workflow clutter.

---

## 4. Carry-Over Judgment Calls (Summary — full evidence in [judgment.md](judgment.md))

- **Who owns this behavior?** Before building, check whether core ComfyUI, an installed pack, or `gdh-nodes` should own it (`Comfy-Org/comfy-mcp` `AGENTS.md`).
- **Who does this change make worse?** Narrow fixes until nobody on a saved workflow or older setup is hurt, and test both sides (`Comfy-Org/comfy-mcp` PR #291).
- **Never regenerate a failing snapshot.** If `node-manifest.json` fails, fix the node or migrate with `io.NodeReplace` (`ComfyUI-Impact-Pack` `AGENTS.md` lines 18-22).
- **Never silently ignore bad or mismatched inputs.** Fail clearly with input name + fix, or surface an explicit warning (`ComfyUI-Impact-Pack` `modules/impact/node_base.py` lines 16-21).
- **Try it, don't trust docs.** Verify ComfyUI V3 API signatures against `resources/ComfyUI/comfy_api/latest/_io.py` or `comfy --json knowledge authoring` (`Comfy-Org/comfy-mcp` commit `42cf0d1`).
