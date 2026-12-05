# Harden (`comfy-node-craft harden`)

Make an existing node resilient against real ComfyUI workflows, edge-case tensors, stale files, caching traps, and saved-workflow upgrades.

## Before you start

- Read [node-floor.md](node-floor.md) and [tensor-contracts.md](tensor-contracts.md).
- Run `scripts\test.ps1` to confirm the baseline passes.

## Hardening Checklist

1. **Batch & channel resilience:**
   - Test `B == 1` and `B >= 2` (animations, batched generations). Never bare `.squeeze()` a `[1, H, W]` mask.
   - Test 3-channel RGB and 4-channel RGBA on every `IMAGE` input; preserve alpha `[..., 3:4]`.
   - Normalize unexpected mask dtypes (`uint8`, `float64`) to `float32` in `[0.0, 1.0]` (Impact Pack commit `e64a14d9`, `8896ea76`).
2. **Cached-input immutability:**
   - Shallow-copy every `LATENT` dict (`out = latent.copy()`) before setting `out["samples"]` or `out["noise_mask"]`, preserving unknown keys (`noise_mask`, `batch_index`, `downscale_ratio_spacial`).
   - Never mutate input tensors or lists in place (`.mul_(`, `.add_(`, `list[0] = ...`).
   - Wrap any temporary mutation of shared objects in `try ... finally` (Impact Pack commit `4c878bb8`).
   - Add an explicit test asserting input identity/equality before and after `execute`.
3. **Optional inputs & bypass/mute:**
   - Test every optional input unplugged AND all plugged at once.
   - Verify wired inputs override widget presets cleanly without errors.
   - Confirm first input and first output of matching types align for ComfyUI bypass.
4. **Early validation & actionable errors:**
   - Catch missing files, NaN/Inf floats, and out-of-range dimensions in `validate_inputs` or at the top of `execute` before heavy work.
   - Error messages must name the input/slot and tell the user how to fix it.
   - Disabled, `None`, zero-strength, or hidden slots must never block execution (see `GDH_SDXLLoader.validate_inputs`).
5. **Caching & lazy execution:**
   - Never return a constant/random value from `fingerprint_inputs` unless the node is genuinely non-idempotent.
   - Use `check_lazy_status` (with `MISSING = object()` default) so switched-off branches don't evaluate upstream nodes.
   - Prefer `enable_expand=True` with deterministic internal node names for composite loaders so tweaking one parameter doesn't reload checkpoints.
6. **Workflow compatibility lockfile:**
   - Run `node_craft.py lint --require-schema` and verify `node-manifest.json` matches. Never regenerate `node-manifest.json` to hide a breaking change.
7. **No-JS API execution:**
   - Verify `execute(...)` runs cleanly with only schema defaults and zero frontend JS involvement.
