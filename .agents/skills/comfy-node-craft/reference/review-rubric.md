# Creator Review Rubric (`comfy-node-craft`)

Score each dimension `1` (broken/missing), `3` (acceptable for personal use), or `5` (worth sharing in a public pack). Cite a file/line or test name for every score.

| Dimension | 1 (Delete after one try) | 3 (Works for the author) | 5 (Worth installing the pack for) |
|---|---|---|---|
| **Discoverability & Copy** (Bar §8) | Cryptic `display_name`, missing `search_aliases`, tooltips just repeat field names | Clear name and aliases; tooltips describe fields | `search_aliases` match replaced core nodes + tasks; tooltips tell creators *what to choose* |
| **First-Minute Ergonomics** (Bar §2, §3) | Fails on defaults, needs adapter nodes, or buries daily controls under clutter | Runs untouched; common inputs at top | Presets for lookup values (`Custom` escape hatch), `advanced=True` on rare knobs, wired inputs override widgets cleanly |
| **Workflow & Cache Safety** (Bar §4, §6, §7) | Mutates cached `LATENT`/tensors, reloads checkpoint on slider tweak, or shifts widget order | Non-mutating, passes `node-manifest.json` | Fixed-name `enable_expand` / `check_lazy_status` caching, bypass slot alignment, zero JS dependency |
| **Failure & Edge Resilience** (Bar §5, §6) | Crashes on `B>=2` or RGBA, generic stacktrace, or blocked by disabled slot | Handles `B>=2`/RGBA; `validate_inputs` catches errors | Actionable errors naming input + fix; disabled/hidden/zero-strength slots never block; `try..finally` cleanup |
| **Sharing Readiness** (Bar §9, §10) | No docs, no example workflow, scope sprawl (40 widgets) | Docs page and unit tests exist | Crisp one-job scope, `docs/` recipe, runnable `workflows/` example, tests cover every documented behavior |
