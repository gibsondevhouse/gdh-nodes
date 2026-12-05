# Review (`comfy-node-craft review`)

Reviews a built `gdh-nodes` node the way a workflow creator who has never met the author would meet it, and reports what would make them keep it or delete it, with ranked findings and suggestions. **Reports only; does not change code.**

Passing tests means the node is correct. This review asks: is it good?

## Before you start

- Read [node-floor.md](node-floor.md) and [review-rubric.md](review-rubric.md).
- Read the node's design in `plans/` if it has one, so you judge it against what it set out to do.
- Run the tests + lint first:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\test.ps1
  ```
  If they fail, stop and route to [debug.md](debug.md).

## Steps

1. **Cold read (use `node-cold-reader` subagent if available, or strict schema-first read):**
   - Pass only `nodes/<file>.py` to `node-cold-reader` (or open ONLY `nodes/<file>.py` first): `node_id`, `display_name`, `description`, `inputs`, `tooltips`, `outputs`.
   - Record what a cold reader guesses the node does and how to wire it. Then read `core/` and `docs/`. Every place the cold guess was wrong is a finding.
2. **Walk the first minute:**
   - Would a creator find it? Test natural search terms against `display_name` and `search_aliases`.
   - Does it run with every widget untouched?
   - Is the most-used control at the top, and are rare controls marked `advanced=True`?
   - Does every tooltip tell the creator *what to choose*?
3. **Try to break it the way real workflows do.** Name the exact test that covers each case, or flag that none exists:
   - optional input left unplugged, and all optional inputs plugged at once
   - batch size `>= 2`; RGBA (`C=4`) images where it takes `IMAGE`
   - a file chosen in a widget that no longer exists on disk (including disabled/hidden slots)
   - cached-input immutability (`LATENT` dict keys preserved, tensors not mutated in place)
   - the node bypassed, and the node muted
   - one widget changed and re-queued: what recomputes?
   - workflow run from the API, with zero JavaScript
   - a workflow saved before the latest change, loaded now (`node-manifest.json` check)
4. **Place it in two real workflows:** the user's current workflow (`workflows/` or ComfyUI `user/default/workflows`) and one different workflow. Name what sits before and after it, and flag any adapter node needed between them.
5. **Compare with what it replaces:** list the core nodes or pack a creator would otherwise use; state what this node does better, worse, and what it hides.
6. **Check sharing readiness:** `docs/` page with a recipe, `workflows/` example, README one-liner, and tests covering every documented behavior.
7. **Score and write the report** using [review-rubric.md](review-rubric.md):
   - **Verdict** (one sentence): keep as is, improve before sharing, or rethink.
   - **What is already good** (max 3 points, citing exact files).
   - **Findings** (max 10, ranked most serious first): what a creator hits, `file:line`, rubric/bar section, and smallest fix.
   - **Suggestions that raise it a level** (at least 3, each with creator value, cost, and workflow-compat impact).
   - **What to leave alone.**
8. Ask the user which findings and suggestions to act on. Each becomes a checklist item in a phase file per `plans/README.md`.

## Gotchas

- Report, do not edit code. The user decides what is worth doing.
- Flag any fix that renames or reorders an input on a shipped node and offer `io.NodeReplace` ([migrate.md](migrate.md)) instead.
- "No findings" is allowed. Praise must be specific (`file:line`), never "clean code".
- Never claim you ran the node inside live ComfyUI unless you actually did; distinguish code/unit-test verification from a live ComfyUI run.
