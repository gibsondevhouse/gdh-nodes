# Design (`comfy-node-craft design`)

Turns a rough node idea into clear, researched documentation that supports a clean, phased build.

**No one-shots. No code in this playbook.** Never jump straight from a prompt to `nodes/` or `core/`, and never rush brainstorming into a single forced turn. Inherit [stack-standards.md](stack-standards.md) automatically so we spend our energy on the hard design questions, iterating on research and documentation until the docs themselves can drive a clean phased build.

## Before you start

- Run `node_craft.py context` if not already run this session.
- Read [stack-standards.md](stack-standards.md) (inherit all settled stack/V3/tensor/test conventions automatically; do not re-ask them).
- Read [node-floor.md](node-floor.md) (§3: the 10-point bar, and §4: judgment calls).
- Read `nodes/` and `docs/` so you know what the pack already has and how its nodes behave.
- Paths to ComfyUI's source, its Python, and `custom_nodes` are in `AGENTS.md` under "Local Environment Paths".

## Phase A — Grounding & Research

1. **Understand the workflow, not just the node.**
   - Look for the workflow file: check `workflows/` here, then `user/default/workflows` next to ComfyUI's `custom_nodes` folder. Read the newest one or the one the user names.
   - Note the model family (SDXL, Flux, video...), the chain of nodes around where the new node would sit, and what the user does by hand each run.
   - Ask only what the file cannot tell you — three questions at most per round. Most useful question: *"What do you do over and over in this workflow that annoys you?"*
2. **Check what already exists (Who owns this?).**
   - Search ComfyUI's own nodes (`nodes.py`, `comfy_extras/`) for the same job.
   - Search the installed packs in `custom_nodes/`.
   - If ComfyUI is running, check `/object_info` (see [debug.md](debug.md)).
   - Say plainly what you found. If a core node or a subgraph already does the job, recommend **not building** — that is a valid result.
3. **Mine for how to do it well.** For the two or three hardest parts, read how ComfyUI's own nodes and installed packs solve them and cite exact files in `research.md` (`plans/stage-01-sdxl-loader/research.md` shows the depth expected).

## Phase B — Iterative Brainstorming & Design Levels

4. **Find the real job.** State in one sentence what the node is for in the workflow, which is often wider or narrower than what was asked.
5. **Walk the 10-point bar** ([node-floor.md](node-floor.md) §3) section by section for anything *not* already settled by [stack-standards.md](stack-standards.md). Skip nothing silently; mark inherited items briefly and focus on node-specific trade-offs.
6. **Give unsolicited advice.** At least **five suggestions** the user did not ask for. For each: what it is, why a creator would care, what it costs to build, and what it risks. Include:
   - at least one thing to leave out or split into a second node,
   - at least one thing that protects saved workflows later,
   - at least one thing that makes the node faster or harder to misuse.
7. **Offer three levels:**

   | Level | Means |
   |---|---|
   | **Does the job** | What was asked, done cleanly on top of `stack-standards.md`. |
   | **Done right** | Plus the suggestions that make it dependable in real workflows: validation, caching, fallbacks, bypass behavior. |
   | **Worth sharing** | Plus what makes another creator install the pack for it: presets, docs recipe, example workflow, optional JS ergonomics. |

   For each level list the inputs, outputs, what the creator sees on the node, and rough size (phases per `plans/README.md`). Say which you recommend and why in two sentences.
8. **Iterate freely.** Discuss, challenge scope, and run deeper research rounds as many times as needed until the user settles on the design.

## Phase C — Doc-Ready Gate (Before Any Code)

9. **Write the stage and documentation contract first** in `plans/stage-NN-<slug>/`:
   - `research.md`: mined references from ComfyUI core and installed packs.
   - `STAGE.md`: goal, chosen design, rejected ideas + why, and the **full node specification** (ordered inputs, types, defaults, ranges/steps, `advanced` flags, tooltips, outputs, caching/lazy rules, failure modes, bypass/no-JS behavior, and phase breakdown per `plans/README.md`).
   - Draft or outline `docs/<node>.md` so the creator-facing behavior and recipes are concrete before coding starts.
10. **Confirm doc readiness with the user** before leaving `design`. Only hand over to [build.md](build.md) (phase by phase, never one-shotted) once the documentation cleanly specifies every phase.

## Gotchas

- Never one-shot a new node from a casual prompt. If the docs don't settle inputs, order, defaults, caching, and failure modes, keep researching and brainstorming.
- Do not re-debate settled conventions from [stack-standards.md](stack-standards.md) — inherit them and spend turns on what is unique to this node.
- Do not pad suggestions: five real ones with costs beat fifteen that all say "add more options".
- Input and output order is permanent once shipped — settle it in `STAGE.md` with room for likely future slots.
- JavaScript is the expensive part of every node in this pack: offer it in "Worth sharing", and design the node to work fully without it.
- "Combine everything into one node" is the most common request and the most common regret — check bar §10 before agreeing.
- Check the design against a second, different workflow before locking `STAGE.md`.

## Verify

- User was told what already exists in core and installed packs.
- User received at least five suggestions (each with a cost) and three levels with a recommendation.
- `plans/stage-NN-<slug>/STAGE.md` and `research.md` document the full contract and rejected ideas cleanly enough to build phase-by-phase.
- User approved moving from docs to build; zero files under `nodes/`, `core/`, or `web/` were changed during `design`.
