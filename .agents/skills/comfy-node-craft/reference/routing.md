# Routing Menu (`comfy-node-craft`)

Loaded when the user invokes `comfy-node-craft` with no specific task ("what can you do?", "where do we stand?").

1. Check the output of `node_craft.py context` from Setup: note the active `plans/` stage, unchecked items, existing nodes, and any lint findings.
2. Present a short, plain-language menu tailored to the current state:
   - **Design a new node or feature** (`design`) — study your workflow first, check what core/installed packs already do, propose 3 levels before writing code.
   - **Build or edit a node** (`build` / `widgets`) — implement V3 schemas in `nodes/` + pure helpers in `core/` + unit tests.
   - **Harden or clarify an existing node** (`harden` / `clarify`) — tighten batch/RGBA/cache edge cases or polish tooltips & `search_aliases`.
   - **Review before shipping** (`review`) — run `node-cold-reader` + creator rubric before merging a stage.
   - **Debug or migrate** (`debug` / `migrate`) — diagnose failing tests/schemas or safely rename/deprecate with `io.NodeReplace`.
   - **Release check** (`release`) — packaging, docs, and stage merge gate.
3. Wait for the user to pick an option — never auto-run edits.
