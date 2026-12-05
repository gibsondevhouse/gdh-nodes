# Release & Packaging (`comfy-node-craft release`)

Manage `gdh-nodes` dependencies, `pyproject.toml`, registry hygiene, NTFS junctions, and stage merge readiness.

## 1. Dependencies (`requirements.txt` & `pyproject.toml`)

- **Prefer built-in / ComfyUI-bundled libraries** (`torch`, `numpy`, `Pillow`, `scipy`, `einops`) before adding anything new.
- **Never run `pip install` without explicit user approval.**
- **Never pin or override `torch`, `torchvision`, `torchaudio`, or `numpy`** in `requirements.txt` or `pyproject.toml` — doing so can break ComfyUI Desktop's shared `.venv`.
- Keep `[tool.comfy]` in `pyproject.toml` accurate (`PublisherId`, `DisplayName`, `Icon`, and `web` if using `web/`).
- If publishing to the Comfy Registry, maintain `.comfyignore` (Impact Pack pattern) so `tests/` and `plans/` stay out of packaged downloads.

## 2. Links, Toggling & Git Hygiene

- Recreate or verify NTFS junctions anytime via:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\setup_links.ps1
  ```
- **Never run `Remove-Item -Recurse` on a junction!** To unlink safely, use File Explorer or `cmd /c rmdir "<junction_path>"`.
- To temporarily disable the pack in ComfyUI without deleting code, rename `C:\Users\chris\Documents\ComfyUI\custom_nodes\gdh-nodes` to `gdh-nodes.disabled`.
- Never commit or push unless the user asks.

## 3. Stage Merge Gate (`plans/README.md`)

Before merging a `stage/NN-<slug>` branch into `master`:
1. Run [review.md](review.md) (`comfy-node-craft review`) on every node the stage touched and show the user the report.
2. Confirm `docs/<node>.md` has inputs, behavior, and a real recipe, `workflows/` has a runnable example, and `README.md` has a one-line summary.
3. Run `node_craft.py doctor` and `scripts\test.ps1` and confirm zero warnings and 100% pass.
