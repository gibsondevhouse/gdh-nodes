"""Test helpers for loading the gdh-nodes package in the same way ComfyUI does."""

import importlib.util
import sys
from pathlib import Path


def _use_cpu_without_a_gpu():
    """On a machine with no GPU (GitHub runners), ComfyUI must be told to use the CPU."""
    import torch

    if not torch.cuda.is_available():
        from comfy.cli_args import args

        args.cpu = True


def load_gdh_package():
    """Load the repo root __init__.py as package ``gdh_nodes``."""
    pkg_name = "gdh_nodes"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]

    _use_cpu_without_a_gpu()
    repo_root = Path(__file__).resolve().parent.parent
    init_path = repo_root / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        init_path,
        submodule_search_locations=[str(repo_root)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {init_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    return module
