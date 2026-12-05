"""Runs the Node-based UI logic tests for the SDXL loader extension."""

import shutil
import subprocess
import unittest
from pathlib import Path


class TestFrontendUiLogic(unittest.TestCase):
    """Behavioural checks for web/sdxl_loader_ui.js (skipped without Node.js)."""

    def test_ui_module_behaviour(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js is not installed")

        script = Path(__file__).resolve().parent / "frontend" / "sdxl_loader_ui.test.mjs"
        self.assertTrue(script.is_file(), f"missing {script}")

        result = subprocess.run(
            [node, str(script)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
