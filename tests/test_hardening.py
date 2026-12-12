"""Stage 21 hardening: one test per wrong or silent result."""

import logging
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from PIL import Image

from helpers import load_gdh_package

load_gdh_package()


class TestSolidifyZero(unittest.TestCase):
    def test_zero_threshold_keeps_black_black(self):
        from gdh_nodes.core.mask_prep import solidify_op

        mask = torch.zeros(1, 4, 4)
        mask[:, 0, 0] = 0.3
        out = solidify_op(mask, 0.0)
        self.assertEqual(float(out[0, 0, 0]), 1.0)
        self.assertEqual(float(out.sum()), 1.0)

if __name__ == "__main__":
    unittest.main()
