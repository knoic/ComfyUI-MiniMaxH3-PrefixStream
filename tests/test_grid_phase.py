import unittest

import numpy as np
import torch

from tools.probe_grid_phase import grid_stats, phase_test, unique_period
from tools.probe_signed_gain import response


class GridTests(unittest.TestCase):
    def test_remove_harmonic(self):
        block = np.random.default_rng(5).normal(size=(8, 8))
        np.testing.assert_allclose(unique_period(np.tile(block, (2, 2))), 0)
        raw = np.cos(np.arange(16) * np.pi / 8)[None, :].repeat(16, 0)
        sums, counts = grid_stats(np.tile(raw, (8, 7)), np.ones((128, 112), bool), 16)
        np.testing.assert_allclose(unique_period(sums / counts), raw, atol=1e-12)

    def test_phase_lock(self):
        controls = np.ones((12, 17, 1))
        self.assertEqual(phase_test(controls, 500)["p"], [1.])
        controls[:, 7, 0] += .2
        stats = phase_test(controls, 500)
        self.assertEqual(stats["peak"], [7])
        self.assertLess(stats["p"][0], .01)

    def test_opposite_and_common_changes(self):
        a = torch.zeros(2, 5, dtype=torch.float64)
        b = torch.ones_like(a)
        linear = response(a, b, -b, .5)
        self.assertEqual(linear["odd_gain"], 2.)
        self.assertEqual(linear["odd_share"], 1.)
        self.assertAlmostEqual(linear["cosine"], -1.)
        even = response(a, b, b, .5)
        self.assertEqual(even["odd_gain"], 0.)
        self.assertAlmostEqual(even["cosine"], 1.)
