"""Unit tests for PrefixStream v5 lab operators (H1, H2, H4)."""
from __future__ import annotations

import unittest

import torch

from pipeline.closed_loop_21d_anchor import _get_21d_operators
from pipeline.v5_lab import (
    apply_log_euclidean_spd_21d,
    apply_pure_bokeh_damp_21d,
    sigma_anneal_gain,
)


class TestV5Lab(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.p21, self.b21, self.f_mat = _get_21d_operators()
        self.root = torch.randn(1, 24, 20, 24, 18)

    def test_sigma_anneal_gain_monotone(self) -> None:
        g_hi = sigma_anneal_gain(0.984)
        g_mid = sigma_anneal_gain(0.858)
        g_lo = sigma_anneal_gain(0.706)
        self.assertGreater(g_hi, g_mid)
        self.assertGreater(g_mid, g_lo)
        self.assertGreaterEqual(g_lo, 0.20)
        self.assertLessEqual(g_hi, 0.65)

    def test_log_euclidean_spd_strictly_reduces_geodesic_distance_and_is_21d(self) -> None:
        x = self.root.clone()
        u = self.b21[:, 8]
        x = x + 1.4 * (torch.einsum("bdthw,d->bthw", x, u).unsqueeze(1) * u.view(1, 24, 1, 1, 1))
        d, st = apply_log_euclidean_spd_21d(x, self.root, self.b21, p_steps=12, strength=0.75)
        self.assertTrue(st["spd_applied"])
        self.assertLess(st["spd_d_ai_after"], st["spd_d_ai_before"])
        rgb_leak = torch.einsum("bdthw,dc->bcthw", d, self.f_mat).abs().max().item()
        self.assertLess(rgb_leak, 1e-5)

    def test_pure_bokeh_damp_is_strictly_non_positive_gain_and_21d(self) -> None:
        d, st = apply_pure_bokeh_damp_21d(self.root * 1.05, self.root, self.p21, bokeh_damp=0.14)
        self.assertTrue(st["bdamp_applied"])
        rgb_leak = torch.einsum("bdthw,dc->bcthw", d, self.f_mat).abs().max().item()
        self.assertLess(rgb_leak, 1e-5)
        # Skip on spatially inverted / uncorrelated scene
        left = torch.zeros_like(self.root); left[:, :, :, :, :9] = torch.randn(1, 24, 20, 24, 9) * 3.0
        right = torch.zeros_like(self.root); right[:, :, :, :, 9:] = torch.randn(1, 24, 20, 24, 9) * 3.0
        d_sk, st_sk = apply_pure_bokeh_damp_21d(right, left, self.p21, bokeh_damp=0.14)
        self.assertFalse(st_sk["bdamp_applied"])
        self.assertEqual(float(d_sk.abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
