"""Unit tests for Wavelock-21D zero-leakage radial FFT octave spectral anchor."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.closed_loop_21d_anchor import _get_21d_operators
from pipeline.wavelock_21d import _radial_fft_masks, apply_wavelock_21d


class TestWavelock21D(unittest.TestCase):
    def test_masks_partition_of_unity_and_zero_dc(self):
        masks = _radial_fft_masks(52, 38, torch.device("cpu"))
        self.assertEqual(tuple(masks.shape), (4, 52, 20))
        self.assertEqual(float(masks[:, 0, 0].abs().sum().item()), 0.0)
        # Everywhere except DC should sum cleanly to 1.0
        s = masks.sum(dim=0)
        s[0, 0] = 1.0
        self.assertLess(float((s - 1.0).abs().max().item()), 1e-5)

    def test_orthogonality_to_3d_rgb_and_dc_preservation(self):
        torch.manual_seed(7)
        p21, _, f_mat = _get_21d_operators()
        r = torch.randn(1, 24, 22, 26, 20)
        x = r[:, :, :20] + 0.20 * torch.randn(1, 24, 20, 26, 20)
        dx, st = apply_wavelock_21d(x, r, p21, p_steps=12, strength=0.8)
        self.assertTrue(st["wl_applied"])
        # Zero leakage into 3D linear RGB subspace
        d_rgb = torch.einsum("bdthw,dc->bcthw", dx, f_mat)
        self.assertLess(float(d_rgb.abs().max().item()), 1e-4)
        # Zero change to spatial mean (DC)
        d_mu = dx.mean(dim=(-2, -1)).abs().max().item()
        self.assertLess(float(d_mu), 1e-5)

    def test_identical_input_is_noop(self):
        torch.manual_seed(3)
        p21, _, _ = _get_21d_operators()
        r = torch.randn(1, 24, 20, 24, 20)
        dx, st = apply_wavelock_21d(r, r, p21, p_steps=0, strength=0.9)
        self.assertTrue(st["wl_applied"])
        self.assertLess(float(dx.abs().max().item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
