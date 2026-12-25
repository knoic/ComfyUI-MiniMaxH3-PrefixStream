import unittest
import torch

from pipeline.anchor_sink import _H3_RGB_RIDGE_PINV
from pipeline.closed_loop_21d_anchor import _get_21d_operators
from pipeline.v6_sthf_lab import (
    apply_hf_boil_coral_21d,
    apply_region_hf_coral_21d,
    apply_rgb3d_sthf_damp,
)


class TestV6STHFLab(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.p21, self.b21, self.f_mat = _get_21d_operators()

    def test_hf_boil_coral_kills_flicker_preserves_static_and_rgb(self):
        # Static structured scene + small baseline noise
        static = torch.randn(1, 24, 1, 16, 16).expand(1, 24, 15, 16, 16).clone()
        r = static + torch.randn(1, 24, 15, 16, 16) * 0.05
        # Add strong alternating-frame Nyquist boil to x
        alt = torch.tensor([(-1.0) ** t for t in range(15)]).view(1, 1, 15, 1, 1)
        boil_noise = torch.randn(1, 24, 1, 16, 16) * 0.35 * alt
        x = r + boil_noise
        d, st = apply_hf_boil_coral_21d(x, r, self.b21, strength=0.80)
        self.assertTrue(st["hfboil_applied"])
        self.assertGreater(st["hfboil_max_lam"], 2.0)
        # Zero RGB leakage
        rgb_leak = float(torch.einsum("bdthw,dc->bcthw", d, self.f_mat).abs().max())
        self.assertLess(rgb_leak, 1e-5)
        # Boundary steps 0 and -1 untouched
        self.assertEqual(float(d[:, :, 0].abs().max()), 0.0)
        self.assertEqual(float(d[:, :, -1].abs().max()), 0.0)
        # Clean copy -> noop
        d0, st0 = apply_hf_boil_coral_21d(r, r, self.b21, strength=0.80)
        self.assertFalse(st0["hfboil_applied"])
        self.assertEqual(float(d0.abs().max()), 0.0)

    def test_region_hf_coral_cuts_bokeh_grit_restores_detail_and_rgb_orthog(self):
        # Structured left=bokeh, right=detail scene
        r = torch.randn(1, 24, 15, 24, 18) * 0.15
        r[:, :, :, :, 9:] = torch.randn(1, 24, 15, 24, 9) * 1.5
        # Corrupt x: inflate bokeh noise (+100%) and shrink detail (-25%)
        x = r.clone()
        x[:, :, :, :, :9] = x[:, :, :, :, :9] * 1.8
        x[:, :, :, :, 9:] = x[:, :, :, :, 9:] * 0.78
        d, st = apply_region_hf_coral_21d(x, r, self.p21, self.b21, bokeh_strength=0.70, detail_strength=0.60)
        self.assertTrue(st["rhf_applied"])
        self.assertGreater(st["rhf_bk_mx"], 1.5)
        self.assertLess(st["rhf_dt_mn"], 0.8)
        rgb_leak = float(torch.einsum("bdthw,dc->bcthw", d, self.f_mat).abs().max())
        self.assertLess(rgb_leak, 1e-5)

    def test_rgb3d_sthf_damp_zero_global_rgb_shift_and_kills_boil(self):
        r = torch.randn(1, 24, 15, 24, 18) * 0.2
        r[:, :, :, :, 9:] = torch.randn(1, 24, 15, 24, 9) * 1.4
        # Clean copy -> noop
        d0, st0 = apply_rgb3d_sthf_damp(r, r, self.p21, self.f_mat, _H3_RGB_RIDGE_PINV)
        self.assertFalse(st0["rgb3d_sthf_applied"])
        # Corrupt with strong luma/chroma boil + bokeh grit
        alt = torch.tensor([(-1.0) ** t for t in range(15)]).view(1, 1, 15, 1, 1)
        x = r + torch.randn(1, 24, 1, 24, 18) * 0.35 * alt
        d, st = apply_rgb3d_sthf_damp(x, r, self.p21, self.f_mat, _H3_RGB_RIDGE_PINV)
        self.assertTrue(st["rgb3d_sthf_applied"])
        self.assertGreater(st["rgb3d_rms"], 0.005)
        # Global per-frame 3D RGB mean shift must be ~0 (exposure/tint bit-exact invariant)
        d_rgb = torch.einsum("bdthw,dc->bcthw", d, self.f_mat)
        self.assertLess(float(d_rgb.mean(dim=(-2, -1)).abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
