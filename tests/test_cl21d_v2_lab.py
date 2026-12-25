"""Unit tests for CL21D v2 production helper operators."""
import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.cl21d_v2_lab import apply_cl21d_v2
from pipeline.closed_loop_21d_anchor import _get_21d_operators


class TestCL21DV2Helpers(unittest.TestCase):
    def test_cl21d_v2_preserves_prefix_and_3d_rgb_orthogonality(self):
        torch.manual_seed(0)
        root = torch.randn(1, 24, 22, 16, 12)
        body = root[:, :, :12].clone()
        gen = root[:, :, :20] + 0.15 * torch.randn(1, 24, 20, 16, 12)
        full = torch.cat([body, gen], dim=2)
        orig = full.clone()

        out, st = apply_cl21d_v2(
            full, root, prefix_steps=12,
            coral_mode="full_coral", coral_strength=0.85,
            qhf_strength=0.80, qtok_strength=0.65,
            tail_strength=0.75, tdamp_strength=0.70,
            srgb_strength=0.0,
        )
        self.assertTrue(st["applied"])
        self.assertTrue(torch.equal(full, orig))
        self.assertTrue(torch.equal(out[:, :, :12], orig[:, :, :12]))
        _, _, f_mat = _get_21d_operators()
        delta = out[:, :, 12:] - orig[:, :, 12:]
        d_rgb = torch.einsum("bdthw,dc->bcthw", delta, f_mat)
        self.assertLess(float(d_rgb.abs().max().item()), 1e-4)

    def test_cl21d_v2_srgb_reduces_regional_split(self):
        torch.manual_seed(1)
        _, _, f_mat = _get_21d_operators()
        u_rgb, _ = torch.linalg.qr(f_mat)
        bg_pat = torch.linspace(0.5, -0.5, 18).view(1, 1, 1, 18, 1).expand(1, 3, 27, 18, 12)
        root = 0.25 * torch.randn(1, 24, 27, 18, 12) + torch.einsum("bcthw,cd->bdthw", bg_pat, u_rgb.T)
        x = root.clone()
        ramp = torch.linspace(-0.08, 0.08, 18).view(1, 1, 1, 18, 1)
        shift_rgb = ramp.expand(1, 3, 15, 18, 12)
        x[:, :, 12:] += torch.einsum("bcthw,cd->bdthw", shift_rgb, u_rgb.T)
        out, st = apply_cl21d_v2(
            x, root, prefix_steps=12,
            mean_strength=0.0, cov_strength=0.0, spec_strength=0.0, srgb_strength=0.85,
        )
        self.assertTrue(st.get("srgb_applied"))
        r_rgb = torch.einsum("bdthw,dc->bcthw", root[:, :, :12], f_mat)
        x_rgb = torch.einsum("bdthw,dc->bcthw", x[:, :, 12:], f_mat)
        o_rgb = torch.einsum("bdthw,dc->bcthw", out[:, :, 12:], f_mat)
        before = abs(float((x_rgb[:, :, 4:, :6].mean() - r_rgb[:, :, :, :6].mean()) - (x_rgb[:, :, 4:, 12:].mean() - r_rgb[:, :, :, 12:].mean())))
        after = abs(float((o_rgb[:, :, 4:, :6].mean() - r_rgb[:, :, :, :6].mean()) - (o_rgb[:, :, 4:, 12:].mean() - r_rgb[:, :, :, 12:].mean())))
        self.assertLess(after, before * 0.4)


if __name__ == "__main__":
    unittest.main()
