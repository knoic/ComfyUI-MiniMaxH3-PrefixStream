"""Unit tests for PrefixStream v4 anti-degradation operators."""
from __future__ import annotations

import unittest

import torch

from pipeline.closed_loop_21d_anchor import _get_21d_operators, apply_closed_loop_21d_anchor
from pipeline.audio_latent_anchor import apply_audio_latent_anchor, attach_inloop_audio_anchor_wrapper
from pipeline.v4_lab import (
    apply_audio_coral_32d,
    apply_bokeh_safe_qhf,
    apply_partial_coral_v4,
    apply_spatial_21d_field_anchor,
    apply_temporal_top_damp_21d,
)


class TestV4AntiDrift(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.p21, self.b21, self.f_mat = _get_21d_operators()
        self.root = torch.randn(1, 24, 20, 24, 18)

    def test_coral_v4_never_shuts_off_at_high_lam_and_is_21d_orthogonal(self) -> None:
        # Inflate one 21D direction by 2.5x (exceeds old v3 guard_max=1.45!)
        x = self.root.clone()
        u = self.b21[:, 10]
        x = x + 1.5 * (torch.einsum("bdthw,d->bthw", x, u).unsqueeze(1) * u.view(1, 24, 1, 1, 1))
        d, st = apply_partial_coral_v4(x, self.root, self.b21, p_steps=12, strength=0.85, min_gain=0.80)
        self.assertTrue(st["coral_v4_applied"])
        self.assertGreater(st["coral_v4_max_lam"], 1.85)
        self.assertGreater(st["coral_v4_rms"], 0.01)
        # Strict orthogonality to 3D linear RGB basis
        rgb_leak = torch.einsum("bdthw,dc->bcthw", d, self.f_mat).abs().max().item()
        self.assertLess(rgb_leak, 1e-5)

    def test_bokeh_safe_qhf_suppresses_flat_grit_without_boosting(self) -> None:
        x = self.root.clone()
        d, st = apply_bokeh_safe_qhf(x, self.root, self.p21, p_steps=0, strength=0.95)
        self.assertTrue(st["bqhf_applied"])
        self.assertLess(float(d.square().mean().sqrt().item()), 0.005)
        # Strict orthogonality to 3D linear RGB basis
        rgb_leak = torch.einsum("bdthw,dc->bcthw", d, self.f_mat).abs().max().item()
        self.assertLess(rgb_leak, 1e-5)

    def test_spatial_21d_field_anchor_zero_mean_and_scene_guard(self) -> None:
        x = self.root.clone()
        x[:, :, :, :8, :] += 0.08 * self.b21[:, 5].view(1, 24, 1, 1, 1)
        d, st = apply_spatial_21d_field_anchor(x, self.root, self.p21, strength=0.50, same_scene_verified=True)
        self.assertTrue(st["sf21_applied"])
        self.assertLess(float(d.mean((-2, -1)).abs().max().item()), 1e-5)
        # Uncorrelated scene must skip when not same_scene_verified
        d_skip, st_skip = apply_spatial_21d_field_anchor(-self.root, self.root, self.p21, strength=0.50, same_scene_verified=False)
        self.assertFalse(st_skip["sf21_applied"])
        self.assertEqual(float(d_skip.abs().max().item()), 0.0)

    def test_temporal_top_damp_vanishes_on_linear_motion(self) -> None:
        t = torch.arange(15, dtype=torch.float32).view(1, 1, 15, 1, 1)
        ramp = self.root[:, :, :1].expand(1, 24, 15, 24, 18) + 0.1 * t
        d, st = apply_temporal_top_damp_21d(ramp, ramp, self.b21, max_td2_ratio=1.06, strength=0.55)
        self.assertLess(float(d.abs().max().item()), 1e-5)

    def test_audio_coral_32d_preserves_prefix_and_contracts_explosion(self) -> None:
        ra = torch.randn(1, 32, 2, 120)
        va = torch.randn(1, 32, 2, 160)
        va[:, :4, :, 65:] *= 2.5
        out, st = apply_audio_coral_32d(va, ra, prefix_audio_ticks=65, max_ratio=1.15, strength=0.45, upper_only=True)
        self.assertTrue(st["acoral_applied"])
        self.assertEqual(float((out[..., :65] - va[..., :65]).abs().max().item()), 0.0)
        self.assertLess(float(out[:, :4, :, 65:].std()), float(va[:, :4, :, 65:].std()))

    def test_closed_loop_v4_preserves_prefix_bit_exact(self) -> None:
        x = torch.cat([self.root[:, :, :12], self.root[:, :, :18] * 1.15], dim=2)
        out, st = apply_closed_loop_21d_anchor(x, self.root, prefix_steps=12, v4_mode=True, coral_strength=0.85)
        self.assertTrue(st["applied"])
        self.assertEqual(float((out[:, :, :12] - x[:, :, :12]).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
