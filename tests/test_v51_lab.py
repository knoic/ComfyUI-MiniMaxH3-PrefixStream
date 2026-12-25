import unittest
import torch

from pipeline.closed_loop_21d_anchor import _get_21d_operators
from pipeline.v5_lab import (
    apply_excess_bokeh_damp_21d,
    apply_log_euclidean_spd_21d_v51,
)
from pipeline.midblock_attn_sink import _scaled_tail_balanced_group


class TestV51Lab(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.p21, self.b21, _ = _get_21d_operators()

    def test_spd_v51_exact_deadzone_identity(self):
        r = torch.randn(1, 24, 15, 24, 18)
        d, st = apply_log_euclidean_spd_21d_v51(r, r, self.b21, p_steps=0)
        self.assertTrue(st["spd_applied"])
        self.assertLess(float(d.abs().max()), 1e-5)

    def test_spd_v51_contracts_inflated_and_protects_collapse(self):
        r = torch.randn(1, 24, 15, 24, 18)
        # Inflated directions
        x_hi = r * 1.6
        d_hi, st_hi = apply_log_euclidean_spd_21d_v51(x_hi, r, self.b21, p_steps=0)
        self.assertLess(st_hi["spd_d_ai_after"], st_hi["spd_d_ai_before"])
        self.assertGreater(float(d_hi.square().mean().sqrt()), 0.01)
        # Deeply collapsed direction (should stay gentle)
        x_lo = r * 0.45
        _, st_lo = apply_log_euclidean_spd_21d_v51(x_lo, r, self.b21, p_steps=0)
        self.assertLess(st_lo["spd_d_ai_after"], st_lo["spd_d_ai_before"] + 1e-4)

    def test_excess_bokeh_damp_noop_when_clean_and_damps_when_gritty(self):
        # Structured left-vs-right scene so spatial saliency correlation > 0.65
        base = torch.zeros(1, 24, 15, 24, 18)
        base[:, :, :, :, 9:] = torch.randn(1, 24, 15, 24, 9) * 2.0
        clean = base + torch.randn_like(base) * 0.05
        # Clean copy -> ZERO damping!
        d_clean, st_clean = apply_excess_bokeh_damp_21d(clean, clean, self.p21, max_damp=0.16)
        self.assertFalse(st_clean["ebdamp_applied"])
        self.assertEqual(float(d_clean.abs().max()), 0.0)
        # Gritty bokeh -> damps flat side strictly without ringing
        gritty = base + torch.randn_like(base) * 0.25
        d_grit, st_grit = apply_excess_bokeh_damp_21d(gritty, clean, self.p21, max_damp=0.16)
        self.assertTrue(st_grit["ebdamp_applied"])
        self.assertGreater(st_grit["ebdamp_bk_ratio"], 1.05)
        self.assertGreater(float(d_grit.square().mean().sqrt()), 0.001)

    def test_scaled_tail_balanced_group_exact_softmax_match(self):
        q = torch.randn(1, 4, 16, 8)
        k = torch.randn(1, 4, 16, 8)
        v = torch.randn(1, 4, 16, 8)
        ki = torch.tensor([0, 1], dtype=torch.long)
        ci_mem = torch.tensor([2, 3], dtype=torch.long)
        ci_tail = torch.tensor([4, 5], dtype=torch.long)
        bal, tscale = 1.4, 0.75
        out = _scaled_tail_balanced_group(q, k, v, ki, ci_mem, ci_tail, balance=bal, tail_scale=tscale, q_range=(8, 16))
        # Exact reference via explicit logit bias
        import math
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(8.0)
        logits[:, :, 8:16, ki] += math.log(bal)
        logits[:, :, 8:16, ci_tail] += math.log(tscale)
        ref = torch.softmax(logits, dim=-1) @ v
        self.assertLess(float((out - ref).abs().max()), 1e-4)

        # Verify AC-only dc_retain=0.0 still produces non-zero AC delta AND zero per-frame spatial DC mean!
        out_ac = _scaled_tail_balanced_group(
            q, k, v, ki, ci_mem, ci_tail, balance=bal, tail_scale=tscale,
            q_range=(8, 16), dc_retain=0.0, frame_tokens=4,
        )
        base_ref = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(8.0), dim=-1) @ v
        diff_ac = (out_ac - base_ref)[:, :, 8:16].view(1, 4, 2, 4, 8)
        self.assertGreater(float(diff_ac.abs().max()), 0.02)
        self.assertLess(float(diff_ac.mean(dim=3).abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
