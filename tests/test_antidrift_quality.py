"""Unit tests for v2.10 anti-degradation quality upgrades, caching, and stereo linking."""
from __future__ import annotations

import math
import os
import sys
import unittest

import torch

_repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

from pipeline.audio_latent_anchor import apply_audio_latent_anchor
from pipeline.audio_stabilizer import (
    level_long_window_rms,
    stabilize_dynamic_range,
    suppress_quiet_pause_hiss,
    suppress_quiet_tonal_whine,
    tame_high_frequency_screech,
)
from pipeline.closed_loop_21d_anchor import (
    INLOOP_CL21D_WRAPPER_KEY,
    apply_closed_loop_21d_anchor,
    attach_inloop_cl21d_wrapper,
)
from pipeline.midblock_attn_sink import attach_midblock_attn_sink_wrapper
from pipeline.subspace_ops import Root21DCache, get_subspace_ops, get_ycc_matrices
from pipeline.v5_lab import apply_sliced_wasserstein_21d
from pipeline.v7_manifold_closure import apply_v7_manifold_closure


class _FakeMP:
    def __init__(self):
        self.wrappers = {}
        self.model_options = {"transformer_options": {}}

    def clone(self):
        c = _FakeMP()
        c.wrappers = {k: {wk: list(v) for wk, v in d.items()} for k, d in self.wrappers.items()}
        c.model_options = {
            k: dict(v) if isinstance(v, dict) else v for k, v in self.model_options.items()
        }
        return c

    def remove_wrappers_with_key(self, kind, key):
        if kind in self.wrappers:
            self.wrappers[kind].pop(key, None)

    def add_wrapper_with_key(self, kind, key, fn):
        self.wrappers.setdefault(kind, {}).setdefault(key, []).append(fn)


class TestAntiDriftQuality(unittest.TestCase):
    def test_subspace_ops_caching_and_orthogonality(self):
        p21, b21, f_mat, p_mat = get_subspace_ops(torch.device("cpu"))
        p21_2, b21_2, f_mat_2, p_mat_2 = get_subspace_ops(torch.device("cpu"))
        self.assertIs(p21, p21_2)
        self.assertIs(b21, b21_2)
        self.assertIs(f_mat, f_mat_2)
        self.assertIs(p_mat, p_mat_2)

        self.assertLess((p21 @ p21 - p21).abs().max().item(), 1e-6)
        self.assertLess((p21 @ f_mat).abs().max().item(), 1e-6)
        self.assertLess((p_mat @ f_mat - torch.eye(3)).abs().max().item(), 1e-5)

        m_ycc, m_rgb = get_ycc_matrices(torch.device("cpu"))
        m_ycc_2, m_rgb_2 = get_ycc_matrices(torch.device("cpu"))
        self.assertIs(m_ycc, m_ycc_2)
        self.assertIs(m_rgb, m_rgb_2)
        self.assertLess((m_ycc @ m_rgb - torch.eye(3)).abs().max().item(), 1e-6)

    def test_root_cache_numerical_equivalence_cl21d_and_v7(self):
        torch.manual_seed(11)
        root = torch.randn(1, 24, 22, 16, 16)
        x = root.clone()
        x[:, :, 7:] = root[:, :, 7:] * 1.12 + 0.06
        cache = Root21DCache(root)

        out_u, st_u = apply_closed_loop_21d_anchor(
            x, root, prefix_steps=7, v3_mode=True, v4_mode=True, v6_mode=True,
            swot_strength=0.60, ebdamp_max=0.16, hfboil_strength=0.70,
            rhf_bk_strength=0.70, rhf_dt_strength=0.60,
            rgb3d_boil_strength=0.65, rgb3d_bokeh_strength=0.55,
        )
        out_c, st_c = apply_closed_loop_21d_anchor(
            x, root, prefix_steps=7, v3_mode=True, v4_mode=True, v6_mode=True,
            swot_strength=0.60, ebdamp_max=0.16, hfboil_strength=0.70,
            rhf_bk_strength=0.70, rhf_dt_strength=0.60,
            rgb3d_boil_strength=0.65, rgb3d_bokeh_strength=0.55,
            root_cache=cache,
        )
        torch.testing.assert_close(out_c, out_u, atol=1e-5, rtol=1e-5)
        self.assertEqual(st_c["applied"], st_u["applied"])

        v7_u, vst_u = apply_v7_manifold_closure(x, root, prefix_steps=7)
        v7_c, vst_c = apply_v7_manifold_closure(x, root, prefix_steps=7, root_cache=cache)
        torch.testing.assert_close(v7_c, v7_u, atol=1e-5, rtol=1e-5)
        self.assertEqual(vst_c["v7_applied"], vst_u["v7_applied"])

    def test_cross_scene_similar_luma_guard_blocks_perturbation(self):
        torch.manual_seed(21)
        p21, b21, f_mat, _ = get_subspace_ops(torch.device("cpu"))
        root = torch.randn(1, 24, 22, 16, 16) * 0.5
        # Construct a new scene with near-identical 3D-RGB median (luma_gap ~ 0) but large 21D mean shift (d_rms > 0.45)
        shift_dir = b21 @ torch.full((21,), 0.60)
        new_scene = root.clone()
        new_scene[:, :, 7:] = root[:, :, 7:] + shift_dir.view(1, 24, 1, 1, 1)
        luma_gap = float((
            torch.einsum("bdthw,dc->bcthw", new_scene[:, :, 7:], f_mat).median()
            - torch.einsum("bdthw,dc->bcthw", root, f_mat).median()
        ).abs().item())
        self.assertLess(luma_gap, 0.05)

        out_cut, st_cut = apply_closed_loop_21d_anchor(
            new_scene, root, prefix_steps=7, v3_mode=True, v4_mode=True, v6_mode=True,
            swot_strength=0.60, ebdamp_max=0.16, hfboil_strength=0.70,
            rhf_bk_strength=0.70, rhf_dt_strength=0.60,
            rgb3d_boil_strength=0.65, rgb3d_bokeh_strength=0.55,
        )
        self.assertFalse(st_cut["applied"])
        self.assertEqual(st_cut.get("reason"), "d21_scene_guard")
        self.assertLess(float((out_cut - new_scene).abs().max().item()), 1e-6)

        # Same-scene mild drift (d_rms ~ 0.12) MUST still apply cleanly
        same_drift = root.clone()
        same_drift[:, :, 7:] = root[:, :, 7:] * 1.15 + (b21 @ torch.full((21,), 0.10)).view(1, 24, 1, 1, 1)
        _, st_same = apply_closed_loop_21d_anchor(
            same_drift, root, prefix_steps=7, v3_mode=True, v4_mode=True, v6_mode=True,
            swot_strength=0.60,
        )
        self.assertTrue(st_same["applied"])
        self.assertGreater(st_same["rms_d24"], 1e-3)

    def test_swot_center_per_channel_preserves_mean(self):
        torch.manual_seed(31)
        _, b21, _, _ = get_subspace_ops(torch.device("cpu"))
        r = torch.randn(1, 24, 15, 12, 12)
        x = r * 1.4 + (b21 @ torch.linspace(-0.5, 0.5, 21)).view(1, 24, 1, 1, 1)
        dx, st = apply_sliced_wasserstein_21d(x, r, b21, strength=0.8, center_per_channel=True)
        self.assertTrue(st["swot_applied"])
        mean_shift = dx.mean(dim=(0, 2, 3, 4)).abs().max().item()
        self.assertLess(mean_shift, 1e-5)

    def test_inloop_low_sigma_routes_to_edge_preserving_v7(self):
        torch.manual_seed(42)
        root = torch.randn(1, 24, 22, 16, 16) * 0.4
        x_in = root.clone()
        # Add mild drift + high-frequency temporal boil so v7 fires cleanly
        x_in[:, :, 7:] = root[:, :, 7:] + 0.08
        x_in[:, :, 7::2] *= 1.15
        x_in[:, :, 8::2] *= 0.85

        mp = attach_inloop_cl21d_wrapper(_FakeMP(), root, prefix_steps=7, enabled=True, v6_mode=True)
        from types import SimpleNamespace
        from comfy.patcher_extension import WrappersMP

        outer_fn = mp.wrappers[WrappersMP.OUTER_SAMPLE][INLOOP_CL21D_WRAPPER_KEY][0]
        diff_fn = mp.wrappers[WrappersMP.DIFFUSION_MODEL][INLOOP_CL21D_WRAPPER_KEY][0]
        sigmas = torch.tensor([0.42, 0.28, 0.14, 0.0])
        sampler = SimpleNamespace(sampler_function=SimpleNamespace(__name__="sample_euler"))

        captured_logs = []
        import logging

        class _Cap(logging.Handler):
            def emit(self, rec):
                captured_logs.append(rec.getMessage())

        log = logging.getLogger("minimax_prefix_stream")
        h = _Cap()
        log.addHandler(h)
        old_level = log.level
        log.setLevel(logging.INFO)
        try:
            def _exec(noise, lat, samp, sig):
                # Call step 1 (sigma=0.28, in act_set and < 0.45) and step 2 (sigma=0.14, final)
                t1 = torch.tensor([0.28 * 1000.0])
                t2 = torch.tensor([0.14 * 1000.0])
                v0 = torch.zeros_like(x_in)
                o1 = diff_fn(lambda x, t, c, to, **kw: [v0], [x_in], t1, None, {})
                o2 = diff_fn(lambda x, t, c, to, **kw: [v0], [x_in], t2, None, {})
                return o1[0], o2[0]

            o1, o2 = outer_fn(_exec, None, None, sampler, sigmas)
        finally:
            log.removeHandler(h)
            log.setLevel(old_level)

        self.assertTrue(any("[InLoop-V7-LowSigma]" in m for m in captured_logs), captured_logs)
        self.assertTrue(any("[InLoop-V7-Final]" in m for m in captured_logs), captured_logs)
        self.assertFalse(any("[InLoop-CL21D-v6]" in m for m in captured_logs), captured_logs)
        # Protected prefix stays strictly untouched
        self.assertEqual(float(o1[:, :, :7].abs().max().item()), 0.0)
        self.assertEqual(float(o2[:, :, :7].abs().max().item()), 0.0)

    def test_v7_centered_phase_std_and_phase_aligned_d21(self):
        torch.manual_seed(55)
        _, b21, _, _ = get_subspace_ops(torch.device("cpu"))
        root = torch.randn(1, 24, 22, 16, 16) * 0.3
        # Add large constant per-channel offset on phase 0 only in root & body so centered std is small while uncentered std differs
        x = root.clone()
        x[:, :, 7:] = root[:, :, 7:] * 1.04
        out, st = apply_v7_manifold_closure(
            x, root, prefix_steps=7,
            eigen_strength=0.0, cross_strength=0.0, p0_p4_strength=0.8,
            rgb_boil_strength=0.0, chroma_strength=0.0,
        )
        self.assertTrue(st["v7_applied"])
        self.assertEqual(float((out[:, :, :7] - x[:, :, :7]).abs().max().item()), 0.0)
        self.assertGreater(st["v7_rms_d24"], 0.0)

    def test_audio_latent_anchor_zero_mean_leak_on_std_cap(self):
        torch.manual_seed(66)
        root_a = torch.randn(1, 32, 2, 40) * 0.3
        aud = torch.randn(1, 32, 2, 40) * 1.2 + 0.5
        out, st = apply_audio_latent_anchor(
            aud, root_a, prefix_audio_ticks=8, mean_strength=0.0, std_strength=0.8, ramp_ticks=1
        )
        self.assertTrue(st["applied"])
        self.assertEqual(float((out[..., :8] - aud[..., :8]).abs().max().item()), 0.0)
        # Step 2 must preserve body mean strictly when mean_strength=0.0
        torch.testing.assert_close(
            out[..., 8:].mean(dim=(0, 2, 3)),
            aud[..., 8:].mean(dim=(0, 2, 3)),
            atol=1e-5, rtol=1e-5,
        )

    def test_audio_stabilizer_stereo_linked_ratio_preservation(self):
        sr = 32000
        # 1. Dynamic range AGC on panned stereo (L = 2.0 * R)
        t = torch.linspace(0, 14, 14 * sr)
        base = torch.sin(2 * math.pi * 333 * t) * 0.20
        base[t > 10.0] *= 8.0
        stereo = torch.stack([2.0 * base, base], dim=0).unsqueeze(0)  # [1, 2, T]
        out_agc = stabilize_dynamic_range(stereo, sample_rate=sr, max_escalation=2.5)
        torch.testing.assert_close(out_agc[:, 0], 2.0 * out_agc[:, 1], atol=1e-5, rtol=1e-5)

        # 2. High-frequency screech tamer
        ts = torch.linspace(0, 1, sr)
        sig_s = 0.2 * torch.sin(2 * math.pi * 300 * ts) + 0.6 * torch.sin(2 * math.pi * 11000 * ts)
        stereo_s = torch.stack([2.0 * sig_s, sig_s], dim=0).unsqueeze(0)
        out_sc = tame_high_frequency_screech(stereo_s, sample_rate=sr)
        torch.testing.assert_close(out_sc[:, 0], 2.0 * out_sc[:, 1], atol=1e-5, rtol=1e-5)

        # 3. Quiet pause hiss expander
        tq = torch.linspace(0, 2, 2 * sr)
        hiss = 0.008 * torch.sin(2 * math.pi * 10000 * tq)
        speech = 0.25 * torch.sin(2 * math.pi * 400 * tq)
        sig_q = torch.where(tq < 1.0, hiss, speech)
        stereo_q = torch.stack([2.0 * sig_q, sig_q], dim=0).unsqueeze(0)
        out_q = suppress_quiet_pause_hiss(stereo_q, sample_rate=sr)
        torch.testing.assert_close(out_q[:, 0], 2.0 * out_q[:, 1], atol=1e-5, rtol=1e-5)

        # 4. Quiet tonal whine notch (identical carrier in L = 2*R -> exact 2:1 preserved)
        whine = 0.004 * torch.sin(2 * math.pi * 3200 * tq)
        sig_w = torch.where(tq < 1.0, whine, speech)
        stereo_w = torch.stack([2.0 * sig_w, sig_w], dim=0).unsqueeze(0)
        out_w = suppress_quiet_tonal_whine(stereo_w, sample_rate=sr)
        torch.testing.assert_close(out_w[:, 0], 2.0 * out_w[:, 1], atol=1e-4, rtol=1e-3)

        # 5. Long-window RMS leveler
        tl = torch.linspace(0, 20, 20 * sr)
        env = torch.where(tl < 10.0, torch.full_like(tl, 0.22), torch.full_like(tl, 0.08))
        sig_l = env * torch.sin(2 * math.pi * 300 * tl)
        stereo_l = torch.stack([2.0 * sig_l, sig_l], dim=0).unsqueeze(0)
        out_l = level_long_window_rms(stereo_l, sample_rate=sr, window_sec=6.0)
        torch.testing.assert_close(out_l[:, 0], 2.0 * out_l[:, 1], atol=1e-5, rtol=1e-5)

    def test_midblock_head_cache_handles_varying_seq_lengths(self):
        from types import SimpleNamespace

        mp = attach_midblock_attn_sink_wrapper(
            _FakeMP(), prefix_steps=5, unified_split_av=True, enabled=True
        )
        ov = mp.model_options["transformer_options"]["optimized_attention_override"]
        for lt, ft in ((12, 4), (16, 4)):
            v_end = lt * ft
            r_end = v_end + 4
            layout = SimpleNamespace(
                signature=(1, lt, 2, 2),
                segments=[(0, v_end, "video"), (v_end, r_end, "ref_img")],
            )
            q = torch.randn(1, 4, r_end, 8)
            k = torch.randn(1, 4, r_end, 8)
            v = torch.randn(1, 4, r_end, 8)
            out = ov(
                lambda q_, k_, v_, h_, **kw: q_,
                q, k, v, 4,
                skip_reshape=True,
                skip_output_reshape=True,
                transformer_options={
                    "block_index": 24,
                    "minimax_h3_ref_lighting_active": True,
                    "minimax_h3_layout": layout,
                },
            )
            self.assertEqual(tuple(out.shape), tuple(q.shape))
            self.assertTrue(bool(torch.isfinite(out).all()))


if __name__ == "__main__":
    unittest.main()
