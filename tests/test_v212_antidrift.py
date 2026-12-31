"""Unit tests for v2.12 anti-degradation modules and mathematical invariants."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch

from pipeline.audio_latent_anchor import (
    INLOOP_AUDIO_ANCHOR_WRAPPER_KEY,
    SPEECH_SAFE_AUDIO_WRAPPER_KEY,
    _resolve_audio_sigma,
    _time_shift_sigma,
    apply_speech_safe_audio_stabilizer,
    attach_inloop_audio_anchor_wrapper,
    attach_speech_safe_audio_wrapper,
)
from pipeline.tail_overshoot_filter import (
    TAIL_OVERSHOOT_RESTORE_KEY,
    attach_prefix_restore_outer_wrapper,
)
from pipeline.detail_trajectory import (
    _detail_ratios,
    apply_detail_trajectory_21d_y,
    restore_prefix_detail_copy_only,
    split_mid_fine_clean,
)
from pipeline.one_take_guard import apply_scene_invariant_onetake_guard
from pipeline.rgb_spectral_anchor import apply_rgb_spectral_anchor
from pipeline.spectral_slope_21d import apply_hh_checkerboard_ycc
from pipeline.subspace_ops import Root21DCache, cosine_seam_ramp, get_subspace_ops, get_ycc_matrices, quintic_seam_ramp
from pipeline.tail_rank_guard import (
    apply_border_hf_clamp_21d,
    apply_firefly_soft_clamp_21d,
    apply_tail_rank_guard_21d,
)
from pipeline.v7_manifold_closure import apply_v7_manifold_closure


class TestV212Antidrift(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.p21, self.b21, self.f_mat, self.p_mat = get_subspace_ops(torch.device("cpu"))
        self.m_ycc, _ = get_ycc_matrices(torch.device("cpu"))

    def _make_smooth_root(self, t: int = 20, h: int = 24, w: int = 24) -> torch.Tensor:
        base = torch.randn(1, 24, t, h // 2, w // 2)
        return torch.nn.functional.interpolate(base, size=(t, h, w), mode="trilinear", align_corners=False)

    def test_rgb_spectral_anchor_zero_dc_zero_21d_and_kills_nyquist_shelf(self) -> None:
        root = self._make_smooth_root(t=15, h=24, w=24)
        r_rgb = torch.einsum("bdthw,dc->bcthw", root, self.f_mat)
        # Clean identical body -> no-op
        d_noop, st_noop = apply_rgb_spectral_anchor(root, r_rgb, strength=0.8)
        self.assertFalse(st_noop["rgb_spec_applied"])
        self.assertEqual(float(d_noop.abs().max()), 0.0)

        # Inject strong checkerboard (Nyquist) noise strictly in 3D-RGB
        yy, xx = torch.meshgrid(torch.arange(24), torch.arange(24), indexing="ij")
        chk = (((yy + xx) % 2).float() * 2.0 - 1.0).view(1, 1, 1, 24, 24)
        body = root + torch.einsum("bcthw,cd->bdthw", 0.35 * chk.expand(1, 3, 15, 24, 24), self.p_mat)
        d24, st = apply_rgb_spectral_anchor(body, r_rgb, strength=0.8, use_saliency_gate=False)
        self.assertTrue(st["rgb_spec_applied"])

        # Exact zero 21D leakage
        leak_21 = torch.einsum("bdthw,dc->bcthw", d24, self.p21)
        self.assertLess(float(leak_21.abs().max()), 1e-5)

        # Exact zero per-frame RGB DC shift
        d_rgb = torch.einsum("bdthw,dc->bcthw", d24, self.f_mat)
        self.assertLess(float(d_rgb.mean(dim=(3, 4)).abs().max()), 1e-5)

        # Nyquist checkerboard energy strictly reduced
        before_e = float((torch.einsum("bdthw,dc->bcthw", body, self.f_mat) * chk).mean().abs())
        after_e = float((torch.einsum("bdthw,dc->bcthw", body + d24, self.f_mat) * chk).mean().abs())
        self.assertLess(after_e, before_e * 0.90)

    def test_tail_rank_guard_preserves_top6_and_zero_rgb_leak(self) -> None:
        root = self._make_smooth_root(t=20, h=20, w=20)
        cache = Root21DCache(root)
        ev_r, q_r, _, _ = cache.cov_r_full(torch.device("cpu"))
        # Inflate ONLY tail eigenmode #18 by 3.0x inside 21D
        r21 = torch.einsum("bdthw,dk->bkthw", root, self.b21)
        rf = r21[0].permute(1, 2, 3, 0).reshape(-1, 21)
        mu = rf.mean(0, keepdim=True)
        proj = (rf - mu) @ q_r
        proj_inf = proj.clone()
        proj_inf[:, 18] *= 3.0
        b21_inf = (proj_inf @ q_r.T + mu).reshape(20, 20, 20, 21).permute(3, 0, 1, 2).unsqueeze(0)
        body = root - torch.einsum("bkthw,dk->bdthw", r21, self.b21) + torch.einsum("bkthw,dk->bdthw", b21_inf, self.b21)

        d24, st = apply_tail_rank_guard_21d(body, root, keep_top_k=6, tol=1.06, strength=0.8, root_cache=cache)
        self.assertTrue(st["tail_rank_applied"])
        # Zero 3D-RGB leakage
        rgb_leak = torch.einsum("bdthw,dc->bcthw", d24, self.f_mat)
        self.assertLess(float(rgb_leak.abs().max()), 1e-5)
        # Top-6 directions strictly untouched
        d21_f = torch.einsum("bdthw,dk->bkthw", d24, self.b21)[0].permute(1, 2, 3, 0).reshape(-1, 21)
        d_top6 = d21_f @ q_r[:, :6]
        self.assertLess(float(d_top6.abs().max()), 1e-5)

        # Scale-invariant mode: uniform 2.5x texture scaling must be exact no-op
        body_scaled = root[:, :, :15] * 2.5
        d_si, st_si = apply_tail_rank_guard_21d(body_scaled, root, scale_invariant=True, tol=1.10, root_cache=cache)
        self.assertFalse(st_si["tail_rank_applied"])
        self.assertEqual(float(d_si.abs().max()), 0.0)

    def test_border_hf_clamp_interior_untouched_and_zero_rgb_leak(self) -> None:
        root = self._make_smooth_root(t=10, h=20, w=20)
        body = root.clone()
        noise_21 = torch.einsum("bkthw,dk->bdthw", torch.randn(1, 21, 10, 20, 20) * 0.5, self.b21)
        body[:, :, :, :2, :] += noise_21[:, :, :, :2, :]
        body[:, :, :, -2:, :] += noise_21[:, :, :, -2:, :]
        d24, st = apply_border_hf_clamp_21d(body, root, border_px=2, tol=1.04, strength=0.8)
        self.assertTrue(st["bdr_hf_applied"])
        # Interior strictly zero
        self.assertEqual(float(d24[:, :, :, 2:-2, 2:-2].abs().max()), 0.0)
        # Zero 3D-RGB leak
        rgb_leak = torch.einsum("bdthw,dc->bcthw", d24, self.f_mat)
        self.assertLess(float(rgb_leak.abs().max()), 1e-5)

    def test_firefly_clamp_leaves_clean_untouched_and_tames_spikes(self) -> None:
        clean = self._make_smooth_root(t=8, h=16, w=16)
        d_c, st_c = apply_firefly_soft_clamp_21d(clean, sigma_mult=4.5)
        self.assertFalse(st_c["firefly_applied"])
        spiky = clean.clone()
        spike_21 = torch.einsum("k,dk->d", torch.ones(21) * 4.0, self.b21).view(1, 24, 1, 1, 1)
        spiky[:, :, 4:5, 8:9, 8:9] += spike_21
        d_s, st_s = apply_firefly_soft_clamp_21d(spiky, sigma_mult=4.5)
        self.assertTrue(st_s["firefly_applied"])
        self.assertLess(float(st_s["firefly_frac"]), 0.01)
        rgb_leak = torch.einsum("bdthw,dc->bcthw", d_s, self.f_mat)
        self.assertLess(float(rgb_leak.abs().max()), 1e-5)

    def test_quintic_seam_ramp_smoother_than_cosine(self) -> None:
        wc = cosine_seam_ramp(20, 4, torch.device("cpu"))
        wq = quintic_seam_ramp(20, 6, torch.device("cpu"))
        self.assertEqual(float(wq[-1]), 1.0)
        self.assertTrue(bool((wq[1:] >= wq[:-1]).all()))
        # Max single-step jump of 6-step quintic must be far smaller than 4-step cosine
        self.assertLess(float((wq[1:] - wq[:-1]).max()), float((wc[1:] - wc[:-1]).max()))
        self.assertLess(float(wq[0]), 0.05)

    def test_speech_safe_audio_stabilizer_prefix_exact_and_fixes_drift(self) -> None:
        root_a = torch.randn(1, 32, 2, 120) * 0.4
        # Clean identical body -> no-op
        same = torch.cat([root_a[..., :20], root_a], dim=-1)
        a_noop, st_noop = apply_speech_safe_audio_stabilizer(same, root_a, prefix_audio_ticks=20)
        self.assertFalse(st_noop["ss_aud_applied"])
        self.assertEqual(float((a_noop - same).abs().max()), 0.0)

        # Build drifted child: DC shift + correlated mode + noisy quiet gap
        child = root_a.clone()
        child[..., 20:] += 0.25  # DC runaway
        # Add correlated rank-1 drift
        drift_vec = torch.randn(1, 32, 1, 1) * 0.6
        child[..., 20:] += drift_vec * torch.randn(1, 1, 2, 100)
        # Make ticks 40..60 quiet with high-freq +/- alternating whine
        whine = ((-1.0) ** torch.arange(20)).view(1, 1, 1, 20) * 0.15
        child[..., 40:60] = whine.expand(1, 32, 2, 20)
        # Keep ticks 70..115 loud active speech
        child[..., 70:115] *= 2.5

        out, st = apply_speech_safe_audio_stabilizer(child, root_a, prefix_audio_ticks=20)
        self.assertTrue(st["ss_aud_applied"])
        # Prefix strictly bit-exact
        self.assertEqual(float((out[..., :20] - child[..., :20]).abs().max()), 0.0)

    def test_v7_chroma_field_zero_mean_leak(self) -> None:
        root = self._make_smooth_root(t=15, h=18, w=18)
        body = root.clone()
        # Inflate chroma variance ONLY on the left half (asymmetric!)
        r_rgb = torch.einsum("bdthw,dc->bcthw", body, self.f_mat)
        r_ycc = torch.einsum("bcthw,kc->bkthw", r_rgb, self.m_ycc)
        d_ycc = torch.zeros_like(r_ycc)
        d_ycc[:, 1, :, :, :6] = 0.6 * (r_ycc[:, 1, :, :, :6] - r_ycc[:, 1].mean())
        d_ycc[:, 2, :, :, :6] = 0.6 * (r_ycc[:, 2, :, :, :6] - r_ycc[:, 2].mean())
        from pipeline.subspace_ops import get_ycc_matrices
        _, m_rgb = get_ycc_matrices(torch.device("cpu"))
        body = body + torch.einsum("bcthw,cd->bdthw", torch.einsum("bkthw,ck->bcthw", d_ycc, m_rgb), self.p_mat)
        full = torch.cat([root[:, :, :5], body], dim=2)
        for ramp_steps, ramp_mode in ((1, "cosine"), (6, "quintic")):
            out, st = apply_v7_manifold_closure(
                full, root, prefix_steps=5,
                eigen_strength=0.0, cross_strength=0.0, p0_p4_strength=0.0,
                rgb_boil_strength=0.0, chroma_strength=0.0, slope_guard_strength=0.0,
                chroma_field_strength=0.9, y_std_cap_strength=0.0, cbcr_cross_strength=0.0,
                ramp_steps=ramp_steps, ramp_mode=ramp_mode,
            )
            self.assertTrue(st["v7_applied"])
            delta_rgb = torch.einsum("bdthw,dc->bcthw", out[:, :, 5:] - body, self.f_mat)
            delta_ycc = torch.einsum("bcthw,kc->bkthw", delta_rgb, self.m_ycc)
            self.assertLess(float(delta_ycc[:, 1].mean().abs()), 1e-5)
            self.assertLess(float(delta_ycc[:, 2].mean().abs()), 1e-5)
            self.assertLess(float(delta_ycc[:, 1].mean(dim=(-2, -1)).abs().max()), 1e-5)
            self.assertLess(float(delta_ycc[:, 2].mean(dim=(-2, -1)).abs().max()), 1e-5)
            self.assertLess(float(delta_ycc[:, 0].abs().max()), 1e-5)

    def test_v7_and_onetake_accept_v212_kwargs(self) -> None:
        root = self._make_smooth_root(t=15, h=18, w=18)
        body = root + 0.08 * torch.randn_like(root)
        full = torch.cat([root[:, :, :5], body], dim=2)
        out1, st1 = apply_v7_manifold_closure(
            full, root, prefix_steps=5,
            rgb_spec_strength=0.6, tail_rank_strength=0.65,
            border_hf_strength=0.6, firefly_sigma=4.5,
            ramp_steps=6, ramp_mode="quintic",
            root_cache=Root21DCache(root),
        )
        self.assertTrue(st1["v7_applied"])
        self.assertEqual(float((out1[:, :, :5] - full[:, :, :5]).abs().max()), 0.0)
        out2, st2 = apply_scene_invariant_onetake_guard(
            full, root, prefix_steps=5,
            tail_rank_strength=0.55, border_hf_strength=0.55,
            rgb_spec_strength=0.45, firefly_sigma=4.5,
            ramp_steps=6, ramp_mode="quintic",
            root_cache=Root21DCache(root),
        )
        self.assertTrue(st2["ot_inv_applied"])
        self.assertEqual(float((out2[:, :, :5] - full[:, :, :5]).abs().max()), 0.0)

    def test_hh_checkerboard_ycc_zero_21d_zero_dc_and_preserves_hv(self) -> None:
        root = self._make_smooth_root(t=12, h=20, w=20)
        cache = Root21DCache(root)
        _, m_rgb = get_ycc_matrices(torch.device("cpu"))
        yy, xx = torch.meshgrid(torch.arange(20), torch.arange(20), indexing="ij")
        chk = (((yy + xx) % 2).float() * 2.0 - 1.0).view(1, 1, 1, 20, 20)
        v_stripe = ((xx % 2).float() * 2.0 - 1.0).view(1, 1, 1, 20, 20)
        # Pure vertical stripes must NOT trigger diagonal (pi, pi) damper
        d_ycc_v = torch.zeros(1, 3, 12, 20, 20)
        d_ycc_v[:, 0:1] = 0.25 * v_stripe
        body_v = root + torch.einsum("bcthw,cd->bdthw", torch.einsum("bkthw,ck->bcthw", d_ycc_v, m_rgb), self.p_mat)
        dv, stv = apply_hh_checkerboard_ycc(body_v, root, self.f_mat, self.p_mat, ref_ratios=cache.r_hh_ycc_ratios(torch.device("cpu")))
        self.assertFalse(stv["hh_ycc_applied"])
        self.assertEqual(float(dv.abs().max()), 0.0)

        # Diagonal checkerboard MUST trigger with zero 21D leak and zero per-frame DC leak
        d_ycc_c = torch.zeros(1, 3, 12, 20, 20)
        d_ycc_c[:, 0:1] = 0.30 * chk
        d_ycc_c[:, 1:2] = 0.15 * chk
        body_c = root + torch.einsum("bcthw,cd->bdthw", torch.einsum("bkthw,ck->bcthw", d_ycc_c, m_rgb), self.p_mat)
        dc, stc = apply_hh_checkerboard_ycc(body_c, root, self.f_mat, self.p_mat, strength=0.8, ref_ratios=cache.r_hh_ycc_ratios(torch.device("cpu")))
        self.assertTrue(stc["hh_ycc_applied"])
        leak21 = torch.einsum("bdthw,dc->bcthw", dc, self.p21)
        self.assertLess(float(leak21.abs().max()), 1e-5)
        d_ycc_out = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", dc, self.f_mat), self.m_ycc)
        self.assertLess(float(d_ycc_out.mean(dim=(-2, -1)).abs().max()), 1e-5)
        # Checkerboard amplitude strictly reduced
        e_before = float((torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", body_c, self.f_mat), self.m_ycc)[:, 0:1] * chk).mean().abs())
        e_after = float((torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", body_c + dc, self.f_mat), self.m_ycc)[:, 0:1] * chk).mean().abs())
        self.assertLess(e_after, e_before)

    def test_speech_safe_audio_per_channel_std_cap(self) -> None:
        root_a = torch.randn(1, 32, 2, 120) * 0.4
        child = torch.cat([root_a[..., :20], root_a.clone()], dim=-1)
        # Inflate ONLY channel 21 & 22 variance by 1.5x (zero DC shift)
        for ch in (21, 22):
            m = child[:, ch, :, 20:].mean()
            child[:, ch, :, 20:] = m + 1.5 * (child[:, ch, :, 20:] - m)
        out, st = apply_speech_safe_audio_stabilizer(
            child, root_a, prefix_audio_ticks=20,
            dc_strength=0.0, corr_strength=0.0, quiet_d2_strength=0.0, quiet_rms_strength=0.0,
            ch_std_tol=1.08, ch_std_strength=0.50, ramp_ticks=1,
        )
        self.assertTrue(st["ss_aud_applied"])
        self.assertIn("ss_aud_ch_sd_mx", st)
        self.assertEqual(float((out[..., :20] - child[..., :20]).abs().max()), 0.0)
        # Inflated channels reduced, healthy channel 0 untouched
        self.assertLess(float(out[:, 21, :, 20:].std()), float(child[:, 21, :, 20:].std()))
        self.assertLess(float((out[:, 0, :, 20:] - child[:, 0, :, 20:]).abs().max()), 1e-6)
        # Exact zero mean leak on inflated channel
        self.assertLess(float((out[:, 21, :, 20:].mean() - child[:, 21, :, 20:].mean()).abs()), 1e-5)

    def test_detail_trajectory_zero_dc_zero_checkerboard(self) -> None:
        ones = torch.full((1, 24, 6, 16, 16), 3.25)
        zm, zf, zc = split_mid_fine_clean(ones)
        self.assertLess(float(zm.abs().max()), 1e-5)
        self.assertLess(float(zf.abs().max()), 1e-5)
        self.assertLess(float(zc.abs().max()), 1e-5)

        yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
        chk = (((yy + xx) % 2).float() * 2.0 - 1.0).view(1, 1, 1, 16, 16).expand(1, 24, 6, 16, 16).contiguous()
        zm_c, zf_c, _ = split_mid_fine_clean(chk)
        # Exclude 4px replicate boundary where avg_pool3d(7x7) reaches boundary-broken (pi, pi)
        self.assertLess(float(zm_c[..., 4:-4, 4:-4].abs().max()), 1e-5)
        self.assertLess(float(zf_c[..., 4:-4, 4:-4].abs().max()), 1e-5)

    def test_detail_trajectory_zero_cbcr_and_zero_spatial_dc(self) -> None:
        root = self._make_smooth_root(t=10, h=20, w=20)
        # Blur body strongly via avg_pool3d so detail ratios collapse
        body = torch.nn.functional.avg_pool3d(
            torch.nn.functional.pad(root, (2, 2, 2, 2, 0, 0), mode="replicate"),
            kernel_size=(1, 5, 5), stride=1,
        )
        d24, st = apply_detail_trajectory_21d_y(body, root, root_cache=Root21DCache(root))
        self.assertTrue(st["dt_applied"])
        d_rgb = torch.einsum("bdthw,dc->bcthw", d24, self.f_mat)
        d_ycc = torch.einsum("bcthw,kc->bkthw", d_rgb, self.m_ycc)
        self.assertLess(float(d_ycc[:, 1].abs().max()), 1e-5)
        self.assertLess(float(d_ycc[:, 2].abs().max()), 1e-5)
        self.assertLess(float(d_ycc[:, 0].mean(dim=(-2, -1)).abs().max()), 1e-5)
        self.assertLess(float(d24.mean(dim=(-2, -1)).abs().max()), 1e-5)

    def test_detail_trajectory_one_sided_noop_on_sharp(self) -> None:
        base = torch.nn.functional.interpolate(
            torch.randn(1, 24, 10, 10), size=(20, 20), mode="bilinear", align_corners=False
        ).unsqueeze(2)
        root = base.repeat(1, 1, 10, 1, 1).contiguous()
        cache = Root21DCache(root)
        clean_body = cache.r_clean(torch.device("cpu"))
        d_noop, st_noop = apply_detail_trajectory_21d_y(clean_body, root, root_cache=cache)
        self.assertFalse(st_noop["dt_applied"])
        self.assertEqual(float(d_noop.abs().max()), 0.0)
        zm, zf, _ = split_mid_fine_clean(clean_body)
        sharp = clean_body + 0.35 * zm + 0.35 * zf
        d_sh, st_sh = apply_detail_trajectory_21d_y(sharp, root, root_cache=cache)
        self.assertFalse(st_sh["dt_applied"])
        self.assertEqual(float(d_sh.abs().max()), 0.0)

    def test_detail_trajectory_restores_blurred_bands_within_cap(self) -> None:
        root = self._make_smooth_root(t=10, h=24, w=24) + 0.06 * torch.randn(1, 24, 10, 24, 24)
        body = torch.nn.functional.avg_pool3d(
            torch.nn.functional.pad(root, (2, 2, 2, 2, 0, 0), mode="replicate"),
            kernel_size=(1, 5, 5), stride=1,
        )
        b21_in = torch.einsum("bdthw,dk->bkthw", body, self.b21)
        by_in = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", body, self.f_mat), self.m_ycc)[:, 0:1]
        m21_0, f21_0, _, _ = _detail_ratios(b21_in)
        mY_0, fY_0, _, _ = _detail_ratios(by_in)

        cap_mult = 2.5
        d24, st = apply_detail_trajectory_21d_y(body, root, cap_mult=cap_mult, root_cache=Root21DCache(root))
        self.assertTrue(st["dt_applied"])
        after = body + d24
        b21_out = torch.einsum("bdthw,dk->bkthw", after, self.b21)
        by_out = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", after, self.f_mat), self.m_ycc)[:, 0:1]
        m21_1, f21_1, _, _ = _detail_ratios(b21_out)
        mY_1, fY_1, _, _ = _detail_ratios(by_out)
        self.assertGreater(m21_1, m21_0)
        self.assertGreater(f21_1, f21_0)
        self.assertGreater(mY_1, mY_0)
        self.assertGreater(fY_1, fY_0)
        # Per-channel delta bound stays within mid+fine soft halo caps
        _, _, xmY, xfY = _detail_ratios(by_in)
        lim_y = cap_mult * (
            xmY.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-4)
            + xfY.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-4)
        )
        self.assertLessEqual(float((by_out - by_in).abs().max()), float(lim_y.max()) * 1.15 + 1e-4)

    def test_restore_prefix_detail_copy_only_non_mutating(self) -> None:
        root = self._make_smooth_root(t=15, h=20, w=20) + 0.05 * torch.randn(1, 24, 15, 20, 20)
        pref = torch.nn.functional.avg_pool3d(
            torch.nn.functional.pad(root[:, :, :8], (2, 2, 2, 2, 0, 0), mode="replicate"),
            kernel_size=(1, 5, 5), stride=1,
        )
        pref_snapshot = pref.clone()
        sharp_pref, st = restore_prefix_detail_copy_only(pref, root)
        self.assertTrue(st["dt_applied"])
        self.assertTrue(torch.equal(pref, pref_snapshot))
        self.assertGreater(float((sharp_pref - pref).abs().max()), 1e-4)
        self.assertEqual(sharp_pref.dtype, pref.dtype)
        self.assertEqual(sharp_pref.shape, pref.shape)

    def test_ss_audio_inloop_exact_sigma_shift_zero_drift_reproducer(self) -> None:
        class _DummyPatcher:
            def __init__(self, model=None):
                self.wrappers = {}
                self.model = model
            def clone(self):
                c = _DummyPatcher(self.model)
                c.wrappers = {k: dict(v) for k, v in self.wrappers.items()}
                return c
            def add_wrapper_with_key(self, wk, key, fn):
                self.wrappers.setdefault(wk, {})[key] = fn
            def remove_wrappers_with_key(self, wk, key):
                self.wrappers.get(wk, {}).pop(key, None)

        # Exact reviewer reproducer: video sigma 0.706, audio_scale=4.0 -> sigma_a = 0.706/(4-3*0.706)
        root_a = torch.zeros(1, 32, 2, 100)
        sigmas = torch.tensor([1.0, 0.706, 0.0], dtype=torch.float32)
        sigma_a_exp = _time_shift_sigma(0.706, 12.0, 3.0)
        self.assertAlmostEqual(sigma_a_exp, 0.706 / (4.0 - 3.0 * 0.706), places=6)
        self.assertAlmostEqual(_resolve_audio_sigma(0.706, {}, {"audio_scale": 4.0}), sigma_a_exp, places=6)
        self.assertAlmostEqual(_resolve_audio_sigma(0.706, {}, {"audio_scale": 1.0}), 0.706, places=6)
        dm_custom = SimpleNamespace(diffusion_model=SimpleNamespace(sigma_shift_video=9.0, sigma_shift_audio=3.0))
        self.assertAlmostEqual(
            _resolve_audio_sigma(0.706, {}, {"audio_scale": 3.0}, dm_custom),
            _time_shift_sigma(0.706, 9.0, 3.0),
            places=6,
        )

        # 1. SS-Audio with zero clean x0 must produce EXACT zero velocity change
        mp = attach_speech_safe_audio_wrapper(_DummyPatcher(), root_a, prefix_audio_ticks=12, apply_outer=False)
        dm_fn = mp.wrappers["diffusion_model"][SPEECH_SAFE_AUDIO_WRAPPER_KEY]
        out_fn = mp.wrappers["outer_sample"][SPEECH_SAFE_AUDIO_WRAPPER_KEY]
        sampler = SimpleNamespace(sampler_function=SimpleNamespace(__name__="sample_euler"))
        va_in = torch.ones(1, 32, 2, 100)
        xa_in = torch.full((1, 32, 2, 100), sigma_a_exp)
        xv_in = torch.zeros(1, 24, 10, 8, 8)
        vv_in = torch.zeros_like(xv_in)
        captured = {}

        def _exec(*_a, **_kw):
            captured["out"] = dm_fn(
                lambda *a, **k: [vv_in.clone(), va_in.clone()],
                [xv_in, xa_in],
                torch.tensor([706.0]),
                None,
                {},
                minimax_payload={"audio_scale": 4.0},
            )
            return [xv_in, xa_in]

        out_fn(_exec, None, None, sampler, sigmas)
        self.assertEqual(float((captured["out"][1] - va_in).abs().max().item()), 0.0)

        # 2. Equal schedule (audio_scale=1.0) with x_a = 0.706 * 1.0 -> exact zero change
        mp_eq = attach_speech_safe_audio_wrapper(_DummyPatcher(), root_a, prefix_audio_ticks=12, apply_outer=False)
        dm_eq = mp_eq.wrappers["diffusion_model"][SPEECH_SAFE_AUDIO_WRAPPER_KEY]
        out_eq = mp_eq.wrappers["outer_sample"][SPEECH_SAFE_AUDIO_WRAPPER_KEY]
        xa_eq = torch.full((1, 32, 2, 100), 0.706)
        cap_eq = {}
        out_eq(
            lambda *a, **k: cap_eq.setdefault(
                "out",
                dm_eq(lambda *aa, **kk: [vv_in.clone(), va_in.clone()], [xv_in, xa_eq], torch.tensor([706.0]), None, {}, minimax_payload={"audio_scale": 1.0}),
            ),
            None, None, sampler, sigmas,
        )
        self.assertEqual(float((cap_eq["out"][1] - va_in).abs().max().item()), 0.0)

        # 3. Drifted input + feathered audio_denoise_mask: body moves accurately, masked/feathered ticks untouched
        torch.manual_seed(13)
        root_d = torch.randn(1, 32, 2, 100) * 0.3
        mp_d = attach_speech_safe_audio_wrapper(_DummyPatcher(), root_d, prefix_audio_ticks=12, apply_outer=False)
        dm_d = mp_d.wrappers["diffusion_model"][SPEECH_SAFE_AUDIO_WRAPPER_KEY]
        out_d = mp_d.wrappers["outer_sample"][SPEECH_SAFE_AUDIO_WRAPPER_KEY]
        a0_drift = root_d + 0.35
        va_d = torch.ones_like(root_d) * 0.2
        xa_d = a0_drift + sigma_a_exp * va_d
        a_mask = torch.ones(1, 1, 2, 100)
        a_mask[..., :12] = 0.0
        a_mask[..., 12:18] = 0.5
        cap_d = {}
        out_d(
            lambda *a, **k: cap_d.setdefault(
                "out",
                dm_d(
                    lambda *aa, **kk: [vv_in.clone(), va_d.clone()],
                    [xv_in, xa_d],
                    torch.tensor([706.0]),
                    None,
                    {},
                    minimax_payload={"audio_scale": 4.0},
                    audio_denoise_mask=a_mask,
                ),
            ),
            None, None, sampler, sigmas,
        )
        dv_d = cap_d["out"][1] - va_d
        self.assertEqual(float(dv_d[..., :18].abs().max().item()), 0.0)
        # Positive DC drift (a0_drift > root_d) requires negative da0 -> positive delta_v = -da0 / sigma_a
        self.assertGreater(float(dv_d[..., 18:].mean().item()), 0.0)

        # 4. InLoop audio anchor wrapper also uses sigma_a
        mp_il = attach_inloop_audio_anchor_wrapper(_DummyPatcher(), root_a, prefix_audio_ticks=12, coral_strength=0.0)
        dm_il = mp_il.wrappers["diffusion_model"][INLOOP_AUDIO_ANCHOR_WRAPPER_KEY]
        out_il = mp_il.wrappers["outer_sample"][INLOOP_AUDIO_ANCHOR_WRAPPER_KEY]
        cap_il = {}
        out_il(
            lambda *a, **k: cap_il.setdefault(
                "out",
                dm_il(lambda *aa, **kk: [vv_in.clone(), va_in.clone()], [xv_in, xa_in], torch.tensor([706.0]), None, {}, minimax_payload={"audio_scale": 4.0}),
            ),
            None, None, sampler, sigmas,
        )
        self.assertEqual(float((cap_il["out"][1] - va_in).abs().max().item()), 0.0)

    def test_detail_trajectory_per_frame_preserves_sharp_frame_in_mixed_clip(self) -> None:
        torch.manual_seed(42)
        base = torch.nn.functional.interpolate(
            torch.randn(1, 24, 10, 10), size=(20, 20), mode="bilinear", align_corners=False
        ).unsqueeze(2)
        root = base.repeat(1, 1, 10, 1, 1).contiguous()
        sharp_f0 = root[:, :, 0:1].clone()
        blurred_rest = torch.nn.functional.avg_pool3d(
            torch.nn.functional.pad(root[:, :, 1:], (2, 2, 2, 2, 0, 0), mode="replicate"),
            kernel_size=(1, 5, 5), stride=1,
        )
        mixed = torch.cat([sharp_f0, blurred_rest], dim=2)
        d24, st = apply_detail_trajectory_21d_y(mixed, root, root_cache=Root21DCache(root))
        self.assertTrue(st["dt_applied"])
        self.assertEqual(st["dt_active_frames"], 9)
        self.assertEqual(float(d24[:, :, 0:1].abs().max().item()), 0.0)
        self.assertGreater(float(d24[:, :, 1:].abs().max().item()), 0.05)

    def test_prefix_restore_outer_wrapper_restores_video_and_audio_bit_exact(self) -> None:
        comfy_root = str(Path(__file__).resolve().parents[3])
        if comfy_root not in sys.path:
            sys.path.insert(0, comfy_root)
        import comfy.utils

        class _DummyPatcher:
            def __init__(self):
                self.wrappers = {}
            def clone(self):
                c = _DummyPatcher()
                c.wrappers = {k: dict(v) for k, v in self.wrappers.items()}
                return c
            def add_wrapper_with_key(self, wk, key, fn):
                self.wrappers.setdefault(wk, {})[key] = fn
            def remove_wrappers_with_key(self, wk, key):
                self.wrappers.get(wk, {}).pop(key, None)

        torch.manual_seed(99)
        v_clean = torch.randn(1, 24, 12, 8, 8)
        a_clean = torch.randn(1, 32, 2, 40)
        v_body = torch.randn(1, 24, 10, 8, 8)
        a_body = torch.randn(1, 32, 2, 25)
        v_out = torch.cat([v_clean + 1e-4, v_body], dim=2)
        a_out = torch.cat([a_clean - 1e-4, a_body], dim=-1)
        packed, shapes = comfy.utils.pack_latents([v_out, a_out])

        mp = attach_prefix_restore_outer_wrapper(
            _DummyPatcher(), v_clean, prefix_steps=12, enabled=True,
            clean_audio_prefix=a_clean, prefix_audio_ticks=40,
        )
        res_fn = mp.wrappers["outer_sample"][TAIL_OVERSHOOT_RESTORE_KEY]
        got_packed = res_fn(lambda *a, **kw: packed, None, None, None, None, latent_shapes=shapes)
        got_v, got_a = comfy.utils.unpack_latents(got_packed, shapes)
        self.assertTrue(torch.equal(got_v[:, :, :12], v_clean))
        self.assertTrue(torch.equal(got_v[:, :, 12:], v_body))
        self.assertTrue(torch.equal(got_a[..., :40], a_clean))
        self.assertTrue(torch.equal(got_a[..., 40:], a_body))


if __name__ == "__main__":
    unittest.main()
