import unittest
from unittest import mock

import torch

import nodes
from engine.h3_grid import KVCacheConfig
from pipeline.anchor_sink import (
    ONE_TAKE_MODE,
    TALKING_HEAD_MODE,
    _H3_LATENT_RGB_FACTORS,
    _H3_RGB_RIDGE_PINV,
)
from pipeline.root_photo_anchor import (
    DEFAULT_PASS2_PHOTO_STRENGTH,
    DEFAULT_ROOT_PHOTO_STRENGTH,
    PASS2_PHOTO_ANCHOR_WRAPPER_KEY,
    ROOT_PHOTO_ANCHOR_WRAPPER_KEY,
    apply_pass2_exposure_preserve,
    apply_pure_3d_rgb_photo_anchor,
    attach_pass2_exposure_preserve_wrapper,
    attach_root_photo_anchor_wrapper,
)


class _FakeModelPatcher:
    def __init__(self, wrappers=None):
        self.wrappers = dict(wrappers or {})

    def clone(self):
        return _FakeModelPatcher({k: dict(v) for k, v in self.wrappers.items()})

    def remove_wrappers_with_key(self, kind, key):
        if kind in self.wrappers:
            self.wrappers[kind].pop(key, None)

    def add_wrapper_with_key(self, kind, key, fn):
        self.wrappers.setdefault(kind, {})[key] = fn


def _outer_key(model):
    for k in model.wrappers:
        if ROOT_PHOTO_ANCHOR_WRAPPER_KEY in model.wrappers[k]:
            return k
    return None


class TestRootPhotoAnchor(unittest.TestCase):
    def _make_root(self, t=25, h=8, w=8):
        g = torch.Generator().manual_seed(42)
        return torch.randn(1, 24, t, h, w, generator=g, dtype=torch.float32) * 0.25

    def test_21d_nullspace_invariance_and_bit_exact_prefix(self):
        root = self._make_root(t=25)
        v = root.clone()
        # Darken body uniformly along RGB subspace (ch02, ch09)
        v[:, 2:3, 7:] -= 0.22
        v[:, 9:10, 7:] -= 0.14
        out, stats = apply_pure_3d_rgb_photo_anchor(v, root, prefix_steps=7, strength=0.75, ramp_steps=10)
        self.assertTrue(stats["applied"])
        self.assertGreater(stats["mean_drgb"], 0.01)

        # Prefix must stay 100% bit-exact
        self.assertTrue(torch.equal(out[:, :, :7], v[:, :, :7]))

        # Delta must lie strictly in the 3D RGB subspace spanned by _H3_RGB_RIDGE_PINV rows
        delta = (out - v)[:, :, 7:]  # [1, 24, Tb, H, W]
        f_mat = _H3_LATENT_RGB_FACTORS.double()  # [24, 3]
        p_mat = _H3_RGB_RIDGE_PINV.double()  # [3, 24]
        # Orthogonal projector onto rowspace(p_mat): Q = P^T (P P^T)^-1 P
        q_rgb = p_mat.T @ torch.linalg.inv(p_mat @ p_mat.T) @ p_mat
        d_flat = delta.double().permute(0, 2, 3, 4, 1).reshape(-1, 24)
        proj = d_flat @ q_rgb.T
        orth_err = (d_flat - proj).abs().max().item()
        self.assertLess(orth_err, 1e-5, f"21D orthogonal leakage: {orth_err}")
        # Confirm we actually moved luminance upward
        r_rgb = torch.einsum("bdthw,dc->bcthw", root[:, :, :20], f_mat.float())
        v_rgb = torch.einsum("bdthw,dc->bcthw", v[:, :, 7:], f_mat.float())
        o_rgb = torch.einsum("bdthw,dc->bcthw", out[:, :, 7:], f_mat.float())
        self.assertLess(abs(o_rgb.mean().item() - r_rgb.mean().item()), abs(v_rgb.mean().item() - r_rgb.mean().item()))

    def test_cosine_ramp_starts_smooth_from_seam(self):
        root = self._make_root(t=25)
        v = root.clone()
        v[:, 2:3, 7:] -= 0.25
        v[:, 9:10, 7:] -= 0.15
        out, stats = apply_pure_3d_rgb_photo_anchor(v, root, prefix_steps=7, strength=0.75, ramp_steps=10)
        self.assertTrue(stats["applied"])
        step_norms = (out - v)[0, :, 7:].abs().mean(dim=(0, 2, 3))
        # First body step after seam is gently ramped; later plateau steps carry full correction
        self.assertLess(step_norms[0].item(), step_norms[9].item() * 0.15)
        self.assertGreater(step_norms[9].item(), 0.0)

    def test_same_sign_highlight_guard_blocks_wide_pullback_washout(self):
        root = self._make_root(t=25)
        # Construct wide-shot pullback: median drops (darker shadows/foliage) while highlights rise (bright sky)
        f_mat = _H3_LATENT_RGB_FACTORS
        p_mat = _H3_RGB_RIDGE_PINV
        r_rgb = torch.einsum("bdthw,dc->bcthw", root, f_mat)
        # Shift lower 60% down and upper 40% up per channel -> q50 drops (d_mid > 0), q90 rises (d_hi < 0)
        flat = r_rgb.permute(1, 0, 2, 3, 4).reshape(3, -1)
        q60 = torch.quantile(flat, 0.60, dim=1).view(1, 3, 1, 1, 1)
        delta_rgb = torch.where(r_rgb < q60, torch.full_like(r_rgb, -0.30), torch.full_like(r_rgb, +0.30))
        v = root + torch.einsum("bcthw,cd->bdthw", delta_rgb, p_mat)
        out, stats = apply_pure_3d_rgb_photo_anchor(v, root, prefix_steps=7, strength=0.75)
        self.assertFalse(stats["applied"])
        self.assertEqual(stats["mean_drgb"], 0.0)
        self.assertTrue(torch.equal(out, v))

    def test_scene_cut_guard_tapers_to_zero_on_large_luma_gap(self):
        root = self._make_root(t=25)
        p_mat = _H3_RGB_RIDGE_PINV
        delta_rgb = torch.full((1, 3, 25, 8, 8), -0.80, dtype=torch.float32)
        v = root + torch.einsum("bcthw,cd->bdthw", delta_rgb, p_mat)
        out, stats = apply_pure_3d_rgb_photo_anchor(v, root, prefix_steps=7, strength=0.75)
        self.assertFalse(stats["applied"])
        self.assertEqual(stats["mean_drgb"], 0.0)
        self.assertTrue(torch.equal(out, v))

    def test_cross_color_and_21d_scene_change_guards_prevent_magenta_cast(self):
        root = self._make_root(t=25)
        p_mat = _H3_RGB_RIDGE_PINV
        # Same average luminance but opposing R/B (+drop) vs G (+rise) -> would otherwise boost R+B and skip G
        delta_rgb = torch.zeros((1, 3, 25, 8, 8), dtype=torch.float32)
        delta_rgb[:, 0] = -0.10
        delta_rgb[:, 1] = +0.20
        delta_rgb[:, 2] = -0.10
        v_chroma = root + torch.einsum("bcthw,cd->bdthw", delta_rgb, p_mat)
        out_c, stats_c = apply_pure_3d_rgb_photo_anchor(v_chroma, root, prefix_steps=7, strength=1.0)
        self.assertFalse(stats_c["applied"])
        self.assertTrue(torch.equal(out_c, v_chroma))

        # Large 21D orthogonal scene shift with near-zero RGB luma gap -> must cleanly bypass
        f_mat = _H3_LATENT_RGB_FACTORS.float()
        u_rgb, _ = torch.linalg.qr(f_mat)
        p21 = torch.eye(24) - u_rgb @ u_rgb.T
        v_21 = root.clone()
        d21 = torch.zeros(24)
        d21[16] = 1.0
        d21 = d21 @ p21
        v_21[:, :, 7:] += d21.view(1, 24, 1, 1, 1) * 2.5
        out_21, stats_21 = apply_pure_3d_rgb_photo_anchor(v_21, root, prefix_steps=7, strength=1.0)
        self.assertFalse(stats_21["applied"])
        self.assertTrue(torch.equal(out_21, v_21))

    def test_wrapper_lifecycle_and_applier_gating(self):
        root = self._make_root(t=47)
        dark_target = root.clone()
        dark_target[:, 2:3, 12:] -= 0.25

        # Direct wrapper attach/clear
        base_m = _FakeModelPatcher()
        m_on = attach_root_photo_anchor_wrapper(base_m, root, prefix_steps=12, strength=DEFAULT_ROOT_PHOTO_STRENGTH)
        okey = _outer_key(m_on)
        self.assertIsNotNone(okey)
        res = m_on.wrappers[okey][ROOT_PHOTO_ANCHOR_WRAPPER_KEY](lambda: dark_target)
        self.assertTrue(torch.equal(res[:, :, :12], dark_target[:, :, :12]))
        self.assertFalse(torch.equal(res[:, :, 12:], dark_target[:, :, 12:]))

        m_off = attach_root_photo_anchor_wrapper(m_on, None, 0, 0.0)
        self.assertIsNone(_outer_key(m_off))
        self.assertIsNotNone(_outer_key(m_on))  # clone safety

        # Applier gating across modes
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        src = nodes.pack_av_latent(root, torch.zeros(1, 32, 2, 263))
        tgt = nodes.pack_av_latent(torch.zeros_like(root), torch.zeros(1, 32, 2, 263))
        cond = [[torch.zeros(1), {}]]
        cond_ext_vid = [[torch.zeros(1), {"minimax_refs": [{"kind": "video", "latent_t": 7, "latent": root[:, :, :7]}]}]]

        with mock.patch.object(nodes, "_require_native_masked_av_support"), mock.patch.object(
            nodes, "_talking_head_root", return_value=root
        ), mock.patch.object(nodes, "RefreshV2") as mock_rv2:
            mock_rv2.return_value.patch.side_effect = lambda m, *a, **kw: (m,)

            # Talking Head, spectral_clamp=0 -> attached
            m_th, _, _, _ = applier.apply_cache(
                _FakeModelPatcher(), cond, KVCacheConfig(anchor_sink_mode=TALKING_HEAD_MODE, rolling_frames=39), src, tgt
            )
            self.assertIsNotNone(_outer_key(m_th))

            # One-Take, spectral_clamp=0 -> attached
            m_ot, _, _, _ = applier.apply_cache(
                _FakeModelPatcher(), cond, KVCacheConfig(anchor_sink_mode=ONE_TAKE_MODE, rolling_frames=39), src, tgt
            )
            self.assertIsNotNone(_outer_key(m_ot))

            # Off mode with scene_root -> zero-cost photometric anchor stays attached
            m_off_ap, _, _, _ = applier.apply_cache(
                _FakeModelPatcher(), cond, KVCacheConfig(anchor_sink_mode="Off (Default)", rolling_frames=39), src, tgt
            )
            self.assertIsNotNone(_outer_key(m_off_ap))

            # Missing scene_root -> NOT attached, stale wrapper cleared
            with mock.patch.object(nodes, "_talking_head_root", return_value=None):
                m_noroot, _, _, _ = applier.apply_cache(
                    m_th, cond, KVCacheConfig(anchor_sink_mode="Off (Default)", rolling_frames=39), src, tgt
                )
            self.assertIsNone(_outer_key(m_noroot))

            # spectral_clamp > 0 -> NOT attached, stale wrapper cleared
            m_sc, _, _, _ = applier.apply_cache(
                m_th,
                cond,
                KVCacheConfig(anchor_sink_mode=TALKING_HEAD_MODE, rolling_frames=39, spectral_clamp_strength=0.3),
                src,
                tgt,
            )
            self.assertIsNone(_outer_key(m_sc))

            # External ref_video / RefMods -> pure 3D-RGB photometric anchor stays attached (with scene-cut guards)
            # so continuations do not progressively darken while CL21D / Ref2V / Refresh remain disabled.
            m_ev, _, _, _ = applier.apply_cache(
                m_th, cond_ext_vid, KVCacheConfig(anchor_sink_mode=TALKING_HEAD_MODE, rolling_frames=39), src, tgt
            )
            self.assertIsNotNone(_outer_key(m_ev))

            # Initial clip -> NOT attached, stale wrapper cleared
            m_init, _, _, _ = applier.apply_cache(
                m_th, cond, KVCacheConfig(anchor_sink_mode=TALKING_HEAD_MODE, rolling_frames=39), None, tgt
            )
            self.assertIsNone(_outer_key(m_init))

    def test_pass2_exposure_preserve_cross_res_and_wrapper(self):
        from pipeline.subspace_ops import get_subspace_ops

        # Cross-resolution Pass-1 clean reference vs darkened / contrast-crushed Pass-2 HD output
        g = torch.Generator().manual_seed(7)
        ref_lo = torch.randn(1, 24, 22, 8, 12, generator=g, dtype=torch.float32) * 0.25
        p21, _, f_mat, p_mat = get_subspace_ops(torch.device("cpu"))

        # Build darkened + shadow-crushed HD tensor (resembles Shot 72 Pass 2: d_lo=+0.15, d_mid=+0.15, d_hi=+0.02)
        ref_hi = torch.nn.functional.interpolate(
            ref_lo.permute(0, 2, 1, 3, 4).reshape(22, 24, 8, 12),
            size=(16, 24),
            mode="bilinear",
            align_corners=False,
        ).reshape(1, 22, 24, 16, 24).permute(0, 2, 1, 3, 4).contiguous()
        ref_rgb = torch.einsum("bdthw,dc->bcthw", ref_hi, f_mat)
        med = ref_rgb.median()
        dark_rgb = torch.where(ref_rgb <= med, ref_rgb - 0.15, ref_rgb - 0.08)
        dark_hi = ref_hi + torch.einsum("bcthw,cd->bdthw", dark_rgb - ref_rgb, p_mat)

        # Initial Pass 2 (prefix_steps=0): uniform weight restores frame 0 too, 21D untouched
        out_init, st_init = apply_pass2_exposure_preserve(dark_hi, ref_lo, prefix_steps=0, strength=0.85)
        self.assertTrue(st_init["applied"])
        self.assertGreater(st_init["mean_drgb"], 0.06)
        diff_24 = out_init - dark_hi
        diff_21 = torch.einsum("cd,bdthw->bcthw", p21, diff_24)
        self.assertLess(float(diff_21.abs().max().item()), 1e-5)
        out_f0_rgb = torch.einsum("bdthw,dc->bcthw", out_init[:, :, :1], f_mat)
        dark_f0_rgb = torch.einsum("bdthw,dc->bcthw", dark_hi[:, :, :1], f_mat)
        self.assertGreater(float((out_f0_rgb - dark_f0_rgb).mean().item()), 0.06)
        # Highlights are not excessively boosted past reference q90
        ref_q90 = torch.quantile(ref_rgb.reshape(3, -1), 0.90, dim=1)
        out_q90 = torch.quantile(torch.einsum("bdthw,dc->bcthw", out_init, f_mat).reshape(3, -1), 0.90, dim=1)
        self.assertLess(float((out_q90 - ref_q90).abs().max().item()), 0.06)

        # Continuation Pass 2 (prefix_steps=7): prefix stays bit-exact
        out_cont, st_cont = apply_pass2_exposure_preserve(dark_hi, ref_lo, prefix_steps=7, strength=0.85, ramp_steps=4)
        self.assertTrue(st_cont["applied"])
        self.assertTrue(torch.equal(out_cont[:, :, :7], dark_hi[:, :, :7]))
        self.assertFalse(torch.equal(out_cont[:, :, 7:], dark_hi[:, :, 7:]))

        # Bridge Pass 2 (prefix_steps=5, end_steps=17): both left and right anchors stay bit-exact
        out_br, st_br = apply_pass2_exposure_preserve(dark_hi, ref_lo, prefix_steps=5, end_steps=17, strength=0.85, ramp_steps=3)
        self.assertTrue(st_br["applied"])
        self.assertTrue(torch.equal(out_br[:, :, :5], dark_hi[:, :, :5]))
        self.assertTrue(torch.equal(out_br[:, :, 17:], dark_hi[:, :, 17:]))
        self.assertFalse(torch.equal(out_br[:, :, 5:17], dark_hi[:, :, 5:17]))

        # Wrapper skips intermediate sigma_end>0 and applies on final sigma_end==0
        base_m = _FakeModelPatcher()
        m_p2 = attach_pass2_exposure_preserve_wrapper(base_m, ref_lo, prefix_steps=0, strength=DEFAULT_PASS2_PHOTO_STRENGTH)
        okey = next(k for k in m_p2.wrappers if PASS2_PHOTO_ANCHOR_WRAPPER_KEY in m_p2.wrappers[k])
        wrap_fn = m_p2.wrappers[okey][PASS2_PHOTO_ANCHOR_WRAPPER_KEY]
        res_mid = wrap_fn(lambda *a, **kw: dark_hi, None, None, None, torch.tensor([1.0, 0.5]))
        self.assertTrue(torch.equal(res_mid, dark_hi))
        res_fin = wrap_fn(lambda *a, **kw: dark_hi, None, None, None, torch.tensor([0.5, 0.0]))
        self.assertFalse(torch.equal(res_fin, dark_hi))

        m_clr = attach_pass2_exposure_preserve_wrapper(m_p2, None, 0, strength=0.0)
        self.assertFalse(any(PASS2_PHOTO_ANCHOR_WRAPPER_KEY in v for v in m_clr.wrappers.values()))

    def test_seam_adaptive_ramp_fixes_step_drop_while_staying_smooth_on_gradual_drift(self):
        root = self._make_root(t=25)
        # Case 1: Immediate step drop right after seam (like Shot 75 step 12)
        v_step = root.clone()
        v_step[:, 2:3, 7:] -= 0.25
        v_step[:, 9:10, 7:] -= 0.15
        out_step, st_step = apply_pure_3d_rgb_photo_anchor(
            v_step, root, prefix_steps=7, strength=0.85, ramp_steps=4, seam_adaptive=True
        )
        self.assertTrue(st_step["applied"])
        norms_step = (out_step - v_step)[0, :, 7:].abs().mean(dim=(0, 2, 3))
        self.assertGreaterEqual(norms_step[0].item(), norms_step[5].item() * 0.85)

        # Case 2: Gradual drift (t=0 matches root, drift starts at t>=3)
        v_grad = root.clone()
        v_grad[:, 2:3, 10:] -= 0.25
        v_grad[:, 9:10, 10:] -= 0.15
        out_grad, st_grad = apply_pure_3d_rgb_photo_anchor(
            v_grad, root, prefix_steps=7, strength=0.85, ramp_steps=4, seam_adaptive=True
        )
        self.assertTrue(st_grad["applied"])
        norms_grad = (out_grad - v_grad)[0, :, 7:].abs().mean(dim=(0, 2, 3))
        self.assertLessEqual(norms_grad[0].item(), norms_grad[5].item() * 0.25)

    def test_bridge_exposure_preserve_respects_true_5step_phases_no_strobe(self):
        from pipeline.continuation_orchestrator import build_bridge_exposure_ref
        from pipeline.subspace_ops import get_subspace_ops

        g = torch.Generator().manual_seed(19)
        _, _, f_mat, p_mat = get_subspace_ops(torch.device("cpu"))
        v_ref = torch.randn(1, 24, 46, 8, 8, generator=g, dtype=torch.float32) * 0.12
        # Match H3 5-step VAE keyframe offset: phase-0 steps sit ~0.30 lower in RGB than inter-frames.
        p0_shift_rgb = torch.full((1, 3, 1, 1, 1), -0.30, dtype=torch.float32)
        p0_shift_24 = torch.einsum("bcthw,cd->bdthw", p0_shift_rgb, p_mat)
        for t in range(46):
            if t % 5 == 0:
                v_ref[:, :, t : t + 1] += p0_shift_24

        # Darken bridge body (steps 2..35) uniformly by -0.08 in RGB while keeping anchors [:2] and [35:] clean.
        dark_rgb = torch.full((1, 3, 1, 1, 1), -0.08, dtype=torch.float32)
        dark_24 = torch.einsum("bcthw,cd->bdthw", dark_rgb, p_mat)
        v_in = v_ref.clone()
        v_in[:, :, 2:35] += dark_24

        bridge_ref, bridge_phases = build_bridge_exposure_ref(v_in, lead_steps=2, keep_steps=35)
        self.assertIsNotNone(bridge_ref)
        self.assertEqual(int(bridge_ref.shape[2]), 13)
        self.assertEqual(len(bridge_phases), 13)
        self.assertEqual(bridge_phases, (0, 1, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0))

        out, st = apply_pass2_exposure_preserve(
            v_in,
            bridge_ref,
            prefix_steps=2,
            end_steps=35,
            strength=0.85,
            ramp_steps=4,
            ref_phases=bridge_phases,
        )
        self.assertTrue(st["applied"])
        # Both anchors stay bit-exact.
        self.assertTrue(torch.equal(out[:, :, :2], v_in[:, :, :2]))
        self.assertTrue(torch.equal(out[:, :, 35:], v_in[:, :, 35:]))

        out_rgb = torch.einsum("bdthw,dc->bcthw", out, f_mat)
        ref_rgb = torch.einsum("bdthw,dc->bcthw", v_ref, f_mat)
        in_rgb = torch.einsum("bdthw,dc->bcthw", v_in, f_mat)
        for t in (5, 10, 15, 20, 25, 30):
            err_p0 = float((out_rgb[:, :, t] - ref_rgb[:, :, t]).mean().abs().item())
            self.assertLess(err_p0, 0.03, msg=f"phase-0 step {t} drifted/strobed: err={err_p0:.4f}")
        for t in (6, 7, 8, 9, 11, 12, 13, 14, 21, 22, 23, 24):
            in_gap = float((ref_rgb[:, :, t] - in_rgb[:, :, t]).mean().item())
            out_gap = float((ref_rgb[:, :, t] - out_rgb[:, :, t]).mean().abs().item())
            self.assertLess(out_gap, in_gap * 0.45, msg=f"non-p0 step {t} did not lift: in_gap={in_gap:.4f} out_gap={out_gap:.4f}")

        # Anchor slice with ONLY non-p0 phases must refuse partial-phase shift so p0 never strobes dark.
        non_p0_ref = v_ref[:, :, 1:4]
        non_p0_phases = (1, 2, 3)
        out_np0, st_np0 = apply_pass2_exposure_preserve(
            v_in,
            non_p0_ref,
            prefix_steps=2,
            end_steps=35,
            strength=0.85,
            ramp_steps=4,
            ref_phases=non_p0_phases,
        )
        self.assertFalse(st_np0["applied"])
        self.assertTrue(torch.equal(out_np0, v_in))

    def test_phase_asymmetric_guard_never_creates_17f_strobe(self):
        from pipeline.subspace_ops import get_subspace_ops

        root = self._make_root(t=32, h=8, w=8)
        _, _, f_mat, p_mat = get_subspace_ops(torch.device("cpu"))
        r_rgb = torch.einsum("bdthw,dc->bcthw", root, f_mat)
        # Replicate Shot 76 P1: phase-0 steps drop uniformly in both median and highlight (same_pos=True),
        # while non-p0 steps drop in median but rise in green highlight (d_hi[1] < 0 -> same_pos=False).
        v_rgb = r_rgb.clone()
        for t in range(12, 32):
            if t % 5 == 0:
                v_rgb[:, :, t] -= 0.08
            else:
                v_rgb[:, :, t] -= 0.05
                hi_mask = v_rgb[:, 1, t] > torch.quantile(v_rgb[:, 1, t].reshape(-1), 0.75)
                v_rgb[:, 1, t] = torch.where(hi_mask, v_rgb[:, 1, t] + 0.12, v_rgb[:, 1, t])
        v = root + torch.einsum("bcthw,cd->bdthw", v_rgb - r_rgb, p_mat)

        out_no_sf, st_no_sf = apply_pure_3d_rgb_photo_anchor(
            v, root, prefix_steps=12, strength=0.85, ramp_steps=4, seam_adaptive=True, spatial_field_strength=0.0
        )
        self.assertFalse(st_no_sf["applied"])
        self.assertTrue(torch.equal(out_no_sf, v))

        out_sf, _ = apply_pure_3d_rgb_photo_anchor(
            v, root, prefix_steps=12, strength=0.85, ramp_steps=4, seam_adaptive=True
        )
        d_rgb = torch.einsum("bdthw,dc->bcthw", out_sf - v, f_mat)
        p0_idx = [t for t in range(12, 32) if t % 5 == 0]
        np0_idx = [t for t in range(12, 32) if t % 5 != 0]
        p0_mean = float(d_rgb[:, :, p0_idx].mean().item())
        np0_mean = float(d_rgb[:, :, np0_idx].mean().item())
        self.assertLess(abs(p0_mean - np0_mean), 1e-4)

        # Scene-cut guard on apply_pass2_exposure_preserve: luma_gap > 0.60 tapers to applied=False.
        cut_rgb = torch.full((1, 3, 25, 8, 8), -0.75, dtype=torch.float32)
        v_cut = root[:, :, :25] + torch.einsum("bcthw,cd->bdthw", cut_rgb, p_mat)
        out_cut, st_cut = apply_pass2_exposure_preserve(v_cut, root[:, :, :25], prefix_steps=0, strength=0.85)
        self.assertFalse(st_cut["applied"])
        self.assertTrue(torch.equal(out_cut, v_cut))

    def test_d_hi_asymmetry_and_spatial_field_do_not_inject_cyan_cast(self):
        from pipeline.subspace_ops import get_subspace_ops

        root = self._make_root(t=25, h=12, w=8)
        _, _, f_mat, p_mat = get_subspace_ops(torch.device("cpu"))
        r_rgb = torch.einsum("bdthw,dc->bcthw", root, f_mat)

        # Case 1: Mild d_hi R-lag with balanced d_mid (resembles Qingyi Shot3/Shot4 cyan drift)
        v1_rgb = r_rgb.clone()
        q75_r = torch.quantile(r_rgb[:, 0:1].reshape(-1), 0.75)
        v1_rgb[:, :, 7:] -= 0.12  # uniform darkening (d_mid ~ +0.12 balanced)
        v1_rgb[:, 0:1, 7:] = torch.where(r_rgb[:, 0:1, 7:] > q75_r, v1_rgb[:, 0:1, 7:] + 0.05, v1_rgb[:, 0:1, 7:])
        v1 = root + torch.einsum("bcthw,cd->bdthw", v1_rgb - r_rgb, p_mat)

        out1, st1 = apply_pure_3d_rgb_photo_anchor(v1, root, prefix_steps=7, strength=0.75, ramp_steps=4)
        self.assertTrue(st1["applied"])
        d1_vec = torch.tensor(st1["mean_drgb_vec"])
        self.assertGreater(float(d1_vec.mean().item()), 0.02)
        self.assertLessEqual(float((d1_vec - d1_vec.mean()).abs().max().item()), 0.010)
        # Spatial field per-cell chroma spread must remain tightly bounded too
        d1_map = torch.einsum("bdthw,dc->bcthw", out1[:, :, 15:] - v1[:, :, 15:], f_mat).mean(dim=2)
        cell_d = torch.nn.functional.adaptive_avg_pool2d(d1_map, (3, 2))
        cell_chroma = (cell_d - cell_d.mean(dim=1, keepdim=True)).abs().max().item()
        self.assertLessEqual(float(cell_chroma), 0.016)

        # Case 2: Large d_hi chroma divergence (> 0.08) with balanced d_mid must taper to applied=False
        v2_rgb = r_rgb.clone()
        v2_rgb[:, :, 7:] -= 0.18
        v2_rgb[:, 0:1, 7:] = torch.where(r_rgb[:, 0:1, 7:] > q75_r, v2_rgb[:, 0:1, 7:] + 0.16, v2_rgb[:, 0:1, 7:])
        v2 = root + torch.einsum("bcthw,cd->bdthw", v2_rgb - r_rgb, p_mat)

        out2, st2 = apply_pure_3d_rgb_photo_anchor(
            v2, root, prefix_steps=7, strength=0.75, ramp_steps=4, spatial_field_strength=0.0
        )
        self.assertFalse(st2["applied"])
        self.assertTrue(torch.equal(out2, v2))


if __name__ == "__main__":
    unittest.main()
