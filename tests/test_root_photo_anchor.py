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
    DEFAULT_ROOT_PHOTO_STRENGTH,
    ROOT_PHOTO_ANCHOR_WRAPPER_KEY,
    apply_pure_3d_rgb_photo_anchor,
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

            # External ref_video -> NOT attached, stale wrapper cleared
            m_ev, _, _, _ = applier.apply_cache(
                m_th, cond_ext_vid, KVCacheConfig(anchor_sink_mode=TALKING_HEAD_MODE, rolling_frames=39), src, tgt
            )
            self.assertIsNone(_outer_key(m_ev))

            # Initial clip -> NOT attached, stale wrapper cleared
            m_init, _, _, _ = applier.apply_cache(
                m_th, cond, KVCacheConfig(anchor_sink_mode=TALKING_HEAD_MODE, rolling_frames=39), None, tgt
            )
            self.assertIsNone(_outer_key(m_init))


if __name__ == "__main__":
    unittest.main()
