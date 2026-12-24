import unittest
from unittest import mock

import torch

import nodes
from engine.h3_grid import KVCacheConfig
from pipeline.anchor_sink import (
    ONE_TAKE_MODE,
    TALKING_HEAD_MODE,
    _H3_LATENT_RGB_FACTORS,
)
from pipeline.closed_loop_21d_anchor import (
    CLOSED_LOOP_21D_WRAPPER_KEY,
    _get_21d_operators,
    apply_closed_loop_21d_anchor,
    attach_closed_loop_21d_anchor_wrapper,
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
        if CLOSED_LOOP_21D_WRAPPER_KEY in model.wrappers[k]:
            return k
    return None


class TestClosedLoop21DAnchor(unittest.TestCase):
    def _make_root(self, t=47, h=8, w=8, seed=123):
        g = torch.Generator().manual_seed(seed)
        return torch.randn(1, 24, t, h, w, generator=g, dtype=torch.float32) * 0.25

    def test_rgb_nullspace_invariance_and_bit_exact_prefix(self):
        root = self._make_root(t=47)
        v = root.clone()
        # Inject mild 21D mean drift on ch16/ch22 within guard range
        v[:, 16:17, 12:] += 0.10
        v[:, 22:23, 12:] += 0.08
        out, stats = apply_closed_loop_21d_anchor(v, root, prefix_steps=12)
        self.assertTrue(stats["applied"])
        self.assertTrue(torch.equal(out[:, :, :12], v[:, :, :12]))

        delta = (out - v)[:, :, 12:]
        f_mat = _H3_LATENT_RGB_FACTORS.double()
        rgb_leak = torch.einsum("bdthw,dc->bcthw", delta.double(), f_mat).abs().max().item()
        self.assertLess(rgb_leak, 1e-5, f"3D-RGB leakage detected: {rgb_leak}")

    def test_mean_contraction_and_clamp(self):
        root = self._make_root(t=47)
        v = root.clone()
        v[:, 16:17, 12:] += 0.12
        v[:, 22:23, 12:] -= 0.10
        out, stats = apply_closed_loop_21d_anchor(
            v, root, prefix_steps=12, cov_strength=0.0, spec_strength=0.0, ramp_steps=1
        )
        self.assertTrue(stats["applied"])
        self.assertLess(
            abs((out[:, 16, 12:] - root[:, 16, 12:]).mean().item()),
            abs((v[:, 16, 12:] - root[:, 16, 12:]).mean().item()) * 0.25,
        )
        self.assertLess(
            abs((out[:, 22, 12:] - root[:, 22, 12:]).mean().item()),
            abs((v[:, 22, 12:] - root[:, 22, 12:]).mean().item()) * 0.25,
        )

        # Verify per-channel shift is bounded near mean_clamp=0.14 (after final p21 projection)
        v_big = root.clone()
        v_big[:, 16:17, 12:] += 0.30
        out_big, stats_big = apply_closed_loop_21d_anchor(
            v_big, root, prefix_steps=12, mean_clamp=0.14, cov_strength=0.0, spec_strength=0.0, ramp_steps=1
        )
        self.assertTrue(stats_big["applied"])
        max_shift = (v_big[:, :, 12:] - out_big[:, :, 12:]).abs().max().item()
        self.assertLessEqual(max_shift, 0.145)

    def test_one_sided_minor_cov_cap_preserves_top6_and_underinflated(self):
        root = self._make_root(t=47, h=12, w=12, seed=7)
        _, b21, _ = _get_21d_operators()
        r_clean = root[:, :, :42]
        r_21 = torch.einsum("bdthw,dk->bkthw", r_clean, b21)
        r_flat = r_21[0].permute(1, 2, 3, 0).reshape(-1, 21)
        r_flat = r_flat - r_flat.mean(0, keepdim=True)
        cov_r = (r_flat.T @ r_flat) / max(1, r_flat.shape[0] - 1)
        ev_r, evec_r = torch.linalg.eigh(cov_r)
        order = torch.argsort(ev_r, descending=True)
        ev_r = ev_r[order]
        evec_r = evec_r[:, order]

        # Inflate direction 10 (minor) by 1.2x std (~1.44x var), shrink direction 15 by 0.8x std (~0.64x var),
        # and inflate direction 0 (top-6) by 1.2x std to ensure top-6 stays untouched.
        v_body = root[:, :, 12:].clone()
        w_21 = torch.einsum("bdthw,dk->bkthw", v_body, b21)
        w_mu = w_21.mean(dim=(2, 3, 4), keepdim=True)
        w_c = (w_21 - w_mu)[0].permute(1, 2, 3, 0).reshape(-1, 21)
        z = w_c @ evec_r
        z[:, 0] *= 1.20
        z[:, 10] *= 1.20
        z[:, 15] *= 0.80
        dw_21 = (z @ evec_r.T) - w_c
        dw_5d = dw_21.reshape(35, 12, 12, 21).permute(3, 0, 1, 2).unsqueeze(0)
        v = root.clone()
        v[:, :, 12:] = v_body + torch.einsum("bkthw,dk->bdthw", dw_5d, b21)

        out, stats = apply_closed_loop_21d_anchor(
            v, root, prefix_steps=12, mean_strength=0.0, cov_strength=0.80, cov_keep_top_k=6, cov_max_ratio=1.04, spec_strength=0.0, ramp_steps=1
        )
        self.assertTrue(stats["applied"])

        def _dir_var(tensor_5d, d_idx):
            t21 = torch.einsum("bdthw,dk->bkthw", tensor_5d[:, :, 12:], b21)
            tc = (t21 - t21.mean(dim=(2, 3, 4), keepdim=True))[0].permute(1, 2, 3, 0).reshape(-1, 21)
            return float((tc @ evec_r[:, d_idx]).square().mean().item())

        # Minor inflated direction 10 shrinks toward ev_r[10]
        self.assertLess(_dir_var(out, 10), _dir_var(v, 10))
        # Top-6 direction 0 stays virtually untouched
        self.assertAlmostEqual(_dir_var(out, 0), _dir_var(v, 0), delta=_dir_var(v, 0) * 0.01)
        # Under-inflated minor direction 15 stays untouched (one-sided cap)
        self.assertAlmostEqual(_dir_var(out, 15), _dir_var(v, 15), delta=_dir_var(v, 15) * 0.01)

    def test_framing_change_and_luma_guards(self):
        root = self._make_root(t=47)

        # 1. Large 21D mean drift (>= 0.38 rms) -> mean_guard == 0.0
        v_mean_big = root.clone()
        v_mean_big[:, 16:17, 12:] += 2.5
        v_mean_big[:, 22:23, 12:] += 2.5
        _, stats_m = apply_closed_loop_21d_anchor(
            v_mean_big, root, prefix_steps=12, cov_strength=0.0, spec_strength=0.0
        )
        self.assertEqual(stats_m.get("mean_guard", 0.0), 0.0)

        # 2. Huge minor covariance inflation (>= 2.20 ratio) -> cov_guard == 0.0
        v_cov_big = root.clone()
        v_cov_big[:, 14:24, 12:] *= 2.0
        _, stats_c = apply_closed_loop_21d_anchor(
            v_cov_big, root, prefix_steps=12, mean_strength=0.0, spec_strength=0.0
        )
        self.assertEqual(stats_c.get("cov_guard", 0.0), 0.0)

        # 3. Large 3D-RGB luma shift (>= 0.60) -> skipped
        v_luma = root.clone()
        v_luma[:, 2:3, 12:] -= 2.0
        out_l, stats_l = apply_closed_loop_21d_anchor(v_luma, root, prefix_steps=12)
        self.assertFalse(stats_l["applied"])
        self.assertEqual(stats_l.get("reason"), "luma_gap")
        self.assertTrue(torch.equal(out_l, v_luma))

    def test_cosine_ramp_4_steps(self):
        root = self._make_root(t=47)
        v = root.clone()
        v[:, 16:17, 12:] += 0.12
        out_r4, stats = apply_closed_loop_21d_anchor(
            v, root, prefix_steps=12, cov_strength=0.0, spec_strength=0.0, ramp_steps=4
        )
        out_r1, _ = apply_closed_loop_21d_anchor(
            v, root, prefix_steps=12, cov_strength=0.0, spec_strength=0.0, ramp_steps=1
        )
        self.assertTrue(stats["applied"])
        n4 = (out_r4 - v)[0, :, 12:].abs().mean(dim=(0, 2, 3))
        n1 = (out_r1 - v)[0, :, 12:].abs().mean(dim=(0, 2, 3)).clamp_min(1e-8)
        ratios = (n4 / n1).tolist()
        self.assertLess(ratios[0], ratios[1])
        self.assertLess(ratios[1], ratios[2])
        self.assertLess(ratios[2], ratios[3])
        self.assertAlmostEqual(ratios[3], 1.0, places=4)
        self.assertAlmostEqual(ratios[4], 1.0, places=4)

    def test_wrapper_lifecycle_and_applier_gating(self):
        root = self._make_root(t=47)
        target_v = root.clone()
        target_v[:, 16:17, 12:] += 0.12

        m_on = attach_closed_loop_21d_anchor_wrapper(_FakeModelPatcher(), root, prefix_steps=12, enabled=True)
        okey = _outer_key(m_on)
        self.assertIsNotNone(okey)
        res = m_on.wrappers[okey][CLOSED_LOOP_21D_WRAPPER_KEY](lambda: target_v)
        self.assertTrue(torch.equal(res[:, :, :12], target_v[:, :, :12]))
        self.assertFalse(torch.equal(res[:, :, 12:], target_v[:, :, 12:]))

        m_off = attach_closed_loop_21d_anchor_wrapper(m_on, None, 0, enabled=False)
        self.assertIsNone(_outer_key(m_off))
        self.assertIsNotNone(_outer_key(m_on))

        applier = nodes.MiniMaxPrefixCacheApplierNode()
        src = nodes.pack_av_latent(root, torch.zeros(1, 32, 2, 263))
        tgt = nodes.pack_av_latent(torch.zeros_like(root), torch.zeros(1, 32, 2, 263))
        cond = [[torch.zeros(1), {}]]
        cond_ext_vid = [[torch.zeros(1), {"minimax_refs": [{"kind": "video", "latent_t": 7, "latent": root[:, :, :7]}]}]]

        with mock.patch.object(nodes, "_require_native_masked_av_support"), mock.patch.object(
            nodes, "_talking_head_root", return_value=root
        ), mock.patch.object(nodes, "_talking_head_root_audio", return_value=None), mock.patch.object(
            nodes, "RefreshV2"
        ) as mock_rv2:
            mock_rv2.return_value.patch.side_effect = lambda m, *a, **kw: (m,)

            m_th, _, _, _ = applier.apply_cache(
                _FakeModelPatcher(), cond, KVCacheConfig(anchor_sink_mode=TALKING_HEAD_MODE, rolling_frames=39), src, tgt
            )
            self.assertIsNotNone(_outer_key(m_th))

            m_ot, _, _, _ = applier.apply_cache(
                _FakeModelPatcher(), cond, KVCacheConfig(anchor_sink_mode=ONE_TAKE_MODE, rolling_frames=39), src, tgt
            )
            self.assertIsNotNone(_outer_key(m_ot))

            # One-Take with moved scene (framing < 0.65) -> bypassed, stale wrappers cleared
            with mock.patch.object(nodes, "history_scores", return_value=(0.50, 0.95, -0.20, 0.85)):
                m_moved, _, _, _ = applier.apply_cache(
                    m_ot, cond, KVCacheConfig(anchor_sink_mode=ONE_TAKE_MODE, rolling_frames=39), src, tgt
                )
                self.assertIsNone(_outer_key(m_moved))

            # One-Take with minor turn/sway (0.65 <= framing < 0.90) -> keeps zero-cost OUTER_SAMPLE anchors
            with mock.patch.object(nodes, "history_scores", return_value=(0.20, 0.90, 0.72, 0.90)):
                m_turn, _, _, _ = applier.apply_cache(
                    _FakeModelPatcher(), cond, KVCacheConfig(anchor_sink_mode=ONE_TAKE_MODE, rolling_frames=39), src, tgt
                )
                self.assertIsNotNone(_outer_key(m_turn))

            # Off mode with scene_root -> zero-cost OUTER_SAMPLE guard stays attached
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

            m_sc, _, _, _ = applier.apply_cache(
                m_th,
                cond,
                KVCacheConfig(anchor_sink_mode=TALKING_HEAD_MODE, rolling_frames=39, spectral_clamp_strength=0.3),
                src,
                tgt,
            )
            self.assertIsNone(_outer_key(m_sc))

            m_ev, _, _, _ = applier.apply_cache(
                m_th, cond_ext_vid, KVCacheConfig(anchor_sink_mode=TALKING_HEAD_MODE, rolling_frames=39), src, tgt
            )
            self.assertIsNone(_outer_key(m_ev))

            m_init, _, _, _ = applier.apply_cache(
                m_th, cond, KVCacheConfig(anchor_sink_mode=TALKING_HEAD_MODE, rolling_frames=39), None, tgt
            )
            self.assertIsNone(_outer_key(m_init))

    def test_config_node_defaults_to_one_take_v280(self):
        cfg_node = nodes.MiniMaxPrefixCacheConfigNode
        default_mode = cfg_node.INPUT_TYPES()["optional"]["anchor_sink_mode"][1]["default"]
        self.assertEqual(default_mode, ONE_TAKE_MODE)
        self.assertEqual(cfg_node().create_config()[0].anchor_sink_mode, ONE_TAKE_MODE)


if __name__ == "__main__":
    unittest.main()
