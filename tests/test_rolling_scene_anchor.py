import unittest
from unittest import mock

import torch

import nodes
from pipeline.anchor_sink import ONE_TAKE_MODE, TALKING_HEAD_MODE
from pipeline.long_video_director import KVCacheConfig
from pipeline.ref2v_latent_inject import ROOT_REF2V_TAG
from pipeline.rolling_scene_anchor import select_rolling_scene_root


class _DummyModel:
    def clone(self):
        return self

    def remove_wrappers_with_key(self, *args, **kwargs):
        pass

    def add_wrapper_with_key(self, *args, **kwargs):
        pass

    def set_model_patch_replace(self, *args, **kwargs):
        pass

    @property
    def model_options(self):
        return self.__dict__.setdefault("_opts", {})


class TestRollingSceneAnchor(unittest.TestCase):
    def _make_clip(self, seed: int, sharp: bool = True, t: int = 27):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(1, 24, t, 12, 12, generator=g, dtype=torch.float32) * (0.5 if sharp else 0.05)
        if sharp:
            yy, xx = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
            pat = ((yy + xx) % 2).float() * 0.4 - 0.2
            x[:, :14] += pat[None, None, None]
        return x

    def test_promotes_settled_clip_only_after_leave_and_settle(self):
        root = self._make_clip(1, sharp=True)
        scene_b1 = -self._make_clip(2, sharp=True)
        scene_b2 = scene_b1.clone()
        scene_b2[:, :, :] += 0.02 * torch.randn_like(scene_b2)
        store = {"s1": root, "s2": scene_b1, "s3": scene_b2}
        chain = [{"clip_id": "s1"}, {"clip_id": "s2"}, {"clip_id": "s3"}]

        active, info = select_rolling_scene_root(chain, store.get)
        self.assertTrue(info["promoted"])
        self.assertEqual(info["active_root_id"], "s3")
        self.assertEqual(info["promotions"], 1)
        self.assertTrue(torch.equal(active, scene_b2))

    def test_does_not_promote_mid_sprint_or_blurry_candidate(self):
        root = self._make_clip(10, sharp=True)
        b_sprint = self._make_clip(20, sharp=True)
        c_sprint = self._make_clip(30, sharp=True)
        store = {"s1": root, "s2": b_sprint, "s3": c_sprint}
        _, info = select_rolling_scene_root([{"clip_id": k} for k in store], store.get)
        self.assertFalse(info["promoted"])
        self.assertEqual(info["active_root_id"], "s1")

        blurry_1 = -self._make_clip(40, sharp=False)
        blurry_2 = blurry_1.clone()
        store_b = {"s1": root, "s2": blurry_1, "s3": blurry_2}
        _, info_b = select_rolling_scene_root([{"clip_id": k} for k in store_b], store_b.get)
        self.assertFalse(info_b["promoted"])
        self.assertEqual(info_b["active_root_id"], "s1")

    def test_applier_one_take_uses_rolled_root_without_ref2v_and_leaves_talking_head_intact(self):
        root_old = self._make_clip(1, sharp=True, t=47)
        rolled_root = -self._make_clip(2, sharp=True, t=47)
        src = nodes.pack_av_latent(rolled_root, torch.zeros(1, 32, 2, 263))
        src["minimax_clip_source"] = {"project": "P", "clip_id": "s3"}
        tgt = nodes.pack_av_latent(torch.zeros_like(rolled_root), torch.zeros(1, 32, 2, 263))
        img_ref = {"kind": "image", "latent": torch.randn(1, 24, 1, 12, 12), "latent_h": 12, "latent_w": 12}
        cond = [[torch.zeros(1), {"minimax_refs": [img_ref]}]]

        dummy_rv2 = mock.Mock()
        dummy_rv2.return_value.patch.side_effect = lambda m, *a, **kw: (m,)
        roll_info = {"promoted": True, "active_root_id": "s3", "initial_root_id": "s1", "promotions": 1}

        with mock.patch.object(nodes, "_require_native_masked_av_support"), \
             mock.patch.object(nodes, "_talking_head_root", return_value=root_old), \
             mock.patch.object(nodes, "resolve_branch_chain", return_value=[{"clip_id": "s1"}, {"clip_id": "s2"}, {"clip_id": "s3"}]), \
             mock.patch.object(nodes, "select_rolling_scene_root", return_value=(rolled_root, roll_info)), \
             mock.patch.object(nodes, "history_scores", return_value=(0.05, 0.90, 0.96, 0.95)), \
             mock.patch.object(nodes, "attach_anchor_sink_wrapper", side_effect=lambda m, **kw: m), \
             mock.patch.object(nodes, "RefreshV2", dummy_rv2), \
             mock.patch.object(nodes, "attach_closed_loop_21d_anchor_wrapper", side_effect=lambda m, *a, **kw: m) as mock_cl, \
             mock.patch.object(nodes, "attach_root_photo_anchor_wrapper", side_effect=lambda m, *a, **kw: m) as mock_rp, \
             mock.patch.object(nodes, "attach_uni21d_spectral_anchor_wrapper", side_effect=lambda m, *a, **kw: m) as mock_u21:
            # One-Take promotes rolled_root, skips Ref2V, attaches RefreshV2 + same_scene_verified=True
            _, out_cond, _, _ = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                _DummyModel(), cond, KVCacheConfig(rolling_frames=39, anchor_sink_mode=ONE_TAKE_MODE), src, tgt
            )
            self.assertEqual(len(out_cond[0][1]["minimax_refs"]), 1)
            self.assertTrue(all(not r.get(ROOT_REF2V_TAG) for r in out_cond[0][1]["minimax_refs"]))
            dummy_rv2.return_value.patch.assert_called_once()
            self.assertTrue(torch.equal(dummy_rv2.return_value.patch.call_args[0][2]["samples"], rolled_root))
            self.assertTrue(mock_cl.call_args.kwargs.get("same_scene_verified"))
            self.assertTrue(mock_rp.call_args.kwargs.get("same_scene_verified"))
            self.assertTrue(mock_u21.call_args.kwargs.get("same_scene_verified"))

            # Talking Head ignores rolling promotion and keeps full Ref2V-MultiKey untouched
            _, out_th, _, _ = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                _DummyModel(), cond, KVCacheConfig(rolling_frames=39, anchor_sink_mode=TALKING_HEAD_MODE), src, tgt
            )
            self.assertEqual(len(out_th[0][1]["minimax_refs"]), 5)


if __name__ == "__main__":
    unittest.main()
