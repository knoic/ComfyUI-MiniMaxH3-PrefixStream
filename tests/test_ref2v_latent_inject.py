import unittest
from unittest import mock

import torch

import nodes
from pipeline.anchor_sink import ANCHOR_SINK_MODES
from pipeline.long_video_director import KVCacheConfig
from pipeline.ref2v_latent_inject import (
    ROOT_REF2V_TAG,
    append_root_multikey_ref,
    append_root_video_ref,
    has_external_video_reference,
    is_root_ref2v_enabled,
    select_root_ref_window,
)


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


class TestRef2VLatentInject(unittest.TestCase):
    def test_mode_enablement(self):
        for disabled in ("", None, "Off", "Off (Default)", "none", "0", "disabled"):
            self.assertFalse(is_root_ref2v_enabled(disabled), msg=f"expected False for {disabled!r}")
        for mode in ANCHOR_SINK_MODES:
            expected = mode != "Off (Default)"
            self.assertEqual(is_root_ref2v_enabled(mode), expected, msg=mode)

    def test_select_root_ref_window_budget(self):
        self.assertEqual(select_root_ref_window(47, 42), (30, 12))
        self.assertEqual(select_root_ref_window(47, 47), (35, 7))
        self.assertEqual(select_root_ref_window(37, 42), (20, 12))
        self.assertEqual(select_root_ref_window(37, 47), (25, 7))
        self.assertEqual(select_root_ref_window(7, 47), (0, 7))
        self.assertIsNone(select_root_ref_window(5, 47))

    def test_append_preserves_order_immutability_and_idempotency(self):
        img_ref = {"kind": "image", "latent": torch.randn(1, 24, 1, 4, 4), "latent_h": 4, "latent_w": 4}
        aud_ref = {"kind": "audio", "ref_audio_t": 10, "audio_latent": torch.randn(1, 32, 2, 10)}
        orig_refs = [img_ref, aud_ref]
        cond = [[torch.zeros(1), {"minimax_refs": orig_refs}]]
        root_v = torch.randn(1, 24, 47, 4, 4)
        target_v = torch.randn(1, 24, 42, 4, 4)

        out_cond, info = append_root_video_ref(cond, root_v, target_video=target_v)
        self.assertIsNotNone(info)
        self.assertEqual(info["ref_steps"], 12)
        self.assertEqual(info["start_step"] % 5, 0)
        self.assertEqual(info["end_step"], info["start_step"] + 12)
        # Caller list untouched
        self.assertEqual(len(orig_refs), 2)
        refs = out_cond[0][1]["minimax_refs"]
        self.assertEqual(len(refs), 3)
        self.assertEqual(refs[0]["kind"], "image")
        self.assertEqual(refs[1]["kind"], "audio")
        self.assertEqual(refs[2]["kind"], "video")
        self.assertTrue(refs[2][ROOT_REF2V_TAG])
        s0, e0 = info["start_step"], info["end_step"]
        self.assertTrue(torch.equal(refs[2]["latent"], root_v[:, :, s0:e0]))
        self.assertFalse(has_external_video_reference(out_cond))

        # Re-appending replaces the internal tagged entry without duplicating
        out_cond2, info2 = append_root_video_ref(out_cond, root_v, target_video=torch.randn(1, 24, 47, 4, 4))
        self.assertIsNotNone(info2)
        self.assertEqual(info2["ref_steps"], 7)
        self.assertEqual(info2["start_step"] % 5, 0)
        self.assertEqual(info2["end_step"], info2["start_step"] + 7)
        self.assertEqual(len(out_cond2[0][1]["minimax_refs"]), 3)
        self.assertEqual(out_cond2[0][1]["minimax_refs"][2]["latent_t"], 7)

    def test_append_skips_external_video_and_bad_inputs(self):
        root_v = torch.randn(1, 24, 47, 4, 4)
        for ext_kind in ("video", "video_audio"):
            cond = [[torch.zeros(1), {"minimax_refs": [{"kind": ext_kind, "latent": torch.randn(1, 24, 5, 4, 4)}]}]]
            self.assertTrue(has_external_video_reference(cond))
            out_cond, info = append_root_video_ref(cond, root_v, target_video=root_v)
            self.assertIsNone(info)
            self.assertIs(out_cond, cond)

        cond_ok = [[torch.zeros(1), {}]]
        # Spatial mismatch
        self.assertIsNone(append_root_video_ref(cond_ok, root_v, target_video=torch.randn(1, 24, 42, 6, 4))[1])
        # NaN tensor inside selected window [35:42]
        bad_root = root_v.clone()
        bad_root[0, 0, 35, 0, 0] = float("nan")
        self.assertIsNone(append_root_video_ref(cond_ok, bad_root, target_video=root_v)[1])

    def test_select_root_ref_window_sharpest_interior(self):
        # Smooth root everywhere except sharp high-frequency pattern in [10:22]
        root_v = torch.zeros(1, 24, 47, 12, 12)
        yy, xx = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
        checker = ((yy + xx) % 2).float() * 2.0 - 1.0
        root_v[:, :14, 10:22] = checker[None, None, None]
        self.assertEqual(select_root_ref_window(47, 42, root_video=root_v), (10, 12))
        self.assertEqual(select_root_ref_window(47, 47, root_video=root_v), (10, 7))

    def test_append_root_multikey_ref_structure_immutability_and_skip(self):
        img_ref = {"kind": "image", "latent": torch.randn(1, 24, 1, 10, 10), "latent_h": 10, "latent_w": 10}
        orig_refs = [img_ref]
        cond = [[torch.zeros(1), {"minimax_refs": orig_refs}]]
        root_v = torch.zeros(1, 24, 47, 10, 10)
        yy, xx = torch.meshgrid(torch.arange(10), torch.arange(10), indexing="ij")
        checker = ((yy + xx) % 2).float() * 2.0 - 1.0
        root_v[:, :14, 5:10] = checker[None, None, None]

        out_cond, info = append_root_multikey_ref(cond, root_v, target_video=root_v)
        self.assertEqual(info["video_start"], 5)
        self.assertEqual(info["video_steps"], 5)
        self.assertEqual(info["p0_keys"], [15, 25, 35])
        self.assertEqual(info["total_ref_steps"], 8)
        self.assertEqual(len(orig_refs), 1)
        refs = out_cond[0][1]["minimax_refs"]
        self.assertEqual(len(refs), 5)
        self.assertEqual([r["kind"] for r in refs], ["image", "video", "image", "image", "image"])
        self.assertEqual(refs[1]["latent_t"], 5)
        self.assertTrue(all(r.get(ROOT_REF2V_TAG) for r in refs[1:]))
        self.assertFalse(has_external_video_reference(out_cond))

        # Idempotent re-append does not duplicate tagged entries
        out_cond2, _ = append_root_multikey_ref(out_cond, root_v, target_video=root_v)
        self.assertEqual(len(out_cond2[0][1]["minimax_refs"]), 5)

        # External video ref skips cleanly
        ext_cond = [[torch.zeros(1), {"minimax_refs": [{"kind": "video", "latent": torch.randn(1, 24, 5, 10, 10)}]}]]
        out_ext, info_ext = append_root_multikey_ref(ext_cond, root_v, target_video=root_v)
        self.assertIsNone(info_ext)
        self.assertIs(out_ext, ext_cond)

    def test_applier_all_modes_and_external_ref_skip(self):
        source_v = torch.randn(1, 24, 47, 4, 4)
        source_a = torch.randn(1, 32, 2, 263)
        target_v = torch.randn(1, 24, 47, 4, 4)
        target_a = torch.randn(1, 32, 2, 263)
        source = nodes.pack_av_latent(source_v, source_a)
        target = nodes.pack_av_latent(target_v, target_a)
        root_v = torch.randn(1, 24, 47, 4, 4)
        img_ref = {"kind": "image", "latent": torch.randn(1, 24, 1, 4, 4), "latent_h": 4, "latent_w": 4}
        base_refs = [img_ref]
        cond = [[torch.zeros(1), {"minimax_refs": base_refs}]]

        dummy_refresh = mock.Mock()
        dummy_refresh.return_value.patch.side_effect = lambda m, *args, **kwargs: (m,)
        with mock.patch.object(nodes, "_require_native_masked_av_support"), \
             mock.patch.object(nodes, "_talking_head_root", return_value=root_v), \
             mock.patch.object(nodes, "RefreshV2", dummy_refresh), \
             mock.patch.object(nodes, "attach_anchor_sink_wrapper", side_effect=lambda m, **kw: m), \
             mock.patch.object(nodes, "attach_fixed_shot_keystone_wrapper", side_effect=lambda m, **kw: m), \
             mock.patch.object(nodes, "should_refresh", return_value=False), \
             mock.patch.object(nodes, "history_scores", return_value=(0.05, 0.90, 0.95, 0.95)):
            for mode in ANCHOR_SINK_MODES:
                cfg = KVCacheConfig(rolling_frames=39, anchor_sink_mode=mode)
                _, out_cond, _, _ = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                    _DummyModel(), cond, cfg, source, target
                )
                out_refs = out_cond[0][1]["minimax_refs"]
                if mode == "Off (Default)":
                    self.assertIs(out_refs, base_refs)
                    self.assertEqual(len(out_refs), 1)
                elif mode == "Talking Head (口播模式)":
                    self.assertEqual(len(out_refs), 5, msg=f"mode={mode}")
                    self.assertEqual([r["kind"] for r in out_refs], ["image", "video", "image", "image", "image"])
                    self.assertEqual(out_refs[1]["latent_t"], 5)
                    self.assertTrue(all(r.get(ROOT_REF2V_TAG) for r in out_refs[1:]))
                else:
                    self.assertEqual(len(out_refs), 2, msg=f"mode={mode}")
                    self.assertEqual(out_refs[0]["kind"], "image")
                    self.assertEqual(out_refs[1]["kind"], "video")
                    self.assertTrue(out_refs[1][ROOT_REF2V_TAG])
                    self.assertEqual(out_refs[1]["latent_t"], 7)

            # Moved camera / changed framing skips implicit Ref2V-Latent in One-Take mode
            with mock.patch.object(nodes, "history_scores", return_value=(0.45, 0.95, 0.40, 0.90)):
                cfg = KVCacheConfig(rolling_frames=39, anchor_sink_mode="One-Take (智能刷新)")
                _, out_cond, _, _ = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                    _DummyModel(), cond, cfg, source, target
                )
                self.assertEqual(len(out_cond[0][1]["minimax_refs"]), 1)
                self.assertTrue(all(not r.get(ROOT_REF2V_TAG) for r in out_cond[0][1]["minimax_refs"]))

            # External user ref_video skips implicit tail append cleanly across active modes
            ext_ref = {"kind": "video", "latent": torch.randn(1, 24, 5, 4, 4), "latent_h": 4, "latent_w": 4}
            ext_cond = [[torch.zeros(1), {"minimax_refs": [img_ref, ext_ref]}]]
            cfg = KVCacheConfig(rolling_frames=39, anchor_sink_mode="One-Take (智能刷新)")
            _, out_cond, _, _ = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                _DummyModel(), ext_cond, cfg, source, target
            )
            self.assertEqual(len(out_cond[0][1]["minimax_refs"]), 2)
            self.assertTrue(all(not r.get(ROOT_REF2V_TAG) for r in out_cond[0][1]["minimax_refs"]))

    def test_odd_spatial_dimensions_padded_for_patchify(self):
        cond = [[torch.zeros(1), {"minimax_refs": []}]]
        root_v = torch.randn(1, 24, 37, 48, 85)
        target_v = torch.randn(1, 24, 52, 48, 85)

        out_mk, info_mk = append_root_multikey_ref(cond, root_v, target_video=target_v)
        self.assertIsNotNone(info_mk)
        for rb in out_mk[0][1]["minimax_refs"]:
            z = rb["latent"]
            self.assertEqual(tuple(z.shape[-2:]), (48, 86))
            self.assertEqual((rb["latent_h"], rb["latent_w"]), (48, 86))
            self.assertEqual(z.numel() % 4, 0)
            b, c, t_full, h_full, w_full = z.shape
            z.reshape(b, c, t_full, 1, h_full // 2, 2, w_full // 2, 2)

        out_v, info_v = append_root_video_ref(cond, root_v, target_video=target_v)
        self.assertIsNotNone(info_v)
        rb = out_v[0][1]["minimax_refs"][0]
        self.assertEqual(tuple(rb["latent"].shape[-2:]), (48, 86))
        self.assertEqual((rb["latent_h"], rb["latent_w"]), (48, 86))
        b, c, t_full, h_full, w_full = rb["latent"].shape
        rb["latent"].reshape(b, c, t_full, 1, h_full // 2, 2, w_full // 2, 2)


if __name__ == "__main__":
    unittest.main()
