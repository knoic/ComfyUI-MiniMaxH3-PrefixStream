import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import nodes


class RegionEditTests(unittest.TestCase):
    def setUp(self):
        check = patch.object(nodes, "_require_native_masked_av_support")
        check.start()
        self.addCleanup(check.stop)
        self.video = torch.randn(1, 24, 7, 40, 64)
        self.audio = torch.randn(1, 32, 2, 37)
        self.target = nodes.pack_av_latent(self.video, self.audio)
        self.mask = torch.zeros(22, 40, 64)
        self.mask[5, 2, 2] = 1
        self.mask[-1, 7, 12] = 1
        self.cfg = nodes.KVCacheConfig(mask_expand=0, mask_temporal_expand=0, mask_feather=0)

    def run_edit(self, mask=None, target=None, prev=None, cond=None):
        return nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
            object(), cond or [], self.cfg, prev, target or self.target,
            mask=self.mask if mask is None else mask)[3]

    def sampled(self, latent):
        v, a = nodes._unpack_latent(latent)
        return nodes.pack_av_latent(torch.full_like(v, 42), torch.zeros_like(a), latent)

    def test_fixed_box_union_patch_time_and_exact_restore(self):
        edit = self.run_edit()
        self.assertEqual(edit["minimax_edit"].box, (0, 0, 32, 32))
        vm, am = nodes._unpack_latent({"samples": edit["noise_mask"]})
        self.assertEqual(vm.sum().item(), 8)
        self.assertEqual(am.sum().item(), 0)
        restored = nodes._restore_edit(self.sampled(edit))
        self.assertNotIn("noise_mask", restored)
        self.assertNotIn("minimax_edit", restored)
        v, a = nodes._unpack_latent(restored)
        expected = self.video.clone()
        expected[:, :, 2, 2:4, 2:4] = 42
        expected[:, :, 6, 6:8, 12:14] = 42
        self.assertTrue(torch.equal(v, expected))
        self.assertTrue(torch.equal(a, self.audio))
        self.assertFalse(torch.equal(self.video, expected))

    def test_config_clamps_and_defensive_direct_call(self):
        config, = nodes.MiniMaxPrefixCacheConfigNode().create_config(mask_crop="unknown",
            mask_margin="0.3", mask_expand="-10", mask_temporal_expand=999, mask_feather=-3,
            mask_invert="false")
        self.assertEqual((config.mask_crop, config.mask_margin, config.mask_expand,
                          config.mask_temporal_expand, config.mask_feather, config.mask_invert),
                         ("Auto", 1, 0, 24, 0, False))
        self.cfg.mask_crop = "Fixed"
        self.cfg.mask_margin = 0.1
        self.cfg.mask_feather = -2
        self.mask[0, 0, 0] = self.mask[0, -1, -1] = 1
        self.assertEqual(self.run_edit()["minimax_edit"].box, (0, 0, 40, 64))

    def test_controls_require_full_canvas(self):
        self.cfg.mask_crop = "Fixed"
        cond = [[None, {"control": object()}]]
        self.assertEqual(self.run_edit(cond=cond)["minimax_edit"].box, (0, 0, 40, 64))
        block = SimpleNamespace(previous=SimpleNamespace(control_patch=object()))
        model = SimpleNamespace(model_options={"transformer_options": {"patches_replace": {
            "dit": {("double_block", 0): block}}}})
        result = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(model, [], self.cfg,
            target_latent=self.target, mask=self.mask)[3]
        self.assertEqual(result["minimax_edit"].box, (0, 0, 40, 64))

    def test_context_identity_and_baselines(self):
        self.cfg.rolling_frames = 5
        src = {"project": "p", "clip_id": "a"}
        prev = dict(self.target, minimax_clip_source=src)
        target = dict(self.target, minimax_clip_source=dict(src, mask_locks="{}"))
        with self.assertRaisesRegex(ValueError, "same clip"):
            self.run_edit(prev=prev, target=target)
        prev[nodes.SINK_ANCHORS_KEY] = [{"anchor": "previous"}]
        prev[nodes.ROOT_SPECTRAL_BASELINE_KEY] = {"baseline": "previous"}
        edited = self.run_edit(prev=prev)
        for key in (nodes.SINK_ANCHORS_KEY, nodes.ROOT_SPECTRAL_BASELINE_KEY):
            self.assertIs(edited[key], prev[key])

    def test_left_lock_aligns_noncanonical_tail_and_audio(self):
        source = dict(project="P", clip_id="B", parent_clip_id="A", prefix=5,
                      mask_locks=json.dumps(dict(project="P", source="B", left="A")))
        target = dict(self.target, minimax_clip_source=source)
        v = torch.arange(8.).view(1, 1, 8, 1, 1).expand(1, 24, 8, 40, 64)
        a = torch.arange(44.).view(1, 1, 1, 44).expand(1, 32, 2, 44)
        index = {"clips": [{"clip_id":"A"}, {"clip_id":"B", "parent_clip_id":"A"}]}
        with patch("pipeline.region_edit.load_project_index", return_value=index), patch(
                "pipeline.region_edit.load_clip_asset", return_value=(v, a, None, None, {})):
            video, audio = nodes._unpack_latent(self.run_edit(target=target))
            self.assertEqual(video[0, 0, :2, 0, 0].tolist(), [5., 6.])
            self.assertTrue(torch.equal(audio[..., :8], a[..., 29:37]))
            index["clips"][1]["parent_end_steps"] = 8
            with self.assertRaisesRegex(ValueError, "锁前"):
                self.run_edit(target=target)
        source["mask_locks"] = "{"
        with self.assertRaisesRegex(ValueError, "重绘锁定"):
            self.run_edit(target=target)

    def test_protect_overlap_and_keep_full_frame_for_guides(self):
        self.cfg.rolling_frames = 5
        prev = nodes.pack_av_latent(self.video+100, self.audio+100)
        cond = [[None, {"minimax_keyframes": [{"resolved_frame_index": 7}]}]]
        edit = self.run_edit(torch.ones(17, 40, 64), prev=prev, cond=cond)
        self.assertEqual(edit["minimax_prefix_frames"], 5)
        self.assertEqual(edit["minimax_edit"].box, (0, 0, 40, 64))
        v, a = nodes._unpack_latent(nodes._restore_edit(self.sampled(edit)))
        self.assertTrue(torch.equal(v[:, :, :2], self.video[:, :, -2:]+100))
        self.assertTrue((v[:, :, 2:] == 42).all())
        self.assertTrue(torch.equal(a[..., -5:], self.audio[..., -5:]))
        self.assertTrue(torch.equal(a[..., :8], self.audio[..., -8:]+100))

    def test_static_inverted_and_invalid_masks(self):
        self.cfg.mask_invert = True
        static = torch.zeros(40, 64)
        static[5:15, 7:19] = 1
        edit = self.run_edit(static)
        self.assertEqual(edit["minimax_edit"].box, (0, 0, 40, 64))
        with self.assertRaisesRegex(ValueError, "Empty mask before inversion"):
            self.run_edit(torch.zeros(40, 64))
        for bad in (torch.ones(40, 64), torch.zeros(21, 40, 64), torch.zeros(40, 40)):
            with self.assertRaises(ValueError):
                self.run_edit(bad)
        with self.assertRaisesRegex(ValueError, "encoded"):
            self.run_edit(target=nodes.pack_av_latent(self.video*0, self.audio))
        with self.assertRaisesRegex(ValueError, "geometry"):
            nodes._restore_edit(nodes.pack_av_latent(self.video[..., :2], self.audio, edit))

    def test_invert_rejects_prefix_only_and_protects_missing_track_groups(self):
        self.cfg.mask_invert = True
        self.cfg.mask_temporal_expand = 4
        mask = torch.zeros_like(self.mask)
        mask[:5] = 1
        with self.assertRaisesRegex(ValueError, "Empty mask before inversion"):
            self.run_edit(mask, target=dict(self.target, minimax_prefix_frames=5))
        mask[:, :20, :] = 1
        mask[6] = 0  # H3 group [5,9) includes this missing detection.
        with self.assertLogs("minimax_prefix_stream", level="WARNING"):
            edit = self.run_edit(mask)
        self.assertFalse(edit["minimax_edit"].blend[:, :, 2].any())
        restored = nodes._unpack_latent(nodes._restore_edit(self.sampled(edit)))[0]
        self.assertTrue(torch.equal(restored[:, :, 2], self.video[:, :, 2]))
        self.assertTrue((restored[:, :, 3, -1] == 42).all())
        self.assertTrue(torch.equal(restored[:, :, :, 0], self.video[:, :, :, 0]))

    def test_repaint_to_continuation_consumes_request_once(self):
        source = dict(self.target, minimax_mask_requested=True,
                      minimax_clip_source={"clip_id": "original", "project": "test"})
        blank = nodes.pack_av_latent(self.video*0, self.audio*0)
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        with self.assertRaisesRegex(ValueError, "遮罩重绘"):
            applier.apply_cache(object(), [], self.cfg, source, blank)
        sampled = self.sampled(self.run_edit(prev=source, target=blank))
        self.assertTrue(source["minimax_mask_requested"])
        self.assertNotIn("minimax_mask_requested", sampled)
        self.cfg.rolling_frames = 5
        next_latent = applier.apply_cache(object(), [], self.cfg, sampled, blank)[3]
        self.assertNotIn("minimax_edit_provenance", next_latent)
        self.assertNotIn("minimax_mask_requested", next_latent)
        self.assertTrue(torch.equal(nodes._unpack_latent(next_latent)[0][:, :, :2],
                                    nodes._unpack_latent(nodes._restore_edit(sampled))[0][:, :, -2:]))

    def test_sequence_edit_preserves_context_and_body_length(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": root}):
            saver = nodes.MiniMaxClipBinSaverNode()
            def save(latent, **kwargs):
                return saver.save_clip(latent, project_name="Sequence", save_video=False, **kwargs)["result"][0]
            original = save(dict(self.target, minimax_prefix_frames=5, minimax_import_tail_frames=6))
            picker = nodes.MiniMaxClipBinTreePickerNode()
            picked = picker.pick_clip(project_name="Sequence", clip_selection=original)["result"]
            edit = self.run_edit(torch.ones(11, 40, 64), target=picked[0])
            new = save(self.sampled(edit), clip_context=picked[6])
            v, a, _, _, meta = nodes.load_clip_asset("Sequence", new)
            self.assertEqual((meta["frames"], meta["latent_frames"]), (11, 22))
            self.assertEqual((meta["minimax_prefix_frames"], meta["minimax_import_tail_frames"]), (5, 6))
            self.assertTrue(torch.equal(v[:, :, :2], self.video[:, :, :2]))
            self.assertTrue(torch.equal(v[:, :, -2:], self.video[:, :, -2:]))
            self.assertTrue(torch.equal(a, self.audio))
            frames = torch.linspace(0, 1, 22).view(22, 1, 1, 1).expand(-1, 32, 32, 3)
            for decoded in (frames, frames[5:16]):
                saved = save(self.sampled(edit), clip_context=picked[6], images=decoded)
                _, _, last, first, _ = nodes.load_clip_asset("Sequence", saved)
                self.assertAlmostEqual(first.mean().item(), 5 / 21, delta=1/255)
                self.assertAlmostEqual(last.mean().item(), 15 / 21, delta=1/255)

    def test_sampler_to_picker_roundtrip_and_sibling(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": root}):
            saver = nodes.MiniMaxClipBinSaverNode()
            def save(latent, **kwargs):
                return saver.save_clip(latent, project_name="MaskEdit", save_video=False, **kwargs)["result"][0]
            parent = save(self.target)
            original = save(dict(self.target, minimax_prefix_frames=5), parent_clip_id=parent)
            picker = nodes.MiniMaxClipBinTreePickerNode()
            picked = picker.pick_clip(project_name="MaskEdit", clip_selection=original)["result"]
            blank = nodes.pack_av_latent(self.video*0, self.audio*0)
            edit = self.run_edit(self.mask[5:], target=blank, prev=picked[0])
            sampled = self.sampled(edit)
            with patch.object(nodes, "decode_single_clip_with_context",
                              return_value=(None, None, dict(output_frames=17, used_prev_context=False,
                                                            decoded_video_steps=7, lead_crop_frames=5))) as decode:
                nodes.MiniMaxContextAVVAEDecodeNode().decode_with_context(
                    object(), sampled, clip_context=picked[6])
                self.assertIsNone(decode.call_args.kwargs["prev_latent"])
                full = nodes._unpack_latent(decode.call_args.kwargs["curr_latent"])[0]
                self.assertEqual(full.shape, self.video.shape)
            new = save(sampled, clip_context=picked[6])
            v, a, _, _, meta = nodes.load_clip_asset("MaskEdit", new)
            self.assertEqual(meta["parent_clip_id"], parent)
            self.assertEqual(meta["mask_original_clip_id"], original)
            self.assertEqual(meta["minimax_prefix_frames"], 5)
            self.assertTrue(torch.equal(v, full))
            self.assertTrue(torch.equal(a, self.audio))
            # Even a zero-frame trim materializes the crop. Provenance must
            # survive this without retaining the original video tensors.
            passthrough = nodes.MiniMaxTrimPrefixLatentNode().trim(latent=sampled)[2]
            self.assertNotIn("minimax_edit", passthrough)
            self.assertNotIn("noise_mask", passthrough)
            saved = save(passthrough, clip_context=picked[6])
            v, a, _, _, meta = nodes.load_clip_asset("MaskEdit", saved)
            self.assertEqual(meta["parent_clip_id"], parent)
            self.assertEqual(meta["mask_original_clip_id"], original)
            self.assertTrue(torch.equal(v, full))
            for changed in (nodes.pack_av_latent(v[..., :16], a, passthrough),
                            nodes.pack_av_latent(v, a[..., :-1], passthrough)):
                with self.assertRaisesRegex(ValueError, "archive geometry"):
                    save(changed, clip_context=picked[6])

    def test_reject_sampler_dropping_edit_state(self):
        graph = {
            "1": {"class_type": "MiniMaxPrefixCacheApplier", "inputs": {"mask": ["9", 0]}},
            "2": {"class_type": "CustomSampler", "inputs": {"latent_image": ["1", 3]}},
            "3": {"inputs": {"latent": ["2", 0]}},
        }
        with self.assertRaisesRegex(ValueError, "metadata lost"):
            nodes.MiniMaxClipBinSaverNode().save_clip(self.target, graph=graph, node_id="3")
        graph["4"] = {"class_type": "LatentFilter", "inputs": {"samples": ["2", 0]}}
        graph["5"] = {"class_type": "OtherFilter", "inputs": {"latent": ["4", 0]}}
        graph["3"]["inputs"]["latent"] = ["5", 0]
        with self.assertRaisesRegex(ValueError, "metadata lost"):
            nodes.MiniMaxClipBinSaverNode().save_clip(self.target, graph=graph, node_id="3")
        with self.assertRaisesRegex(ValueError, "metadata lost"):
            nodes.MiniMaxClipBinSaverNode().save_clip(self.target,
                clip_context={"prev_latent": {"minimax_mask_requested": True}})
        graph["1"]["inputs"].clear()
        nodes._check_edit_metadata(self.target, "latent", graph, "3")

    def test_preview_source_and_wildcard_routes(self):
        ctx = {"prev_latent": dict(self.target, minimax_mask_requested=True)}
        with self.assertRaisesRegex(ValueError, "curr_latent"):
            nodes._check_edit_metadata(None, "curr_latent")
        nodes._check_edit_metadata(dict(ctx["prev_latent"], minimax_clip_source={"clip_id":"a"}),
                                   "latent", clip_context=ctx)
        with patch.object(nodes, "decode_single_clip_with_context",
                          return_value=(None, None, dict(output_frames=22, used_prev_context=False,
                                                        decoded_video_steps=7, lead_crop_frames=0))) as decode:
            nodes.MiniMaxContextAVVAEDecodeNode().decode_with_context(
                object(), ctx["prev_latent"], clip_context=ctx)
            self.assertIsNone(decode.call_args.kwargs["prev_latent"])
        graph = {"src":{"class_type":"LoadLatent"}, "out":{"inputs":{"latent":["src",0]}}}
        nodes._check_edit_metadata(self.target, "latent", graph, "out", ctx)
        graph["src"] = {"class_type":"AnySwitch", "inputs":{"samples":["sampler",0]}}
        graph["sampler"] = {"class_type":"Sampler", "inputs":{"latent_image":["apply",3]}}
        graph["apply"] = {"class_type":"MiniMaxPrefixCacheApplier", "inputs":{"mask":["m",0]}}
        with patch.dict(nodes.NODE_CLASS_MAPPINGS, {"AnySwitch":SimpleNamespace(RETURN_TYPES=("*",))}):
            with self.assertRaisesRegex(ValueError, "metadata lost"):
                nodes._check_edit_metadata(self.target, "latent", graph, "out")

    def test_neighbor_locks_and_rejoin(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, MINIMAX_CLIP_BIN_DIR=root):
            saver = nodes.MiniMaxClipBinSaverNode()
            picker = nodes.MiniMaxClipBinTreePickerNode()
            def save(latent, **kw):
                return saver.save_clip(latent, project_name="Neighbors", save_video=False, **kw)["result"][0]
            def clip(value, parent=""):
                data = nodes.pack_av_latent(torch.full_like(self.video, value), torch.full_like(self.audio, value))
                data["minimax_prefix_frames"] = 5 if parent else 0
                return save(data, parent_clip_id=parent)
            first = clip(1)
            middle = clip(2, first)
            last = clip(3, middle)

            def edit(source, left="", right=""):
                settings = json.dumps(dict(project="Neighbors", source=source, left=left, right=right))
                result = picker.pick_clip(project_name="Neighbors", clip_selection=source, mask_locks=settings)["result"]
                latent = self.run_edit(torch.ones(40, 64), target=result[0])
                return latent, result[6]

            for left in ("", first):
                for right in ("", last):
                    with self.subTest(left=bool(left), right=bool(right)):
                        latent, context = edit(middle, left, right)
                        v, a = nodes._unpack_latent(latent)
                        vm, am = nodes._unpack_latent({"samples": latent["noise_mask"]})
                        self.assertTrue((v[:, :, :2] == int(bool(left))).all())
                        self.assertTrue((a[..., :8] == int(bool(left))).all())
                        self.assertTrue((vm[:, :, :2] == int(not left)).all())
                        self.assertTrue((am[..., :8] == int(not left)).all())
                        self.assertFalse(am[..., 8:].any())
                        self.assertEqual(v.shape[2], 12 if right else 7)
                        self.assertTrue((vm[:, :, 2:7] == 1).all())
                        if right:
                            self.assertTrue((v[:, :, 7:] == 3).all())
                            self.assertTrue((a[..., 37:] == 3).all())
                            self.assertFalse(vm[:, :, 7:].any())
                        sampled = self.sampled(latent)
                        if right:
                            sampled = nodes.MiniMaxTrimPrefixLatentNode().trim(latent=sampled)[2]
                        saved = save(sampled, clip_context=context)
                        full, audio, _, _, meta = nodes.load_clip_asset("Neighbors", saved)
                        self.assertEqual(meta["frames"], 17)
                        self.assertEqual(meta["parent_clip_id"], first)
                        self.assertEqual(meta["bridge_rejoin_clip_id"], right or None)
                        self.assertTrue(torch.equal(audio, torch.full_like(self.audio, 2)))
                        self.assertEqual(full.shape, self.video.shape)
                        self.assertTrue((full[:, :, :2] == 2).all())
                        self.assertTrue((full[:, :, 2:] == 42).all())
                        if right:
                            route = nodes.load_clip_bin_lineage_latents("Neighbors", last, merge_choices={last: saved})
                            self.assertEqual([c["clip_id"] for c in route], [first, saved, last])
                            merged, _, _ = nodes.stitch_latent_chain(route)
                            self.assertEqual(merged.shape[2], 17)
                            self.assertTrue((merged[:, :, -5:] == 3).all())
            # A root may lock its successor, but never its own first frame.
            latent, context = edit(first, right=middle)
            saved = save(self.sampled(latent), clip_context=context)
            route = nodes.load_clip_bin_lineage_latents("Neighbors", last, merge_choices={middle: saved})
            self.assertEqual([c["clip_id"] for c in route], [saved, middle, last])
            for _ in range(2):
                latent, context = edit(saved, right=middle)
                saved = save(self.sampled(latent), clip_context=context)
                route = nodes.load_clip_bin_lineage_latents("Neighbors", last, merge_choices={middle: saved})
                self.assertEqual([c["clip_id"] for c in route], [saved, middle, last])
            with self.assertRaisesRegex(ValueError, "锁前"):
                edit(first, left=last)
            with self.assertRaisesRegex(ValueError, "锁后"):
                edit(first, right=last)

    def test_default_expansion_and_protected_cells(self):
        self.cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config()
        self.target["minimax_prefix_frames"] = 5
        edit = self.run_edit()
        blend = edit["minimax_edit"].blend
        self.assertFalse(blend[:, :, :2].any())
        self.assertTrue(blend[:, :, 3].any())
        self.assertTrue(((blend > 0) & (blend < 1)).any())
        full, _ = nodes._unpack_latent(nodes._restore_edit(self.sampled(edit)))
        self.assertTrue(torch.equal(full[..., -1], self.video[..., -1]))
        self.assertTrue(torch.equal(full[:, :, :2], self.video[:, :, :2]))
