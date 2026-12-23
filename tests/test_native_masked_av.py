"""Tests for the Native Masked AV continuation path."""

import os
import sys
import unittest
from unittest import mock

import torch


_repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

from engine.cache_manager import KVCacheConfig
from engine.continuation_state import prepare_identity_references
import nodes
from pipeline.native_masked_av import (
    apply_native_masked_av,
    is_exact_masked_av_context,
    masked_av_tail_slice,
)
from pipeline.long_video_director import LongVideoSession


class NativeMaskedAVTests(unittest.TestCase):
    def test_native_audio_guide_uses_source_context_without_freezing_target_audio(self):
        video = torch.randn(1, 24, 52, 2, 2)
        audio = torch.randn(1, 32, 2, 292)
        target_audio = torch.randn_like(audio)
        source = nodes.pack_av_latent(video, audio)
        target = nodes.pack_av_latent(torch.zeros_like(video), target_audio)
        cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(
            continuation_frames="22", audio_continuation_mode="Native Audio Guide",
            audio_feather_ticks=4)
        embedding = torch.zeros(1)
        cond = [[embedding, {"minimax_keyframes": [
            {"resolved_frame_index": 0, "latent": torch.ones(1, 24, 1, 2, 2)},
            {"resolved_frame_index": 174, "latent": torch.ones(1, 24, 1, 2, 2)}]}]]
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            _, out_cond, session, masked = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                object(), cond, cfg, source, target)
        _, out_audio = nodes._unpack_latent(masked)
        vm, am = nodes._unpack_latent({"samples": masked["noise_mask"]})
        self.assertTrue(torch.equal(out_audio, target_audio))
        self.assertTrue(torch.all(am == 1))
        self.assertTrue(torch.all(vm[:, :, :7] == 0))
        self.assertTrue(torch.all(vm[:, :, 7:] == 1))
        self.assertEqual(session.last_rolling_frames, 22)
        guides = out_cond[0][1]["minimax_keyframes"]
        self.assertEqual(len(guides), 2)
        self.assertEqual(guides[0]["resolved_frame_index"], 174)
        self.assertEqual(guides[1]["resolved_frame_index"], 0)
        torch.testing.assert_close(guides[1]["audio_latent"], audio[..., -37:])
        self.assertNotEqual(guides[1]["audio_latent"].data_ptr(), audio[..., -37:].data_ptr())
        # Reusing returned conditioning must replace the prior head guide.
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            _, repeated, _, _ = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                object(), out_cond, cfg, source, target)
        self.assertEqual(len(repeated[0][1]["minimax_keyframes"]), 2)
        self.assertEqual(len(cond[0][1]["minimax_keyframes"]), 2)
        torch.testing.assert_close(nodes._unpack_latent(source)[1], audio)

    def test_all_native_images_survive_missing_references_without_growth(self):
        refs = [{"kind": "image", "latent": torch.randn(1, 24, 1, 2, 2), "latent_h": 2, "latent_w": 2}
                for _ in range(3)]
        cond = [[torch.zeros(1), {"minimax_refs": refs}]]
        original, state = prepare_identity_references(cond)
        self.assertIs(original, cond)
        for _ in range(5):
            restored, state = prepare_identity_references([[torch.zeros(1), {}]], state)
            self.assertEqual(len(restored[0][1]["minimax_refs"]), 3)
            for expected, ref in zip(refs, restored[0][1]["minimax_refs"]):
                self.assertTrue(torch.equal(expected["latent"], ref["latent"]))
            restored_again, state = prepare_identity_references(restored, state)
            self.assertIs(restored_again, restored)

    def test_keyframes_and_legacy_anchor_do_not_silently_become_refs(self):
        image = torch.randn(1, 24, 1, 2, 2)
        cond = [[torch.zeros(1), {"minimax_keyframes": [{"resolved_frame_index": 0, "latent": image}]}]]
        result, state = prepare_identity_references(cond, {"minimax_identity_anchor": image})
        self.assertIs(result, cond)
        self.assertEqual(state["minimax_identity_refs"], [])
        self.assertNotIn("minimax_refs", result[0][1])

    def test_explicit_legacy_identity_uses_saved_image_not_generated_samples(self):
        original = torch.randn(1, 24, 1, 2, 2)
        target = nodes.pack_av_latent(torch.zeros(1, 24, 37, 2, 2), torch.zeros(1, 32, 2, 207))
        identity = {"samples": torch.ones(1, 24, 37, 2, 2), "minimax_identity_anchor": original}
        _, cond, _, latent = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
            object(), [[torch.zeros(1), {}]], target_latent=target, identity_latent=identity)
        self.assertTrue(torch.equal(cond[0][1]["minimax_refs"][0]["latent"], original))
        self.assertTrue(torch.equal(latent["minimax_identity_refs"][0]["latent"], original))

    def test_soft_video_context_is_opt_in_and_leaves_audio_independent(self):
        v = torch.randn(1, 24, 37, 2, 2)
        a = torch.randn(1, 32, 2, 207)
        hard = apply_native_masked_av(torch.zeros_like(v), torch.zeros_like(a), v, a)
        soft = apply_native_masked_av(torch.zeros_like(v), torch.zeros_like(a), v, a,
                                      video_context_denoise=0.06)
        for x, y in zip(hard[:2], soft[:2]):
            self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.all(hard[2][:, :, :12] == 0))
        self.assertTrue(torch.all(soft[2][:, :, :12] == 0.06))
        self.assertTrue(torch.all(soft[2][:, :, 12:] == 1))
        self.assertTrue(torch.equal(hard[3], soft[3]))

    def test_continuation_model_and_soft_mask_reach_native_node_output(self):
        initial, corrective = object(), object()
        source = nodes.pack_av_latent(torch.randn(1, 24, 37, 2, 2), torch.randn(1, 32, 2, 207))
        target = nodes.pack_av_latent(torch.zeros(1, 24, 37, 2, 2), torch.zeros(1, 32, 2, 207))
        cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(video_context_denoise=0.03)
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        model, _, _, _ = applier.apply_cache(initial, [], target_latent=target, continuation_model=corrective)
        self.assertIs(model, initial)
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            model, _, _, masked = applier.apply_cache(initial, [], cfg, source, target, continuation_model=corrective)
        self.assertIs(model, corrective)
        vm, _ = nodes._unpack_latent({"samples": masked["noise_mask"]})
        self.assertTrue(torch.all(vm[:, :, :12] == 0.03))

    def test_trimmed_context_matches_full_context_without_tail_loss(self):
        v = torch.randn(1, 24, 37, 2, 2)
        a = torch.randn(1, 32, 2, 207)
        source = nodes.pack_av_latent(v, a)
        target = nodes.pack_av_latent(torch.zeros_like(v), torch.zeros_like(a))
        _, _, cropped = nodes.MiniMaxTrimPrefixLatentNode().trim(latent=source, trim_frames=39)
        self.assertEqual(cropped["minimax_video_start_step"], 12)
        self.assertEqual(cropped["minimax_audio_start_tick"], 65)
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            for frames in (22, 39, 56, 73):
                cfg = KVCacheConfig(rolling_frames=frames, audio_feather_ticks=0)
                _, _, _, full = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(object(), [], cfg, source, target)
                _, _, _, cut = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(object(), [], cfg, cropped, target)
                for x, y in zip(nodes._unpack_latent(full), nodes._unpack_latent(cut)):
                    self.assertTrue(torch.equal(x, y), f"Mismatch at {frames} frames")

    def test_original_identity_survives_drifting_generated_context(self):
        original = torch.randn(1, 24, 1, 2, 2)
        cond = [[torch.zeros(1), {"minimax_refs": [{"kind": "image", "latent": original, "latent_h": 2, "latent_w": 2}]}]]
        target = nodes.pack_av_latent(torch.zeros(1, 24, 37, 2, 2), torch.zeros(1, 32, 2, 207))
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        _, _, _, source = applier.apply_cache(object(), cond, target_latent=target)
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            for drift in (0.2, 0.4, 0.6):
                # Supply deliberately changed generated latents; the original anchor must not follow them.
                v, a = nodes._unpack_latent(source)
                source = nodes.pack_av_latent(v + drift, a, source)
                _, result_cond, _, source = applier.apply_cache(object(), [[torch.zeros(1), {}]], context_latent=source, target_latent=target)
                refs = result_cond[0][1]["minimax_refs"]
                self.assertEqual(len(refs), 1)
                self.assertTrue(torch.equal(refs[0]["latent"], original))
                self.assertEqual(refs[0]["latent_h"], 2)
                self.assertTrue(torch.equal(source["minimax_identity_anchor"], original))
                self.assertTrue(torch.equal(original, cond[0][1]["minimax_refs"][0]["latent"]))

    def test_repeated_latent_trims_track_actual_boundaries(self):
        v = torch.randn(1, 24, 37, 2, 2)
        a = torch.randn(1, 32, 2, 207)
        trimmer = nodes.MiniMaxTrimPrefixLatentNode()
        _, _, cropped = trimmer.trim(latent=nodes.pack_av_latent(v, a), trim_frames=39)
        _, _, cropped = trimmer.trim(latent=cropped, trim_frames=22)
        # The second cut starts at phase 2: seven more steps span 25, not 22 frames.
        self.assertEqual(cropped["minimax_video_start_step"], 19)
        self.assertEqual(cropped["minimax_audio_start_tick"], 107)
        cv, ca = nodes._unpack_latent(cropped)
        self.assertTrue(torch.equal(cv, v[:, :, 19:]))
        self.assertTrue(torch.equal(ca, a[..., 107:]))

    def test_explicit_identity_and_native_references(self):
        identity = torch.randn(1, 24, 1, 2, 2)
        source = nodes.pack_av_latent(torch.randn(1, 24, 37, 2, 2), torch.randn(1, 32, 2, 207))
        target = nodes.pack_av_latent(torch.zeros(1, 24, 37, 2, 2), torch.zeros(1, 32, 2, 207))
        ref = {"kind": "image", "latent": identity}
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            _, cond, _, result = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                object(), [[torch.zeros(1), {"minimax_refs": [ref]}]], context_latent=source,
                target_latent=target, identity_latent={"samples": identity})
        self.assertEqual(len(cond[0][1]["minimax_refs"]), 1)
        self.assertTrue(torch.equal(result["minimax_identity_anchor"], identity))

    def test_current_image_reference_replaces_saved_origin(self):
        original = torch.randn(1, 24, 1, 2, 2)
        generated = {"kind": "image", "latent": original + 1}
        cond, state = prepare_identity_references([[torch.zeros(1), {"minimax_refs": [generated]}]],
            {"minimax_identity_refs": [{"kind": "image", "latent": original}]})
        self.assertEqual(len(cond[0][1]["minimax_refs"]), 1)
        self.assertTrue(torch.equal(state["minimax_identity_refs"][0]["latent"], generated["latent"]))

    def test_old_full_clip_does_not_invent_an_image_reference(self):
        v = torch.randn(1, 24, 37, 2, 2)
        a = torch.randn(1, 32, 2, 207)
        source = nodes.pack_av_latent(v, a)
        target = nodes.pack_av_latent(torch.zeros_like(v), torch.zeros_like(a))
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            _, cond, _, masked = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                object(), [[torch.zeros(1), {}]], context_latent=source, target_latent=target)
        self.assertNotIn("minimax_refs", cond[0][1])
        self.assertNotIn("minimax_identity_anchor", masked)

    def test_matches_official_22_frame_cut_concat_masks(self):
        source_v = torch.randn(1, 24, 37, 2, 2)
        source_a = torch.randn(1, 32, 2, 207)
        target_v, target_a = torch.randn_like(source_v), torch.randn_like(source_a)
        v, a, vm, am, plan = apply_native_masked_av(
            target_v, target_a, source_v, source_a, context_frames=22)
        self.assertEqual(plan["actual_context_frames"], 22)
        self.assertTrue(torch.equal(v, torch.cat((source_v[:, :, -7:], target_v[:, :, 7:]), dim=2)))
        self.assertTrue(torch.equal(a, torch.cat((source_a[..., -37:], target_a[..., 37:]), dim=-1)))
        self.assertTrue(torch.all(vm[:, :, :7] == 0))
        self.assertTrue(torch.all(vm[:, :, 7:] == 1))
        self.assertTrue(torch.all(am[..., :37] == 0))
        self.assertTrue(torch.all(am[..., 37:] == 1))

    def test_short_target_stays_masked_and_rounds_audio_duration_once(self):
        source_v = torch.randn(1, 24, 37, 2, 2)
        source_a = torch.randn(1, 32, 2, 207)
        source = nodes.pack_av_latent(source_v, source_a)
        target = nodes.pack_av_latent(torch.zeros(1, 24, 7, 2, 2), torch.zeros(1, 32, 2, 37))
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            _, _, session, masked = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                object(), [[torch.zeros(1), {}]], KVCacheConfig(), source, target)
        self.assertEqual(session.last_rolling_frames, 5)
        self.assertIn("noise_mask", masked)
        v, a = nodes._unpack_latent(masked)
        self.assertTrue(torch.equal(v[:, :, :2], source_v[:, :, -2:]))
        self.assertTrue(torch.equal(a[..., :9], source_a[..., -9:]))
        self.assertTrue(torch.all(a[..., 9:] == 0))
        # Direct legacy helper call (align_global_audio_grid=False) still rounds duration once (8 ticks)
        _, a_local, _, _, local_plan = apply_native_masked_av(
            torch.zeros(1, 24, 7, 2, 2), torch.zeros(1, 32, 2, 37), source_v, source_a, context_frames=5
        )
        self.assertEqual(local_plan["audio_steps"], 8)
        self.assertTrue(torch.equal(a_local[..., :8], source_a[..., -8:]))

    def test_repeated_continuations_keep_references_and_source_unchanged(self):
        refs = [{"kind": "image", "latent": torch.randn(1, 24, 1, 2, 2)}]
        cond = [[torch.zeros(1), {"minimax_refs": refs}]]
        source = nodes.pack_av_latent(torch.randn(1, 24, 37, 2, 2), torch.randn(1, 32, 2, 207))
        cfg = KVCacheConfig(rolling_frames=22, audio_feather_ticks=0)
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            for _ in range(4):
                sv, sa = nodes._unpack_latent(source)
                before_v, before_a = sv.clone(), sa.clone()
                target = nodes.pack_av_latent(torch.randn_like(sv), torch.randn_like(sa))
                _, out_cond, _, masked = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                    object(), cond, cfg, source, target)
                v, a = nodes._unpack_latent(masked)
                self.assertTrue(torch.equal(v[:, :, :7], sv[:, :, -7:]))
                self.assertTrue(torch.equal(a[..., :37], sa[..., -37:]))
                self.assertTrue(torch.equal(sv, before_v))
                self.assertTrue(torch.equal(sa, before_a))
                self.assertIs(out_cond[0][1]["minimax_refs"], refs)
                source = masked

    def test_safe_native_phase_alignment_and_commit_use_actual_prefix(self):
        session = LongVideoSession(KVCacheConfig(cache_mode="Safe Native", rolling_frames=39))
        video = torch.randn(1, 24, 35, 2, 2)
        _, cond = session.prepare_next_clip(object(), [[torch.zeros(1), {}]], video)
        # start=23 must advance to 25, not 26; ten steps remain.
        self.assertEqual(session.last_rolling_steps, 10)
        self.assertTrue(torch.equal(cond[0][1]["minimax_keyframes"][0]["latent"], video[:, :, 25:26]))
        delivered, _ = session.commit_generated_clip(video)
        self.assertEqual(delivered.shape[2], 25)
        session.is_current_clip_trimmed = True
        session.prepare_next_clip(object(), [[torch.zeros(1), {}]])
        self.assertEqual(session.last_rolling_frames, 0)
        self.assertFalse(session.is_current_clip_trimmed)
        delivered, _ = session.commit_generated_clip(video)
        self.assertEqual(delivered.shape[2], 35)

    def test_default_mode_and_exact_context_grid(self):
        options, metadata = nodes.MiniMaxPrefixCacheConfigNode.INPUT_TYPES()["required"]["continuation_frames"]
        self.assertEqual(options[0], "39")
        self.assertEqual(metadata["default"], "39")
        self.assertEqual(nodes.MiniMaxPrefixCacheConfigNode().create_config()[0].rolling_frames, 39)
        cfg = KVCacheConfig()
        self.assertTrue(cfg.is_native_masked_av_mode())
        self.assertEqual(cfg.rolling_frames, 39)
        self.assertTrue(is_exact_masked_av_context(39))
        self.assertTrue(is_exact_masked_av_context(90))
        self.assertFalse(is_exact_masked_av_context(22))

    def test_canonical_tail_slice(self):
        plan = masked_av_tail_slice(video_latent_t=37, context_frames=39, target_video_t=37)
        self.assertEqual(plan["context_steps"], 12)
        self.assertEqual(plan["actual_context_frames"], 39)
        self.assertEqual(plan["start_t"] % 5, 0)
        self.assertEqual(plan["end_t"] % 5, 2)
        self.assertEqual(plan["ignored_tail_frames"], 0)

    def test_copies_av_and_builds_independent_masks(self):
        source_video = torch.randn(1, 24, 37, 4, 4)
        source_audio = torch.randn(1, 32, 2, 207)
        target_video = torch.zeros_like(source_video)
        target_audio = torch.zeros_like(source_audio)
        out_v, out_a, video_mask, audio_mask, plan = apply_native_masked_av(
            target_video, target_audio, source_video, source_audio, context_frames=39
        )
        self.assertTrue(torch.equal(out_v[:, :, :12], source_video[:, :, 25:37]))
        self.assertEqual(plan["audio_steps"], 65)
        self.assertTrue(torch.equal(out_a[..., :65], source_audio[..., 142:207]))
        self.assertTrue(torch.all(video_mask[:, :, :12] == 0))
        self.assertTrue(torch.all(video_mask[:, :, 12:] == 1))
        self.assertTrue(torch.all(audio_mask[..., :65] == 0))
        self.assertTrue(torch.all(audio_mask[..., 65:] == 1))

    def test_audio_feather_releases_only_audio_tail(self):
        source_video = torch.randn(1, 24, 37, 2, 2)
        source_audio = torch.randn(1, 32, 2, 207)
        target_video = torch.zeros_like(source_video)
        target_audio = torch.zeros_like(source_audio)
        _, _, video_mask, audio_mask, _ = apply_native_masked_av(
            target_video, target_audio, source_video, source_audio,
            context_frames=39, audio_feather_ticks=4,
        )
        self.assertTrue(torch.all(video_mask[:, :, :12] == 0))
        self.assertTrue(torch.all(audio_mask[..., :61] == 0))
        self.assertTrue(torch.all(audio_mask[..., 61:65] > 0))

    def test_applier_outputs_masked_latent_and_removes_head_keyframe(self):
        source = nodes.pack_av_latent(
            torch.randn(1, 24, 37, 2, 2),
            torch.randn(1, 32, 2, 207),
        )
        target = nodes.pack_av_latent(
            torch.zeros(1, 24, 37, 2, 2),
            torch.zeros(1, 32, 2, 207),
        )
        conditioning = [[torch.zeros(1), {"minimax_keyframes": [
            {"resolved_frame_index": 0, "latent": torch.zeros(1)},
            {"resolved_frame_index": 123, "latent": torch.ones(1)},
        ]}]]
        with mock.patch.object(nodes, "_require_native_masked_av_support", return_value=None):
            model, out_cond, session, masked = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                model=object(),
                conditioning=conditioning,
                cache_config=KVCacheConfig(),
                context_latent=source,
                target_latent=target,
            )
        self.assertIsNotNone(model)
        self.assertEqual(session.last_rolling_frames, 39)
        self.assertIn("noise_mask", masked)
        self.assertEqual(len(out_cond[0][1]["minimax_keyframes"]), 1)
        self.assertEqual(out_cond[0][1]["minimax_keyframes"][0]["resolved_frame_index"], 123)

    def test_applier_falls_back_for_a_short_target(self):
        source = nodes.pack_av_latent(
            torch.randn(1, 24, 2, 2, 2),
            torch.randn(1, 32, 2, 8),
        )
        target = nodes.pack_av_latent(
            torch.zeros(1, 24, 2, 2, 2),
            torch.zeros(1, 32, 2, 8),
        )
        with mock.patch.object(nodes, "_require_native_masked_av_support", return_value=None):
            model, _cond, session, out_latent = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                model=object(),
                conditioning=[[torch.zeros(1), {}]],
                cache_config=KVCacheConfig(),
                context_latent=source,
                target_latent=target,
            )
        self.assertIsNotNone(model)
        self.assertIs(out_latent["samples"], target["samples"])
        self.assertEqual(session.last_rolling_frames, 5)
        self.assertEqual(out_latent["minimax_prefix_frames"], 5)
        self.assertEqual(out_latent["minimax_video_start_step"], 0)
        self.assertEqual(out_latent["minimax_audio_start_tick"], 0)

    def test_safe_native_records_prefix_frames_and_keeps_start_step_zero(self):
        source = nodes.pack_av_latent(
            torch.randn(1, 24, 72, 2, 2),
            torch.randn(1, 32, 2, 405),
        )
        target = nodes.pack_av_latent(
            torch.zeros(1, 24, 72, 2, 2),
            torch.zeros(1, 32, 2, 405),
        )
        cfg = KVCacheConfig(cache_mode="Safe Native (Fallback)", rolling_frames=39)
        applier = nodes.MiniMaxPrefixCacheApplierNode()

        # Continuation clip records actual snapped prefix frames while keeping start_step=0
        _, _, sess_cont, out_cont = applier.apply_cache(
            model=object(),
            conditioning=[[torch.zeros(1), {}]],
            cache_config=cfg,
            context_latent=source,
            target_latent=target,
        )
        self.assertEqual(sess_cont.last_rolling_frames, 39)
        self.assertEqual(out_cont["minimax_prefix_frames"], 39)
        self.assertEqual(out_cont["minimax_video_start_step"], 0)
        self.assertEqual(out_cont["minimax_audio_start_tick"], 0)

        # Initial clip clears any stale minimax_prefix_frames
        stale_target = dict(target, minimax_prefix_frames=39)
        _, _, sess_init, out_init = applier.apply_cache(
            model=object(),
            conditioning=[[torch.zeros(1), {}]],
            cache_config=cfg,
            context_latent=None,
            target_latent=stale_target,
        )
        self.assertEqual(sess_init.last_rolling_frames, 0)
        self.assertNotIn("minimax_prefix_frames", out_init)
        self.assertEqual(out_init["minimax_video_start_step"], 0)

    def test_auto_audio_mode_switches_to_guide_with_ref_audio_and_feathers_without(self):
        source_v = torch.randn(1, 24, 37, 2, 2)
        source_a = torch.randn(1, 32, 2, 207)
        target_v = torch.zeros_like(source_v)
        target_a = torch.randn_like(source_a)
        source = nodes.pack_av_latent(source_v, source_a)
        target = nodes.pack_av_latent(target_v, target_a)
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        cfg_auto = KVCacheConfig()  # Default: Auto (Recommended)

        # 1. With external ref_audio -> Auto selects Native Audio Guide (video still masked)
        cond_with_ref_audio = [[torch.zeros(1), {
            "minimax_refs": [{"kind": "audio", "ref_audio_t": 207, "audio_latent": torch.randn(1, 32, 2, 207)}]
        }]]
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            _, out_cond, _, masked_ref = applier.apply_cache(object(), cond_with_ref_audio, cfg_auto, source, target)
        _, out_a_ref = nodes._unpack_latent(masked_ref)
        vm_ref, am_ref = nodes._unpack_latent({"samples": masked_ref["noise_mask"]})
        self.assertTrue(torch.all(vm_ref[:, :, :12] == 0))
        self.assertTrue(torch.all(am_ref == 1))
        self.assertEqual(out_a_ref.shape[-1], 206)
        self.assertEqual(len(out_cond[0][1]["minimax_keyframes"]), 1)
        torch.testing.assert_close(out_cond[0][1]["minimax_keyframes"][0]["audio_latent"], source_a[..., -65:])

        # 2. Without ref_audio -> Auto uses Masked Prefix with 4-tick cosine feather
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            _, _, _, masked_plain = applier.apply_cache(object(), [[torch.zeros(1), {}]], cfg_auto, source, target)
        vm_plain, am_plain = nodes._unpack_latent({"samples": masked_plain["noise_mask"]})
        self.assertTrue(torch.all(vm_plain[:, :, :12] == 0))
        self.assertTrue(torch.all(am_plain[..., :61] == 0))
        self.assertTrue(torch.all(am_plain[..., 61:65] > 0))
        self.assertTrue(torch.all(am_plain[..., 65:] == 1))

        # 3. Explicit Masked Prefix with feather=0 is strictly respected even with ref_audio
        cfg_explicit = KVCacheConfig(audio_continuation_mode="Masked Prefix", audio_feather_ticks=0)
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            _, _, _, masked_exp = applier.apply_cache(object(), cond_with_ref_audio, cfg_explicit, source, target)
        _, am_exp = nodes._unpack_latent({"samples": masked_exp["noise_mask"]})
        self.assertTrue(torch.all(am_exp[..., :65] == 0))
        self.assertTrue(torch.all(am_exp[..., 65:] == 1))

    def test_talking_head_and_one_take_auto_audio_respects_zero_feather(self):
        from pipeline.anchor_sink import ONE_TAKE_MODE, TALKING_HEAD_MODE

        source_v = torch.randn(1, 24, 37, 2, 2)
        source_a = torch.randn(1, 32, 2, 207)
        target_v = torch.zeros_like(source_v)
        target_a = torch.randn_like(source_a)
        source = nodes.pack_av_latent(source_v, source_a)
        target = nodes.pack_av_latent(target_v, target_a)
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        cond_with_ref_audio = [[torch.zeros(1), {
            "minimax_refs": [{"kind": "audio", "ref_audio_t": 207, "audio_latent": torch.randn(1, 32, 2, 207)}]
        }]]

        for mode in (TALKING_HEAD_MODE, ONE_TAKE_MODE):
            cfg = KVCacheConfig(anchor_sink_mode=mode, audio_feather_ticks=0)
            with mock.patch.object(nodes, "_require_native_masked_av_support"), mock.patch.object(
                nodes, "_talking_head_root", return_value=None
            ):
                _, _, _, masked_plain = applier.apply_cache(object(), [[torch.zeros(1), {}]], cfg, source, target)
            _, am_plain = nodes._unpack_latent({"samples": masked_plain["noise_mask"]})
            self.assertTrue(torch.all(am_plain[..., :65] == 0), f"{mode} should keep 0-tick feather")
            self.assertTrue(torch.all(am_plain[..., 65:] == 1))

            with mock.patch.object(nodes, "_require_native_masked_av_support"), mock.patch.object(
                nodes, "_talking_head_root", return_value=None
            ):
                _, out_cond, _, masked_ref = applier.apply_cache(object(), cond_with_ref_audio, cfg, source, target)
            _, am_ref = nodes._unpack_latent({"samples": masked_ref["noise_mask"]})
            self.assertTrue(torch.all(am_ref == 1))
            self.assertEqual(len(out_cond[0][1]["minimax_keyframes"]), 1)

    def test_safe_native_pads_odd_spatial_keyframes_for_h3_patchify(self):
        # 752x1344 pixel video -> latent H=47 (odd), W=84; H3 patchify_video needs even H/W (48x84)
        video = torch.randn(1, 24, 37, 47, 84)
        audio = torch.randn(1, 32, 2, 207)
        session = LongVideoSession(KVCacheConfig(cache_mode="Safe Native (Fallback)", rolling_frames=22))
        _, out_cond = session.prepare_next_clip(object(), [[torch.zeros(1), {}]], video, audio)
        video_kfs = [kf for kf in out_cond[0][1]["minimax_keyframes"] if "latent" in kf]
        self.assertEqual(len(video_kfs), 7)
        for kf in video_kfs:
            self.assertEqual(tuple(kf["latent"].shape), (1, 24, 1, 48, 84))
            # Original 47 rows preserved, 48th row replicated from row 46
            self.assertTrue(torch.equal(kf["latent"][:, :, :, :47, :], kf["latent"][:, :, :, :47, :]))
            self.assertTrue(torch.equal(kf["latent"][:, :, :, 47, :], kf["latent"][:, :, :, 46, :]))


if __name__ == "__main__":
    unittest.main()
