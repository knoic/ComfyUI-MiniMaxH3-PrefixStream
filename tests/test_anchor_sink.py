"""Unit tests for Global-RoPE sparse root anchors and asymmetric tail noise augmentation."""

import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock
import torch

_repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

import nodes
from engine.continuation_state import ROOT_SPECTRAL_BASELINE_KEY, SINK_ANCHORS_KEY, decode_state, encode_state
from pipeline.anchor_sink import (
    ANCHOR_SINK_MODES,
    CONTEXT_HF_DAMP_BLOCK_INDICES,
    DEEP_SINK_GAP_FRAMES,
    FEATURE_GUARD_BLOCK_INDICES,
    FRAME_RESCALE,
    LIGHTING_BLOCK_INDICES,
    MAX_NATIVE_ROPE_FRAMES,
    _apply_tail_noise_augmentation,
    _balanced_attention_group,
    _collect_ref_and_sink_indices,
    _compute_rgb_p90_and_std,
    _is_late_lock_step,
    _spectral_step_window_weight,
    attach_anchor_sink_wrapper,
    attach_dit_feature_guard_patches,
    attach_fixed_shot_keystone_wrapper,
    build_shifted_layout,
    clamp_x0_spectral_envelope_in_loop,
    extract_root_spectral_baseline,
    extract_sink_anchors,
    inject_sink_anchor_keyframes,
    is_deep_sink_mode,
    is_fixed_shot_keystone_mode,
    join_match_video_latent,
    make_anchor_sink_diffusion_wrapper,
    make_keystone_outer_sample_wrapper,
    parse_anchor_sink_count,
    remove_dit_feature_guard_patches,
    root_anchored_calibrate_video_latent,
    select_active_sink_anchors,
    tail_noise_aug_schedule,
)


class _DummyLayout:
    def __init__(self, segments, position_ids):
        self.segments = segments
        self.position_ids = position_ids
        self.seq_len = int(position_ids.shape[0])


class _DummyAttn(torch.nn.Module):
    def __init__(self, hidden=16, heads=2, head_dim=8):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.qkv_proj = torch.nn.Linear(hidden, inner * 3, bias=False)
        self.q_norm = torch.nn.RMSNorm(head_dim, eps=1e-5)
        self.k_norm = torch.nn.RMSNorm(head_dim, eps=1e-5)
        self.out_proj = torch.nn.Linear(inner, hidden, bias=False)

    def forward(self, x, rope_freqs=None, transformer_options={}):
        if isinstance(x, list):
            x = x.pop()
        return torch.zeros_like(x)


class _DummyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _DummyAttn()


class _DummyDiffusionModel:
    def __init__(self, num_blocks=50):
        self.blocks = [_DummyBlock() for _ in range(num_blocks)]


class _DummyModelPatcher:
    def __init__(self, diffusion_model=None):
        self.wrappers = {}
        self.object_patches = {}
        self.model_options = {"transformer_options": {}}
        self._diffusion_model = diffusion_model

    def clone(self):
        c = _DummyModelPatcher(diffusion_model=self._diffusion_model)
        c.wrappers = {
            wt: {k: list(v) for k, v in kd.items()}
            for wt, kd in self.wrappers.items()
        }
        c.object_patches = dict(self.object_patches)
        c.model_options = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in self.model_options.items()
        }
        return c

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj

    def get_model_object(self, name):
        if name == "diffusion_model":
            return self._diffusion_model
        return None

    def remove_wrappers_with_key(self, wrapper_type, key):
        self.wrappers.get(wrapper_type, {}).pop(key, None)

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)


class TestAnchorSink(unittest.TestCase):
    def test_extract_and_select_anchors_respects_15s_native_rope_cap(self):
        v_root = torch.randn(1, 24, 37, 8, 8)  # 124 frames
        bank = extract_sink_anchors(v_root, max_anchors=3)
        self.assertEqual(len(bank), 3)
        self.assertEqual(bank[0]["frame_index"], 0)
        self.assertEqual(bank[1]["frame_index"], 34)
        self.assertEqual(bank[2]["frame_index"], 68)
        self.assertEqual(tuple(bank[0]["latent"].shape), (1, 24, 1, 8, 8))

        # Segment 2: origin=85f, target=124f -> exact global origin (85 + 124 = 209 <= 362)
        active2, eff2 = select_active_sink_anchors(bank, anchor_count=3, global_origin_frame=85, target_frames=124)
        self.assertEqual(eff2, 85)
        self.assertEqual([a["frame_index"] for a in active2], [0, 34, 68])

        # Segment 3: origin=170f, target=124f -> exact global origin (170 + 124 = 294 <= 362)
        active3, eff3 = select_active_sink_anchors(bank, anchor_count=2, global_origin_frame=170, target_frames=124)
        self.assertEqual(eff3, 170)
        self.assertEqual([a["frame_index"] for a in active3], [0, 34])

        # Long chain (Segment 6): origin=425f, target=124f -> clamped to 362 - 124 = 238f (~15s total RoPE)
        active6, eff6 = select_active_sink_anchors(bank, anchor_count=3, global_origin_frame=425, target_frames=124)
        self.assertEqual(eff6, MAX_NATIVE_ROPE_FRAMES - 124)
        self.assertEqual(eff6 + 124, MAX_NATIVE_ROPE_FRAMES)
        self.assertEqual([a["frame_index"] for a in active6], [0, 34, 68])

    def test_build_shifted_layout_keeps_sink_at_origin_and_shifts_window_streams(self):
        # Segments: text(4), sink cond(2), local cond(2), cond_audio(3), ref_img(2), audio(6), video(8)
        segments = [
            (0, 4, "text"),
            (4, 6, "cond"),        # cond_ord=0 (root sink at frame 0)
            (6, 8, "cond"),        # cond_ord=1 (local window keyframe)
            (8, 11, "cond_audio"), # local Native Audio Guide
            (11, 13, "ref_img"),
            (13, 19, "audio"),
            (19, 27, "video"),
        ]
        pos = torch.zeros((27, 3), dtype=torch.float64)
        pos[:, 0] = torch.arange(27, dtype=torch.float64)
        orig_pos = pos.clone()
        layout = _DummyLayout(segments, pos)

        delta_t = FRAME_RESCALE * 170
        shifted = build_shifted_layout(layout, delta_t, sink_cond_indices=[0])

        # Original layout must not be mutated
        self.assertTrue(torch.equal(layout.position_ids, orig_pos))
        # Text, sink cond (ord=0), and ref_img stay untouched
        self.assertTrue(torch.equal(shifted.position_ids[0:6, 0], orig_pos[0:6, 0]))
        self.assertTrue(torch.equal(shifted.position_ids[11:13, 0], orig_pos[11:13, 0]))
        # Local cond (ord=1), cond_audio, target audio, target video all shift by +delta_t
        self.assertTrue(torch.allclose(shifted.position_ids[6:11, 0], orig_pos[6:11, 0] + delta_t))
        self.assertTrue(torch.allclose(shifted.position_ids[13:27, 0], orig_pos[13:27, 0] + delta_t))

    def test_tail_noise_augmentation_matches_flow_matching_and_preserves_outer_mask(self):
        video_x = torch.randn(1, 24, 37, 4, 4)
        clean_prefix = torch.ones(1, 24, 12, 4, 4) * 2.0
        video_x[:, :, :12] = clean_prefix
        outer_mask = torch.ones(1, 1, 37, 4, 4)
        outer_mask[:, :, :12] = 0.0
        outer_mask_before = outer_mask.clone()

        noise_cache = {}
        sigma_v = 0.8
        tail_aug = 0.06
        v_mod, m_mod = _apply_tail_noise_augmentation(
            video_x=video_x,
            denoise_mask=outer_mask,
            clean_video_prefix=clean_prefix,
            prefix_steps=12,
            sigma_v=sigma_v,
            tail_noise_aug=tail_aug,
            seed=42,
            noise_cache=noise_cache,
        )

        # Outer mask is never mutated
        self.assertTrue(torch.equal(outer_mask, outer_mask_before))
        # Generated tail frames [12:] are completely untouched
        self.assertTrue(torch.equal(v_mod[:, :, 12:], video_x[:, :, 12:]))
        self.assertTrue(torch.equal(m_mod[:, :, 12:], outer_mask[:, :, 12:]))

        # Prefix effective mask tapers monotonically: step 0 = 1.8x nominal, step 11 = 0.2x nominal, mean == tail_aug
        sched = tail_noise_aug_schedule(12, tail_aug)
        self.assertAlmostEqual(float(sched[0].item()), 1.8 * tail_aug, places=5)
        self.assertAlmostEqual(float(sched[-1].item()), 0.2 * tail_aug, places=5)
        self.assertAlmostEqual(float(sched.mean().item()), tail_aug, places=5)
        self.assertTrue(bool((sched[:-1] >= sched[1:]).all()))

        expected_m = (sched / sigma_v).view(1, 1, 12, 1, 1).expand_as(m_mod[:, :, :12])
        self.assertTrue(torch.allclose(m_mod[:, :, :12], expected_m, atol=1e-5))
        rows_t = 1.0 - m_mod[0, 0, :12, 0, 0] * sigma_v
        self.assertTrue(torch.allclose(rows_t, 1.0 - sched, atol=1e-5))

        # Prefix input follows per-step Flow-Matching blend: (1 - eff_sigma_t) * clean + eff_sigma_t * eps
        eps = noise_cache[(42, int(round(sigma_v * 10000.0)), tuple(clean_prefix.shape))]
        sched_view = sched.view(1, 1, 12, 1, 1)
        expected_prefix = (1.0 - sched_view) * clean_prefix + sched_view * eps
        self.assertTrue(torch.allclose(v_mod[:, :, :12], expected_prefix, atol=1e-5))
        # Different denoising step sigma produces fresh independent noise (prevents static imprinting)
        v_mod2, _ = _apply_tail_noise_augmentation(
            video_x=video_x,
            denoise_mask=outer_mask,
            clean_video_prefix=clean_prefix,
            prefix_steps=12,
            sigma_v=0.65,
            tail_noise_aug=tail_aug,
            seed=42,
            noise_cache=noise_cache,
        )
        self.assertFalse(torch.equal(v_mod[:, :, :12], v_mod2[:, :, :12]))

        # Small sigma_v below seam floor (0.005 < 0.2 * 0.06) clamps every step to eff_m == 1.0
        _, m_small = _apply_tail_noise_augmentation(
            video_x=video_x,
            denoise_mask=outer_mask,
            clean_video_prefix=clean_prefix,
            prefix_steps=12,
            sigma_v=0.005,
            tail_noise_aug=tail_aug,
            seed=42,
            noise_cache=noise_cache,
        )
        self.assertTrue(torch.allclose(m_small[:, :, :12], torch.ones_like(m_small[:, :, :12])))

        # Low video_context_denoise (e.g. 0.06) must NOT suppress tapered tail_noise_aug where
        # schedule > prefix_mask * sigma_v, while keeping seam steps at >= 0.06 and outer_mask untouched.
        low_denoise_mask = torch.ones_like(outer_mask)
        low_denoise_mask[:, :, :12] = 0.06
        low_before = low_denoise_mask.clone()
        v_low, m_low = _apply_tail_noise_augmentation(
            video_x=video_x,
            denoise_mask=low_denoise_mask,
            clean_video_prefix=clean_prefix,
            prefix_steps=12,
            sigma_v=0.8,
            tail_noise_aug=0.12,
            seed=42,
            noise_cache=noise_cache,
        )
        self.assertTrue(torch.equal(low_denoise_mask, low_before))
        self.assertFalse(torch.equal(v_low[:, :, :1], video_x[:, :, :1]))
        self.assertAlmostEqual(float(m_low[0, 0, 0, 0, 0].item()), (1.8 * 0.12) / 0.8, places=5)
        self.assertAlmostEqual(float(m_low[0, 0, 11, 0, 0].item()), 0.06, places=5)

    def test_diffusion_wrapper_end_to_end_and_replacement_dedup(self):
        patcher = _DummyModelPatcher()
        clean_v = torch.randn(1, 24, 12, 4, 4)
        p1 = attach_anchor_sink_wrapper(patcher, clean_v, prefix_steps=12, effective_origin_frame=85, tail_noise_aug=0.05)
        p2 = attach_anchor_sink_wrapper(p1, clean_v, prefix_steps=12, effective_origin_frame=170, tail_noise_aug=0.05)
        # Re-attaching must replace rather than stack duplicate wrappers
        w_dict = next(iter(p2.wrappers.values()))
        self.assertEqual(len(w_dict["minimax_h3_anchor_sink"]), 1)

        wrapper = make_anchor_sink_diffusion_wrapper(clean_v, prefix_steps=12, effective_origin_frame=85, tail_noise_aug=0.05)
        layout = _DummyLayout(
            [(0, 4, "text"), (4, 6, "cond"), (6, 12, "audio"), (12, 24, "video")],
            torch.arange(24, dtype=torch.float64).unsqueeze(1).repeat(1, 3),
        )
        captured = {}

        def fake_executor(x, timestep, context, transformer_options, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None, **kw):
            captured["x"] = x
            captured["payload"] = minimax_payload
            captured["mask"] = denoise_mask
            return x

        vx = torch.zeros(1, 24, 37, 4, 4)
        ax = torch.zeros(1, 32, 2, 207)
        mask = torch.ones(1, 1, 37, 4, 4)
        mask[:, :, :12] = 0.0
        payload = {"layout": layout, "keyframes": [{"resolved_frame_index": 0, "latent": clean_v[:, :, :1], "_minimax_sink_anchor": True}], "seed": 7}
        wrapper(fake_executor, [vx, ax], torch.tensor([800.0]), torch.zeros(1, 4, 16), {}, minimax_payload=payload, denoise_mask=mask)

        # Sink cond (4:6) unshifted; audio+video (6:24) shifted by 85 * 5/3
        delta_t = FRAME_RESCALE * 85
        self.assertTrue(torch.equal(captured["payload"]["layout"].position_ids[4:6, 0], layout.position_ids[4:6, 0]))
        self.assertTrue(torch.allclose(captured["payload"]["layout"].position_ids[6:24, 0], layout.position_ids[6:24, 0] + delta_t))
        self.assertAlmostEqual(float(captured["mask"][0, 0, 0, 0, 0].item()), (1.8 * 0.05) / 0.8, places=5)
        self.assertAlmostEqual(float(captured["mask"][0, 0, 11, 0, 0].item()), (0.2 * 0.05) / 0.8, places=5)

    def test_state_roundtrip_and_applier_multi_segment_lineage_and_legacy_backfill(self):
        # 1. encode_state / decode_state roundtrip
        v1 = torch.randn(1, 24, 37, 4, 4)
        a1 = torch.randn(1, 32, 2, 207)
        anchors = extract_sink_anchors(v1, max_anchors=3)
        lat_state = {
            "minimax_video_start_step": 0,
            "minimax_audio_start_tick": 0,
            "minimax_global_origin_frame": 170,
            SINK_ANCHORS_KEY: anchors,
        }
        tensors, meta = encode_state(lat_state)
        restored = decode_state(tensors, meta)
        self.assertEqual(restored["minimax_global_origin_frame"], 170)
        self.assertEqual(len(restored[SINK_ANCHORS_KEY]), 3)
        self.assertTrue(torch.equal(restored[SINK_ANCHORS_KEY][0]["latent"], v1[:, :, :1]))

        # 2. Applier preserves Segment 1 anchors across Segment 2 -> Segment 3 without overwriting
        cfg_node = nodes.MiniMaxPrefixCacheConfigNode()
        (cfg,) = cfg_node.create_config(
            cache_mode="Native Masked AV (Recommended)",
            continuation_frames="39",
            anchor_sink_mode="Origin+Mid 2f (Global RoPE)",
            tail_noise_aug=0.05,
        )
        self.assertEqual(parse_anchor_sink_count(cfg.anchor_sink_mode), 2)
        self.assertAlmostEqual(cfg.tail_noise_aug, 0.05)

        applier = nodes.MiniMaxPrefixCacheApplierNode()
        base_model = _DummyModelPatcher()
        base_cond = [[torch.zeros(1, 4, 16), {}]]
        seg1_lat = nodes.pack_av_latent(v1, a1)
        seg1_lat["minimax_video_start_step"] = 0
        seg1_lat["minimax_audio_start_tick"] = 0
        seg1_lat["minimax_global_origin_frame"] = 0

        target_lat = nodes.pack_av_latent(torch.zeros_like(v1), torch.zeros_like(a1))
        with mock.patch.object(nodes, "_require_native_masked_av_support", return_value=None):
            m2, c2, _, masked2 = applier.apply_cache(
                model=base_model,
                conditioning=base_cond,
                cache_config=cfg,
                context_latent=seg1_lat,
                target_latent=target_lat,
            )
            self.assertEqual(masked2["minimax_global_origin_frame"], 85)
            sink_kfs2 = [kf for kf in c2[0][1].get("minimax_keyframes", []) if kf.get("_minimax_sink_anchor")]
            self.assertEqual([kf["resolved_frame_index"] for kf in sink_kfs2], [0, 34])
            self.assertTrue(torch.equal(sink_kfs2[0]["latent"], v1[:, :, :1]))
            self.assertTrue(any("minimax_h3_anchor_sink" in d for d in m2.wrappers.values()))

            # Simulate Segment 2 output (distinct values) -> Segment 3 MUST still keep Segment 1's anchors!
            v2 = torch.randn(1, 24, 37, 4, 4) + 10.0
            a2 = torch.randn(1, 32, 2, 207)
            seg2_lat = nodes.pack_av_latent(v2, a2, masked2)
            m3, c3, _, masked3 = applier.apply_cache(
                model=base_model,
                conditioning=base_cond,
                cache_config=cfg,
                context_latent=seg2_lat,
                target_latent=target_lat,
            )
            self.assertEqual(masked3["minimax_global_origin_frame"], 170)
            sink_kfs3 = [kf for kf in c3[0][1].get("minimax_keyframes", []) if kf.get("_minimax_sink_anchor")]
            self.assertEqual([kf["resolved_frame_index"] for kf in sink_kfs3], [0, 34])
            # Anchors still equal Segment 1's clean frames, NOT Segment 2's!
            self.assertTrue(torch.equal(sink_kfs3[0]["latent"], v1[:, :, :1]))
            self.assertTrue(any("minimax_h3_anchor_sink" in d for d in m3.wrappers.values()))

        # 3. Legacy Clip Bin backfill: Shot 1 & Shot 2 saved without sink anchors -> Picker backfills from root!
        temp_dir = tempfile.mkdtemp(prefix="minimax_legacy_sink_")
        old_fp = sys.modules.get("folder_paths")
        old_env = os.environ.get("MINIMAX_CLIP_BIN_DIR")
        os.environ["MINIMAX_CLIP_BIN_DIR"] = temp_dir
        try:
            dummy_fp = types.ModuleType("folder_paths")
            dummy_fp.get_output_directory = lambda: temp_dir
            sys.modules["folder_paths"] = dummy_fp
            saver = nodes.MiniMaxClipBinSaverNode()
            id1, _, _ = saver.save_clip(
                latent=nodes.pack_av_latent(v1, a1),
                project_name="LegacySinkProj",
                shot_tag="Shot 1",
                save_video=False,
            )["result"]
            seg2_legacy = nodes.pack_av_latent(v2, a2)
            seg2_legacy["minimax_prefix_frames"] = 39
            id2, _, _ = saver.save_clip(
                latent=seg2_legacy,
                project_name="LegacySinkProj",
                shot_tag="Shot 2",
                parent_clip_id=id1,
                save_video=False,
            )["result"]

            picker = nodes.MiniMaxClipBinPickerNode()
            picked_lat = picker.pick_clip(project_name="LegacySinkProj", clip_selection=id2)["result"][0]
            self.assertEqual(picked_lat["minimax_global_origin_frame"], 85)
            self.assertEqual(len(picked_lat[SINK_ANCHORS_KEY]), 4)
            self.assertTrue(torch.equal(picked_lat[SINK_ANCHORS_KEY][0]["latent"], v1[:, :, :1]))
        finally:
            if old_env is None:
                os.environ.pop("MINIMAX_CLIP_BIN_DIR", None)
            else:
                os.environ["MINIMAX_CLIP_BIN_DIR"] = old_env
            if old_fp is None:
                sys.modules.pop("folder_paths", None)
            else:
                sys.modules["folder_paths"] = old_fp
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_real_comfyui_packed_layout_compatibility(self):
        """Verify build_shifted_layout works directly against ComfyUI's real PackedLayout if available."""
        comfy_root = os.path.abspath(os.path.join(_repo_dir, "..", ".."))
        if comfy_root not in sys.path and os.path.isdir(os.path.join(comfy_root, "comfy")):
            sys.path.insert(0, comfy_root)
        try:
            import comfy.ldm.minimax.model as h3_model
        except Exception:
            self.skipTest("ComfyUI comfy.ldm.minimax.model not importable in standalone environment")

        sink_kf = {
            "resolved_frame_index": 0,
            "latent": torch.zeros(1, 24, 1, 4, 4),
            "_minimax_sink_anchor": True,
        }
        guide_audio_kf = {
            "resolved_frame_index": 0,
            "audio_latent": torch.zeros(1, 32, 2, 65),
        }
        layout = h3_model.PackedLayout(
            text_len=16,
            latent_t=37,
            latent_h=4,
            latent_w=4,
            audio_t=207,
            keyframes=[sink_kf, guide_audio_kf],
        )
        delta_t = FRAME_RESCALE * 170
        shifted = build_shifted_layout(layout, delta_t, sink_cond_indices=[0])
        self.assertEqual(shifted.signature, layout.signature)
        self.assertEqual(shifted.seq_len, layout.seq_len)

        seg_map = {kind: (a, b) for a, b, kind in layout.segments}
        ca, cb = seg_map["cond"]
        va, vb = seg_map["video"]
        aa, ab = seg_map["audio"]
        ga, gb = seg_map["cond_audio"]
        # Root sink frame stays at cursor + 0 (= 16.0); target video/audio & local audio guide shift to cursor + delta_t!
        self.assertAlmostEqual(float(shifted.position_ids[ca, 0].item()), 16.0, places=5)
        self.assertAlmostEqual(float(shifted.position_ids[va, 0].item()), 16.0 + delta_t, places=5)
        self.assertAlmostEqual(float(shifted.position_ids[aa, 0].item()), 16.0 + delta_t, places=5)
        self.assertAlmostEqual(float(shifted.position_ids[ga, 0].item()), 16.0 + delta_t, places=5)

    def test_fixed_shot_keystone_slot0_skip_first_join_match_and_lighting_attn(self):
        # 1. Mode detection: Fixed Shot Keystone uses slot 0, not external cond keyframes
        fixed_mode = ANCHOR_SINK_MODES[-1]
        self.assertTrue(is_fixed_shot_keystone_mode(fixed_mode))
        self.assertEqual(parse_anchor_sink_count(fixed_mode), 0)

        # 2. skip_first=True preserves slot 0 (0.0 mask) and tapers slots 1..6
        video_x = torch.zeros(1, 24, 37, 4, 4)
        clean_prefix = torch.ones(1, 24, 7, 4, 4)
        mask = torch.ones(1, 1, 37, 4, 4)
        mask[:, :, :7] = 0.0
        v_mod, m_mod = _apply_tail_noise_augmentation(
            video_x=video_x,
            denoise_mask=mask,
            clean_video_prefix=clean_prefix,
            prefix_steps=7,
            sigma_v=0.8,
            tail_noise_aug=0.08,
            seed=7,
            noise_cache={},
            skip_first=True,
        )
        self.assertTrue(torch.equal(v_mod[:, :, :1], video_x[:, :, :1]))
        self.assertEqual(float(m_mod[0, 0, 0, 0, 0].item()), 0.0)
        self.assertAlmostEqual(float(m_mod[0, 0, 1, 0, 0].item()), (1.8 * 0.08) / 0.8, places=5)
        self.assertAlmostEqual(float(m_mod[0, 0, 6, 0, 0].item()), (0.2 * 0.08) / 0.8, places=5)

        # 3. join_match_video_latent reduces post-seam mean/detail jumps without mutating prefix [:7]
        torch.manual_seed(11)
        parent_tail5 = torch.randn(1, 24, 5, 8, 8) * 0.5
        sampled = torch.randn(1, 24, 37, 8, 8) * 0.5
        sampled[:, :, :7] = 1.234  # sentinel prefix must stay bit-exact
        # Inject an artificial +0.8 darkening/bias + excessive 3x3 high-freq spike into newly generated frames
        hf_noise = torch.randn(1, 24, 30, 8, 8)
        hf_noise = hf_noise - torch.nn.functional.avg_pool2d(
            torch.nn.functional.pad(hf_noise.reshape(-1, 24, 8, 8), (1, 1, 1, 1), mode="replicate"),
            3, 1,
        ).reshape(1, 24, 30, 8, 8)
        sampled[:, :, 7:] = sampled[:, :, 7:] + 0.8 + 0.6 * hf_noise
        matched = join_match_video_latent(sampled, parent_tail5, prefix_steps=7)
        self.assertTrue(torch.equal(matched[:, :, :7], sampled[:, :, :7]))
        self.assertLess(float(matched[:, :, 7:12].mean().abs()), float(sampled[:, :, 7:12].mean().abs()))

        # 4. OUTER_SAMPLE wrapper restores real slot 0 & runs Join Match
        orig0 = torch.full((1, 24, 1, 8, 8), -3.5)
        outer = make_keystone_outer_sample_wrapper(orig0, parent_tail5, prefix_steps=7)
        out_post = outer(lambda *a, **kw: sampled.clone())
        self.assertTrue(torch.allclose(out_post[:, :, 0:1], orig0))
        self.assertLess(float(out_post[:, :, 7:12].mean().abs()), float(sampled[:, :, 7:12].mean().abs()))

        # 5. Balanced attention strictly shifts weight from ci -> ki without touching other tokens
        torch.manual_seed(3)
        qb = torch.randn(1, 2, 12, 8)
        kb = torch.randn(1, 2, 12, 8)
        vb = torch.randn(1, 2, 12, 8)
        ki = torch.tensor([2, 3], dtype=torch.long)
        ci = torch.tensor([4, 5, 6], dtype=torch.long)
        o_bal1 = _balanced_attention_group(qb, kb, vb, ki, ci, balance=1.0)
        o_base = torch.nn.functional.scaled_dot_product_attention(qb, kb, vb)
        self.assertTrue(torch.allclose(o_bal1, o_base, atol=1e-5))
        o_bal3 = _balanced_attention_group(qb, kb, vb, ki, ci, balance=3.0)
        # Moving share toward ki must strictly reduce distance to ki-only value output
        oK = torch.nn.functional.scaled_dot_product_attention(qb, kb[:, :, ki], vb[:, :, ki])
        self.assertLess(float((o_bal3 - oK).pow(2).mean()), float((o_base - oK).pow(2).mean()))

        # 6. Full Applier integration + lighting block patch execution
        diff_model = _DummyDiffusionModel(num_blocks=50)
        base_model = _DummyModelPatcher(diffusion_model=diff_model)
        cfg_node = nodes.MiniMaxPrefixCacheConfigNode()
        (cfg,) = cfg_node.create_config(
            cache_mode="Native Masked AV (Recommended)",
            continuation_frames="22",
            anchor_sink_mode=fixed_mode,
            tail_noise_aug=0.0,  # should auto-default to DEFAULT_KEYSTONE_TAIL_AUG
        )
        v_root = torch.randn(1, 24, 37, 8, 8)
        v_prev = torch.randn(1, 24, 37, 8, 8)
        a_prev = torch.randn(1, 32, 2, 207)
        prev_lat = nodes.pack_av_latent(v_prev, a_prev)
        prev_lat["minimax_video_start_step"] = 0
        prev_lat["minimax_audio_start_tick"] = 0
        prev_lat["minimax_global_origin_frame"] = 102
        prev_lat[SINK_ANCHORS_KEY] = extract_sink_anchors(v_root, max_anchors=3)
        target_lat = nodes.pack_av_latent(torch.zeros_like(v_prev), torch.zeros_like(a_prev))

        applier = nodes.MiniMaxPrefixCacheApplierNode()
        with mock.patch.object(nodes, "_require_native_masked_av_support", return_value=None):
            m_out, c_out, _, masked_out = applier.apply_cache(
                model=base_model,
                conditioning=[[torch.zeros(1, 4, 16), {}]],
                cache_config=cfg,
                context_latent=prev_lat,
                target_latent=target_lat,
            )
        # No external cond sink anchors added; instead slot 0 inside masked_out matches v_root[:, :, :1]
        self.assertFalse(any(kf.get("_minimax_sink_anchor") for kf in c_out[0][1].get("minimax_keyframes", [])))
        v_masked, _ = nodes._unpack_latent(masked_out)
        self.assertTrue(torch.equal(v_masked[:, :, :1], v_root[:, :, :1]))
        # Real slot 0 stays recoverable via OUTER_SAMPLE wrapper
        outer_ws = [w for d in m_out.wrappers.get("outer_sample", {}).values() for w in d]
        self.assertEqual(len(outer_ws), 1)
        restored = outer_ws[0](lambda *a, **kw: v_masked.clone())
        self.assertTrue(torch.equal(restored[:, :, :1], v_prev[:, :, 30:31]))

        # Lighting blocks patched & handle Kijai [h] list handover without errors
        for b_idx in LIGHTING_BLOCK_INDICES:
            self.assertIn(f"diffusion_model.blocks.{b_idx}.attn.forward", m_out.object_patches)
        patched_fwd = m_out.object_patches[f"diffusion_model.blocks.{LIGHTING_BLOCK_INDICES[0]}.attn.forward"]
        dummy_layout = types.SimpleNamespace(
            signature=(4, 37, 8, 8, 207),
            segments=[(0, 4, "text"), (4, 4 + 37 * 16, "video")],
        )
        res_attn = patched_fwd(
            [torch.randn(4 + 37 * 16, 16)],
            transformer_options={
                "minimax_h3_keystone_active": True,
                "minimax_h3_layout": dummy_layout,
                "minimax_head_chunks": 2,
            },
        )
        self.assertEqual(res_attn.shape, (4 + 37 * 16, 16))

        # 7. Late Lock Tail Capstone activates only in second half of sampling steps via applier wrapper
        dm_ws = [w for d in m_out.wrappers.get("diffusion_model", {}).values() for w in d]
        self.assertEqual(len(dm_ws), 1)
        sigmas_8 = torch.tensor([1.0, 0.985, 0.968, 0.947, 0.923, 0.880, 0.780, 0.500, 0.0], dtype=torch.float32)
        seen_t_steps = []

        def _check_executor(eff_x, timestep, context, topts, minimax_payload=None, denoise_mask=None, **kw):
            seen_t_steps.append((int(eff_x[0].shape[2]), int(denoise_mask.shape[2]), float(denoise_mask[:, :, -1].max()), minimax_payload.get("layout") if isinstance(minimax_payload, dict) else None))
            return [torch.zeros_like(eff_x[0]), torch.zeros_like(eff_x[1])]

        dm_ws[0](
            _check_executor,
            [torch.randn(1, 24, 37, 8, 8), torch.randn(1, 32, 2, 207)],
            torch.tensor([float(sigmas_8[2]) * 1000.0]),  # early step 2/8 -> NO capstone
            torch.zeros(1, 4, 16),
            transformer_options={"sample_sigmas": sigmas_8},
            minimax_payload={"seed": 42, "layout": dummy_layout},
            denoise_mask=torch.cat([torch.zeros(1, 1, 7, 8, 8), torch.ones(1, 1, 30, 8, 8)], dim=2),
        )
        res_late = dm_ws[0](
            _check_executor,
            [torch.randn(1, 24, 37, 8, 8), torch.randn(1, 32, 2, 207)],
            torch.tensor([float(sigmas_8[5]) * 1000.0]),  # late step 5/8 -> capstone appended & trimmed
            torch.zeros(1, 4, 16),
            transformer_options={"sample_sigmas": sigmas_8},
            minimax_payload={"seed": 42, "layout": dummy_layout},
            denoise_mask=torch.cat([torch.zeros(1, 1, 7, 8, 8), torch.ones(1, 1, 30, 8, 8)], dim=2),
        )
        self.assertEqual(seen_t_steps[0][0], 37)
        self.assertEqual(seen_t_steps[1][:3], (38, 38, 0.0))
        self.assertEqual(res_late[0].shape[2], 37)

    def test_late_lock_tail_capstone_schedule_and_value(self):
        sigmas_8 = torch.tensor([1.0, 0.985, 0.968, 0.947, 0.923, 0.880, 0.780, 0.500, 0.0], dtype=torch.float32)
        for idx in range(4):
            self.assertFalse(_is_late_lock_step(float(sigmas_8[idx]), {"sample_sigmas": sigmas_8}))
        for idx in range(4, 8):
            self.assertTrue(_is_late_lock_step(float(sigmas_8[idx]), {"sample_sigmas": sigmas_8}))
        self.assertFalse(_is_late_lock_step(0.98, {}))
        self.assertTrue(_is_late_lock_step(0.85, {}))

        capstone = torch.full((1, 24, 1, 8, 8), 2.25)
        prefix = torch.full((1, 24, 12, 8, 8), 0.5)
        wrapper = make_anchor_sink_diffusion_wrapper(
            clean_video_prefix=prefix,
            prefix_steps=7,
            tail_noise_aug=0.0,
            tail_capstone_latent=capstone,
            late_lock_ratio=0.5,
        )
        vx = torch.randn(1, 24, 12, 8, 8)
        ax = torch.randn(1, 32, 2, 40)
        dm = torch.cat([torch.zeros(1, 1, 7, 8, 8), torch.ones(1, 1, 5, 8, 8)], dim=2)
        captured = {}

        def _cap_exec(eff_x, timestep, context, topts, minimax_payload=None, denoise_mask=None, **kw):
            captured["vx"] = eff_x[0].clone()
            captured["dm"] = denoise_mask.clone()
            out_v = torch.arange(eff_x[0].shape[2], dtype=torch.float32).view(1, 1, -1, 1, 1).expand_as(eff_x[0]).clone()
            return [out_v, eff_x[1].clone()]

        out = wrapper(
            _cap_exec,
            [vx, ax],
            torch.tensor([float(sigmas_8[6]) * 1000.0]),
            torch.zeros(1, 4, 16),
            transformer_options={"sample_sigmas": sigmas_8},
            minimax_payload={"seed": 7},
            denoise_mask=dm,
        )
        self.assertEqual(captured["vx"].shape[2], 13)
        self.assertTrue(torch.allclose(captured["vx"][:, :, 12:13], capstone, atol=0.015))
        self.assertTrue(torch.equal(captured["dm"][:, :, 12:13], torch.zeros(1, 1, 1, 8, 8)))
        self.assertEqual(out[0].shape[2], 12)
        self.assertEqual(float(out[0][0, 0, -1, 0, 0]), 11.0)

    def test_in_loop_spectral_clamp_one_sided_phase_final_step_skip_and_persistence(self):
        torch.manual_seed(17)
        root_v = torch.randn(1, 24, 22, 8, 8) * 0.4
        baseline = extract_root_spectral_baseline(root_v, source_start_step=0)
        self.assertIsNotNone(baseline)
        for key in ("hf_rms_p0", "hf_rms_p14", "ch_std_p0", "ch_std_p14"):
            self.assertEqual(tuple(baseline[key].shape), (1, 24, 1, 1, 1))

        # Persistence roundtrip through encode_state / decode_state
        tensors, meta = encode_state({
            "minimax_video_start_step": 0,
            "minimax_audio_start_tick": 0,
            "minimax_global_origin_frame": 85,
            ROOT_SPECTRAL_BASELINE_KEY: baseline,
        })
        restored = decode_state(tensors, meta)
        self.assertIn(ROOT_SPECTRAL_BASELINE_KEY, restored)
        for key in ("hf_rms_p0", "hf_rms_p14", "ch_std_p0", "ch_std_p14"):
            self.assertTrue(torch.allclose(restored[ROOT_SPECTRAL_BASELINE_KEY][key], baseline[key]))

        # Construct x_t and velocity such that x0 = x_t - sigma * v has severe HF burn on generated tail
        sigmas_8 = torch.tensor([1.0, 0.988, 0.973, 0.952, 0.923, 0.878, 0.800, 0.632, 0.0], dtype=torch.float32)
        sigma_mid = 0.632  # step 7 is last step; test step 6 (sigma=0.800) as mid-step
        sigma_active = float(sigmas_8[6])
        prefix_steps = 7
        x0_clean = torch.randn(1, 24, 17, 8, 8) * 0.25
        # Inject strong spatial HF checkerboard overshoot only in generated tail
        grid_y, grid_x = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
        checker = (((grid_y + grid_x) % 2).float() * 2.0 - 1.0).view(1, 1, 1, 8, 8)
        x0_burned = x0_clean.clone()
        x0_burned[:, :, prefix_steps:] = x0_burned[:, :, prefix_steps:] + 1.5 * checker

        eps = torch.randn_like(x0_burned)
        x_t = sigma_active * eps + (1.0 - sigma_active) * x0_burned
        vel_burned = (x_t - x0_burned) / sigma_active

        vel_fixed = clamp_x0_spectral_envelope_in_loop(
            video_x=x_t,
            video_vel=vel_burned,
            sigma_v=sigma_active,
            prefix_steps=prefix_steps,
            root_baseline=baseline,
            transformer_options={"sample_sigmas": sigmas_8},
            strength=0.65,
        )
        # Prefix velocity stays bit-exact; generated x0 HF energy strictly decreases
        self.assertTrue(torch.equal(vel_fixed[:, :, :prefix_steps], vel_burned[:, :, :prefix_steps]))
        x0_after = x_t[:, :, prefix_steps:] - sigma_active * vel_fixed[:, :, prefix_steps:]
        hf_before = (x0_burned[:, :, prefix_steps:] - x0_burned[:, :, prefix_steps:].mean(dim=(-2, -1), keepdim=True)).pow(2).mean()
        hf_after = (x0_after - x0_after.mean(dim=(-2, -1), keepdim=True)).pow(2).mean()
        self.assertLess(float(hf_after), float(hf_before))

        # One-sided: low-HF flat x0 (below root ceiling) must stay untouched
        x0_quiet = torch.zeros_like(x0_clean) + 0.05
        x_t_q = sigma_active * eps + (1.0 - sigma_active) * x0_quiet
        vel_q = (x_t_q - x0_quiet) / sigma_active
        vel_q_out = clamp_x0_spectral_envelope_in_loop(
            video_x=x_t_q,
            video_vel=vel_q,
            sigma_v=sigma_active,
            prefix_steps=prefix_steps,
            root_baseline=baseline,
            transformer_options={"sample_sigmas": sigmas_8},
            strength=0.80,
        )
        self.assertTrue(torch.allclose(vel_q_out, vel_q, atol=1e-5))

        # Final denoising step (sigma_next == 0.0) must be strictly skipped
        vel_final = clamp_x0_spectral_envelope_in_loop(
            video_x=x_t,
            video_vel=vel_burned,
            sigma_v=sigma_mid,
            prefix_steps=prefix_steps,
            root_baseline=baseline,
            transformer_options={"sample_sigmas": sigmas_8},
            strength=0.80,
        )
        self.assertTrue(torch.equal(vel_final, vel_burned))

    def test_dit_feature_guard_context_hf_damp_adain_and_patch_dedup(self):
        torch.manual_seed(23)
        patcher = _DummyModelPatcher()
        # Simulate an existing third-party double_block patch (e.g. Fun ControlNet) on block 32
        third_party_calls = []

        def third_party_patch(args, extra_args):
            third_party_calls.append(args["img"].shape)
            return extra_args["original_block"](args)

        patcher.model_options["transformer_options"]["patches_replace"] = {
            "dit": {("double_block", 32): third_party_patch}
        }

        # Re-attaching must dedup our patch while preserving third-party patch
        attach_dit_feature_guard_patches(patcher, prefix_steps=5, strength=0.6, skip_first=False)
        attach_dit_feature_guard_patches(patcher, prefix_steps=5, strength=0.6, skip_first=False)
        dit_map = patcher.model_options["transformer_options"]["patches_replace"]["dit"]
        for b_idx in FEATURE_GUARD_BLOCK_INDICES:
            self.assertIn(("double_block", b_idx), dit_map)
        self.assertIs(dit_map[("double_block", 32)].previous, third_party_patch)
        self.assertTrue(patcher.model_options["transformer_options"]["minimax_h3_feature_guard_active"])

        # Synthetic packed sequence: text(4), ref_img(16), video(10 frames * 16 tokens = 160) -> seq=180, D=32
        lat_h, lat_w = 8, 8  # hp=4, wp=4 -> 16 tokens/frame
        latent_t = 10
        frame_tokens = 16
        layout = types.SimpleNamespace(
            signature=(4, latent_t, lat_h, lat_w, 40),
            segments=[(0, 4, "text"), (4, 20, "ref_img"), (20, 180, "video")],
        )
        h = torch.randn(180, 32) * 0.5
        # Make clean ref_img centered near 0.0 (std ~0.3) and drifted generated frames shifted by +3.0
        h[4:20] = torch.randn(16, 32) * 0.3
        # Add checkerboard spatial HF onto prefix steps 0..4 (tokens 20..100)
        gy, gx = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij")
        chk = (((gy + gx) % 2).float() * 2.0 - 1.0).reshape(16, 1)
        h[20:100] = chk.repeat(5, 32) * 2.0
        # Shift generated frames 5..9 (tokens 100..180)
        h[100:180] = torch.randn(80, 32) * 0.8 + 3.0

        text_before = h[0:4].clone()
        ref_before = h[4:20].clone()
        gen_before = h[100:180].clone()
        prefix_hf_before = float(h[20:100].pow(2).mean())

        block32_patch = dit_map[("double_block", 32)]
        out = block32_patch(
            {"img": h, "layout": layout, "transformer_options": {"minimax_h3_feature_guard_active": True}},
            {"original_block": lambda a: {"img": a["img"]}},
        )
        h_out = out["img"]
        # Third-party patch still ran; text & ref_img untouched; prefix HF damped;
        # cross-framing ref_img must NOT pull global mean/std onto generated frames!
        self.assertEqual(len(third_party_calls), 1)
        self.assertTrue(torch.equal(h_out[0:4], text_before))
        self.assertTrue(torch.equal(h_out[4:20], ref_before))
        self.assertLess(float(h_out[20:100].pow(2).mean()), prefix_hf_before)
        self.assertTrue(torch.equal(h_out[100:180], gen_before))

        # Fixed Shot Keystone (skip_first=True): same-framing slot 0 stays sharp, slots 1..4 HF-damped,
        # and generated frames get one-sided contrast cap (never amplified) + gentle mean pull toward slot 0.
        attach_dit_feature_guard_patches(patcher, prefix_steps=5, strength=0.6, skip_first=True)
        h_ks = torch.randn(180, 32) * 0.3
        h_ks[20:36] = torch.randn(16, 32) * 0.25  # clean slot 0 (lower std)
        h_ks[36:100] = chk.repeat(4, 32) * 2.0    # slots 1..4 with HF spots
        h_ks[100:180] = torch.randn(80, 32) * 1.2 + 3.0  # over-contrasted & shifted gen frames
        slot0_before = h_ks[20:36].clone()
        slots14_hf_before = float(h_ks[36:100].pow(2).mean())
        gen_std_before = float(h_ks[100:180].std())
        gen_mean_before = float(h_ks[100:180].mean().abs())
        ks_patch = patcher.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 32)]
        h_ks_out = ks_patch(
            {"img": h_ks, "layout": layout, "transformer_options": {"minimax_h3_feature_guard_active": True}},
            {"original_block": lambda a: {"img": a["img"]}},
        )["img"]
        self.assertTrue(torch.equal(h_ks_out[20:36], slot0_before))
        self.assertLess(float(h_ks_out[36:100].pow(2).mean()), slots14_hf_before)
        self.assertLess(float(h_ks_out[100:180].std()), gen_std_before)
        self.assertLess(float(h_ks_out[100:180].mean().abs()), gen_mean_before)

        # Removing patches restores third-party patch cleanly
        remove_dit_feature_guard_patches(patcher)
        dit_after = patcher.model_options["transformer_options"]["patches_replace"]["dit"]
        self.assertIs(dit_after[("double_block", 32)], third_party_patch)
        self.assertNotIn(("double_block", CONTEXT_HF_DAMP_BLOCK_INDICES[0]), dit_after)
        self.assertFalse(patcher.model_options["transformer_options"]["minimax_h3_feature_guard_active"])

    def test_applier_wires_spectral_clamp_and_feature_guard_in_off_and_keystone_modes(self):
        cfg_node = nodes.MiniMaxPrefixCacheConfigNode()
        (cfg_off,) = cfg_node.create_config(
            cache_mode="Native Masked AV (Recommended)",
            continuation_frames="22",
            anchor_sink_mode="Off (Default)",
            tail_noise_aug=0.0,
            spectral_clamp_strength=0.55,
            dit_feature_guard=0.50,
        )
        self.assertAlmostEqual(cfg_off.spectral_clamp_strength, 0.55)
        self.assertAlmostEqual(cfg_off.dit_feature_guard, 0.50)

        applier = nodes.MiniMaxPrefixCacheApplierNode()
        base_model = _DummyModelPatcher(diffusion_model=_DummyDiffusionModel(num_blocks=50))
        v1 = torch.randn(1, 24, 22, 8, 8)
        a1 = torch.randn(1, 32, 2, 120)
        seg1 = nodes.pack_av_latent(v1, a1)
        seg1["minimax_video_start_step"] = 0
        seg1["minimax_audio_start_tick"] = 0
        target = nodes.pack_av_latent(torch.zeros_like(v1), torch.zeros_like(a1))

        with mock.patch.object(nodes, "_require_native_masked_av_support", return_value=None):
            m_off, _, _, masked_off = applier.apply_cache(
                model=base_model,
                conditioning=[[torch.zeros(1, 4, 16), {}]],
                cache_config=cfg_off,
                context_latent=seg1,
                target_latent=target,
            )
        # Even in anchor_sink_mode=Off, both spectral clamp wrapper and DiT feature guard patches attach!
        self.assertIn(ROOT_SPECTRAL_BASELINE_KEY, masked_off)
        self.assertTrue(any("minimax_h3_anchor_sink" in d for d in m_off.wrappers.values()))
        self.assertTrue(m_off.model_options["transformer_options"].get("minimax_h3_feature_guard_active"))
        self.assertIn(
            ("double_block", LIGHTING_BLOCK_INDICES[0]),
            m_off.model_options["transformer_options"]["patches_replace"]["dit"],
        )

    def test_ref_img_lighting_balance_q_gen_only_and_applier_integration(self):
        # 1. q_range strictly isolates rebalancing to generated queries [q0:q1], leaving text/audio/prefix bit-exact
        torch.manual_seed(31)
        qb = torch.randn(1, 2, 20, 8)
        kb = torch.randn(1, 2, 20, 8)
        vb = torch.randn(1, 2, 20, 8)
        # Layout: text(0:2), ref_img(2:5), audio(5:8), prefix_video(8:13), gen_video(13:20)
        ki = torch.tensor([2, 3, 4], dtype=torch.long)
        ci = torch.tensor([8, 9, 10, 11, 12], dtype=torch.long)
        q_range = (13, 20)

        o_base = torch.nn.functional.scaled_dot_product_attention(qb, kb, vb)
        o_ref = _balanced_attention_group(qb, kb, vb, ki, ci, balance=1.8, q_range=q_range)
        # Non-gen queries (text, ref_img, audio, prefix) stay bit-exact untouched!
        self.assertTrue(torch.allclose(o_ref[:, :, :13], o_base[:, :, :13], atol=1e-5))
        # Gen video queries strictly move toward ref_img value output
        oK_gen = torch.nn.functional.scaled_dot_product_attention(qb[:, :, 13:20], kb[:, :, ki], vb[:, :, ki])
        self.assertLess(
            float((o_ref[:, :, 13:20] - oK_gen).pow(2).mean()),
            float((o_base[:, :, 13:20] - oK_gen).pow(2).mean()),
        )

        # 2. Applier wires ref_lighting_balance in moving-camera (Off / Origin 1f) mode
        cfg_node = nodes.MiniMaxPrefixCacheConfigNode()
        (cfg,) = cfg_node.create_config(
            cache_mode="Native Masked AV (Recommended)",
            continuation_frames="22",
            anchor_sink_mode="Off (Default)",
            ref_lighting_balance=1.7,
        )
        self.assertAlmostEqual(cfg.ref_lighting_balance, 1.7)

        diff_model = _DummyDiffusionModel(num_blocks=50)
        base_model = _DummyModelPatcher(diffusion_model=diff_model)
        v1 = torch.randn(1, 24, 22, 8, 8)
        a1 = torch.randn(1, 32, 2, 120)
        seg1 = nodes.pack_av_latent(v1, a1)
        seg1["minimax_video_start_step"] = 0
        seg1["minimax_audio_start_tick"] = 0
        target = nodes.pack_av_latent(torch.zeros_like(v1), torch.zeros_like(a1))

        applier = nodes.MiniMaxPrefixCacheApplierNode()
        with mock.patch.object(nodes, "_require_native_masked_av_support", return_value=None):
            m_ref, _, _, _ = applier.apply_cache(
                model=base_model,
                conditioning=[[torch.zeros(1, 4, 16), {}]],
                cache_config=cfg,
                context_latent=seg1,
                target_latent=target,
            )

        topts_out = m_ref.model_options["transformer_options"]
        self.assertTrue(topts_out.get("minimax_h3_ref_lighting_active"))
        self.assertFalse(topts_out.get("minimax_h3_keystone_active"))
        for b_idx in LIGHTING_BLOCK_INDICES:
            self.assertIn(f"diffusion_model.blocks.{b_idx}.attn.forward", m_ref.object_patches)

        # Run patched forward on layout WITH ref_img -> produces exact shape
        patched_fwd = m_ref.object_patches[f"diffusion_model.blocks.{LIGHTING_BLOCK_INDICES[0]}.attn.forward"]
        # text(4) + ref_img(16) + audio(10) + video(12 frames * 16 tokens = 192) = 222 tokens
        layout_with_ref = types.SimpleNamespace(
            signature=(4, 12, 8, 8, 5),
            segments=[(0, 4, "text"), (4, 20, "ref_img"), (20, 30, "audio"), (30, 222, "video")],
        )
        res_with_ref = patched_fwd(
            torch.randn(222, 16),
            transformer_options={
                "minimax_h3_ref_lighting_active": True,
                "minimax_h3_layout": layout_with_ref,
                "minimax_head_chunks": 2,
            },
        )
        self.assertEqual(res_with_ref.shape, (222, 16))

        # Run patched forward on layout WITHOUT ref_img or cond -> cleanly falls back to prev_fn (zeros)
        layout_no_ref = types.SimpleNamespace(
            signature=(4, 12, 8, 8, 5),
            segments=[(0, 4, "text"), (4, 14, "audio"), (14, 206, "video")],
        )
        res_no_ref = patched_fwd(
            torch.randn(206, 16),
            transformer_options={
                "minimax_h3_ref_lighting_active": True,
                "minimax_h3_layout": layout_no_ref,
            },
        )
        self.assertTrue(torch.equal(res_no_ref, torch.zeros(206, 16)))

    def test_v210_deep_sink_shift12_window_and_rgb_p90_calibration(self):
        # 1. Deep Sink 60s+ mode keeps constant sweet-spot RoPE gap even at 60s+ (1440 frames)
        deep_mode = "Deep Sink (60s+ 相对锚定)"
        self.assertIn(deep_mode, ANCHOR_SINK_MODES)
        self.assertTrue(is_deep_sink_mode(deep_mode))
        self.assertEqual(parse_anchor_sink_count(deep_mode), 1)
        v_root = torch.randn(1, 24, 37, 8, 8)
        bank = extract_sink_anchors(v_root, max_anchors=3)
        active, eff_origin = select_active_sink_anchors(
            bank,
            anchor_count=1,
            global_origin_frame=1440,
            target_frames=158,
            relative_gap_frames=DEEP_SINK_GAP_FRAMES,
        )
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["frame_index"], 0)
        self.assertEqual(eff_origin, DEEP_SINK_GAP_FRAMES)
        self.assertLess(eff_origin + 158, MAX_NATIVE_ROPE_FRAMES)

        # 2. Dual-anchor lighting index collection combines BOTH ref_img and root sink cond (ignoring local cond)
        layout_dual = types.SimpleNamespace(
            segments=[
                (0, 4, "text"),
                (4, 10, "cond"),      # ord=0 (root sink)
                (10, 16, "cond"),     # ord=1 (local guide - must be ignored)
                (16, 26, "ref_img"),  # character sheet ref
                (26, 46, "video"),
            ]
        )
        ki = _collect_ref_and_sink_indices(layout_dual, sink_cond_indices=(0,), device=torch.device("cpu"))
        self.assertEqual(ki.tolist(), list(range(4, 10)) + list(range(16, 26)))

        # 3. Shift-invariant spectral window activates mid-late steps even under shift_video=12.0 (15 steps)
        t_lin = torch.linspace(1.0, 0.0, 16)
        sigmas_shift12 = (12.0 * t_lin) / (1.0 + 11.0 * t_lin)
        weights = [
            _spectral_step_window_weight(float(sigmas_shift12[i]), {"sample_sigmas": sigmas_shift12})
            for i in range(15)
        ]
        # Steps 0..3 untouched, steps 6..12 strongly active, final step 14 strictly 0.0
        self.assertEqual(weights[0], 0.0)
        self.assertEqual(weights[14], 0.0)
        self.assertGreater(weights[9], 0.90)
        self.assertGreater(sum(1 for w in weights if w > 0.10), 6)

        # 4. 3D RGB p90 ridge subspace calibration corrects exposure/yellowing without mutating prefix or scene cuts
        torch.manual_seed(41)
        root_lat = torch.randn(1, 24, 22, 8, 8)
        baseline = extract_root_spectral_baseline(root_lat, source_start_step=0)
        self.assertIn("hf5_rms_p14", baseline)
        self.assertIn("rgb_p90_p14", baseline)

        # Simulate darkening (-0.08 R, -0.07 G, -0.10 B yellowing) on generated tail [7:]
        drifted = root_lat.clone()
        drifted[:, 9, 7:] -= 0.14
        drifted[:, 2, 7:] += 0.10
        prefix_before = drifted[:, :, :7].clone()
        p90_root, _ = _compute_rgb_p90_and_std(root_lat[:, :, 7:])
        p90_before, _ = _compute_rgb_p90_and_std(drifted[:, :, 7:])

        fixed = root_anchored_calibrate_video_latent(drifted, baseline, prefix_steps=7, strength=0.55)
        self.assertTrue(torch.equal(fixed[:, :, :7], prefix_before))
        p90_after, _ = _compute_rgb_p90_and_std(fixed[:, :, 7:])
        self.assertLess(float((p90_after - p90_root).norm()), float((p90_before - p90_root).norm()))

        # Genuine dark scene cut (>0.42 RGB jump) must bypass photometric spring automatically
        dark_cut = root_lat.clone()
        dark_cut[:, 9, 7:] -= 1.5
        p90_cut_before, _ = _compute_rgb_p90_and_std(dark_cut[:, :, 7:])
        cut_out = root_anchored_calibrate_video_latent(dark_cut, baseline, prefix_steps=7, strength=0.55)
        p90_cut_after, _ = _compute_rgb_p90_and_std(cut_out[:, :, 7:])
        self.assertTrue(torch.allclose(p90_cut_after, p90_cut_before, atol=0.02))

    def test_v220_framing_matched_deep_sink_and_p95_shadow_floor(self):
        # 1. 4-point bank spans wide (0), mid, and near-end close-up frames; Deep Sink picks framing-matched anchor
        v_root = torch.zeros(1, 24, 47, 8, 8)
        # Frame 0: wide bright background (+1.5 on luma ch9)
        v_root[:, 9, 0] = 1.5
        # Last phase-0 frame (step 45): close-up dark center subject (-1.5 center, +1.5 border)
        v_root[:, 9, 45] = 1.5
        v_root[:, 9, 45, 2:6, 2:6] = -1.5

        bank4 = extract_sink_anchors(v_root, max_anchors=4)
        self.assertEqual(len(bank4), 4)
        self.assertEqual(bank4[-1]["step_index"], 45)

        # Close-up seam frame -> must match step 45 (close-up), NOT frame 0 (wide)!
        closeup_seam = v_root[:, :, 45:46].clone() + 0.05
        active_cu, eff_cu = select_active_sink_anchors(
            bank4,
            anchor_count=1,
            global_origin_frame=600,
            target_frames=158,
            relative_gap_frames=DEEP_SINK_GAP_FRAMES,
            reference_latent=closeup_seam,
        )
        self.assertEqual(eff_cu, DEEP_SINK_GAP_FRAMES)
        self.assertEqual(active_cu[0]["frame_index"], 0)
        self.assertEqual(active_cu[0]["source_frame_index"], bank4[-1]["frame_index"])
        self.assertTrue(torch.equal(active_cu[0]["latent"], bank4[-1]["latent"]))

        # Wide seam frame -> must match frame 0 (wide)!
        wide_seam = v_root[:, :, 0:1].clone()
        active_w, _ = select_active_sink_anchors(
            bank4,
            anchor_count=1,
            global_origin_frame=600,
            target_frames=158,
            relative_gap_frames=DEEP_SINK_GAP_FRAMES,
            reference_latent=wide_seam,
        )
        self.assertEqual(active_w[0]["source_frame_index"], 0)

        # 2. Baseline stores rgb_p95 & y_p15 and lifts crushed shadows without touching highlights
        torch.manual_seed(55)
        root_lat = torch.randn(1, 24, 22, 8, 8)
        baseline = extract_root_spectral_baseline(root_lat, source_start_step=0)
        self.assertIn("rgb_p95_p14", baseline)
        self.assertIn("y_p15_p14", baseline)

        crushed = root_lat.clone()
        # Push only dark pixels (ch9 < 0) further down on generated tail [7:]
        dark_mask = crushed[:, 9:10, 7:] < 0.0
        crushed[:, 9:10, 7:] = torch.where(dark_mask, crushed[:, 9:10, 7:] - 0.5, crushed[:, 9:10, 7:])
        fixed = root_anchored_calibrate_video_latent(crushed, baseline, prefix_steps=7, strength=0.55)
        # Shadow floor lifted back toward root
        self.assertGreater(float(fixed[:, 9, 7:][dark_mask[:, 0]].mean()), float(crushed[:, 9, 7:][dark_mask[:, 0]].mean()))


if __name__ == "__main__":
    unittest.main()
