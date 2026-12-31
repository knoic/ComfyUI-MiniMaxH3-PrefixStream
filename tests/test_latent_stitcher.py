"""Unit tests for P0 multi-window latent concatenation and continuous chunked AV VAE decode."""

import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
import torch.nn.functional as F

_repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

import nodes
from engine.clip_bin_manager import load_clip_asset, rebuild_project_index, save_clip_asset
from engine.clip_bin_api import get_project_clips_api
from engine.h3_grid import FRAME_PER_TOKEN, latent_steps_to_pixel_frames
from pipeline.latent_stitcher import (
    decode_audio_chunked,
    decode_video_continuous,
    load_clip_bin_lineage_latents,
    stitch_latent_chain,
)


class _DummyVideoVAE:
    def __init__(self, noncausal=False):
        self.calls = []
        self.first_stage_model = types.SimpleNamespace(noncausal=noncausal)

    def decode(self, v):
        self.calls.append(tuple(v.shape))
        frames = latent_steps_to_pixel_frames(int(v.shape[2]))
        return torch.zeros((1, frames, 16, 16, 3), dtype=torch.float32)


class _ConvAudioVAE:
    """Finite-receptive-field 1D conv decoder mimicking BigVGAN boundary behavior."""

    audio_sample_rate = 32000

    def __init__(self, samples_per_tick=8):
        self.samples_per_tick = samples_per_tick
        self.calls = []
        g = torch.Generator().manual_seed(7)
        self.kernel = torch.randn(1, 32, 7, generator=g) * 0.1

    def decode(self, a):
        # a: [B, 32, 2, T]
        self.calls.append(tuple(a.shape))
        b, c, s, t = a.shape
        x = a.permute(0, 2, 1, 3).reshape(b * s, c, t).float()
        # Two stacked 1D convs -> receptive field radius = 6 ticks (well inside halo=16)
        y = F.conv1d(x, self.kernel, padding=3)
        y = F.conv1d(y.repeat(1, c, 1), self.kernel, padding=3)
        # Upsample by samples_per_tick and return ComfyUI [B, samples, channels] layout
        y = y.repeat_interleave(self.samples_per_tick, dim=-1).reshape(b, s, t * self.samples_per_tick)
        return y.movedim(1, -1)


class TestLatentStitcher(unittest.TestCase):
    def _make_chained_windows(self, window_steps=37, overlap_steps=12, count=3):
        # 37 steps = 124 frames, 12 steps = 39 frames, audio ticks = 207 / overlap 65
        audio_ticks = int(round(latent_steps_to_pixel_frames(window_steps) * 40.0 / 24.0))
        overlap_frames = latent_steps_to_pixel_frames(overlap_steps)
        overlap_audio = int(round(overlap_frames * 40.0 / 24.0))

        g = torch.Generator().manual_seed(123)
        windows = []
        prev_v = None
        prev_a = None
        for idx in range(count):
            v = torch.randn(1, 24, window_steps, 4, 4, generator=g)
            a = torch.randn(1, 32, 2, audio_ticks, generator=g)
            if prev_v is not None:
                v[:, :, :overlap_steps] = prev_v[:, :, -overlap_steps:]
                a[..., :overlap_audio] = prev_a[..., -overlap_audio:]
            lat = nodes.pack_av_latent(v, a)
            lat["minimax_video_start_step"] = 0
            lat["minimax_audio_start_tick"] = 0
            if idx > 0:
                lat["minimax_prefix_frames"] = overlap_frames
            windows.append(lat)
            prev_v, prev_a = v, a
        return windows, overlap_frames, overlap_audio

    def test_three_window_latent_stitch_exact_geometry_and_values(self):
        windows, overlap_frames, overlap_audio = self._make_chained_windows(37, 12, 3)
        v_all, a_all, summary = stitch_latent_chain(windows, default_overlap_frames=overlap_frames)

        # 37 + 25 + 25 = 87 steps -> 5*17 + 2 -> 17*17 + 5 = 294 frames
        self.assertEqual(tuple(v_all.shape), (1, 24, 87, 4, 4))
        self.assertEqual(summary["total_video_steps"], 87)
        self.assertEqual(summary["total_video_frames"], 294)
        self.assertEqual(summary["window_count"], 3)

        # Check exact tensor continuity across window boundaries
        v0, a0 = nodes._unpack_latent(windows[0])
        v1, a1 = nodes._unpack_latent(windows[1])
        v2, a2 = nodes._unpack_latent(windows[2])
        self.assertTrue(torch.equal(v_all[:, :, :37], v0))
        self.assertTrue(torch.equal(v_all[:, :, 37:62], v1[:, :, 12:]))
        self.assertTrue(torch.equal(v_all[:, :, 62:87], v2[:, :, 12:]))

        expected_a_ticks = a0.shape[-1] + (a1.shape[-1] - overlap_audio) + (a2.shape[-1] - overlap_audio)
        self.assertEqual(a_all.shape[-1], expected_a_ticks)
        self.assertTrue(torch.equal(a_all[..., :a0.shape[-1]], a0))

    def test_clip_bin_lineage_auto_stitch_and_stale_start_fallback(self):
        temp_dir = tempfile.mkdtemp(prefix="minimax_latent_chain_")
        old_fp = sys.modules.get("folder_paths")
        old_env = os.environ.get("MINIMAX_CLIP_BIN_DIR")
        os.environ["MINIMAX_CLIP_BIN_DIR"] = temp_dir
        try:
            dummy_fp = types.ModuleType("folder_paths")
            dummy_fp.get_output_directory = lambda: temp_dir
            sys.modules["folder_paths"] = dummy_fp

            windows, _, _ = self._make_chained_windows(17, 7, 3)  # 56f windows, 22f overlap
            prev_id = None
            last_id = None
            for idx, w in enumerate(windows):
                v, a = nodes._unpack_latent(w)
                meta, *_ = save_clip_asset(
                    project_name="ChainProj",
                    video_tensor=v,
                    audio_tensor=a,
                    images=None,
                    shot_tag=f"Shot {idx + 1}",
                    parent_clip_id=prev_id,
                )
                prev_id = meta.clip_id
                last_id = meta.clip_id

            loaded = load_clip_bin_lineage_latents("", last_id)
            self.assertEqual(len(loaded), 3)

            # Exporting with a stale start_clip_id from another branch must safely fall back to full chain
            v_vae = _DummyVideoVAE()
            a_vae = _ConvAudioVAE(samples_per_tick=8)
            exporter = nodes.MiniMaxClipBinLineageDecodeNode()
            images, audio, total_frames, _ = exporter.export_lineage(
                video_vae=v_vae,
                lineage='{"project": "ChainProj", "start_clip_id": "nonexistent_branch_clip", "end_clip_id": "' + last_id + '"}',
                audio_vae=a_vae,
                audio_chunk_core_ticks=64,
                audio_chunk_halo_ticks=16,
            )
            # 17 + 10 + 10 = 37 steps -> 124 frames
            self.assertEqual(total_frames, 124)
            self.assertEqual(images.shape[0], 124)
            self.assertIsNotNone(audio)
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

    def test_chunked_audio_decode_matches_full_decode_without_boundary_error(self):
        g = torch.Generator().manual_seed(99)
        audio_latent = torch.randn(1, 32, 2, 200, generator=g)

        vae_full = _ConvAudioVAE(samples_per_tick=8)
        full_out = decode_audio_chunked(
            vae_full, audio_latent, core_ticks=256, halo_ticks=32, global_normalize=False
        )
        self.assertEqual(len(vae_full.calls), 1)

        vae_chunked = _ConvAudioVAE(samples_per_tick=8)
        chunked_out = decode_audio_chunked(
            vae_chunked, audio_latent, core_ticks=64, halo_ticks=16, global_normalize=False
        )
        self.assertGreater(len(vae_chunked.calls), 1)
        self.assertEqual(chunked_out["waveform"].shape, full_out["waveform"].shape)
        max_err = (chunked_out["waveform"] - full_out["waveform"]).abs().max().item()
        self.assertLess(max_err, 1e-5)

    def test_mixed_overlap_auto_detection_without_metadata(self):
        # Simulates real lineage mixing 22f (k=7) and 5f (k=2) overlaps with no prefix metadata
        g = torch.Generator().manual_seed(42)
        v0 = torch.randn(1, 24, 37, 4, 4, generator=g)
        v1 = torch.randn(1, 24, 27, 4, 4, generator=g)
        v1[:, :, :7] = v0[:, :, -7:]  # 22f overlap
        v2 = torch.randn(1, 24, 22, 4, 4, generator=g)
        v2[:, :, :2] = v1[:, :, -2:]  # 5f overlap

        v_all, _, summary = stitch_latent_chain(
            [{"samples": v0}, {"samples": v1}, {"samples": v2}],
            default_overlap_frames=39,
        )
        self.assertEqual(summary["windows"][1]["overlap_frames"], 22)
        self.assertEqual(summary["windows"][2]["overlap_frames"], 5)
        self.assertEqual(v_all.shape[2], 37 + (27 - 7) + (22 - 2))

    def test_phase_mismatch_raises_clear_error(self):
        v0 = torch.zeros(1, 24, 37, 4, 4)
        v1 = torch.zeros(1, 24, 37, 4, 4)
        with self.assertRaises(ValueError) as ctx:
            stitch_latent_chain([{"samples": v0}, {"samples": v1}], default_overlap_frames=10)
        self.assertIn("5-token phase mismatch", str(ctx.exception))

    def test_lineage_decode_node_single_clip_with_leading_and_trailing_halo(self):
        temp_dir = tempfile.mkdtemp(prefix="minimax_halo_export_")
        old_fp = sys.modules.get("folder_paths")
        old_env = os.environ.get("MINIMAX_CLIP_BIN_DIR")
        os.environ["MINIMAX_CLIP_BIN_DIR"] = temp_dir
        try:
            dummy_fp = types.ModuleType("folder_paths")
            dummy_fp.get_output_directory = lambda: temp_dir
            sys.modules["folder_paths"] = dummy_fp

            # 3 chained clips: 17 steps (56f) each with 7-step (22f) overlap
            windows, _, _ = self._make_chained_windows(17, 7, 3)
            clip_ids = []
            prev_id = None
            for idx, w in enumerate(windows):
                v, a = nodes._unpack_latent(w)
                meta, *_ = save_clip_asset(
                    project_name="HaloProj",
                    video_tensor=v,
                    audio_tensor=a,
                    images=None,
                    shot_tag=f"Shot {idx + 1}",
                    parent_clip_id=prev_id,
                    continuation_state={"minimax_prefix_frames": 22 if idx > 0 else 0},
                )
                prev_id = meta.clip_id
                clip_ids.append(meta.clip_id)

            # Export ONLY middle clip (clip_ids[1]) via TreePicker.lineage -> LineageDecodeNode
            picker = nodes.MiniMaxClipBinTreePickerNode()
            picked = picker.pick_clip(
                project_name="HaloProj",
                clip_selection=clip_ids[1],
                export_start_clip_id=clip_ids[1],
            )["result"]
            lineage_json = picked[5]

            v_vae = _DummyVideoVAE()
            a_vae = _ConvAudioVAE(samples_per_tick=8)
            exporter = nodes.MiniMaxClipBinLineageDecodeNode()
            images, audio, total_frames, report = exporter.export_lineage(
                video_vae=v_vae,
                lineage=lineage_json,
                audio_vae=a_vae,
                use_context_halo=True,
                audio_chunk_core_ticks=64,
                audio_chunk_halo_ticks=16,
            )
            # Middle clip has 56f total, 22f leading prefix -> 34 new frames
            self.assertEqual(total_frames, 34)
            self.assertEqual(images.shape[0], 34)
            # Full previous clip (17 steps) + clip 1 body (10 steps) + 5 trailing halo steps from child = 32 steps!
            self.assertEqual(v_vae.calls[0][2], 32)
            self.assertIn("lead_crop=56f", report)
            self.assertIn("tail_halo=5v/", report)
            self.assertIsNotNone(audio)
            self.assertEqual(audio["sample_rate"], 32000)

            # Also verify 5f-overlap single-clip export brings full previous clip (17 + 15 = 32 steps, lead_crop=56f)
            windows_5f, _, _ = self._make_chained_windows(17, 2, 2)  # 56f each, 5f (2 steps) overlap
            ids_5f = []
            p_id = None
            for idx, w in enumerate(windows_5f):
                v, a = nodes._unpack_latent(w)
                m5, *_ = save_clip_asset(
                    project_name="Halo5fProj",
                    video_tensor=v,
                    audio_tensor=a,
                    images=None,
                    shot_tag=f"S{idx + 1}",
                    parent_clip_id=p_id,
                )
                p_id = m5.clip_id
                ids_5f.append(m5.clip_id)

            v_vae_5f = _DummyVideoVAE()
            a_vae_5f = _ConvAudioVAE(samples_per_tick=8)
            imgs_5f, aud_5f, f_5f, rep_5f = exporter.export_lineage(
                video_vae=v_vae_5f,
                lineage=f'{{"project": "Halo5fProj", "start_clip_id": "{ids_5f[1]}", "end_clip_id": "{ids_5f[1]}"}}',
                audio_vae=a_vae_5f,
                use_context_halo=True,
                audio_chunk_core_ticks=64,
                audio_chunk_halo_ticks=32,
            )
            # 56f - 5f overlap = 51 new frames; decoded with full previous clip (17) + new body (15) = 32 latent steps!
            self.assertEqual(f_5f, 51)
            self.assertEqual(imgs_5f.shape[0], 51)
            self.assertEqual(v_vae_5f.calls[0][2], 32)
            self.assertIn("lead_crop=56f", rep_5f)
            self.assertIsNotNone(aud_5f)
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

    def test_context_av_vae_decode_node_initial_and_continuation(self):
        windows, _, _ = self._make_chained_windows(17, 2, 2)  # 56f each, 5f (2 steps) overlap
        decoder = nodes.MiniMaxContextAVVAEDecodeNode()

        # Case 1: Initial clip (prev_latent=None) -> decodes 17 steps, keeps all 56 frames
        v_vae_init = _DummyVideoVAE()
        a_vae_init = _ConvAudioVAE(samples_per_tick=8)
        imgs_init, aud_init, total_init = decoder.decode_with_context(
            video_vae=v_vae_init,
            curr_latent=windows[0],
            audio_vae=a_vae_init,
            prev_latent=None,
        )
        self.assertEqual(total_init, 56)
        self.assertEqual(imgs_init.shape[0], 56)
        self.assertEqual(v_vae_init.calls[0][2], 17)
        self.assertIsNotNone(aud_init)

        # Case 2: Continuation clip (prev_latent=windows[0]) -> merges full prev (17) + new body (15) = 32 steps,
        # crops full prev (56f) and outputs exact 51 new frames + synced audio
        v_vae_cont = _DummyVideoVAE()
        a_vae_cont = _ConvAudioVAE(samples_per_tick=8)
        imgs_cont, aud_cont, total_cont = decoder.decode_with_context(
            video_vae=v_vae_cont,
            curr_latent=windows[1],
            audio_vae=a_vae_cont,
            prev_latent=windows[0],
        )
        self.assertEqual(total_cont, 51)
        self.assertEqual(imgs_cont.shape[0], 51)
        self.assertEqual(v_vae_cont.calls[0][2], 32)
        self.assertIsNotNone(aud_cont)
        self.assertEqual(aud_cont["sample_rate"], 32000)

        # Case 3: Passing prev_latent via clip_context bus works identically
        v_vae_bus = _DummyVideoVAE()
        imgs_bus, _, total_bus = decoder.decode_with_context(
            video_vae=v_vae_bus,
            curr_latent=windows[1],
            audio_vae=None,
            prev_latent=None,
            clip_context={"project_name": "BusProj", "clip_id": "clip_0", "prev_latent": windows[0], "lineage": ""},
        )
        self.assertEqual(total_bus, 51)
        self.assertEqual(imgs_bus.shape[0], 51)
        self.assertEqual(v_vae_bus.calls[0][2], 32)

    def test_explicit_prefix_metadata_wins_over_high_l1_shot_change(self):
        # 8-clip Safe Native chain (72 steps = 243f each, 39f / 12-step overlap) with completely
        # independent random latents (L1 >> 0.05) simulating shot-to-shot camera cuts.
        g = torch.Generator().manual_seed(2026)
        windows = []
        for idx in range(8):
            v = torch.randn(1, 24, 72, 4, 4, generator=g)
            a = torch.randn(1, 32, 2, 405, generator=g)
            lat = nodes.pack_av_latent(v, a)
            lat["minimax_video_start_step"] = 0
            lat["minimax_audio_start_tick"] = 0
            if idx > 0:
                lat["minimax_prefix_frames"] = 39
            windows.append(lat)

        v_all, a_all, summary = stitch_latent_chain(windows, default_overlap_frames=0)
        # 72 + 7 * (72 - 12) = 492 steps -> 243 + 7 * 204 = 1671 frames
        self.assertEqual(v_all.shape[2], 492)
        self.assertEqual(summary["total_video_frames"], 1671)
        self.assertEqual(a_all.shape[-1], 405 + 7 * (405 - 65))

        # Single-clip Context AV VAE Decode must also merge prev_latent and output 204 frames
        decoder = nodes.MiniMaxContextAVVAEDecodeNode()
        v_vae = _DummyVideoVAE()
        a_vae = _ConvAudioVAE(samples_per_tick=8)
        imgs, aud, total = decoder.decode_with_context(
            video_vae=v_vae,
            curr_latent=windows[1],
            audio_vae=a_vae,
            prev_latent=windows[0],
        )
        self.assertEqual(total, 204)
        self.assertEqual(imgs.shape[0], 204)
        self.assertEqual(v_vae.calls[0][2], 132)
        self.assertIsNotNone(aud)

    def test_mixed_legacy_and_new_lineage_infers_fallback_overlap(self):
        # Simulates Issue #5 Project 2: Shots 1-3 are legacy Safe Native clips without
        # minimax_prefix_frames (high L1 shot cuts), followed by Shot 4 with minimax_prefix_frames=39.
        temp_dir = tempfile.mkdtemp(prefix="minimax_mixed_legacy_")
        old_fp = sys.modules.get("folder_paths")
        old_env = os.environ.get("MINIMAX_CLIP_BIN_DIR")
        os.environ["MINIMAX_CLIP_BIN_DIR"] = temp_dir
        try:
            dummy_fp = types.ModuleType("folder_paths")
            dummy_fp.get_output_directory = lambda: temp_dir
            sys.modules["folder_paths"] = dummy_fp

            g = torch.Generator().manual_seed(999)
            prev_id = None
            last_id = None
            for idx in range(4):
                v = torch.randn(1, 24, 72, 4, 4, generator=g)
                a = torch.randn(1, 32, 2, 405, generator=g)
                state = {"minimax_prefix_frames": 39} if idx == 3 else {}
                meta, *_ = save_clip_asset(
                    project_name="MixedLegacyProj",
                    video_tensor=v,
                    audio_tensor=a,
                    images=None,
                    shot_tag=f"Shot {idx + 1}",
                    parent_clip_id=prev_id,
                    save_video=False,
                    continuation_state=state,
                )
                prev_id = meta.clip_id
                last_id = meta.clip_id

            exporter = nodes.MiniMaxClipBinLineageDecodeNode()
            images, audio, total_frames, _ = exporter.export_lineage(
                video_vae=_DummyVideoVAE(),
                lineage='{"project": "MixedLegacyProj", "start_clip_id": "", "end_clip_id": "' + last_id + '"}',
                audio_vae=_ConvAudioVAE(samples_per_tick=8),
                audio_chunk_core_ticks=64,
                audio_chunk_halo_ticks=16,
            )
            # 243 + 3 * 204 = 855 frames
            self.assertEqual(total_frames, 855)
            self.assertEqual(images.shape[0], 855)
            self.assertIsNotNone(audio)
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

    def test_adaptive_audio_latent_crossfade_blends_only_divergent_seams(self):
        v0 = torch.randn(1, 24, 37, 2, 2)
        v1 = torch.randn(1, 24, 37, 2, 2)
        a0 = torch.zeros(1, 32, 2, 207)
        a1 = torch.ones(1, 32, 2, 207)
        w0 = nodes.pack_av_latent(v0, a0)
        w1 = nodes.pack_av_latent(v1, a1)
        w1["minimax_prefix_frames"] = 39  # 65 audio ticks overlap

        _, a_all, _ = stitch_latent_chain([w0, w1])
        # Earlier ticks of a0 stay 0, body of a1 stays 1, 4-tick seam smoothly rises in (0, 1)
        self.assertTrue(torch.all(a_all[..., :203] == 0))
        self.assertTrue(torch.all(a_all[..., 207:] == 1))
        seam = a_all[0, 0, 0, 203:207]
        self.assertTrue(torch.all((seam > 0.0) & (seam < 1.0)))
        self.assertTrue(torch.all(seam[1:] > seam[:-1]))

    def test_two_sided_second_clip_regeneration_and_shared_export(self):
        class TokenVideoVAE(_DummyVideoVAE):
            def decode(self, v):
                self.calls.append(tuple(v.shape))
                spans = torch.tensor([FRAME_PER_TOKEN[k % 5] for k in range(v.shape[2])])
                frames = v[0, 0, :, 0, 0].repeat_interleave(spans)
                return frames.view(1, -1, 1, 1, 1).expand(-1, -1, 2, 2, 3).contiguous()

        class CapturingAudioVAE(_ConvAudioVAE):
            def decode(self, a):
                self.latent = a.clone()
                return super().decode(a)

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(sys.modules, {
            "folder_paths": types.SimpleNamespace(get_output_directory=lambda: temp_dir),
        }), patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": temp_dir}):
            project = "Bridge"

            def save(tag, value, steps, parent=None, cut=None, bridge_links=None):
                frames = latent_steps_to_pixel_frames(steps)
                v = torch.full((1, 24, steps, 2, 2), value)
                a = torch.full((1, 32, 2, round(frames * 40 / 24)), value)
                if parent:
                    # Archived heads deliberately disagree with previous clips.
                    v[:, :, :7] = 0.8
                    a[..., :37] = 0.8
                meta, _, _ = save_clip_asset(
                    v, a, None, project_name=project, shot_tag=tag, parent_clip_id=parent, save_video=False,
                    continuation_state={"minimax_prefix_frames": 22} if parent else None,
                    parent_end_steps=cut, parent_end_frames=latent_steps_to_pixel_frames(cut) if cut else None,
                    bridge_links=bridge_links,
                )
                return meta.clip_id

            root = save("Original 1", 0.01, 22)
            old_second = save("Original 2", 0.02, 17, root, cut=17)
            shared = save("Original 3", 0.03, 17, old_second, cut=12)
            originals = {3: shared}
            for idx in range(4, 13):
                originals[idx] = save(f"Original {idx}", idx / 100.0, 17, originals[idx - 1])
            endpoint = originals[12]

            picker = nodes.MiniMaxClipBinTreePickerNode()
            settings = {"project": project, "left_clip_id": root, "original_clip_id": old_second, "rejoin_clip_id": shared}
            source, _, _, _, _, _, context, _, _ = picker.pick_clip(
                project_name=project, clip_selection=root, bridge_selection=json.dumps(settings),
            )["result"]
            target = nodes.pack_av_latent(torch.zeros(1, 24, 2, 2, 2), torch.zeros(1, 32, 2, 8))
            with patch.object(nodes, "_require_native_masked_av_support"):
                _, _, _, masked = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                    object(), [], context_latent=source, target_latent=target,
                )
            v, a = nodes._unpack_latent(masked)
            vm, am = nodes._unpack_latent({"samples": masked["noise_mask"]})
            self.assertEqual(v.shape[2], 18)
            self.assertEqual(a.shape[-1], 100)
            self.assertEqual(vm[0, 0, :, 0, 0].tolist(), [0] * 7 + [1] * 5 + [0] * 6)
            self.assertEqual(am[0, 0, 0].tolist(), [0] * 37 + [1] * 28 + [0] * 35)
            self.assertTrue(torch.all(v[:, :, :7] == 0.01))
            self.assertTrue(torch.all(a[..., :37] == 0.01))
            self.assertTrue(torch.all(v[:, :, 12:] == 0.03))
            self.assertTrue(torch.all(a[..., 65:] == 0.03))

            # Simulate the sampler writing only where the two masks permit it.
            sampled = nodes.pack_av_latent(torch.where(vm == 1, 0.9, v), torch.where(am == 1, 0.9, a), masked)
            preview, preview_audio, preview_frames = nodes.MiniMaxContextAVVAEDecodeNode().decode_with_context(
                TokenVideoVAE(), sampled, audio_vae=CapturingAudioVAE(800), clip_context=context,
            )
            self.assertEqual(preview_frames, 17)
            self.assertTrue(torch.all(preview == 0.9))
            self.assertEqual(preview_audio["waveform"].shape[-1], round(17 * 32000 / 24))
            new_second = nodes.MiniMaxClipBinSaverNode().save_clip(
                sampled, clip_context=context, shot_tag="New 2", save_video=False,
            )["result"][0]
            saved_v, saved_a, _, _, saved_meta = load_clip_asset(project, new_second)
            self.assertEqual((saved_v.shape[2], saved_a.shape[-1], saved_meta["frames"]), (12, 65, 17))
            self.assertEqual(saved_meta["parent_end_steps"], 17)
            self.assertEqual(load_clip_asset(project, shared)[-1]["parent_clip_id"], old_second)
            # Rebuild the index to prove the merge is persisted in the new take's metadata.
            rebuild_project_index(project)
            clips = {c["clip_id"]: c for c in get_project_clips_api(project)["clips"]}
            self.assertEqual(clips[shared]["merge_parent_clip_ids"], [new_second])

            decoder = nodes.MiniMaxClipBinLineageDecodeNode()
            original_payload = picker.pick_clip(project_name=project, clip_selection=endpoint)["result"][5]
            original, _, original_frames, _ = decoder.export_lineage(TokenVideoVAE(), original_payload)
            route = {"merge_clip_id": shared, "replacement_clip_id": new_second}
            payload = picker.pick_clip(project_name=project, clip_selection=endpoint,
                                       export_replacement=json.dumps(route))["result"][5]
            video_vae = TokenVideoVAE()
            audio_vae = CapturingAudioVAE(800)
            edited, _, frames, report = decoder.export_lineage(
                video_vae, payload, audio_vae=audio_vae, audio_chunk_core_ticks=9999,
            )
            root_end, shared_start = 56, 73
            self.assertEqual(frames, original_frames)
            self.assertEqual(len(video_vae.calls), 1)
            self.assertTrue(torch.equal(edited[:root_end], original[:root_end]))
            self.assertTrue(torch.all(edited[root_end:shared_start] == 0.9))
            self.assertTrue(torch.equal(edited[shared_start:], original[shared_start:]))
            self.assertTrue(torch.all(audio_vae.latent[..., 93:121] == 0.9))
            self.assertTrue(torch.all(audio_vae.latent[..., 121:126] == 0.03))
            self.assertIn("12 clip(s)", report)
            self.assertNotIn("cut)", report)
            self.assertNotIn(new_second, [c["clip_id"] for c in load_clip_bin_lineage_latents(project, endpoint)])

            from_shared = json.loads(payload)
            from_shared["start_clip_id"] = shared
            suffix, _, _, _ = decoder.export_lineage(TokenVideoVAE(), json.dumps(from_shared), use_context_halo=False)
            self.assertTrue(torch.equal(suffix, edited[shared_start:]))
            invalid = {**json.loads(payload), "replacement_clip_id": root}
            with self.assertRaisesRegex(ValueError, "merge route is no longer available"):
                decoder.export_lineage(TokenVideoVAE(), json.dumps(invalid))

            new_ninth = save("New 9", 0.7, 17, originals[8], bridge_links={
                "original_clip_id": originals[9], "rejoin_clip_id": originals[10],
                "bridge_rejoin_overlap_frames": 22, "prefix_frames": 22,
            })
            choices = {shared: new_second, originals[10]: new_ninth}
            combined_payload = picker.pick_clip(
                project_name=project, clip_selection=endpoint,
                export_replacement=json.dumps({"project": project, "replacements": choices}),
            )["result"][5]
            self.assertEqual(json.loads(combined_payload)["replacements"], choices)
            both_vae = TokenVideoVAE()
            both_audio_vae = CapturingAudioVAE(800)
            both, _, both_frames, _ = decoder.export_lineage(
                both_vae, combined_payload, audio_vae=both_audio_vae, audio_chunk_core_ticks=9999,
            )
            expected = edited.clone()
            expected[original == 0.09] = 0.7
            self.assertTrue(torch.any(original == 0.09))
            self.assertTrue(torch.equal(both, expected))
            self.assertEqual(both_frames, original_frames)
            self.assertEqual(len(both_vae.calls), 1)
            self.assertTrue(torch.any(both_audio_vae.latent == 0.9))
            self.assertTrue(torch.any(both_audio_vae.latent == 0.7))

            # A later choice is remembered by the picker but is outside an earlier export endpoint.
            early_payload = {**json.loads(combined_payload), "end_clip_id": shared}
            early, _, _, _ = decoder.export_lineage(TokenVideoVAE(), json.dumps(early_payload))
            self.assertTrue(torch.equal(early, both[:early.shape[0]]))

    def test_mid_clip_branched_lineage_decode_and_trailing_halo_guard(self):
        temp_dir = tempfile.mkdtemp(prefix="minimax_mid_branch_")
        old_fp = sys.modules.get("folder_paths")
        old_env = os.environ.get("MINIMAX_CLIP_BIN_DIR")
        os.environ["MINIMAX_CLIP_BIN_DIR"] = temp_dir
        try:
            dummy_fp = types.ModuleType("folder_paths")
            dummy_fp.get_output_directory = lambda: temp_dir
            sys.modules["folder_paths"] = dummy_fp

            g = torch.Generator().manual_seed(321)
            # Parent: 37 steps = 124f, 207 audio ticks
            v0 = torch.randn(1, 24, 37, 4, 4, generator=g)
            a0 = torch.randn(1, 32, 2, 207, generator=g)
            meta0, *_ = save_clip_asset(
                project_name="MidBranchProj",
                video_tensor=v0,
                audio_tensor=a0,
                images=None,
                shot_tag="Root",
                save_video=False,
            )

            # Branch A: full-tail continuation (22f overlap -> 37 + 30 = 67 steps = 226f)
            v_a = torch.randn(1, 24, 37, 4, 4, generator=g)
            v_a[:, :, :7] = v0[:, :, -7:]
            a_a = torch.randn(1, 32, 2, 207, generator=g)
            a_a[..., :37] = a0[..., -37:]
            meta_a, *_ = save_clip_asset(
                project_name="MidBranchProj",
                video_tensor=v_a,
                audio_tensor=a_a,
                images=None,
                shot_tag="BranchA_Full",
                parent_clip_id=meta0.clip_id,
                save_video=False,
                continuation_state={"minimax_prefix_frames": 22},
            )

            # Branch B: mid-clip cut at 22 steps (73f, 122 audio ticks) + 30 new steps = 52 steps (175f)
            v_b = torch.randn(1, 24, 37, 4, 4, generator=g)
            v_b[:, :, :7] = v0[:, :, 15:22]
            a_b = torch.randn(1, 32, 2, 207, generator=g)
            a_b[..., :37] = a0[..., 85:122]
            meta_b, *_ = save_clip_asset(
                project_name="MidBranchProj",
                video_tensor=v_b,
                audio_tensor=a_b,
                images=None,
                shot_tag="BranchB_Cut",
                parent_clip_id=meta0.clip_id,
                parent_end_steps=22,
                parent_end_frames=73,
                save_video=False,
                continuation_state={"minimax_prefix_frames": 22},
            )

            exporter = nodes.MiniMaxClipBinLineageDecodeNode()
            # 1. Exporting Branch B truncates Root to 22 steps (73f) + 30 new steps = 52 steps (175f)
            img_b, aud_b, total_b, _ = exporter.export_lineage(
                video_vae=_DummyVideoVAE(),
                lineage='{"project": "MidBranchProj", "start_clip_id": "", "end_clip_id": "' + meta_b.clip_id + '"}',
                audio_vae=_ConvAudioVAE(samples_per_tick=8),
                use_context_halo=True,
            )
            self.assertEqual(total_b, 175)
            self.assertEqual(img_b.shape[0], 175)
            self.assertIsNotNone(aud_b)

            # Verify stitched latent matches truncated parent + Branch B body exactly
            loaded_b = load_clip_bin_lineage_latents("MidBranchProj", meta_b.clip_id)
            stitched_v, stitched_a, _ = stitch_latent_chain(loaded_b)
            self.assertEqual(tuple(stitched_v.shape), (1, 24, 52, 4, 4))
            self.assertTrue(torch.equal(stitched_v[:, :, :22], v0[:, :, :22]))
            self.assertTrue(torch.equal(stitched_v[:, :, 22:], v_b[:, :, 7:]))
            self.assertEqual(stitched_a.shape[-1], 122 + (207 - 37))

            # 2. Exporting Branch B alone with leading context halo crops exact truncated parent (73f)
            img_b_single, _, total_b_single, _ = exporter.export_lineage(
                video_vae=_DummyVideoVAE(),
                lineage='{"project": "MidBranchProj", "start_clip_id": "' + meta_b.clip_id + '", "end_clip_id": "' + meta_b.clip_id + '"}',
                audio_vae=_ConvAudioVAE(samples_per_tick=8),
                use_context_halo=True,
            )
            self.assertEqual(total_b_single, 102)
            self.assertEqual(img_b_single.shape[0], 102)

            # 3. Exporting Branch A still exports full Root + Branch A (226f)
            img_a, _, total_a, _ = exporter.export_lineage(
                video_vae=_DummyVideoVAE(),
                lineage='{"project": "MidBranchProj", "start_clip_id": "", "end_clip_id": "' + meta_a.clip_id + '"}',
                use_context_halo=True,
            )
            self.assertEqual(total_a, 226)
            self.assertEqual(img_a.shape[0], 226)

            # 4. Multi-scene timeline: BranchA followed by Scene2 (Shot 3 -> Shot 4 across scene_cut)
            from pipeline.latent_stitcher import decode_clip_bin_lineage_range

            v_s2_root = torch.randn(1, 24, 37, 4, 4, generator=g)
            a_s2_root = torch.randn(1, 32, 2, 207, generator=g)
            meta_s2_1, *_ = save_clip_asset(
                project_name="MidBranchProj",
                video_tensor=v_s2_root,
                audio_tensor=a_s2_root,
                images=None,
                shot_tag="Scene2_Root",
                parent_clip_id=meta_a.clip_id,
                link_type="scene_cut",
                save_video=False,
            )
            v_s2_cont = torch.randn(1, 24, 37, 4, 4, generator=g)
            v_s2_cont[:, :, :7] = v_s2_root[:, :, -7:]
            a_s2_cont = torch.randn(1, 32, 2, 207, generator=g)
            a_s2_cont[..., :37] = a_s2_root[..., -37:]
            meta_s2_2, *_ = save_clip_asset(
                project_name="MidBranchProj",
                video_tensor=v_s2_cont,
                audio_tensor=a_s2_cont,
                images=None,
                shot_tag="Scene2_Cont",
                parent_clip_id=meta_s2_1.clip_id,
                link_type="continue",
                save_video=False,
                continuation_state={"minimax_prefix_frames": 22},
            )

            class _CountingVideoVAE(_DummyVideoVAE):
                def __init__(self):
                    super().__init__()
                    self.calls = []

                def decode(self, samples):
                    self.calls.append(tuple(samples.shape))
                    return super().decode(samples)

            counting_vae = _CountingVideoVAE()
            scene_imgs, scene_aud, scene_report = decode_clip_bin_lineage_range(
                project_name="MidBranchProj",
                end_clip_id=meta_s2_2.clip_id,
                video_vae=counting_vae,
                audio_vae=_ConvAudioVAE(samples_per_tick=8),
                use_context_halo=True,
            )
            # Must decode Scene 1 and Scene 2 in separate VAE passes (never cross-scene latent stitch)
            self.assertGreaterEqual(len(counting_vae.calls), 2)
            self.assertTrue(all(call_shape[2] <= 67 for call_shape in counting_vae.calls))
            self.assertEqual(scene_report["scene_count"], 2)
            self.assertEqual(scene_report["scene_cut_count"], 1)
            self.assertEqual(scene_report["window_count"], 4)
            self.assertEqual(scene_imgs.shape[0], 226 + 226)
            self.assertTrue(torch.equal(scene_imgs[:226], img_a))
            self.assertIsNotNone(scene_aud)

            # Starting sub-range inside Scene 2 must NOT invoke Scene 1 leading halo across the cut
            counting_sub_vae = _CountingVideoVAE()
            sub_imgs, _, sub_report = decode_clip_bin_lineage_range(
                project_name="MidBranchProj",
                end_clip_id=meta_s2_2.clip_id,
                video_vae=counting_sub_vae,
                start_clip_id=meta_s2_1.clip_id,
                use_context_halo=True,
            )
            self.assertEqual(sub_report["scene_count"], 1)
            self.assertEqual(sub_report["scene_cut_count"], 0)
            self.assertEqual(sub_imgs.shape[0], 226)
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

    def test_tail_context_continuation_cross_branch_root_loop_and_cut(self):
        import json
        import types
        from unittest.mock import patch
        import nodes
        from engine.clip_bin_api import get_project_clips_api
        from engine.clip_bin_manager import load_clip_asset, rebuild_project_index, save_clip_asset
        from engine.h3_grid import KVCacheConfig, latent_steps_to_pixel_frames

        class TokenVideoVAE:
            def __init__(self):
                self.calls = []

            def decode(self, samples):
                self.calls.append(tuple(samples.shape))
                frames = []
                for step in range(samples.shape[2]):
                    count = 1 if step % 5 == 0 else 4
                    frame = samples[0, 0, step, :, :].unsqueeze(0).unsqueeze(-1).repeat(count, 1, 1, 3)
                    frames.append(frame)
                return torch.cat(frames, dim=0)

        class CapturingAudioVAE:
            def __init__(self, samples_per_tick=800):
                self.samples_per_tick = samples_per_tick
                self.latent = None

            def decode(self, latent):
                self.latent = latent.clone()
                ticks = latent.shape[-1]
                return torch.ones((1, 2, ticks * self.samples_per_tick), dtype=torch.float32)

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(sys.modules, {
            "folder_paths": types.SimpleNamespace(get_output_directory=lambda: temp_dir),
        }), patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": temp_dir}):
            project = "TailConnectProj"

            def save(tag, value, steps, parent=None):
                frames = latent_steps_to_pixel_frames(steps)
                v = torch.full((1, 24, steps, 2, 2), value)
                a = torch.full((1, 32, 2, round(frames * 40 / 24)), value)
                meta, _, _ = save_clip_asset(
                    v, a, None, project_name=project, shot_tag=tag, parent_clip_id=parent, save_video=False,
                    continuation_state={"minimax_prefix_frames": 22} if parent else None,
                )
                return meta.clip_id

            branch_a = save("Shot 201", 0.11, 22)
            root_b = save("Root B", 0.21, 22)
            shot_17 = save("Shot 17", 0.31, 22, root_b)
            shot_18 = save("Shot 18", 0.41, 22, shot_17)

            picker = nodes.MiniMaxClipBinTreePickerNode()
            cfg = KVCacheConfig(rolling_frames=22)

            # 1. Cross-branch head-to-tail into a continuation clip (Shot 201 -> Bridge -> Shot 17)
            tc_req = {"mode": "tail_connect", "project": project, "left_clip_id": branch_a, "rejoin_clip_id": shot_17}
            source, _, _, _, _, _, context, _, _ = picker.pick_clip(
                project_name=project, clip_selection=branch_a, bridge_selection=json.dumps(tc_req),
            )["result"]
            target = nodes.pack_av_latent(torch.zeros(1, 24, 17, 2, 2), torch.zeros(1, 32, 2, 93))
            self.assertFalse(source["minimax_bridge_context"]["is_loop"])
            with patch.object(nodes, "_require_native_masked_av_support"):
                _, _, _, masked = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                    object(), [], cache_config=cfg, context_latent=source, target_latent=target,
                )
            v, a = nodes._unpack_latent(masked)
            vm, am = nodes._unpack_latent({"samples": masked["noise_mask"]})
            # Left = 7 steps (22f), body = 10 steps (34f) -> keep_steps = 17 (phase 2 == Shot 17 post-prefix phase), right = 7 steps (25f capped <= 50% of 51f)
            self.assertEqual(v.shape[2], 24)
            self.assertEqual(vm[0, 0, :, 0, 0].tolist(), [0] * 7 + [1] * 10 + [0] * 7)
            self.assertTrue(torch.all(v[:, :, :7] == 0.11))
            self.assertTrue(torch.all(v[:, :, 17:] == 0.31))

            sampled = nodes.pack_av_latent(torch.where(vm == 1, 0.77, v), torch.where(am == 1, 0.77, a), masked)
            preview, _, preview_frames = nodes.MiniMaxContextAVVAEDecodeNode().decode_with_context(
                TokenVideoVAE(), sampled, audio_vae=CapturingAudioVAE(800), clip_context=context,
            )
            self.assertEqual(preview_frames, 34)
            self.assertTrue(torch.all(preview == 0.77))

            bridge_id = nodes.MiniMaxClipBinSaverNode().save_clip(
                sampled, clip_context=context, shot_tag="Bridge 17", save_video=False,
            )["result"][0]
            rebuild_project_index(project)
            clips = {c["clip_id"]: c for c in get_project_clips_api(project)["clips"]}
            self.assertEqual(clips[shot_17]["merge_parent_clip_ids"], [bridge_id])
            self.assertIsNone(clips[bridge_id]["bridge_original_clip_id"])
            self.assertEqual(clips[bridge_id]["bridge_rejoin_clip_id"], shot_17)

            # Export stitched cross-branch timeline: Shot 201 -> Bridge 17 -> Shot 17 -> Shot 18
            route = {"project": project, "replacements": {shot_17: bridge_id}}
            payload = picker.pick_clip(
                project_name=project, clip_selection=shot_18, export_replacement=json.dumps(route),
            )["result"][5]
            vae_cross = TokenVideoVAE()
            stitched, _, total_f, report = nodes.MiniMaxClipBinLineageDecodeNode().export_lineage(
                vae_cross, payload, audio_vae=CapturingAudioVAE(800), audio_chunk_core_ticks=9999,
            )
            self.assertEqual(len(vae_cross.calls), 1)
            self.assertIn("4 clip(s)", report)
            self.assertTrue(torch.any(stitched == 0.11))
            self.assertTrue(torch.any(stitched == 0.77))
            self.assertTrue(torch.any(stitched == 0.31))
            self.assertTrue(torch.any(stitched == 0.41))
            self.assertFalse(torch.any(stitched == 0.21))

            # 2. Head-to-tail into a ROOT clip (Shot 201 -> Bridge Root -> Root B, right_phase == 0, overlap == 0)
            root_req = {"mode": "tail_connect", "project": project, "left_clip_id": branch_a, "rejoin_clip_id": root_b}
            src_r, _, _, _, _, _, ctx_r, _, _ = picker.pick_clip(
                project_name=project, clip_selection=branch_a, bridge_selection=json.dumps(root_req),
            )["result"]
            with patch.object(nodes, "_require_native_masked_av_support"):
                _, _, _, masked_r = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                    object(), [], cache_config=cfg, context_latent=src_r, target_latent=target,
                )
            vr, ar = nodes._unpack_latent(masked_r)
            vmr, amr = nodes._unpack_latent({"samples": masked_r["noise_mask"]})
            # target=17 snaps down to keep_steps=15 (phase 0 == Root B phase 0!), right_steps=11 (35f capped <= 50% of 73f)
            self.assertEqual(masked_r["minimax_bridge"]["keep_steps"], 15)
            self.assertEqual(masked_r["minimax_bridge"]["bridge_rejoin_overlap_frames"], 0)
            self.assertEqual(vr.shape[2], 26)
            self.assertEqual(vmr[0, 0, :, 0, 0].tolist(), [0] * 7 + [1] * 8 + [0] * 11)
            sampled_r = nodes.pack_av_latent(torch.where(vmr == 1, 0.66, vr), torch.where(amr == 1, 0.66, ar), masked_r)
            bridge_root_id = nodes.MiniMaxClipBinSaverNode().save_clip(
                sampled_r, clip_context=ctx_r, shot_tag="Bridge RootB", save_video=False,
            )["result"][0]
            route_r = {"project": project, "replacements": {root_b: bridge_root_id}}
            payload_r = picker.pick_clip(
                project_name=project, clip_selection=root_b, export_replacement=json.dumps(route_r),
            )["result"][5]
            vae_root = TokenVideoVAE()
            stitched_r, _, _, _ = nodes.MiniMaxClipBinLineageDecodeNode().export_lineage(
                vae_root, payload_r, audio_vae=CapturingAudioVAE(800), audio_chunk_core_ticks=9999,
            )
            self.assertEqual(len(vae_root.calls), 1)
            self.assertTrue(torch.any(stitched_r == 0.11))
            self.assertTrue(torch.any(stitched_r == 0.66))
            self.assertTrue(torch.any(stitched_r == 0.21))

            # 3. Seamless self-loop (Shot 201 -> Loop -> Shot 201) + branch_cut_frames allowed
            loop_req = {"mode": "tail_connect", "project": project, "left_clip_id": branch_a, "rejoin_clip_id": branch_a}
            src_l, _, _, _, _, _, ctx_l, _, _ = picker.pick_clip(
                project_name=project, clip_selection=branch_a, branch_cut_frames=56, bridge_selection=json.dumps(loop_req),
            )["result"]
            self.assertTrue(src_l["minimax_bridge_context"]["is_loop"])
            with patch.object(nodes, "_require_native_masked_av_support"):
                _, _, _, masked_l = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                    object(), [], cache_config=cfg, context_latent=src_l, target_latent=target,
                )
            vl, al = nodes._unpack_latent(masked_l)
            vml, aml = nodes._unpack_latent({"samples": masked_l["noise_mask"]})
            sampled_l = nodes.pack_av_latent(torch.where(vml == 1, 0.55, vl), torch.where(aml == 1, 0.55, al), masked_l)
            loop_id = nodes.MiniMaxClipBinSaverNode().save_clip(
                sampled_l, clip_context=ctx_l, shot_tag="Loop 201", save_video=False,
            )["result"][0]
            clips_after = {c["clip_id"]: c for c in get_project_clips_api(project)["clips"]}
            self.assertEqual(clips_after[loop_id]["bridge_rejoin_clip_id"], branch_a)
            # Self-loop must NOT create a cyclic merge_parent_clip_ids entry on branch_a
            self.assertNotIn(loop_id, clips_after[branch_a].get("merge_parent_clip_ids", []))

            # 4. Tail-only opening (Fresh Initial -> Root B, zero left context, frozen right tail)
            init_req = {"mode": "tail_connect", "project": project, "left_clip_id": "", "rejoin_clip_id": root_b}
            src_i, _, _, _, cid_i, _, ctx_i, _, _ = picker.pick_clip(
                project_name=project, mode="Force Initial (强制全新首段)", bridge_selection=json.dumps(init_req),
            )["result"]
            self.assertEqual(cid_i, "[INITIAL_GENERATION]")
            self.assertTrue(ctx_i.get("bridge_requested"))
            with patch.object(nodes, "_require_native_masked_av_support"):
                _, _, _, masked_i = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                    object(), [], cache_config=cfg, context_latent=src_i, target_latent=target,
                )
            vi, ai = nodes._unpack_latent(masked_i)
            vmi, ami = nodes._unpack_latent({"samples": masked_i["noise_mask"]})
            # Zero left context, 15 trainable body steps (phase 0 == Root B phase 0), 11 frozen right steps
            self.assertEqual(masked_i["minimax_bridge"]["keep_steps"], 15)
            self.assertEqual(masked_i["minimax_bridge"]["prefix_frames"], 0)
            self.assertEqual(vi.shape[2], 26)
            self.assertEqual(vmi[0, 0, :, 0, 0].tolist(), [1] * 15 + [0] * 11)
            self.assertTrue(torch.all(vi[:, :, 15:] == 0.21))
            sampled_i = nodes.pack_av_latent(torch.where(vmi == 1, 0.88, vi), torch.where(ami == 1, 0.88, ai), masked_i)
            prev_i, _, prev_i_frames = nodes.MiniMaxContextAVVAEDecodeNode().decode_with_context(
                TokenVideoVAE(), sampled_i, audio_vae=CapturingAudioVAE(800), clip_context=ctx_i,
            )
            self.assertEqual(prev_i_frames, latent_steps_to_pixel_frames(15))
            self.assertTrue(torch.all(prev_i == 0.88))
            opening_id = nodes.MiniMaxClipBinSaverNode().save_clip(
                sampled_i, clip_context=ctx_i, shot_tag="Prequel Root", save_video=False,
            )["result"][0]
            saved_opening_meta = load_clip_asset(project, opening_id)[-1]
            self.assertIsNone(saved_opening_meta["parent_clip_id"])
            self.assertEqual(saved_opening_meta["bridge_rejoin_clip_id"], root_b)
            # Export stitched timeline: Prequel Root -> Root B -> Shot 17 -> Shot 18
            route_i = {"project": project, "replacements": {root_b: opening_id}}
            payload_i = picker.pick_clip(
                project_name=project, clip_selection=shot_18, export_replacement=json.dumps(route_i),
            )["result"][5]
            vae_init = TokenVideoVAE()
            stitched_i, _, _, report_i = nodes.MiniMaxClipBinLineageDecodeNode().export_lineage(
                vae_init, payload_i, audio_vae=CapturingAudioVAE(800), audio_chunk_core_ticks=9999,
            )
            self.assertEqual(len(vae_init.calls), 1)
            self.assertIn("4 clip(s)", report_i)
            self.assertTrue(torch.any(stitched_i == 0.88))
            self.assertTrue(torch.any(stitched_i == 0.21))
            self.assertTrue(torch.any(stitched_i == 0.31))
            self.assertTrue(torch.any(stitched_i == 0.41))

    def test_loop_selector_checks_both_joins_and_keeps_whole_take(self):
        class TokenVAE:
            def decode(self, video):
                counts = torch.tensor([FRAME_PER_TOKEN[i % 5] for i in range(video.shape[2])])
                return video[0, :3].movedim(0, -1).repeat_interleave(counts, dim=0)

        def take(first, last):
            v = torch.full((1, 24, 32, 2, 2), 0.3)
            v[:, :, 12] = first
            v[:, :, 24] = last
            a = torch.full((1, 32, 2, 179), last)
            return dict(samples=(v, a), minimax_bridge=dict(
                is_loop=True, project="loop", left_clip_id="nine", rejoin_clip_id="one",
                prefix_frames=39, keep_steps=25, keep_ticks=142))

        selector = nodes.MiniMaxLoopTakeSelectorNode()
        a, b, c = take(.9, .3), take(.3, .9), take(.31, .31)
        selected, report = selector.select(TokenVAE(), a, b, c)
        self.assertIs(selected, c)
        self.assertIn("Selected C", report)
        b["minimax_bridge"]["rejoin_clip_id"] = "different"
        with self.assertRaisesRegex(ValueError, "same clips"):
            selector.select(TokenVAE(), a, b)

    def test_closed_loop_vae_halo_and_39f_right_context(self):
        import types
        from unittest.mock import patch
        from engine.clip_bin_manager import save_clip_asset
        from engine.h3_grid import latent_steps_to_pixel_frames
        from pipeline.latent_stitcher import decode_clip_bin_lineage_range, load_tail_connect_context

        class CapturingVideoVAE:
            def __init__(self):
                self.calls = []
                self.last_input = None

            def decode(self, samples):
                self.calls.append(tuple(samples.shape))
                self.last_input = samples.clone()
                frames = []
                for step in range(samples.shape[2]):
                    count = 1 if step % 5 == 0 else 4
                    frames.append(samples[0, 0, step:step + 1].unsqueeze(-1).repeat(count, 1, 1, 3))
                return torch.cat(frames, dim=0)

        class CapturingAudioVAE:
            def decode(self, latent):
                ticks = latent.shape[-1]
                return torch.ones((1, 2, ticks * 800), dtype=torch.float32)

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(sys.modules, {
            "folder_paths": types.SimpleNamespace(get_output_directory=lambda: temp_dir),
        }), patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": temp_dir}):
            project = "ClosedLoopProj"
            # Root: 27 steps (90 frames, 150 ticks)
            v0 = torch.full((1, 24, 27, 2, 2), 0.25)
            a0 = torch.full((1, 32, 2, 150), 0.25)
            m0, *_ = save_clip_asset(v0, a0, None, project_name=project, shot_tag="Root", save_video=False)

            # Loop clip: 12 overlap (39f) + 11 body = 23 steps -> total = 27 + 11 = 38? Wait: phase 0 needs +13 -> 25 steps -> 27 + 13 = 40 steps (phase 0)
            v1 = torch.full((1, 24, 25, 2, 2), 0.75)
            v1[:, :, :12] = v0[:, :, -12:]
            a1 = torch.full((1, 32, 2, 140), 0.75)
            a1[..., :65] = a0[..., -65:]
            m1, *_ = save_clip_asset(
                v1, a1, None, project_name=project, shot_tag="LoopEnd",
                parent_clip_id=m0.clip_id, save_video=False,
                continuation_state={"minimax_prefix_frames": 39},
                bridge_links={"prefix_frames": 39, "original_clip_id": None, "rejoin_clip_id": m0.clip_id, "bridge_rejoin_overlap_frames": 0},
            )

            # A later branch must not override the explicitly selected loop target.
            save_clip_asset(
                torch.full((1, 24, 27, 2, 2), 0.9), a0, None, project_name=project,
                parent_clip_id=m1.clip_id, shot_tag="Later", save_video=False,
                continuation_state={"minimax_prefix_frames": 39},
            )
            # Verify 90f root gets full 39f (12 steps, 65 ticks) right context
            tc = load_tail_connect_context(project, None, m0.clip_id, "")
            self.assertEqual(tc["right_frames"], 39)
            self.assertEqual(tc["right_video"].shape[2], 12)
            self.assertEqual(tc["right_audio"].shape[-1], 65)

            # Verify closed-loop decode wraps VAE input with [last 5 steps, 40 steps, first 5 steps] = 50 steps
            vae = CapturingVideoVAE()
            imgs, aud, report = decode_clip_bin_lineage_range(
                project_name=project,
                end_clip_id=m1.clip_id,
                video_vae=vae,
                audio_vae=CapturingAudioVAE(),
                use_context_halo=True,
                audio_chunk_core_ticks=9999,
            )
            self.assertEqual(len(vae.calls), 1)
            self.assertEqual(vae.calls[0][2], 5 + 40 + 5)
            self.assertEqual(report["lead_halo_video_frames"], 17)
            self.assertTrue(report["closed_loop"])
            self.assertFalse(report["loop_video_repaired"])
            self.assertEqual(report["tail_halo_video_steps"], 5)
            self.assertTrue(torch.all(vae.last_input[:, :, :5] == 0.75))
            self.assertTrue(torch.all(vae.last_input[:, :, -5:] == 0.25))
            expected_frames = latent_steps_to_pixel_frames(40)
            self.assertEqual(imgs.shape[0], expected_frames)
            self.assertTrue(torch.all(imgs[0] == 0.25))
            self.assertTrue(torch.all(imgs[-1] == 0.75))
            self.assertIsNotNone(aud)

    def test_closed_loop_missing_start_audio_preserves_audio_alignment(self):
        import types
        from unittest.mock import patch
        from engine.clip_bin_manager import save_clip_asset
        from pipeline.latent_stitcher import decode_clip_bin_lineage_range

        class CapturingVideoVAE:
            def decode(self, samples):
                frames = []
                for step in range(samples.shape[2]):
                    count = 1 if step % 5 == 0 else 4
                    frames.append(samples[0, 0, step:step + 1].unsqueeze(-1).repeat(count, 1, 1, 3))
                return torch.cat(frames, dim=0)

        class IndexedAudioVAE:
            def decode(self, latent):
                # Emit one value per tick repeated across 800 samples so truncation is visible.
                ticks = latent[0, 0, 0, :].float()
                return ticks.repeat_interleave(800).view(1, 1, -1).repeat(1, 2, 1)

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(sys.modules, {
            "folder_paths": types.SimpleNamespace(get_output_directory=lambda: temp_dir),
        }), patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": temp_dir}):
            project = "ClosedLoopNoStartAudio"
            # Root m0: 27 steps (90 frames), intentionally without audio latent.
            v0 = torch.full((1, 24, 27, 2, 2), 0.25)
            m0, *_ = save_clip_asset(v0, None, None, project_name=project, shot_tag="RootNoAud", save_video=False)

            # Loop m1: 12 overlap (39f) + 13 body = 25 steps -> total 40 steps (phase 0).
            v1 = torch.full((1, 24, 25, 2, 2), 0.75)
            v1[:, :, :12] = v0[:, :, -12:]
            a1_ticks = 150
            tick_ramp = torch.arange(1, a1_ticks + 1, dtype=torch.float32) / float(a1_ticks)
            a1 = tick_ramp.view(1, 1, 1, a1_ticks).repeat(1, 32, 2, 1)
            m1, *_ = save_clip_asset(
                v1, a1, None, project_name=project, shot_tag="LoopEnd",
                parent_clip_id=m0.clip_id, save_video=False,
                continuation_state={"minimax_prefix_frames": 39},
                bridge_links={"prefix_frames": 39, "original_clip_id": None, "rejoin_clip_id": m0.clip_id, "bridge_rejoin_overlap_frames": 0},
            )

            _, aud, report = decode_clip_bin_lineage_range(
                project_name=project,
                end_clip_id=m1.clip_id,
                video_vae=CapturingVideoVAE(),
                audio_vae=IndexedAudioVAE(),
                use_context_halo=True,
                audio_chunk_core_ticks=9999,
                global_audio_normalize=False,
            )
            _, aud_no_halo, _ = decode_clip_bin_lineage_range(
                project_name=project,
                end_clip_id=m1.clip_id,
                video_vae=CapturingVideoVAE(),
                audio_vae=IndexedAudioVAE(),
                use_context_halo=False,
                audio_chunk_core_ticks=9999,
                global_audio_normalize=False,
            )
            self.assertTrue(report["closed_loop"])
            self.assertIsNotNone(aud)
            self.assertIsNotNone(aud_no_halo)
            wav = aud["waveform"]
            self.assertTrue(torch.equal(wav, aud_no_halo["waveform"]))
            self.assertAlmostEqual(float(wav[0, 0, 0].item()), float(tick_ramp[0].item()), places=5)
            self.assertAlmostEqual(float(wav[0, 0, -1].item()), float(tick_ramp[-1].item()), places=5)

    def test_loop_seam_preserves_timing_and_interior(self):
        from pipeline.loop_seam import blend_loop_audio, repair_loop_video

        frames = torch.full((34, 16, 16, 3), 0.4)
        frames[-8:] += 0.04
        original = frames.clone()
        self.assertTrue(repair_loop_video(frames))
        self.assertLess((frames[-1] - frames[0]).abs().max(), 0.01)
        self.assertTrue(torch.equal(frames[7:-7], original[7:-7]))
        smooth = torch.linspace(0, 1, 34).reshape(-1, 1, 1, 1).repeat(1, 16, 16, 3)
        smooth = torch.cat((smooth, smooth.flip(0)))
        self.assertFalse(repair_loop_video(smooth))

        waveform = torch.zeros(1, 2, 9600)
        waveform[..., 4800:] = 1
        body = blend_loop_audio(waveform, 1600, 8000, 32000)
        self.assertEqual(body.shape[-1], 6400)
        self.assertLess((body[..., 0] - body[..., -1]).abs().max(), 0.001)
        self.assertTrue(torch.equal(body[..., 1280:-1280], waveform[..., 2880:6720]))


if __name__ == "__main__":
    unittest.main()
