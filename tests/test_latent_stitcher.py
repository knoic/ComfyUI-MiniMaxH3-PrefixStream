"""Unit tests for P0 multi-window latent concatenation and continuous chunked AV VAE decode."""

import os
import shutil
import sys
import tempfile
import types
import unittest
import torch
import torch.nn.functional as F

_repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

import nodes
from engine.clip_bin_manager import save_clip_asset
from engine.h3_grid import latent_steps_to_pixel_frames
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


if __name__ == "__main__":
    unittest.main()
