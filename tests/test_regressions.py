"""Regression coverage for storage boundaries, AV data loss and disk streaming."""
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nodes
from engine import clip_bin_manager as bins
from engine.clip_bin_api import update_clip_rating_api
from engine.cache_manager import KVCacheConfig
from pipeline.disk_stream import append_disk_clip
from pipeline.seam_protector import stitch_audio_waveforms


class AVRegressions(unittest.TestCase):
    def test_plain_video_batch_is_not_split_into_audio(self):
        samples = torch.zeros(3, 24, 37, 2, 2)
        video, audio = nodes._unpack_latent({"samples": samples})
        self.assertIs(video, samples)
        self.assertIsNone(audio)

    def test_initial_latent_and_audio_are_preserved(self):
        video = torch.randn(1, 24, 37, 2, 2)
        audio = torch.randn(1, 32, 2, 207)
        latent = nodes.pack_av_latent(video, audio)
        _, _, result = nodes.MiniMaxTrimPrefixLatentNode().trim(latent=latent, cache_config=KVCacheConfig())
        out_v, out_a = nodes._unpack_latent(result)
        self.assertTrue(torch.equal(video, out_v))
        self.assertTrue(torch.equal(audio, out_a))

    def test_audio_only_keeps_remaining_second(self):
        audio = {"waveform": torch.randn(1, 2, 64000), "sample_rate": 32000}
        _, out, _ = nodes.MiniMaxTrimPrefixLatentNode().trim(audio=audio, trim_frames=24)
        self.assertTrue(torch.equal(out["waveform"], audio["waveform"][..., 32000:]))

    def test_trim_uses_effective_prefix_instead_of_requested_length(self):
        latent = nodes.pack_av_latent(torch.zeros(1, 24, 37, 2, 2), torch.zeros(1, 32, 2, 207))
        latent.update(noise_mask="mask", minimax_prefix_frames=39)
        images, _, result = nodes.MiniMaxTrimPrefixLatentNode().trim(
            images=torch.zeros(124, 2, 2, 3), latent=latent, cache_config=KVCacheConfig(rolling_frames=90))
        self.assertEqual(images.shape[0], 85)
        self.assertEqual(nodes._unpack_latent(result)[0].shape[2], 25)

    def test_trim_entire_latent_and_discard_obsolete_mask(self):
        latent = nodes.pack_av_latent(torch.zeros(1, 24, 7, 2, 2), torch.zeros(1, 32, 2, 10))
        latent["noise_mask"] = "old mask"
        _, _, result = nodes.MiniMaxTrimPrefixLatentNode().trim(latent=latent, trim_frames=39)
        video, audio = nodes._unpack_latent(result)
        self.assertEqual(video.shape[2], 0)
        self.assertEqual(audio.shape[-1], 0)
        self.assertNotIn("noise_mask", result)

    def test_audio_mismatch_is_explicit(self):
        prev = {"waveform": torch.zeros(1, 2, 32000), "sample_rate": 32000}
        curr = {"waveform": torch.zeros(1, 2, 48000), "sample_rate": 48000}
        with self.assertRaisesRegex(ValueError, "sample rates"):
            stitch_audio_waveforms(prev, curr, 24)
        curr = {"waveform": torch.zeros(1, 1, 32000), "sample_rate": 32000}
        with self.assertRaisesRegex(ValueError, "channel"):
            stitch_audio_waveforms(prev, curr, 24)

    def test_audio_dtype_and_short_overlap(self):
        prev = {"waveform": torch.ones(1, 2, 32000, dtype=torch.float64), "sample_rate": 32000}
        curr = {"waveform": torch.ones(1, 2, 4), "sample_rate": 32000}
        out = stitch_audio_waveforms(prev, curr, 48, trim_frames=24)
        self.assertEqual(out["waveform"].shape[-1], 64000)
        self.assertEqual(out["waveform"].dtype, torch.float64)

    def test_decode_errors_are_not_empty_successes(self):
        vae = types.SimpleNamespace(decode=lambda _: (_ for _ in ()).throw(ValueError("bad weights")))
        with self.assertRaisesRegex(RuntimeError, "Video VAE"):
            nodes.MiniMaxSafeVAEDecodeNode().decode(vae, {"samples": torch.zeros(1, 24, 7, 2, 2)})
        with self.assertRaisesRegex(RuntimeError, "Audio VAE"):
            nodes.MiniMaxSafeVAEDecodeAudioNode().decode(vae, {"samples": torch.zeros(1, 32, 2, 40)})


class StorageRegressions(unittest.TestCase):
    def test_clip_bin_roundtrips_identity_and_temporal_origin(self):
        video = torch.randn(1, 24, 25, 2, 2)
        audio = torch.randn(1, 32, 2, 142)
        identity = torch.randn(1, 24, 1, 2, 2)
        state = dict(minimax_video_start_step=12, minimax_audio_start_tick=65,
                     minimax_identity_anchor=identity)
        state["minimax_identity_refs"] = [
            {"kind": "image", "latent": identity, "latent_h": 2, "latent_w": 2},
            {"kind": "image", "latent": identity + 1, "latent_h": 2, "latent_w": 2},
        ]
        meta, _, _ = bins.save_clip_asset(video, audio, None, "StateProject", save_video=False,
                                         continuation_state=state)
        _, _, _, _, loaded = bins.load_clip_asset("StateProject", meta.clip_id)
        self.assertEqual(loaded["minimax_video_start_step"], 12)
        self.assertEqual(loaded["minimax_audio_start_tick"], 65)
        self.assertTrue(torch.equal(loaded["minimax_identity_anchor"], identity))
        self.assertEqual(len(loaded["minimax_identity_refs"]), 2)
        self.assertTrue(torch.equal(loaded["minimax_identity_refs"][1]["latent"], identity + 1))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="minimax_regression_")
        folder_paths = types.ModuleType("folder_paths")
        folder_paths.get_output_directory = lambda: self.temp.name
        self.modules = patch.dict(sys.modules, {"folder_paths": folder_paths})
        self.modules.start()
        self.env = patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": self.temp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.modules.stop()
        self.temp.cleanup()

    def test_path_escape_rejected_without_deleting(self):
        outside = Path(self.temp.name, "outside")
        outside.mkdir()
        for clip_id in ("..", "../outside", "..\\outside", str(outside.resolve())):
            with self.subTest(clip_id=clip_id), patch.object(bins.shutil, "rmtree") as delete:
                with self.assertRaises(ValueError):
                    bins.delete_clip_asset("Project", clip_id)
                delete.assert_not_called()
        self.assertTrue(outside.is_dir())

    def test_linked_clip_rejected(self):
        project = bins.get_project_dir("Project")
        path = os.path.join(project, "clip_valid")
        realpath = os.path.realpath
        with patch.object(bins.os.path, "realpath", side_effect=lambda p: self.temp.name if p == path else realpath(p)):
            with self.assertRaisesRegex(ValueError, "Linked"):
                bins.get_clip_dir("Project", "clip_valid")

    def test_atomic_failure_preserves_old_index_and_raises(self):
        bins.save_project_index("Project", {"clips": [], "revision": 1})
        with patch.object(bins.os, "replace", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                bins.save_project_index("Project", {"clips": [], "revision": 2})
        self.assertEqual(bins.load_project_index("Project")["revision"], 1)
        self.assertFalse(list(Path(bins.get_project_dir("Project")).glob(".json_*")))

    def test_failed_delete_does_not_remove_index_entry(self):
        path = Path(bins.get_clip_dir("Project", "clip_valid"))
        path.mkdir()
        bins.save_project_index("Project", {"clips": [{"clip_id": "clip_valid"}]})
        with patch.object(bins.shutil, "rmtree", side_effect=PermissionError("locked")):
            self.assertFalse(bins.delete_clip_asset("Project", "clip_valid"))
        self.assertEqual(len(bins.load_project_index("Project")["clips"]), 1)

    def test_parallel_savers_and_rating_keep_all_assets(self):
        video = torch.zeros(1, 24, 2, 2, 2)
        image = torch.zeros(1, 8, 8, 3)
        def save(i):
            meta, _, _ = bins.save_clip_asset(video, None, image, "Project", shot_tag=str(i), save_video=False)
            self.assertTrue(update_clip_rating_api("Project", meta.clip_id, 5))
            return meta.clip_id
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            ids = list(pool.map(save, range(8)))
        clips = bins.load_project_index("Project")["clips"]
        self.assertEqual({c["clip_id"] for c in clips}, set(ids))
        self.assertTrue(all(c["rating"] == 5 for c in clips))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_disk_stream_appends_exports_and_checks_geometry(self):
        images = torch.zeros(12, 16, 16, 4)
        audio = {"waveform": torch.zeros(1, 2, 16000), "sample_rate": 32000}
        append_disk_clip("Project", "stream", images, audio)
        manifest, _, total = append_disk_clip("Project", "stream", images, audio, trim_frames=6)
        self.assertEqual(total, 18)
        _, output, _ = append_disk_clip("Project", "stream", None, export=True)
        probe = subprocess.run([shutil.which("ffprobe"), "-v", "error", "-count_frames", "-show_streams",
                                "-of", "json", output], capture_output=True, text=True, check=True)
        streams = json.loads(probe.stdout)["streams"]
        video = next(s for s in streams if s["codec_type"] == "video")
        self.assertEqual(int(video["nb_read_frames"]), 18)
        self.assertTrue(any(s["codec_type"] == "audio" for s in streams))
        with self.assertRaisesRegex(ValueError, "consistent"):
            append_disk_clip("Project", "stream", torch.zeros(12, 32, 16, 3), audio)
        self.assertEqual(json.loads(Path(manifest).read_text())["total_frames"], 18)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_disk_stream_failed_export_does_not_duplicate_clip_on_retry(self):
        images = torch.zeros(8, 16, 16, 3)
        audio = {"waveform": torch.zeros(1, 2, 10667), "sample_rate": 32000}
        with patch("pipeline.disk_stream.subprocess.run", side_effect=subprocess.CalledProcessError(1, ["ffmpeg"])):
            with self.assertRaises(subprocess.CalledProcessError):
                append_disk_clip("Project", "retry_stream", images, audio, export=True)

        stream_dir = Path(bins.get_project_dir("Project")) / ".streams" / "retry_stream"
        self.assertFalse((stream_dir / "manifest.json").exists())
        self.assertEqual(list(stream_dir.glob("segment_*.mkv")), [])

        manifest, output, total = append_disk_clip("Project", "retry_stream", images, audio, export=True)
        self.assertEqual(total, 8)
        state = json.loads(Path(manifest).read_text())
        self.assertEqual(state["total_frames"], 8)
        self.assertEqual(len(state["clips"]), 1)
        probe = subprocess.run(
            [shutil.which("ffprobe"), "-v", "error", "-count_frames", "-show_streams", "-of", "json", output],
            capture_output=True, text=True, check=True,
        )
        video = next(s for s in json.loads(probe.stdout)["streams"] if s["codec_type"] == "video")
        self.assertEqual(int(video["nb_read_frames"]), 8)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_disk_stream_export_handles_hash_in_clip_bin_path(self):
        images = torch.zeros(8, 16, 16, 3)
        audio = {"waveform": torch.zeros(1, 2, 10667), "sample_rate": 32000}
        with tempfile.TemporaryDirectory(prefix="minimax#hash_") as hash_dir, patch.dict(
            os.environ, {"MINIMAX_CLIP_BIN_DIR": hash_dir}
        ):
            manifest, output, total = append_disk_clip("Project", "hash_stream", images, audio, export=True)
            self.assertEqual(total, 8)
            self.assertTrue(os.path.isfile(output))
            self.assertEqual(json.loads(Path(manifest).read_text())["total_frames"], 8)
            probe = subprocess.run(
                [shutil.which("ffprobe"), "-v", "error", "-count_frames", "-show_streams", "-of", "json", output],
                capture_output=True, text=True, check=True,
            )
            video = next(s for s in json.loads(probe.stdout)["streams"] if s["codec_type"] == "video")
            self.assertEqual(int(video["nb_read_frames"]), 8)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_disk_stream_manifest_write_failure_preserves_existing_video_and_manifest(self):
        images = torch.zeros(24, 16, 16, 3)
        audio = {"waveform": torch.zeros(1, 2, 32000), "sample_rate": 32000}
        manifest, output, total = append_disk_clip("Project", "atomic_stream", images, audio, export=True)
        self.assertEqual(total, 24)
        stream_dir = Path(manifest).parent

        def _count_frames(path):
            probe = subprocess.run(
                [shutil.which("ffprobe"), "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(path)],
                capture_output=True, text=True, check=True,
            )
            video = next(s for s in json.loads(probe.stdout)["streams"] if s["codec_type"] == "video")
            return int(video["nb_read_frames"])

        self.assertEqual(_count_frames(output), 24)

        # Case 1: manifest write fails -> video.mp4 and manifest.json both stay at 24 frames.
        with patch("pipeline.disk_stream.atomic_write_json", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                append_disk_clip("Project", "atomic_stream", images, audio, export=True)
        self.assertEqual(_count_frames(output), 24)
        self.assertEqual(json.loads(Path(manifest).read_text())["total_frames"], 24)
        self.assertEqual(len(list(stream_dir.glob("segment_*.mkv"))), 1)

        # Case 2: video.mp4 replace fails -> manifest.json rolls back to 24 frames.
        with patch("pipeline.disk_stream.os.replace", side_effect=OSError("replace locked")):
            with self.assertRaises(OSError):
                append_disk_clip("Project", "atomic_stream", images, audio, export=True)
        self.assertEqual(_count_frames(output), 24)
        self.assertEqual(json.loads(Path(manifest).read_text())["total_frames"], 24)
        self.assertEqual(len(list(stream_dir.glob("segment_*.mkv"))), 1)

    def test_disk_stream_rejects_invalid_fps_and_uses_get_ffmpeg_path_fallback(self):
        from pipeline.disk_stream import append_disk_clip

        images = torch.zeros(24, 16, 16, 3)
        with self.assertRaises(ValueError):
            append_disk_clip("Project", "bad_fps", images, fps=0.0)
        with self.assertRaises(ValueError):
            append_disk_clip("Project", "bad_fps", images, fps=float("nan"))
        real_ffmpeg = shutil.which("ffmpeg")
        if real_ffmpeg:
            with patch("pipeline.disk_stream.shutil.which", return_value=None), \
                 patch("pipeline.disk_stream.get_ffmpeg_path", return_value=real_ffmpeg), \
                 patch("engine.timeline_session_manager.get_ffmpeg_path", return_value=real_ffmpeg):
                _, out, total = append_disk_clip("Project", "fallback_ff", images, export=True)
                self.assertEqual(total, 24)
                self.assertTrue(os.path.isfile(out))


if __name__ == "__main__":
    unittest.main()
