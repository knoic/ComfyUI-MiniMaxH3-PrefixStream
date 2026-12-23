import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from engine.clip_bin_manager import get_clip_dir, load_clip_asset
from engine.video_import import ImportVideo, canvas, display_size, input_video, read_segment


class TestCanvas(unittest.TestCase):
    @patch("engine.video_import.load_project_index")
    def test_locked_aspect(self, index):
        index.return_value = {"clips": [{"clip_id": "a", "video_shape": [1, 24, 7, 48, 84]}]}
        self.assertEqual(canvas("p", "a", 1080, 1920), (1344, 768, 432, 768))
        self.assertEqual(canvas("p", "a", 1080, 1920, 1280), (736, 1280, 736, 1308))
        self.assertEqual(canvas("p", "", 1920, 1080, -1), (1920, 1088, 1934, 1088))
        self.assertEqual(canvas("p", "", 1920, 1080, 1024), (1024, 576, 1024, 576))
        self.assertEqual(canvas("p", "", 1316, 2412, 1920), (1056, 1920, 1056, 1935))
        for invalid in [-2, 1, 4097, 1920.5, -1]:
            with self.assertRaises(ValueError):
                canvas("p", "", 3840, 2160, invalid)
        index.return_value = {"clips": []}
        self.assertEqual(canvas("p", "", 3840, 2160), (1344, 768, 1365, 768))

    def test_display_geometry(self):
        self.assertEqual(display_size(dict(width=1920, height=1080, side_data_list=[{"rotation": -90}])),
                         (1080, 1920))
        self.assertEqual(display_size(dict(width=720, height=576, sample_aspect_ratio="16:15")), (768, 576))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg")
class TestImport(unittest.TestCase):
    def test_sequence_windows_and_exports(self):
        from pipeline.latent_stitcher import decode_clip_bin_lineage_range, decode_single_clip_with_context
        files = []
        offset = 0
        lengths = [24, 25, 42]
        for i, count in enumerate(lengths):
            path = self.path.with_name(f"part{i}.mkv")
            files.append(path.name)
            raw = b"".join(bytes([k]) * (32 * 32 * 3) for k in range(offset, offset + count))
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", "32x32", "-r", "24", "-i", "-", "-f", "lavfi", "-i",
                            f"sine=frequency={300+i*100}:sample_rate=32000", "-shortest",
                            "-c:a", "pcm_s16le", "-c:v", "ffv1", str(path)], input=raw, check=True)
            offset += count
        video, audio = Mock(), Mock()
        video.encode.side_effect = lambda x: torch.ones(1, 24, (len(x)-5)//17*5+2, 2, 2)
        audio.encode.side_effect = lambda x: torch.ones(1, 32, 2, x.shape[1]//800)
        ids = ImportVideo().import_video(video, audio, files[0], "demo", "", "", 0, 0, True,
                                         sequence=json.dumps(files))["ui"]["imported_clip"]
        self.assertEqual(len(ids), 3)
        windows = []
        offset = 0
        for i, cid in enumerate(ids):
            v, a, _, _, meta = load_clip_asset("demo", cid)
            prefix = 17 if i else 0
            self.assertEqual(meta["frames"], lengths[i])
            self.assertEqual(meta["minimax_prefix_frames"], prefix)
            self.assertEqual(meta["latent_frames"], prefix + lengths[i] + meta["minimax_import_tail_frames"])
            preview = Path(get_clip_dir("demo", cid)) / meta["video_file"]
            frames = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                              "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(preview)])
            self.assertEqual(int(frames), lengths[i])
            start = offset - prefix
            values = list(range(start, min(sum(lengths), start + meta["latent_frames"])))
            values += [sum(lengths)-1] * meta["import_info"]["padded_after"]
            windows.append(torch.tensor(values).view(-1, 1, 1, 1))
            offset += lengths[i]
        self.assertEqual(len(video.encode.call_args_list), 4)
        for call, expected in zip(video.encode.call_args_list, windows[:2] + [windows[2][:56], windows[2][51:]]):
            self.assertEqual((call.args[0][:, 0, 0, 0]*255).round().tolist(), expected.flatten().tolist())
        self.assertTrue(audio.encode.call_args.args[0].any())
        with patch("pipeline.latent_stitcher.decode_video_continuous", side_effect=[windows[2], *windows]), \
             patch("pipeline.latent_stitcher.decode_audio_chunked",
                   side_effect=lambda _, z, **kw: dict(waveform=torch.ones(1, 2, z.shape[-1]*800), sample_rate=32000)):
            clip = dict(meta, samples=(v, a))
            images, sound, _ = decode_single_clip_with_context(video, clip, audio)
            self.assertEqual(images.flatten().tolist(), list(range(49, 91)))
            self.assertEqual(sound["waveform"].shape[-1], 56000)
            images, sound, _ = decode_clip_bin_lineage_range("demo", ids[-1], video, audio)
            self.assertEqual(images.flatten().tolist(), list(range(91)))
            self.assertEqual(sound["waveform"].shape[-1], round(91*32000/24))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enterContext(patch.dict(os.environ, MINIMAX_CLIP_BIN_DIR=str(root / "bin")))
        folders = Mock()
        folders.get_input_directory.return_value = str(root)
        self.enterContext(patch.dict(sys.modules, {"folder_paths": folders, "comfy.utils": Mock()}))
        self.path = root / "minimax_import" / "sample.mp4"
        self.path.parent.mkdir()
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=160x96:rate=30", "-t", "1", str(self.path)], check=True)

    def test_single_preserved_range(self):
        video, audio = Mock(), Mock()
        video.encode.return_value = torch.ones(1, 24, 12, 6, 10)
        audio.encode.return_value = torch.zeros(1, 32, 2, 65)
        result = ImportVideo().import_video(video, audio, self.path.name, "demo", "", "", 0, 1, True,
                                            sequence=json.dumps([self.path.name]))
        meta = load_clip_asset("demo", result["ui"]["imported_clip"][0])[-1]
        self.assertEqual((meta["frames"], meta["latent_frames"]), (24, 39))
        self.assertEqual(meta["import_info"]["padded_after"], 15)
        self.assertEqual(meta["import_info"]["start"], 0)
        images = video.encode.call_args.args[0]
        self.assertTrue(torch.equal(images[23:], images[23:24].expand_as(images[23:])))

    def test_silent_clip_and_scene_cut(self):
        video, audio = Mock(), Mock()
        video.encode.return_value = torch.zeros(1, 24, 7, 6, 10)
        audio.encode.return_value = torch.zeros(1, 32, 2, 37)
        parent = ""
        for _ in range(2):
            result = ImportVideo().import_video(video, audio, self.path.name, "demo",
                                                parent, "", 0, 1, True)
            clip = result["ui"]["imported_clip"][0]
            _, _, _, _, meta = load_clip_asset("demo", clip)
            self.assertEqual(meta["frames"], 22)
            self.assertEqual(meta["resolution"], [160, 96])
            self.assertEqual(meta["minimax_prefix_frames"], 0)
            self.assertAlmostEqual(meta["import_info"]["start"], 2 / 24)
            self.assertTrue(meta["has_video"])
            self.assertEqual(meta["parent_clip_id"], parent or None)
            if parent:
                self.assertEqual(meta["link_type"], "scene_cut")
            parent = clip
        wave = audio.encode.call_args.args[0]
        self.assertEqual(wave.shape, (1, 37 * 800, 2))
        self.assertFalse(wave.any())

    def test_invalid_range_parent_and_path(self):
        with self.assertRaises(ValueError):
            input_video("../sample.mp4")
        for parent, end in [("", .05), ("", -1), ("missing", 1)]:
            with self.assertRaises(ValueError):
                read_segment(self.path, "demo", parent, 0, end, True)

    def test_custom_edge_large_mismatch_pads(self):
        path = self.path.with_name("wide.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=160x72:rate=30", "-t", "1", str(path)], check=True)
        video, audio = Mock(), Mock()
        video.encode.return_value = torch.zeros(1, 24, 7, 4, 6)
        audio.encode.return_value = torch.zeros(1, 32, 2, 37)
        result = ImportVideo().import_video(video, audio, path.name, "demo",
                                            "", "", 0, 1, False, long_edge=80)
        images = video.encode.call_args.args[0]
        self.assertEqual(images.shape, (22, 64, 96, 3))
        self.assertFalse(images[:, :10].any())
        self.assertFalse(images[:, -11:].any())
        self.assertTrue(images[:, 10:53].any())
        self.assertTrue(images[:, 10:53, :2].any())
        self.assertTrue(images[:, 10:53, -2:].any())
        meta = load_clip_asset("demo", result["ui"]["imported_clip"][0])[-1]
        self.assertEqual(meta["resolution"], [96, 64])
        self.assertEqual(meta["import_info"]["picture_size"], [96, 43])

    def test_small_mismatch_auto_crops_without_black_bars(self):
        path = self.path.with_name("near_fit.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=160x90:rate=30", "-t", "1", str(path)], check=True)
        video, audio = Mock(), Mock()
        video.encode.return_value = torch.zeros(1, 24, 7, 6, 10)
        audio.encode.return_value = torch.zeros(1, 32, 2, 37)
        result = ImportVideo().import_video(video, audio, path.name, "demo",
                                            "", "", 0, 1, False, long_edge=160)
        images = video.encode.call_args.args[0]
        self.assertEqual(images.shape, (22, 96, 160, 3))
        self.assertTrue(images[:, :2].any())
        self.assertTrue(images[:, -2:].any())
        self.assertTrue(images[:, :, :2].any())
        self.assertTrue(images[:, :, -2:].any())
        meta = load_clip_asset("demo", result["ui"]["imported_clip"][0])[-1]
        self.assertEqual(meta["resolution"], [160, 96])
        self.assertEqual(meta["import_info"]["picture_size"], [171, 96])

    def test_full_movie_is_one_clip(self):
        path = self.path.with_name("long.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-stream_loop", "11", "-i", str(self.path),
                        "-c", "copy", str(path)], check=True)
        video, audio = Mock(), Mock()
        video.encode.side_effect = lambda x: torch.zeros(1, 24, (len(x) - 5) // 17 * 5 + 2, 6, 10)
        audio.encode.side_effect = lambda x: torch.zeros(1, 32, 2, x.shape[1] // 800)
        result = ImportVideo().import_video(video, audio, path.name, "demo", "", "", 0, 0, True)
        clip, = result["ui"]["imported_clip"]
        v, a, _, _, meta = load_clip_asset("demo", clip)
        self.assertGreater(video.encode.call_count, 1)
        self.assertGreater(audio.encode.call_count, 1)
        self.assertEqual(meta["frames"], 277)
        self.assertEqual(v.shape[2], 82)
        self.assertEqual(a.shape[-1], 462)
        self.assertAlmostEqual(meta["import_info"]["end"], 12)
        self.assertEqual(read_segment(path, "demo", "", 1, 11, True)[4], 226)
