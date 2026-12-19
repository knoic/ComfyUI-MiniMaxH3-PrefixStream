import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from engine.clip_bin_manager import load_clip_asset
from engine.video_import import ImportVideo, input_video, read_segment


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg")
class TestImport(unittest.TestCase):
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
