import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

import nodes
from engine.clip_frames import FRAME_SLOT, clip_video_path, mark_frame_requests


class TreeFrameTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.dict(os.environ, MINIMAX_CLIP_BIN_DIR=tmp.name))
        self.picker = nodes.MiniMaxClipBinTreePickerNode()
        self.video = torch.ones(1, 24, 37, 2, 2)  # 124 frames
        self.audio = torch.ones(1, 32, 2, 207)
        self.path = Path(tmp.name) / "video.mp4"
        self.graph = {"prompt": {
            "1": {"class_type": "MiniMaxClipBinTreePicker", "inputs": {
                "project_name": "Frames", "clip_selection": "clip1"}},
            "2": {"class_type": "SAM3_VideoTrack", "inputs": {"images": ["1", FRAME_SLOT]}},
            "3": {"class_type": "MiniMaxPrefixCacheApplier", "inputs": {"context_latent": ["1", 0]}},
        }}
        self.enterContext(patch.object(nodes, "load_project_index", return_value={
            "clips": [dict(clip_id="clip1", rating=4, video_file="video.mp4")]}))
        self.enterContext(patch.object(nodes, "get_clip_dir", return_value=tmp.name))
        self.enterContext(patch.object(nodes, "load_clip_asset", return_value=(
            self.video, self.audio, None, None,
            dict(video_file="video.mp4", minimax_prefix_frames=39))))

    def pick(self, **kwargs):
        inputs = mark_frame_requests(self.graph)["prompt"]["1"]["inputs"]
        return self.picker.pick_clip(**inputs, **kwargs)["result"]

    def test_output_demand_and_cache_key(self):
        self.assertEqual(self.picker.RETURN_NAMES[:FRAME_SLOT], nodes.MiniMaxClipBinPickerNode.RETURN_NAMES[:FRAME_SLOT])
        self.assertEqual(nodes.MiniMaxClipBinPickerNode.RETURN_NAMES[FRAME_SLOT], "pass2_latent")
        self.assertEqual(self.picker.RETURN_NAMES[FRAME_SLOT + 1], "pass2_latent")
        self.assertEqual(self.picker.RETURN_NAMES[FRAME_SLOT], "video_frames")
        self.assertEqual(self.picker.RETURN_TYPES[FRAME_SLOT], "IMAGE")
        self.assertTrue(mark_frame_requests(self.graph)["prompt"]["1"]["inputs"]["frames_requested"])
        with patch.object(nodes, "visible_frames") as load:
            self.graph["partial_execution_targets"] = ["3"]
            self.assertIsNone(self.pick()[7])
            self.assertNotIn("frames_requested", self.graph["prompt"]["1"]["inputs"])
            del self.graph["partial_execution_targets"]
            del self.graph["prompt"]["2"]
            self.assertIsNone(self.pick()[7])
            load.assert_not_called()

    def test_vae_and_mask_roundtrip(self):
        vae = Mock(first_stage_model=None)
        vae.decode.return_value = torch.arange(124).view(124, 1, 1, 1).expand(-1, 32, 32, 3) / 124
        result = self.pick(video_vae=vae)
        frames = result[7]
        self.assertEqual(frames.shape, (85, 32, 32, 3))
        self.assertTrue(torch.equal(frames, vae.decode.return_value[39:]))
        with patch.object(nodes, "_require_native_masked_av_support"):
            _, _, _, out = nodes.MiniMaxPrefixCacheApplierNode().apply_cache(
                object(), [], context_latent=result[0], mask=torch.ones_like(frames[..., 0]))
        vm, _ = nodes._unpack_latent({"samples": out["noise_mask"]})
        self.assertFalse(vm[:, :, :12].any())
        self.assertTrue(vm[:, :, 12:].all())

    def test_pinned_cache_survives_edit_save_but_tracks_media_changes(self):
        project = self.path.parent / "Frames"
        project.mkdir()
        index = project / ".bin_index.json"
        index.write_text("{}")
        inputs = dict(project_name="Frames", clip_selection="clip_pinned", frames_requested=True)
        clips = nodes.load_project_index.return_value["clips"]
        clips.append({"clip_id": "clip_pinned"})
        before = self.picker.IS_CHANGED(**inputs)
        clips.append({"clip_id": "clip_edit"})
        index.write_text('{"last_updated": 2}')
        self.assertEqual(before, self.picker.IS_CHANGED(**inputs))
        self.path.write_bytes(b"replacement")
        self.assertNotEqual(before, self.picker.IS_CHANGED(**inputs))

    def test_missing_or_invalid_source(self):
        with self.assertRaisesRegex(ValueError, "video_vae"):
            self.pick()
        self.graph["prompt"]["1"]["inputs"]["clip_selection"] = "initial"
        with self.assertRaisesRegex(ValueError, "video_frames"):
            self.pick()
        for name in ("../outside.mp4", "bad.png", "bad:video.mp4"):
            self.assertIsNone(clip_video_path(self.path.parent, name))

    def test_bad_lock_setting_still_tracks_project_index(self):
        project = self.path.parent / "Frames"
        project.mkdir()
        index = project / ".bin_index.json"
        for value in ("{", "null", "[]", '{"right": []}'):
            index.write_text("{}")
            inputs = dict(project_name="Frames", clip_selection="clip1", mask_locks=value)
            before = self.picker.IS_CHANGED(**inputs)
            index.write_text('{"other":1}')
            self.assertNotEqual(before, self.picker.IS_CHANGED(**inputs))

    def test_pyav_missing_attribute_falls_back(self):
        self.path.write_bytes(b"test")
        vae = Mock(first_stage_model=None)
        vae.decode.return_value = torch.ones(124, 32, 32, 3)
        with patch("engine.clip_frames._read_video", side_effect=AttributeError("rotation")):
            self.assertEqual(self.pick(video_vae=vae)[7].shape, (85, 32, 32, 3))

    def test_lock_cache_tracks_only_selected_neighbors(self):
        project = self.path.parent / "Frames"
        project.mkdir()
        index = project / ".bin_index.json"
        index.write_text("{}")
        nodes.get_clip_dir.side_effect = lambda p, cid, ensure: str(project / cid)
        clips = nodes.load_project_index.return_value["clips"]
        for cid in ("clip_src", "clip_prev", "clip_next", "clip_other"):
            (project / cid).mkdir()
            (project / cid / "latent.safetensors").write_bytes(b"1")
            clips.append({"clip_id": cid})
        opts = dict(project_name="Frames", clip_selection="clip_src", frames_requested=True,
                    mask_locks=json.dumps(dict(left="clip_prev", right="clip_next")))
        initial = self.picker.IS_CHANGED(**opts)
        (project / "clip_other" / "latent.safetensors").write_bytes(b"ignored")
        index.write_text('{"other":1}')
        self.assertEqual(initial, self.picker.IS_CHANGED(**opts))
        for cid in ("clip_prev", "clip_next"):
            previous = self.picker.IS_CHANGED(**opts)
            path = project / cid / "latent.safetensors"
            os.utime(path, (1, 1))
            self.assertNotEqual(previous, self.picker.IS_CHANGED(**opts))
        previous = self.picker.IS_CHANGED(**opts)
        next(c for c in clips if c["clip_id"] == "clip_next")["parent_end_steps"] = 12
        self.assertNotEqual(previous, self.picker.IS_CHANGED(**opts))
        opts["mask_locks"] = json.dumps(dict(left="clip_prev", right="", branch="clip_next"))
        previous = self.picker.IS_CHANGED(**opts)
        (project / "clip_next" / "latent.safetensors").unlink()
        self.assertEqual(previous, self.picker.IS_CHANGED(**opts))

    def write_video(self, first, last, width=32):
        try:
            import av
            import numpy as np
        except ImportError:
            self.skipTest("requires ComfyUI PyAV")
        with av.open(str(self.path), "w") as file:
            stream = file.add_stream("libx264", rate=24)
            stream.width, stream.height = width, 32
            stream.pix_fmt = "yuv420p"
            for i in range(first, last):
                pixels = np.full((32, width, 3), i*2, dtype=np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                    file.mux(packet)
            for packet in stream.encode():
                file.mux(packet)

    def test_full_and_visible_archives_and_branch_cut(self):
        for start in (0, 39):
            with self.subTest(start=start):
                self.write_video(start, 124)
                full = self.pick()[7]
                self.assertEqual(full.shape, (85, 32, 32, 3))
                torch.testing.assert_close(full[:, 0, 0, 0] * 255, torch.arange(39., 124.) * 2,
                                           rtol=0, atol=3)
                cut = self.pick(branch_cut_frames=33)
                self.assertEqual(cut[6]["parent_end_frames"], 73)
                self.assertTrue(torch.equal(cut[7], full[:34]))
                self.assertTrue(torch.equal(cut[1], full[33:34]))

    def test_archive_fallback(self):
        vae = Mock(first_stage_model=None)
        vae.decode.return_value = torch.zeros(124, 32, 32, 3)
        for frames, width in ((84, 32), (85, 64)):
            self.write_video(39, 39+frames, width)
            self.assertFalse(self.pick(video_vae=vae)[7].any())
        self.assertEqual(vae.decode.call_count, 2)
