"""Unit tests for MiniMax H3 Video Chunk Slicer & Timeline Patch Reassembler."""

import sys
import os
import shutil
import tempfile
import unittest
import subprocess
import torch

_repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

import __init__ as pkg_init
import nodes
from engine.timeline_session_manager import (
    TimelineSession,
    get_or_create_timeline_session,
    slice_video_and_audio,
    render_timeline_indicator_image,
)


class _UnwrappingNode:
    def __init__(self, node):
        self._node = node

    def __getattr__(self, name):
        attr = getattr(self._node, name)
        if name in ("slice_chunk", "reassemble_patch"):
            def _wrapped(*args, **kwargs):
                res = attr(*args, **kwargs)
                return res["result"] if isinstance(res, dict) and "result" in res else res
            return _wrapped
        return attr


class TestTimelineSlicer(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_timeline_")
        self.orig_base = os.environ.get("MINIMAX_CLIP_BIN_DIR")
        os.environ["MINIMAX_CLIP_BIN_DIR"] = self.test_dir

    def tearDown(self):
        if self.orig_base is not None:
            os.environ["MINIMAX_CLIP_BIN_DIR"] = self.orig_base
        else:
            os.environ.pop("MINIMAX_CLIP_BIN_DIR", None)
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_node_mappings(self):
        """Verify new nodes are properly exported in both nodes.py and __init__.py."""
        self.assertIn("MiniMaxVideoChunkSlicer", pkg_init.NODE_CLASS_MAPPINGS)
        self.assertIn("MiniMaxVideoPatchReassembler", pkg_init.NODE_CLASS_MAPPINGS)
        self.assertIn("MiniMaxVideoChunkSlicer", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("MiniMaxVideoPatchReassembler", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("MiniMaxVideoChunkSlicer", pkg_init.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertIn("MiniMaxVideoPatchReassembler", pkg_init.NODE_DISPLAY_NAME_MAPPINGS)

    def test_zero_drift_slicing(self):
        """Verify strict integer frame slicing and sample-accurate audio locking."""
        total_frames = 300
        fps = 24.0
        sr = 44100
        total_audio_samples = int(round(total_frames / fps * sr))

        images = torch.ones((total_frames, 64, 64, 3), dtype=torch.float32)
        audio = {
            "waveform": torch.randn((2, total_audio_samples), dtype=torch.float32),
            "sample_rate": sr,
        }

        # Chunk 0: 0 ~ 124
        c0_img, c0_aud, ctx0, info0 = slice_video_and_audio(
            images=images, audio=audio, fps=fps, project_name="UnitTest_ZeroDrift",
            chunk_length=124, chunk_index=0
        )
        self.assertEqual(c0_img.shape[0], 124)
        self.assertEqual(ctx0["start_frame"], 0)
        self.assertEqual(ctx0["end_frame"], 124)
        expected_s0 = int(round(124 / fps * sr))
        self.assertEqual(c0_aud["waveform"].shape[-1], expected_s0)

        # Chunk 1: 124 ~ 248
        c1_img, c1_aud, ctx1, info1 = slice_video_and_audio(
            images=images, audio=audio, fps=fps, project_name="UnitTest_ZeroDrift",
            chunk_length=124, chunk_index=1
        )
        self.assertEqual(c1_img.shape[0], 124)
        self.assertEqual(ctx1["start_frame"], 124)
        self.assertEqual(ctx1["end_frame"], 248)

        # Chunk 2: 248 ~ 300 (Tail chunk, 52 frames)
        c2_img, c2_aud, ctx2, info2 = slice_video_and_audio(
            images=images, audio=audio, fps=fps, project_name="UnitTest_ZeroDrift",
            chunk_length=124, chunk_index=2
        )
        self.assertEqual(c2_img.shape[0], 52)
        self.assertEqual(ctx2["start_frame"], 248)
        self.assertEqual(ctx2["end_frame"], 300)

        # Total sliced frames sum to exactly total_frames with zero drift
        self.assertEqual(c0_img.shape[0] + c1_img.shape[0] + c2_img.shape[0], total_frames)

    def test_in_place_patch_and_gap_detection(self):
        """Verify in-place patching, session assembly, and gap detection."""
        total_frames = 300
        fps = 24.0
        images = torch.zeros((total_frames, 32, 32, 3), dtype=torch.float32)  # All zeros

        session = get_or_create_timeline_session("UnitTest_PatchGap")
        session.initialize_base(images=images, audio=None, fps=fps, chunk_length=100)

        self.assertEqual(len(session.meta["chunks"]), 3)  # 0~100, 100~200, 200~300
        self.assertEqual(session.meta["coverage_ratio"], 0.0)

        # 1. Patch Chunk 0 with all ones
        patch0 = torch.ones((100, 32, 32, 3), dtype=torch.float32)
        session.patch_chunk(chunk_index=0, start_frame=0, end_frame=100, edited_images=patch0, seam_blend_frames=0)
        self.assertAlmostEqual(session.meta["coverage_ratio"], 100 / 300.0, places=3)
        self.assertFalse(session.meta["is_fully_assembled"])
        # Master frames [0:100] should be 1.0, and [100:300] should be 0.0
        self.assertTrue(torch.allclose(session.master_frames[:100], torch.tensor(1.0)))
        self.assertTrue(torch.allclose(session.master_frames[100:], torch.tensor(0.0)))

        # 2. Skip Chunk 1 and patch Chunk 2 (Intentionally leave gap)
        patch2 = torch.full((100, 32, 32, 3), 2.0, dtype=torch.float32)
        session.patch_chunk(chunk_index=2, start_frame=200, end_frame=300, edited_images=patch2, seam_blend_frames=0)
        self.assertFalse(session.meta["is_fully_assembled"])

        # Check gap list: Chunk 1 (100~200) MUST be identified as uncompleted gap
        gaps = session.meta["gaps"]
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0]["chunk_index"], 1)
        self.assertEqual(gaps[0]["start_frame"], 100)
        self.assertEqual(gaps[0]["end_frame"], 200)

        # 3. Patch the missing Chunk 1 to complete the long video
        patch1 = torch.full((100, 32, 32, 3), 1.5, dtype=torch.float32)
        session.patch_chunk(chunk_index=1, start_frame=100, end_frame=200, edited_images=patch1, seam_blend_frames=0)

        # Verify 100% assembly complete
        self.assertEqual(session.meta["coverage_ratio"], 1.0)
        self.assertTrue(session.meta["is_fully_assembled"])
        self.assertEqual(len(session.meta["gaps"]), 0)

    def test_node_execution_pipeline(self):
        """End-to-end execution test of MiniMaxVideoChunkSlicerNode and MiniMaxVideoPatchReassemblerNode."""
        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        reassembler = _UnwrappingNode(nodes.MiniMaxVideoPatchReassemblerNode())

        full_video = torch.randn((150, 48, 48, 3), dtype=torch.float32)
        p_name = "UnitTest_Pipeline"

        # Slice Chunk 0 via connected images
        chunk_imgs, chunk_aud, ctx, v_info, preview, fps_val, frame_cnt, info, prev_last_f, prev_ref_fs = slicer.slice_chunk(
            video_file="none",
            project_name=p_name,
            chunk_length=124,
            chunk_index=0,
            images=full_video,
        )[:10]
        self.assertEqual(chunk_imgs.shape[0], 124)
        self.assertIsNotNone(preview)
        self.assertIn("UnitTest_Pipeline", info)
        self.assertEqual(fps_val, 24.0)
        self.assertEqual(frame_cnt, 124)
        self.assertIn("source_fps", v_info)
        self.assertIn("loaded_frame_count", v_info)
        self.assertEqual(v_info["source_frame_count"], 150)
        self.assertEqual(v_info["loaded_frame_count"], 124)

        # Reassemble
        out_imgs, out_aud, is_done, summary = reassembler.reassemble_patch(
            edited_images=chunk_imgs,
            slice_context=ctx,
            seam_blend_frames=2,
            output_mode="Full Assembled Video (完整拼装长视频)",
        )

        # Master video shape matches original 150 frames
        self.assertEqual(out_imgs.shape[0], 150)
        self.assertFalse(is_done)  # Still has 26 frames in chunk 1 unedited
        self.assertIn("尚未完成", summary)

    def test_direct_video_file_lazy_loading(self):
        """Verify direct video file ingest via ffmpeg without full-RAM pre-decoding."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg not available")

        # Create a synthetic 60-frame mp4 video
        video_path = os.path.join(self.test_dir, "synth_test.mp4")
        cmd = [
            ffmpeg_bin, "-y",
            "-f", "lavfi", "-i", "testsrc=duration=2.5:size=320x240:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=1000:duration=2.5",
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-c:a", "aac",
            video_path
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0 or not os.path.isfile(video_path):
            self.skipTest("ffmpeg synthetic video generation failed")

        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        # Extract chunk 0 (frames 0~30) with target scaling to 640x360
        c_imgs, c_aud, ctx, v_info, preview, fps_val, frame_cnt, info, *extra = slicer.slice_chunk(
            video_file=video_path,
            project_name="UnitTest_FileIngest",
            chunk_length=30,
            chunk_index=0,
            target_width=640,
            target_height=360,
            force_fps=24.0,
            images=None,
        )

        self.assertEqual(c_imgs.shape[0], 30)
        self.assertEqual(c_imgs.shape[1], 360)
        self.assertEqual(c_imgs.shape[2], 640)
        self.assertEqual(ctx["start_frame"], 0)
        self.assertEqual(ctx["end_frame"], 30)
        self.assertIsNotNone(c_aud)
        self.assertEqual(c_aud["sample_rate"], 44100)
        self.assertIn("source_fps", v_info)
        self.assertEqual(v_info["loaded_frame_count"], 30)
        self.assertEqual(v_info["loaded_width"], 640)
        self.assertEqual(v_info["loaded_height"], 360)

        # Test video probing
        from engine.timeline_session_manager import probe_video_info
        probe = probe_video_info(video_path)
        self.assertGreaterEqual(probe["duration"], 2.0)
        self.assertEqual(probe["width"], 320)
        self.assertEqual(probe["height"], 240)
        self.assertTrue(probe["has_audio"])

    def test_export_master_video_and_auto_advance(self):
        """Verify export_master_to_video_file exports clean mp4 and auto_advance stores in ctx."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg not available")

        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        reassembler = _UnwrappingNode(nodes.MiniMaxVideoPatchReassemblerNode())

        full_video = torch.randn((60, 48, 48, 3), dtype=torch.float32)
        p_name = "UnitTest_Export"

        chunk_imgs, chunk_aud, ctx, v_info, preview, fps_val, frame_cnt, info, *extra = slicer.slice_chunk(
            video_file="none",
            project_name=p_name,
            chunk_length=30,
            chunk_index=0,
            auto_advance="Next Chunk (顺序下一段)",
            images=full_video,
        )
        self.assertEqual(ctx["auto_advance"], "Next Chunk (顺序下一段)")

        # Reassemble
        out_imgs, out_aud, is_done, summary = reassembler.reassemble_patch(
            edited_images=chunk_imgs,
            slice_context=ctx,
            seam_blend_frames=2,
            output_mode="Full Assembled Video (完整拼装长视频)",
        )

        from engine.timeline_session_manager import export_master_to_video_file
        res = export_master_to_video_file(
            project_name=p_name,
            output_dir=self.test_dir,
            filename="exported_test.mp4",
        )
        self.assertTrue(res["success"])
        self.assertTrue(os.path.isfile(res["file_path"]))
        self.assertGreaterEqual(res["file_size_mb"], 0.0)
        self.assertEqual(res["total_frames"], 60)

    def test_legacy_shifted_widget_values_resilience(self):
        """Verify slice_chunk handles legacy shifted inputs where auto_advance was 24 and fps was invalid."""
        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        full_video = torch.randn((30, 48, 48, 3), dtype=torch.float32)

        # VALIDATE_INPUTS must return True
        self.assertTrue(nodes.MiniMaxVideoChunkSlicerNode.VALIDATE_INPUTS(auto_advance=24, fps="invalid_fps"))

        # slice_chunk must not crash and fallback to safe defaults
        chunk_imgs, chunk_aud, ctx, v_info, preview, fps_val, frame_cnt, info, *extra = slicer.slice_chunk(
            video_file="none",
            project_name="UnitTest_Resilience",
            chunk_length=30,
            chunk_index=0,
            auto_advance=24,  # Legacy shifted value
            fps="unconvertible",  # Legacy shifted value
            images=full_video,
        )
        self.assertEqual(ctx["auto_advance"], "None (手动控制)")
        self.assertEqual(fps_val, 24.0)
        self.assertEqual(chunk_imgs.shape[0], 30)

    def test_audio_vae_encode_compatibility_and_fallback_silence(self):
        """Regression test for Node 526 NKDAVLatent / VAEEncodeAudio IndexError: tuple index out of range."""
        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        dummy_img = torch.ones((124, 64, 64, 3), dtype=torch.float32)

        # Case 1: Slicing with NO input audio -> must synthesize valid 3D silent audio
        out = slicer.slice_chunk(
            video_file="",
            project_name="UnitTest_AudioCompat",
            chunk_length=124,
            chunk_index=0,
            images=dummy_img,
            audio=None,
        )
        chunk_aud = out[1]
        self.assertIsNotNone(chunk_aud)
        self.assertIn("waveform", chunk_aud)
        self.assertIn("sample_rate", chunk_aud)
        self.assertEqual(chunk_aud["waveform"].ndim, 3)
        self.assertEqual(chunk_aud["waveform"].shape[0], 1)
        self.assertEqual(chunk_aud["waveform"].shape[1], 2)

        # Verify movedim(1, -1) produces [1, samples, channels] where shape[2] is valid (e.g. 2)
        moved = chunk_aud["waveform"].movedim(1, -1)
        self.assertEqual(len(moved.shape), 3)
        self.assertEqual(moved.shape[2], 2)

        # Case 2: Slicing with 2D audio input -> auto converted to 3D
        audio_2d = {"waveform": torch.zeros((2, 44100)), "sample_rate": 44100}
        out_2d = slicer.slice_chunk(
            video_file="",
            project_name="UnitTest_AudioCompat",
            chunk_length=124,
            chunk_index=0,
            images=dummy_img,
            audio=audio_2d,
        )
        self.assertEqual(out_2d[1]["waveform"].ndim, 3)
        self.assertEqual(out_2d[1]["waveform"].shape[0], 1)

        # Case 3: Reassembler output audio must also be valid 3D
        reassembler = _UnwrappingNode(nodes.MiniMaxVideoPatchReassemblerNode())
        ctx = out[2]
        res = reassembler.reassemble_patch(
            edited_images=dummy_img,
            slice_context=ctx,
            edited_audio=chunk_aud,
        )
        out_aud = res[1]
        self.assertIsNotNone(out_aud)
        self.assertEqual(out_aud["waveform"].ndim, 3)
        self.assertEqual(out_aud["waveform"].shape[0], 1)
        self.assertEqual(len(out_aud["waveform"].movedim(1, -1).shape), 3)
        self.assertEqual(out_aud["waveform"].movedim(1, -1).shape[2], 2)

    def test_patch_resolution_mismatch_auto_resize(self):
        """Verify that patch_chunk and Reassembler gracefully auto-resize when edited patch has different resolution."""
        # 1. Master video initialized with 3840x2160 resolution (simulated with smaller proportionally: 64x48)
        total_frames = 100
        master_img = torch.zeros((total_frames, 48, 64, 3), dtype=torch.float32)
        session = get_or_create_timeline_session("UnitTest_ResMismatch")
        session.initialize_base(images=master_img, audio=None, fps=24.0, chunk_length=50)

        # 2. Downstream model outputted a different resolution: e.g. 32x40 (simulating 2688x1512 vs 3840x2160)
        edited_patch = torch.ones((50, 32, 40, 3), dtype=torch.float32)

        # 3. Patch chunk with seam blending enabled (seam_blend_frames=4)
        # Before fix: crashed with RuntimeError: The size of tensor a (64) must match the size of tensor b (40)
        updated_chunk = session.patch_chunk(
            chunk_index=0,
            start_frame=0,
            end_frame=50,
            edited_images=edited_patch,
            seam_blend_frames=4,
        )
        self.assertIsNotNone(updated_chunk)
        self.assertEqual(updated_chunk["status"], "completed")
        self.assertEqual(session.master_frames.shape, (100, 48, 64, 3))

        # 4. Also test via MiniMaxVideoPatchReassemblerNode
        reassembler = _UnwrappingNode(nodes.MiniMaxVideoPatchReassemblerNode())
        ctx = {
            "project_name": "UnitTest_ResMismatch",
            "chunk_index": 1,
            "start_frame": 50,
            "end_frame": 100,
            "frame_count": 50,
            "chunk_length": 50,
            "total_frames": 100,
            "fps": 24.0,
            "width": 64,
            "height": 48,
        }
        # Edited chunk with yet another resolution (e.g. 24x36)
        patch_2 = torch.full((50, 24, 36, 3), 0.8, dtype=torch.float32)
        out_imgs, out_aud, is_done, summary = reassembler.reassemble_patch(
            edited_images=patch_2,
            slice_context=ctx,
            seam_blend_frames=4,
            output_mode="Full Assembled Video (完整拼装长视频)",
        )
        self.assertTrue(is_done)
        self.assertEqual(out_imgs.shape, (100, 48, 64, 3))

    def test_slicer_node_outputs_count_and_types(self):
        """Verify MiniMaxVideoChunkSlicerNode exports 14 returns with prev_edited_last_frame and prev_orig_last_frame."""
        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        self.assertEqual(len(slicer.RETURN_TYPES), 14)
        self.assertEqual(len(slicer.RETURN_NAMES), 14)
        self.assertEqual(slicer.RETURN_NAMES[8], "prev_last_frame")
        self.assertEqual(slicer.RETURN_NAMES[9], "prev_ref_frames")
        self.assertEqual(slicer.RETURN_NAMES[10], "prev_edited_last_frame")
        self.assertEqual(slicer.RETURN_NAMES[11], "prev_orig_last_frame")
        self.assertEqual(slicer.RETURN_NAMES[12], "prev_edited_ref_frames")
        self.assertEqual(slicer.RETURN_NAMES[13], "prev_orig_ref_frames")
        for i in range(8, 14):
            self.assertEqual(slicer.RETURN_TYPES[i], "IMAGE")

        # Check input types
        inputs = slicer.INPUT_TYPES()
        self.assertIn("prev_ref_frames_count", inputs["required"])
        self.assertIn("first_chunk_ref_mode", inputs["required"])
        self.assertIn("optional_first_frame_ref", inputs["optional"])
        self.assertIn("optional_prev_chunk_result", inputs["optional"])

    def test_previous_reference_frames_first_chunk_fallback(self):
        """Verify fallback behavior when slicing chunk 0 (no previous chunk)."""
        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        full_video = torch.arange(60).view(60, 1, 1, 1).repeat(1, 32, 32, 3).float() / 60.0

        # Mode A: Current Chunk First Frame (default)
        out = slicer.slice_chunk(
            video_file="none",
            project_name="UnitTest_FirstChunkFallback",
            chunk_length=30,
            chunk_index=0,
            prev_ref_frames_count=10,
            first_chunk_ref_mode="Current Chunk First Frame (当前片段首帧)",
            images=full_video,
        )
        c_imgs, c_aud, ctx, v_info, preview, fps_val, frame_cnt, info, prev_last_f, prev_ref_fs, ed_last, orig_last, ed_ref, orig_ref = out
        self.assertEqual(prev_last_f.shape, (1, 32, 32, 3))
        self.assertEqual(prev_ref_fs.shape, (10, 32, 32, 3))
        self.assertEqual(ed_last.shape, (1, 32, 32, 3))
        self.assertEqual(orig_last.shape, (1, 32, 32, 3))
        # Matches first frame of chunk 0
        self.assertTrue(torch.allclose(prev_last_f, c_imgs[0:1]))
        self.assertTrue(torch.allclose(orig_last, c_imgs[0:1]))
        self.assertFalse(ctx["prev_ref_info"]["has_prev_chunk"])
        self.assertFalse(ctx["prev_ref_info"]["is_edited"])
        self.assertIn("首段第0帧", info)

        # Mode B: Black / Zero Frame
        out_b = slicer.slice_chunk(
            video_file="none",
            project_name="UnitTest_FirstChunkFallback",
            chunk_length=30,
            chunk_index=0,
            prev_ref_frames_count=10,
            first_chunk_ref_mode="Black / Zero Frame (全黑空帧)",
            images=full_video,
        )
        prev_last_b = out_b[8]
        prev_ref_b = out_b[9]
        ed_last_b = out_b[10]
        orig_last_b = out_b[11]
        self.assertTrue(torch.allclose(prev_last_b, torch.tensor(0.0)))
        self.assertTrue(torch.allclose(prev_ref_b, torch.tensor(0.0)))
        self.assertTrue(torch.allclose(ed_last_b, torch.tensor(0.0)))
        # Orig frame is still the actual video frame 0
        self.assertTrue(torch.allclose(orig_last_b, full_video[0:1]))

        # Mode C: optional_first_frame_ref provided
        custom_ref = torch.full((1, 32, 32, 3), 0.77, dtype=torch.float32)
        out_c = slicer.slice_chunk(
            video_file="none",
            project_name="UnitTest_FirstChunkFallback",
            chunk_length=30,
            chunk_index=0,
            prev_ref_frames_count=8,
            images=full_video,
            optional_first_frame_ref=custom_ref,
        )
        prev_last_c = out_c[8]
        prev_ref_c = out_c[9]
        ed_last_c = out_c[10]
        self.assertTrue(torch.allclose(prev_last_c, torch.tensor(0.77)))
        self.assertEqual(prev_ref_c.shape, (8, 32, 32, 3))
        self.assertTrue(torch.allclose(prev_ref_c, torch.tensor(0.77)))
        self.assertTrue(torch.allclose(ed_last_c, torch.tensor(0.77)))

    def test_previous_reference_frames_edited_propagation(self):
        """Verify that after chunk 0 is edited and reassembled, chunk 1 gets edited frames and original frames distinctly."""
        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        reassembler = _UnwrappingNode(nodes.MiniMaxVideoPatchReassemblerNode())
        p_name = "UnitTest_PrevRefEdited"

        orig_video = torch.zeros((100, 32, 32, 3), dtype=torch.float32)  # Raw video is all zeros

        # 1. Slice Chunk 0
        c0_out = slicer.slice_chunk(
            video_file="none",
            project_name=p_name,
            chunk_length=50,
            chunk_index=0,
            images=orig_video,
        )
        c0_imgs = c0_out[0]
        ctx0 = c0_out[2]

        # 2. Simulate model editing Chunk 0: distinct value 0.95
        edited_c0 = torch.full((50, 32, 32, 3), 0.95, dtype=torch.float32)
        reassembler.reassemble_patch(
            edited_images=edited_c0,
            slice_context=ctx0,
            seam_blend_frames=0,
            save_to_session=True,
        )

        # 3. Slice Chunk 1 (frames 50~100)
        out1 = slicer.slice_chunk(
            video_file="none",
            project_name=p_name,
            chunk_length=50,
            chunk_index=1,
            prev_ref_frames_count=16,
            images=orig_video,
        )
        c1_imgs, c1_aud, ctx1, _, _, _, _, info1, prev_last_f1, prev_ref_fs1, ed_last_f1, orig_last_f1, ed_ref_f1, orig_ref_f1 = out1

        # prev_last_frame and prev_edited_last_frame MUST be the edited frames (0.95)!
        self.assertEqual(prev_last_f1.shape, (1, 32, 32, 3))
        self.assertTrue(torch.allclose(prev_last_f1, torch.tensor(0.95)))
        self.assertEqual(ed_last_f1.shape, (1, 32, 32, 3))
        self.assertTrue(torch.allclose(ed_last_f1, torch.tensor(0.95)))
        self.assertTrue(torch.allclose(ed_ref_f1, torch.tensor(0.95)))

        # prev_orig_last_frame MUST be the original unedited zeros!
        self.assertEqual(orig_last_f1.shape, (1, 32, 32, 3))
        self.assertTrue(torch.allclose(orig_last_f1, torch.tensor(0.0)))
        self.assertEqual(orig_ref_f1.shape, (16, 32, 32, 3))
        self.assertTrue(torch.allclose(orig_ref_f1, torch.tensor(0.0)))

        # Metadata checks
        self.assertTrue(ctx1["prev_ref_info"]["has_prev_chunk"])
        self.assertTrue(ctx1["prev_ref_info"]["is_edited"])
        self.assertEqual(ctx1["prev_ref_info"]["prev_frame_index"], 49)
        self.assertIn("已加载大模型成果 ✅", info1)

    def test_optional_prev_chunk_result_direct_wiring(self):
        """Verify that optional_prev_chunk_result directly feeds the edited reference frame."""
        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        p_name = "UnitTest_DirectWireResult"
        orig_video = torch.zeros((100, 32, 32, 3), dtype=torch.float32)

        # Directly provide external result tensor (e.g. from upstream model) with value 0.42
        external_result = torch.full((10, 32, 32, 3), 0.42, dtype=torch.float32)

        out = slicer.slice_chunk(
            video_file="none",
            project_name=p_name,
            chunk_length=50,
            chunk_index=1,
            images=orig_video,
            optional_prev_chunk_result=external_result,
        )
        _, _, _, _, _, _, _, _, prev_last, _, ed_last, orig_last, _, _ = out
        self.assertTrue(torch.allclose(ed_last, torch.tensor(0.42)))
        self.assertTrue(torch.allclose(prev_last, torch.tensor(0.42)))
        self.assertTrue(torch.allclose(orig_last, torch.tensor(0.0)))

    def test_chunk_length_change_and_reload_consistency(self):
        """Verify that modifying chunk_length dynamically recalculates all chunk boundaries without drift."""
        p_name = "UnitTest_ChunkLengthChange"
        total_frames = 1608
        fps = 24.0
        images = torch.zeros((total_frames, 32, 32, 3), dtype=torch.float32)

        session = get_or_create_timeline_session(p_name)
        session.initialize_base(images=images, audio=None, fps=fps, chunk_length=124)

        self.assertEqual(session.meta["chunk_length"], 124)
        self.assertEqual(len(session.meta["chunks"]), 13)
        self.assertEqual(session.meta["chunks"][0]["start_frame"], 0)
        self.assertEqual(session.meta["chunks"][0]["end_frame"], 124)
        self.assertEqual(session.meta["chunks"][3]["start_frame"], 372)
        self.assertEqual(session.meta["chunks"][3]["end_frame"], 496)

        # Re-initialize / change chunk_length to 90 (as reported in user bug)
        session.initialize_base(images=images, audio=None, fps=fps, chunk_length=90)
        self.assertEqual(session.meta["chunk_length"], 90)
        self.assertEqual(len(session.meta["chunks"]), 18)
        self.assertEqual(session.meta["chunks"][0]["start_frame"], 0)
        self.assertEqual(session.meta["chunks"][0]["end_frame"], 90)
        self.assertEqual(session.meta["chunks"][0]["frame_count"], 90)
        self.assertEqual(session.meta["chunks"][1]["start_frame"], 90)
        self.assertEqual(session.meta["chunks"][1]["end_frame"], 180)
        self.assertEqual(session.meta["chunks"][3]["start_frame"], 270)
        self.assertEqual(session.meta["chunks"][3]["end_frame"], 360)
        self.assertEqual(session.meta["chunks"][3]["frame_count"], 90)
        self.assertEqual(session.meta["chunks"][17]["start_frame"], 1530)
        self.assertEqual(session.meta["chunks"][17]["end_frame"], 1608)
        self.assertEqual(session.meta["chunks"][17]["frame_count"], 78)

    def test_incremental_patch_storage_and_streaming_export(self):
        """Verify incremental patch-based storage without full master_frames materialization and streaming export."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg not available")

        # 1. Create a synthetic 60-frame mp4 video
        video_path = os.path.join(self.test_dir, "synth_patch_test.mp4")
        cmd = [
            ffmpeg_bin, "-y",
            "-f", "lavfi", "-i", "testsrc=duration=2.5:size=64x48:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=1000:duration=2.5",
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-c:a", "aac",
            video_path
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0 or not os.path.isfile(video_path):
            self.skipTest("ffmpeg synthetic video generation failed")

        p_name = "UnitTest_IncrementalPatch"
        session = get_or_create_timeline_session(p_name)
        session.initialize_from_video_file(
            video_path=video_path,
            force_fps=24.0,
            chunk_length=30,
            target_width=64,
            target_height=48,
        )

        # In streaming mode, master_frames MUST be None initially
        self.assertIsNone(session.master_frames)
        self.assertEqual(len(session.meta["chunks"]), 2)  # 0~30, 30~60

        # 2. Patch Chunk 0: distinctive values (0.88)
        patch0 = torch.full((30, 48, 64, 3), 0.88, dtype=torch.float32)
        session.patch_chunk(
            chunk_index=0,
            start_frame=0,
            end_frame=30,
            edited_images=patch0,
            seam_blend_frames=0,
        )

        # Critical verification: master_frames must STILL be None (no 120GB RAM allocation!)
        self.assertIsNone(session.master_frames)

        # Verify patch was saved individually as safetensors
        self.assertTrue(session.has_chunk_patch(0))
        loaded_p0 = session.load_chunk_patch(0, as_float=True)
        self.assertIsNotNone(loaded_p0)
        self.assertTrue(torch.allclose(loaded_p0["frames"][:5], torch.tensor(0.88), atol=0.02))

        # 3. Verify get_previous_reference_frames for Chunk 1 loads from Chunk 0's patch
        last_f, seq_f, is_edited = session.get_previous_reference_frames(
            start_frame=30,
            ref_frames_count=10,
            target_width=64,
            target_height=48,
        )
        self.assertTrue(is_edited)
        self.assertEqual(last_f.shape, (1, 48, 64, 3))
        self.assertEqual(seq_f.shape, (10, 48, 64, 3))
        self.assertTrue(torch.allclose(seq_f, torch.tensor(0.88), atol=0.02))
        self.assertIsNone(session.master_frames)  # Still zero RAM allocation!

        # 4. Verify streaming MP4 export without master_frames
        from engine.timeline_session_manager import export_master_to_video_file
        export_res = export_master_to_video_file(
            project_name=p_name,
            output_dir=self.test_dir,
            filename="streaming_export_test.mp4",
        )
        self.assertTrue(export_res["success"])
        self.assertTrue(os.path.isfile(export_res["file_path"]))
        self.assertEqual(export_res["total_frames"], 60)

        # 5. Verify reset_chunk deletes the patch
        session.reset_chunk(0)
        self.assertFalse(session.has_chunk_patch(0))
        self.assertIsNone(session.load_chunk_patch(0))

    def test_chunk_length_change_preserves_edited_patches_in_streaming_mode(self):
        """Verify rebuilding chunk grid remaps patch files and audio by frame interval."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg not available")

        video_path = os.path.join(self.test_dir, "synth_remap_test.mp4")
        cmd = [
            ffmpeg_bin, "-y",
            "-f", "lavfi", "-i", "color=c=black:size=64x48:rate=24:duration=2.667",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2.667",
            "-frames:v", "64",
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-c:a", "aac",
            video_path,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0 or not os.path.isfile(video_path):
            self.skipTest("ffmpeg synthetic video generation failed")

        p_name = "UnitTest_ChunkRemap"
        session = get_or_create_timeline_session(p_name)
        session.initialize_from_video_file(
            video_path=video_path,
            force_fps=24.0,
            chunk_length=32,
            target_width=64,
            target_height=48,
        )
        self.assertIsNone(session.master_frames)
        self.assertEqual(len(session.meta["chunks"]), 2)

        patch0 = torch.full((32, 48, 64, 3), 0.8, dtype=torch.float32)
        sr = 44100
        patch0_samples = int(round(32 / 24.0 * sr))
        patch0_audio = {
            "waveform": torch.full((1, 2, patch0_samples), 0.5, dtype=torch.float32),
            "sample_rate": sr,
        }
        session.patch_chunk(
            chunk_index=0,
            start_frame=0,
            end_frame=32,
            edited_images=patch0,
            edited_audio=patch0_audio,
            seam_blend_frames=0,
        )

        # Split 32-frame chunk into two 16-frame chunks.
        session.initialize_from_video_file(
            video_path=video_path,
            force_fps=24.0,
            chunk_length=16,
            target_width=64,
            target_height=48,
        )
        self.assertEqual(session.meta["chunks"][0]["status"], "completed")
        self.assertEqual(session.meta["chunks"][1]["status"], "completed")
        self.assertTrue(session.has_chunk_patch(0))
        self.assertTrue(session.has_chunk_patch(1))
        assembled = session.get_assembled_frames()
        self.assertTrue(torch.allclose(assembled[20], torch.tensor(0.8), atol=0.02))
        assembled_aud = session.get_assembled_audio()
        self.assertIsNotNone(assembled_aud)
        c1_s = int(round(16 / 24.0 * sr))
        c1_e = int(round(32 / 24.0 * sr))
        self.assertTrue(torch.allclose(assembled_aud["waveform"][..., c1_s + 100:c1_e - 100], torch.tensor(0.5), atol=0.02))

        # Merge back from 16 to 32 frames.
        session.initialize_from_video_file(
            video_path=video_path,
            force_fps=24.0,
            chunk_length=32,
            target_width=64,
            target_height=48,
        )
        self.assertEqual(session.meta["chunks"][0]["status"], "completed")
        self.assertTrue(session.has_chunk_patch(0))
        self.assertTrue(torch.allclose(session.get_assembled_frames()[20], torch.tensor(0.8), atol=0.02))

        # Change to 48-frame chunks where [0, 32) only partially covers [0, 48).
        # The grid chunk is unprocessed, but the underlying edit and coverage must survive!
        session.initialize_from_video_file(
            video_path=video_path,
            force_fps=24.0,
            chunk_length=48,
            target_width=64,
            target_height=48,
        )
        self.assertEqual(session.meta["chunks"][0]["status"], "unprocessed")
        self.assertFalse(session.has_chunk_patch(0))
        self.assertAlmostEqual(session.meta["coverage_ratio"], 32 / 64.0, places=3)
        self.assertTrue(torch.allclose(session.get_assembled_frames()[20], torch.tensor(0.8), atol=0.02))
        aud_48 = session.get_assembled_audio()
        self.assertIsNotNone(aud_48)
        self.assertTrue(torch.allclose(aud_48["waveform"][..., c1_s + 100:c1_e - 100], torch.tensor(0.5), atol=0.02))

        # Switching back to 32-frame chunks restores completed status and edit audio/video.
        session.initialize_from_video_file(
            video_path=video_path,
            force_fps=24.0,
            chunk_length=32,
            target_width=64,
            target_height=48,
        )
        self.assertEqual(session.meta["chunks"][0]["status"], "completed")
        self.assertTrue(session.has_chunk_patch(0))
        self.assertAlmostEqual(session.meta["coverage_ratio"], 32 / 64.0, places=3)
        self.assertTrue(torch.allclose(session.get_assembled_frames()[20], torch.tensor(0.8), atol=0.02))

    def test_streaming_export_includes_edited_chunk_audio(self):
        """Verify streaming MP4 export retains edited chunk audio for silent and voiced videos."""
        import json
        ffmpeg_bin = shutil.which("ffmpeg")
        ffprobe_bin = shutil.which("ffprobe")
        if not ffmpeg_bin or not ffprobe_bin:
            self.skipTest("ffmpeg/ffprobe not available")

        from engine.timeline_session_manager import export_master_to_video_file

        # Case 1: silent source video + edited audio on chunk 0
        silent_video = os.path.join(self.test_dir, "silent_src.mp4")
        subprocess.run([
            ffmpeg_bin, "-y",
            "-f", "lavfi", "-i", "color=c=black:size=64x48:rate=24:duration=2.5",
            "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", silent_video,
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        p_silent = "UnitTest_SilentWithPatchAudio"
        session = get_or_create_timeline_session(p_silent)
        session.initialize_from_video_file(
            video_path=silent_video, force_fps=24.0, chunk_length=30, target_width=64, target_height=48
        )
        sr = 44100
        n_samples = int(round(30 / 24.0 * sr))
        t = torch.linspace(0, 30 / 24.0, n_samples)
        tone = 0.5 * torch.sin(2 * 3.14159265 * 440.0 * t)
        patch_aud = {"waveform": tone.view(1, 1, -1).repeat(1, 2, 1), "sample_rate": sr}
        session.patch_chunk(
            chunk_index=0, start_frame=0, end_frame=30,
            edited_images=torch.full((30, 48, 64, 3), 0.5), edited_audio=patch_aud, seam_blend_frames=0,
        )
        res = export_master_to_video_file(
            project_name=p_silent, output_dir=self.test_dir, filename="silent_with_patch_audio.mp4"
        )
        self.assertTrue(res["success"])
        self.assertTrue(res["has_audio"])
        probe = subprocess.run(
            [ffprobe_bin, "-v", "error", "-show_streams", "-of", "json", res["file_path"]],
            capture_output=True, text=True, check=True,
        )
        streams = json.loads(probe.stdout)["streams"]
        self.assertTrue(any(s["codec_type"] == "audio" for s in streams))

        # Case 2: voiced source video + edited chunk 0 audio replaces chunk 0 only
        voiced_video = os.path.join(self.test_dir, "voiced_src.mp4")
        subprocess.run([
            ffmpeg_bin, "-y",
            "-f", "lavfi", "-i", "color=c=black:size=64x48:rate=24:duration=2.5",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2.5",
            "-af", "volume=0.5",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", voiced_video,
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        p_voiced = "UnitTest_VoicedWithPatchAudio"
        v_session = get_or_create_timeline_session(p_voiced)
        v_session.initialize_from_video_file(
            video_path=voiced_video, force_fps=24.0, chunk_length=30, target_width=64, target_height=48
        )
        v_session.patch_chunk(
            chunk_index=0, start_frame=0, end_frame=30,
            edited_images=torch.full((30, 48, 64, 3), 0.3),
            edited_audio={"waveform": torch.full((1, 2, n_samples), 0.75, dtype=torch.float32), "sample_rate": sr},
            seam_blend_frames=0,
        )
        assembled_aud = v_session.get_assembled_audio()
        self.assertIsNotNone(assembled_aud)
        w = assembled_aud["waveform"]
        self.assertTrue(torch.allclose(w[..., 100:n_samples - 100], torch.tensor(0.75), atol=1e-4))
        self.assertLess(float(w[..., n_samples + 1000:-1000].abs().max().item()), 0.2)
        self.assertGreater(float(w[..., n_samples + 1000:-1000].abs().max().item()), 0.01)

    def test_streaming_export_closes_stdin_without_communicate(self):
        """Simulate POSIX CPython where Popen.communicate() fails if stdin was closed."""
        from unittest.mock import patch
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg not available")

        video_path = os.path.join(self.test_dir, "posix_pipe_test.mp4")
        subprocess.run([
            ffmpeg_bin, "-y",
            "-f", "lavfi", "-i", "color=c=black:size=64x48:rate=24:duration=1.0",
            "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", video_path,
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        p_name = "UnitTest_PosixPipe"
        session = get_or_create_timeline_session(p_name)
        session.initialize_from_video_file(
            video_path=video_path, force_fps=24.0, chunk_length=24, target_width=64, target_height=48
        )
        session.patch_chunk(
            chunk_index=0, start_frame=0, end_frame=24,
            edited_images=torch.full((24, 48, 64, 3), 0.4), seam_blend_frames=0,
        )

        real_popen = subprocess.Popen

        class StrictPosixPopen:
            def __init__(self, *args, **kwargs):
                self._proc = real_popen(*args, **kwargs)
                self._orig_close = self._proc.stdin.close if self._proc.stdin else None
                self._stdin_closed = False
                if self._proc.stdin:
                    orig_close = self._orig_close

                    def tracking_close():
                        self._stdin_closed = True
                        return orig_close()

                    self._proc.stdin.close = tracking_close

            def communicate(self, *args, **kwargs):
                if self._stdin_closed:
                    raise ValueError("flush of closed file")
                return self._proc.communicate(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._proc, name)

        from engine.timeline_session_manager import export_master_to_video_file
        with patch("engine.timeline_session_manager.subprocess.Popen", side_effect=StrictPosixPopen):
            res = export_master_to_video_file(
                project_name=p_name, output_dir=self.test_dir, filename="posix_pipe_out.mp4"
            )
        self.assertTrue(res["success"])
        self.assertTrue(os.path.isfile(res["file_path"]))

    def test_next_unedited_caps_to_chunk_length_and_avoids_duplication(self):
        """Next Unedited must clamp each slice to chunk_length in tensor and video-file modes."""
        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        reassembler = _UnwrappingNode(nodes.MiniMaxVideoPatchReassemblerNode())
        full_video = torch.zeros((96, 32, 32, 3), dtype=torch.float32)

        # Tensor mode: 96 frames, chunk_length=24
        p_tensor = "UnitTest_NextUneditedTensor"
        c0, _, ctx0, *_ = slicer.slice_chunk(
            video_file="none",
            project_name=p_tensor,
            chunk_length=24,
            slice_mode="Next Unedited (下一未编辑)",
            images=full_video,
        )
        self.assertEqual(c0.shape[0], 24)
        self.assertEqual((ctx0["start_frame"], ctx0["end_frame"]), (0, 24))
        out_imgs, _, _, _ = reassembler.reassemble_patch(
            edited_images=torch.full((24, 32, 32, 3), 0.7),
            slice_context=ctx0,
            seam_blend_frames=0,
        )
        self.assertEqual(out_imgs.shape[0], 96)

        c1, _, ctx1, *_ = slicer.slice_chunk(
            video_file="none",
            project_name=p_tensor,
            chunk_length=24,
            slice_mode="Next Unedited (下一未编辑)",
            images=full_video,
        )
        self.assertEqual(c1.shape[0], 24)
        self.assertEqual((ctx1["start_frame"], ctx1["end_frame"]), (24, 48))

        # Video-file mode
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            video_path = os.path.join(self.test_dir, "next_unedited_96.mp4")
            subprocess.run([
                ffmpeg_bin, "-y",
                "-f", "lavfi", "-i", "color=c=black:size=64x48:rate=24:duration=4.0",
                "-frames:v", "96", "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", video_path,
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            p_file = "UnitTest_NextUneditedFile"
            f0, _, fctx0, *_ = slicer.slice_chunk(
                video_file=video_path,
                project_name=p_file,
                chunk_length=24,
                slice_mode="Next Unedited (下一未编辑)",
                images=None,
            )
            self.assertEqual(f0.shape[0], 24)
            self.assertEqual((fctx0["start_frame"], fctx0["end_frame"]), (0, 24))
            fout, _, _, _ = reassembler.reassemble_patch(
                edited_images=torch.full((24, 48, 64, 3), 0.6),
                slice_context=fctx0,
                seam_blend_frames=0,
            )
            self.assertEqual(fout.shape[0], 96)
            f1, _, fctx1, *_ = slicer.slice_chunk(
                video_file=video_path,
                project_name=p_file,
                chunk_length=24,
                slice_mode="Next Unedited (下一未编辑)",
                images=None,
            )
            self.assertEqual(f1.shape[0], 24)
            self.assertEqual((fctx1["start_frame"], fctx1["end_frame"]), (24, 48))

    def test_custom_range_preserves_timeline_length_and_alignment(self):
        """Editing a custom sub-range [8, 16) must not corrupt chunk grid or total frame count."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg not available")
        video_path = os.path.join(self.test_dir, "custom_range_96.mp4")
        subprocess.run([
            ffmpeg_bin, "-y",
            "-f", "lavfi", "-i", "color=c=black:size=64x48:rate=24:duration=4.0",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4.0",
            "-frames:v", "96", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", video_path,
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        reassembler = _UnwrappingNode(nodes.MiniMaxVideoPatchReassemblerNode())
        p_name = "UnitTest_CustomRange"
        _, _, ctx, *_ = slicer.slice_chunk(
            video_file=video_path,
            project_name=p_name,
            chunk_length=24,
            slice_mode="Custom Range (自定义区间)",
            custom_start_frame=8,
            custom_end_frame=16,
            images=None,
        )
        self.assertEqual((ctx["start_frame"], ctx["end_frame"]), (8, 16))
        edited = torch.full((8, 48, 64, 3), 0.9, dtype=torch.float32)
        out_imgs, out_aud, _, _ = reassembler.reassemble_patch(
            edited_images=edited,
            slice_context=ctx,
            seam_blend_frames=0,
        )
        self.assertEqual(out_imgs.shape[0], 96)
        self.assertTrue(torch.allclose(out_imgs[:8], torch.tensor(0.0), atol=0.05))
        self.assertTrue(torch.allclose(out_imgs[8:16], torch.tensor(0.9), atol=0.02))
        self.assertTrue(torch.allclose(out_imgs[16:], torch.tensor(0.0), atol=0.05))
        sr = int(out_aud["sample_rate"])
        self.assertAlmostEqual(out_aud["waveform"].shape[-1] / float(sr), 4.0, places=2)

        # Re-slicing keeps the [8, 16) edit intact and leaves chunk 0 bounds unmodified.
        slicer.slice_chunk(
            video_file=video_path,
            project_name=p_name,
            chunk_length=24,
            chunk_index=1,
            images=None,
        )
        session = get_or_create_timeline_session(p_name)
        self.assertEqual((session.meta["chunks"][0]["start_frame"], session.meta["chunks"][0]["end_frame"]), (0, 24))
        assembled = session.get_assembled_frames()
        self.assertEqual(assembled.shape[0], 96)
        self.assertTrue(torch.allclose(assembled[8:16], torch.tensor(0.9), atol=0.02))

    def test_non_contiguous_audio_saves_and_save_failure_does_not_mark_completed(self):
        """Non-contiguous audio must persist cleanly; write errors must abort before marking completed."""
        from unittest.mock import patch
        import engine.timeline_session_manager as tsm

        p_name = "UnitTest_AtomicPatchSave"
        session = get_or_create_timeline_session(p_name)
        base = torch.zeros((48, 32, 32, 3), dtype=torch.float32)
        session.initialize_base(images=base, audio=None, fps=24.0, chunk_length=24)

        # Part A: non-contiguous stereo slice
        strided_wave = torch.full((1, 2, 48000), 0.33, dtype=torch.float32)[..., ::2]
        self.assertFalse(strided_wave.is_contiguous())
        session.patch_chunk(
            chunk_index=0, start_frame=0, end_frame=24,
            edited_images=torch.full((24, 32, 32, 3), 0.7),
            edited_audio={"waveform": strided_wave, "sample_rate": 24000},
            seam_blend_frames=0,
        )
        self.assertEqual(session.meta["chunks"][0]["status"], "completed")
        # Reload fresh session from disk (drop in-memory cache).
        with tsm._SESSION_CACHE_LOCK:
            tsm._SESSION_CACHE.pop(p_name, None)
        reloaded = get_or_create_timeline_session(p_name)
        self.assertTrue(reloaded.has_chunk_patch(0))
        loaded_p0 = reloaded.load_chunk_patch(0, as_float=True)
        self.assertIsNotNone(loaded_p0)
        self.assertIsNotNone(loaded_p0["audio"])
        self.assertTrue(torch.allclose(loaded_p0["audio"]["waveform"], torch.tensor(0.33), atol=1e-4))

        # Part B: save failure must raise and keep chunk unprocessed with no leftover temp files.
        p_fail = "UnitTest_AtomicPatchFail"
        fail_session = get_or_create_timeline_session(p_fail)
        fail_session.initialize_base(images=base, audio=None, fps=24.0, chunk_length=24)
        with patch("engine.timeline_session_manager.st_save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                fail_session.patch_chunk(
                    chunk_index=0, start_frame=0, end_frame=24,
                    edited_images=torch.full((24, 32, 32, 3), 0.9),
                    seam_blend_frames=0,
                )
        self.assertEqual(fail_session.meta["chunks"][0]["status"], "unprocessed")
        self.assertEqual(fail_session.meta["coverage_ratio"], 0.0)
        self.assertEqual(fail_session.meta["edits"], [])
        patches_dir = tsm._get_patches_dir(p_fail)
        self.assertEqual([f for f in os.listdir(patches_dir) if f.startswith(".tmp_")], [])

    def test_same_shape_tensor_replacement_and_file_to_tensor_switch(self):
        """Replacing same-shape tensor/FPS must reset session; file->tensor must clear source_video_path."""
        import engine.timeline_session_manager as tsm
        p_name = "UnitTest_TensorReplace"
        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        reassembler = _UnwrappingNode(nodes.MiniMaxVideoPatchReassemblerNode())

        white = torch.ones((48, 32, 32, 3), dtype=torch.float32)
        c0, _, ctx0, *_ = slicer.slice_chunk(
            video_file="none", project_name=p_name, chunk_length=24, chunk_index=0, force_fps=24.0, images=white
        )
        reassembler.reassemble_patch(edited_images=c0, slice_context=ctx0, seam_blend_frames=0)

        # Re-slicing the exact same tensor preserves chunk 0 edit.
        session = get_or_create_timeline_session(p_name)
        self.assertFalse(session.initialize_base(images=white, audio=None, fps=24.0, chunk_length=24))
        self.assertEqual(session.meta["chunks"][0]["status"], "completed")

        # Replacing with same-shape black tensor at 30fps must reset frames and FPS.
        black = torch.zeros((48, 32, 32, 3), dtype=torch.float32)
        sliced_black, _, ctx_b, *_ = slicer.slice_chunk(
            video_file="none", project_name=p_name, chunk_length=24, chunk_index=0, force_fps=30.0, images=black
        )
        self.assertEqual(session.meta["fps"], 30.0)
        self.assertEqual(session.meta["chunks"][0]["status"], "unprocessed")
        self.assertTrue(torch.allclose(sliced_black, torch.tensor(0.0)))
        self.assertTrue(torch.allclose(session.get_assembled_frames(), torch.tensor(0.0)))

        # Switching from video-file mode to tensor mode must clear source_video_path and persist master tensor.
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            video_path = os.path.join(self.test_dir, "switch_src.mp4")
            subprocess.run([
                ffmpeg_bin, "-y",
                "-f", "lavfi", "-i", "color=c=red:size=32x32:rate=24:duration=2.0",
                "-frames:v", "48", "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", video_path,
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            p_switch = "UnitTest_FileToTensor"
            sw = get_or_create_timeline_session(p_switch)
            sw.initialize_from_video_file(video_path=video_path, force_fps=24.0, chunk_length=24, target_width=32, target_height=32)
            self.assertEqual(sw.meta["source_video_path"], video_path)
            sw.initialize_base(images=torch.full((48, 32, 32, 3), 0.25), audio=None, fps=24.0, chunk_length=24)
            self.assertEqual(sw.meta["source_video_path"], "")
            self.assertTrue(sw.meta["master_tensor_file"].startswith("master_"))
            self.assertTrue(os.path.isfile(sw._master_file_path()))
            with tsm._SESSION_CACHE_LOCK:
                tsm._SESSION_CACHE.pop(p_switch, None)
            sw_reloaded = get_or_create_timeline_session(p_switch)
            self.assertIsNotNone(sw_reloaded.master_frames)
            self.assertTrue(torch.allclose(sw_reloaded.master_frames, torch.tensor(0.25), atol=0.02))

    def test_current_patch_only_outputs_chunk_duration_audio(self):
        """Current Patch Only must return audio matching chunk duration in tensor and file modes."""
        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        reassembler = _UnwrappingNode(nodes.MiniMaxVideoPatchReassemblerNode())
        sr = 44100

        # Tensor mode: 4s video, 1s chunk
        full_video = torch.zeros((96, 32, 32, 3), dtype=torch.float32)
        full_audio = {"waveform": torch.full((1, 2, 4 * sr), 0.2, dtype=torch.float32), "sample_rate": sr}
        c0, _, ctx0, *_ = slicer.slice_chunk(
            video_file="none", project_name="UnitTest_PatchOnlyTensor",
            chunk_length=24, chunk_index=0, force_fps=24.0, images=full_video, audio=full_audio,
        )
        out_img, out_aud, _, _ = reassembler.reassemble_patch(
            edited_images=c0, slice_context=ctx0, seam_blend_frames=0,
            output_mode="Current Patch Only (仅当前片段)", edited_audio=None,
        )
        self.assertEqual(out_img.shape[0], 24)
        self.assertAlmostEqual(out_aud["waveform"].shape[-1] / float(out_aud["sample_rate"]), 1.0, places=2)
        self.assertTrue(torch.allclose(out_aud["waveform"], torch.tensor(0.2), atol=1e-4))

        # Video-file mode: 4s voiced video, 1s chunk
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            video_path = os.path.join(self.test_dir, "voiced_4s.mp4")
            subprocess.run([
                ffmpeg_bin, "-y",
                "-f", "lavfi", "-i", "color=c=black:size=64x48:rate=24:duration=4.0",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=4.0",
                "-frames:v", "96", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", video_path,
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            fc0, _, fctx0, *_ = slicer.slice_chunk(
                video_file=video_path, project_name="UnitTest_PatchOnlyFile",
                chunk_length=24, chunk_index=0, force_fps=24.0, images=None,
            )
            fout_img, fout_aud, _, _ = reassembler.reassemble_patch(
                edited_images=fc0, slice_context=fctx0, seam_blend_frames=0,
                output_mode="Current Patch Only (仅当前片段)", edited_audio=None,
            )
            self.assertEqual(fout_img.shape[0], 24)
            self.assertAlmostEqual(fout_aud["waveform"].shape[-1] / float(fout_aud["sample_rate"]), 1.0, places=2)
            self.assertGreater(float(fout_aud["waveform"].abs().max().item()), 0.01)

    def test_seam_blend_does_not_mutate_caller_tensor(self):
        """Seam blending must clone caller's CPU float32 tensor instead of modifying it in place."""
        session = get_or_create_timeline_session("UnitTest_NoCallerMutation")
        base = torch.zeros((48, 32, 32, 3), dtype=torch.float32)
        session.initialize_base(images=base, audio=None, fps=24.0, chunk_length=24)
        caller_white = torch.ones((24, 32, 32, 3), dtype=torch.float32)
        session.patch_chunk(
            chunk_index=1, start_frame=24, end_frame=48,
            edited_images=caller_white, seam_blend_frames=4,
        )
        self.assertTrue(torch.equal(caller_white, torch.ones((24, 32, 32, 3), dtype=torch.float32)))

    def test_streaming_patch_cache_bounded_and_export_does_not_grow_cache(self):
        """Reloaded streaming export must not fill _patch_cache and LRU cache must respect limits."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg not available")
        import engine.timeline_session_manager as tsm
        video_path = os.path.join(self.test_dir, "cache_bound_96.mp4")
        subprocess.run([
            ffmpeg_bin, "-y",
            "-f", "lavfi", "-i", "color=c=black:size=32x32:rate=24:duration=4.0",
            "-frames:v", "96", "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", video_path,
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        p_name = "UnitTest_BoundedCache"
        session = get_or_create_timeline_session(p_name)
        session.initialize_from_video_file(video_path=video_path, force_fps=24.0, chunk_length=16, target_width=32, target_height=32)
        for i in range(6):
            session.patch_chunk(
                chunk_index=i, start_frame=i * 16, end_frame=(i + 1) * 16,
                edited_images=torch.full((16, 32, 32, 3), (i + 1) / 10.0), seam_blend_frames=0,
            )
        self.assertLessEqual(len(session._patch_cache), tsm.PATCH_CACHE_MAX_ENTRIES)

        with tsm._SESSION_CACHE_LOCK:
            tsm._SESSION_CACHE.pop(p_name, None)
        reloaded = get_or_create_timeline_session(p_name)
        self.assertEqual(len(reloaded._patch_cache), 0)
        res = tsm.export_master_to_video_file(project_name=p_name, output_dir=self.test_dir, filename="bounded_out.mp4")
        self.assertTrue(res["success"])
        self.assertEqual(res["total_frames"], 96)
        self.assertEqual(len(reloaded._patch_cache), 0)
        for i in range(6):
            self.assertIsNotNone(reloaded.load_chunk_patch(i, as_float=False, cache=True))
        self.assertLessEqual(len(reloaded._patch_cache), tsm.PATCH_CACHE_MAX_ENTRIES)

    def test_next_unedited_raises_when_fully_assembled(self):
        """Next Unedited must refuse to wrap back and overwrite chunk 0 when coverage is 100%."""
        slicer = _UnwrappingNode(nodes.MiniMaxVideoChunkSlicerNode())
        reassembler = _UnwrappingNode(nodes.MiniMaxVideoPatchReassemblerNode())

        # Tensor mode
        p_tensor = "UnitTest_NextUneditedDoneTensor"
        full_video = torch.zeros((48, 32, 32, 3), dtype=torch.float32)
        for idx in range(2):
            _, _, ctx, *_ = slicer.slice_chunk(
                video_file="none", project_name=p_tensor, chunk_length=24, chunk_index=idx, images=full_video
            )
            reassembler.reassemble_patch(
                edited_images=torch.full((24, 32, 32, 3), 0.7 if idx == 0 else 0.4),
                slice_context=ctx, seam_blend_frames=0,
            )
        with self.assertRaisesRegex(ValueError, "100% assembled"):
            slicer.slice_chunk(
                video_file="none", project_name=p_tensor, chunk_length=24,
                slice_mode="Next Unedited (下一未编辑)", images=full_video,
            )
        session = get_or_create_timeline_session(p_tensor)
        self.assertTrue(torch.allclose(session.master_frames[:24], torch.tensor(0.7), atol=0.02))

        # Video-file mode
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            video_path = os.path.join(self.test_dir, "done_48.mp4")
            subprocess.run([
                ffmpeg_bin, "-y",
                "-f", "lavfi", "-i", "color=c=black:size=32x32:rate=24:duration=2.0",
                "-frames:v", "48", "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", video_path,
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            p_file = "UnitTest_NextUneditedDoneFile"
            for idx in range(2):
                _, _, ctx, *_ = slicer.slice_chunk(
                    video_file=video_path, project_name=p_file, chunk_length=24, chunk_index=idx, images=None
                )
                reassembler.reassemble_patch(
                    edited_images=torch.full((24, 32, 32, 3), 0.8 if idx == 0 else 0.3),
                    slice_context=ctx, seam_blend_frames=0,
                )
            with self.assertRaisesRegex(ValueError, "100% assembled"):
                slicer.slice_chunk(
                    video_file=video_path, project_name=p_file, chunk_length=24,
                    slice_mode="Next Unedited (下一未编辑)", images=None,
                )
            f_session = get_or_create_timeline_session(p_file)
            self.assertTrue(torch.allclose(f_session.get_assembled_frames()[:24], torch.tensor(0.8), atol=0.02))

    def test_tensor_master_save_failure_rolls_back_and_does_not_swallow(self):
        """Master safetensors write failure must raise, roll back memory, and keep disk consistent."""
        from unittest.mock import patch
        import engine.timeline_session_manager as tsm

        p_name = "UnitTest_MasterSaveRollback"
        session = get_or_create_timeline_session(p_name)
        black = torch.zeros((48, 32, 32, 3), dtype=torch.float32)
        session.initialize_base(images=black, audio=None, fps=24.0, chunk_length=24)

        real_atomic_save = tsm._atomic_save_safetensors

        def _fail_master_only(tensors, target_path):
            if os.path.basename(target_path).startswith("master"):
                raise OSError("disk full on master")
            return real_atomic_save(tensors, target_path)

        with patch("engine.timeline_session_manager._atomic_save_safetensors", side_effect=_fail_master_only):
            with self.assertRaises(OSError):
                session.patch_chunk(
                    chunk_index=0, start_frame=0, end_frame=24,
                    edited_images=torch.ones((24, 32, 32, 3), dtype=torch.float32),
                    seam_blend_frames=0,
                )
        self.assertEqual(session.meta["chunks"][0]["status"], "unprocessed")
        self.assertEqual(session.meta["edits"], [])
        self.assertTrue(torch.allclose(session.master_frames, torch.tensor(0.0)))

        with tsm._SESSION_CACHE_LOCK:
            tsm._SESSION_CACHE.pop(p_name, None)
        reloaded = get_or_create_timeline_session(p_name)
        self.assertEqual(reloaded.meta["chunks"][0]["status"], "unprocessed")
        self.assertTrue(torch.allclose(reloaded.master_frames, torch.tensor(0.0)))

    def test_reset_chunk_metadata_failure_preserves_surviving_frames(self):
        """If metadata persistence fails during reset_chunk split, old patch must remain intact."""
        from unittest.mock import patch
        import engine.timeline_session_manager as tsm

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg not available")
        video_path = os.path.join(self.test_dir, "reset_split_96.mp4")
        subprocess.run([
            ffmpeg_bin, "-y",
            "-f", "lavfi", "-i", "color=c=black:size=32x32:rate=24:duration=4.0",
            "-frames:v", "96", "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", video_path,
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        p_name = "UnitTest_ResetAtomic"
        session = get_or_create_timeline_session(p_name)
        session.initialize_from_video_file(video_path=video_path, force_fps=24.0, chunk_length=48, target_width=32, target_height=32)
        sr = 44100
        aud_48 = {"waveform": torch.full((1, 2, int(round(48 / 24.0 * sr))), 0.6, dtype=torch.float32), "sample_rate": sr}
        session.patch_chunk(
            chunk_index=0, start_frame=0, end_frame=48,
            edited_images=torch.full((48, 32, 32, 3), 0.85),
            edited_audio=aud_48, seam_blend_frames=0,
        )
        old_patch_path = session._edit_patch_path(session.meta["edits"][0])
        self.assertTrue(os.path.isfile(old_patch_path))

        session.initialize_from_video_file(video_path=video_path, force_fps=24.0, chunk_length=24, target_width=32, target_height=32)
        with patch("engine.timeline_session_manager.atomic_write_json", side_effect=OSError("meta write failed")):
            with self.assertRaises(OSError):
                session.reset_chunk(0)
        self.assertTrue(os.path.isfile(old_patch_path))

        with tsm._SESSION_CACHE_LOCK:
            tsm._SESSION_CACHE.pop(p_name, None)
        reloaded = get_or_create_timeline_session(p_name)
        self.assertTrue(torch.allclose(reloaded.get_assembled_frames()[24:48], torch.tensor(0.85), atol=0.02))
        s24 = int(round(24 / 24.0 * sr))
        s48 = int(round(48 / 24.0 * sr))
        reloaded_aud = reloaded.get_assembled_audio()
        self.assertIsNotNone(reloaded_aud)
        self.assertTrue(torch.allclose(reloaded_aud["waveform"][..., s24 + 100:s48 - 100], torch.tensor(0.6), atol=0.02))

        # Now succeed: [0, 24) reset, [24, 48) survives, old file removed.
        self.assertTrue(reloaded.reset_chunk(0))
        self.assertFalse(os.path.isfile(old_patch_path))
        self.assertEqual(reloaded.meta["chunks"][0]["status"], "unprocessed")
        self.assertEqual(reloaded.meta["chunks"][1]["status"], "completed")
        self.assertTrue(torch.allclose(reloaded.get_assembled_frames()[24:48], torch.tensor(0.85), atol=0.02))

    def test_tensor_signature_detects_alternating_row_edits_and_audio_only_replacement(self):
        """Signature must catch odd-row edits; audio-only change must refresh unedited master audio."""
        import engine.timeline_session_manager as tsm

        base = torch.zeros((48, 32, 32, 3), dtype=torch.float32)
        odd_rows = base.clone()
        odd_rows[:, 1::2, :, :] = 1.0
        self.assertNotEqual(tsm._compute_tensor_signature(base, 24.0), tsm._compute_tensor_signature(odd_rows, 24.0))

        p_name = "UnitTest_SigAndAudioRefresh"
        session = get_or_create_timeline_session(p_name)
        sr = 44100
        aud_a = {"waveform": torch.full((1, 2, 2 * sr), 0.1, dtype=torch.float32), "sample_rate": sr}
        aud_b = {"waveform": torch.full((1, 2, 2 * sr), 0.5, dtype=torch.float32), "sample_rate": sr}
        session.initialize_base(images=base, audio=aud_a, fps=24.0, chunk_length=24)

        # Updating only odd rows must trigger full refresh.
        self.assertTrue(session.initialize_base(images=odd_rows, audio=aud_a, fps=24.0, chunk_length=24))
        self.assertTrue(torch.allclose(session.master_frames[:, 1::2, :, :], torch.tensor(1.0)))

        # Edit chunk 0 (video-only edit).
        session.patch_chunk(
            chunk_index=0, start_frame=0, end_frame=24,
            edited_images=torch.full((24, 32, 32, 3), 0.75), seam_blend_frames=0,
        )
        # Replace audio only -> master_audio updates while chunk 0 video edit persists!
        self.assertTrue(session.initialize_base(images=odd_rows, audio=aud_b, fps=24.0, chunk_length=24))
        self.assertTrue(torch.allclose(session.master_audio["waveform"], torch.tensor(0.5), atol=1e-4))
        self.assertTrue(torch.allclose(session.master_frames[:24], torch.tensor(0.75), atol=0.02))

    def test_lru_cache_split_slice_does_not_retain_parent_storage(self):
        """Split edit tensors must clone out of parent storage and report exact cached bytes."""
        p_name = "UnitTest_CompactSplitStorage"
        session = get_or_create_timeline_session(p_name)
        base = torch.zeros((96, 32, 32, 3), dtype=torch.float32)
        session.initialize_base(images=base, audio=None, fps=24.0, chunk_length=48)
        session.patch_chunk(
            chunk_index=0, start_frame=0, end_frame=48,
            edited_images=torch.full((48, 32, 32, 3), 0.6),
            edited_audio={"waveform": torch.full((1, 2, 2 * 44100), 0.4), "sample_rate": 44100},
            seam_blend_frames=0,
        )
        session.initialize_base(images=base, audio=None, fps=24.0, chunk_length=24)
        self.assertTrue(session.reset_chunk(0))
        self.assertEqual(len(session.meta["edits"]), 1)
        split_rec = session.meta["edits"][0]
        cached = session._patch_cache[split_rec["edit_id"]]
        frames = cached["frames"]
        wav = cached["audio"]["waveform"]
        self.assertEqual(frames.untyped_storage().nbytes(), frames.numel() * frames.element_size())
        self.assertEqual(wav.untyped_storage().nbytes(), wav.numel() * wav.element_size())
        expected_bytes = sum(session._cache_entry_bytes(v) for v in session._patch_cache.values())
        self.assertEqual(session._patch_cache_bytes, expected_bytes)

    def test_master_saved_then_meta_json_failure_preserves_old_master_on_disk(self):
        """If master_*.safetensors writes before session_meta.json fails, old disk state stays intact."""
        from unittest.mock import patch
        import engine.timeline_session_manager as tsm

        p_name = "UnitTest_VersionedMasterTx"
        session = get_or_create_timeline_session(p_name)
        black = torch.zeros((48, 32, 32, 3), dtype=torch.float32)
        sr = 44100
        silent = {"waveform": torch.zeros((1, 2, 2 * sr), dtype=torch.float32), "sample_rate": sr}
        session.initialize_base(images=black, audio=silent, fps=24.0, chunk_length=24)
        old_master_path = session._master_file_path()
        self.assertTrue(os.path.isfile(old_master_path))

        edited_aud = {"waveform": torch.full((1, 2, sr), 0.7, dtype=torch.float32), "sample_rate": sr}
        with patch("engine.timeline_session_manager.atomic_write_json", side_effect=OSError("meta disk full")):
            with self.assertRaises(OSError):
                session.patch_chunk(
                    chunk_index=0, start_frame=0, end_frame=24,
                    edited_images=torch.ones((24, 32, 32, 3), dtype=torch.float32),
                    edited_audio=edited_aud, seam_blend_frames=0,
                )

        self.assertEqual(session.meta["chunks"][0]["status"], "unprocessed")
        self.assertEqual(session.meta["edits"], [])
        self.assertTrue(os.path.isfile(old_master_path))
        tl_dir = tsm._get_timeline_dir(p_name)
        masters = [f for f in os.listdir(tl_dir) if f.startswith("master") and f.endswith(".safetensors")]
        self.assertEqual(masters, [os.path.basename(old_master_path)])

        with tsm._SESSION_CACHE_LOCK:
            tsm._SESSION_CACHE.pop(p_name, None)
        reloaded = get_or_create_timeline_session(p_name)
        self.assertEqual(reloaded.meta["chunks"][0]["status"], "unprocessed")
        self.assertEqual(reloaded.meta["edits"], [])
        self.assertTrue(torch.allclose(reloaded.master_frames, torch.tensor(0.0)))
        self.assertTrue(torch.allclose(reloaded.master_audio["waveform"], torch.tensor(0.0)))

    def test_resolution_change_meta_failure_preserves_existing_patches(self):
        """Resolution change failing on JSON write must not delete existing patches or mark them lost."""
        from unittest.mock import patch
        import engine.timeline_session_manager as tsm

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg not available")
        video_path = os.path.join(self.test_dir, "res_change_48.mp4")
        subprocess.run([
            ffmpeg_bin, "-y",
            "-f", "lavfi", "-i", "color=c=black:size=32x32:rate=24:duration=2.0",
            "-frames:v", "48", "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", video_path,
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        p_name = "UnitTest_ResChangeTx"
        session = get_or_create_timeline_session(p_name)
        session.initialize_from_video_file(video_path=video_path, force_fps=24.0, chunk_length=24, target_width=32, target_height=32)
        session.patch_chunk(
            chunk_index=0, start_frame=0, end_frame=24,
            edited_images=torch.full((24, 32, 32, 3), 0.8), seam_blend_frames=0,
        )
        edit_path = session._edit_patch_path(session.meta["edits"][0])
        self.assertTrue(os.path.isfile(edit_path))

        with patch("engine.timeline_session_manager.atomic_write_json", side_effect=OSError("meta write failed")):
            with self.assertRaises(OSError):
                session.initialize_from_video_file(video_path=video_path, force_fps=24.0, chunk_length=24, target_width=64, target_height=64)

        self.assertTrue(os.path.isfile(edit_path))
        self.assertEqual(session.meta["chunks"][0]["status"], "completed")
        self.assertEqual(session.meta["width"], 32)
        with tsm._SESSION_CACHE_LOCK:
            tsm._SESSION_CACHE.pop(p_name, None)
        reloaded = get_or_create_timeline_session(p_name)
        self.assertEqual(reloaded.meta["chunks"][0]["status"], "completed")
        self.assertTrue(torch.allclose(reloaded.get_assembled_frames()[:24], torch.tensor(0.8), atol=0.02))

    def test_slicer_and_reassembler_emit_comfyui_executed_ui_payload(self):
        """Both nodes must emit non-empty UI payloads so ComfyUI execution.py dispatches executed events."""
        slicer = nodes.MiniMaxVideoChunkSlicerNode()
        reassembler = nodes.MiniMaxVideoPatchReassemblerNode()
        self.assertTrue(getattr(reassembler, "OUTPUT_NODE", False))

        full_video = torch.zeros((48, 32, 32, 3), dtype=torch.float32)
        s_ret = slicer.slice_chunk(
            video_file="none", project_name="UnitTest_UIPayload", chunk_length=24, chunk_index=0, images=full_video
        )
        self.assertIsInstance(s_ret, dict)
        self.assertIn("ui", s_ret)
        self.assertIn("timeline_state", s_ret["ui"])
        ctx = s_ret["result"][2]

        r_ret = reassembler.reassemble_patch(
            edited_images=torch.full((24, 32, 32, 3), 0.5),
            slice_context=ctx, seam_blend_frames=0,
        )
        self.assertIsInstance(r_ret, dict)
        self.assertIn("ui", r_ret)
        self.assertTrue(r_ret["ui"]["timeline_state"][0]["saved"])
        self.assertEqual(len(r_ret["ui"]["timeline_state"][0]["meta"]["edits"]), 1)

        try:
            import execution
            _, s_ui, _ = execution.get_output_from_returns([s_ret], slicer)
            _, r_ui, _ = execution.get_output_from_returns([r_ret], reassembler)
            self.assertGreater(len(s_ui), 0)
            self.assertGreater(len(r_ui), 0)
            self.assertEqual(r_ui["timeline_state"][0]["meta"]["gaps"][0]["start_frame"], 24)
        except ImportError:
            pass

    def test_large_video_checkerboard_inversion_and_long_audio_shift_detected(self):
        """Full-byte digests must catch 72 MiB checkerboard inversion and 90s audio impulse shift."""
        import engine.timeline_session_manager as tsm

        # 72 MiB uint8-equivalent float32 video: 6 * 1024 * 1024 * 3 floats = 75,497,472 bytes (~72 MiB)
        h, w = 512, 512
        yy = torch.arange(h).view(h, 1)
        xx = torch.arange(w).view(1, w)
        board = ((yy + xx) % 2).float().view(1, h, w, 1).repeat(24, 1, 1, 3)
        # 24 * 512 * 512 * 3 * 4 = 72 MiB
        inverted = 1.0 - board
        self.assertGreater(board.numel() * board.element_size(), 64 * 1024 * 1024)
        self.assertNotEqual(tsm._compute_tensor_signature(board, 24.0), tsm._compute_tensor_signature(inverted, 24.0))

        # 90s stereo 48kHz audio (> 32 MiB float32) with single impulse shifted by 250ms
        sr = 48000
        n = 90 * sr
        wav1 = torch.zeros((1, 2, n), dtype=torch.float32)
        wav2 = torch.zeros((1, 2, n), dtype=torch.float32)
        wav1[:, :, sr * 10] = 1.0
        wav2[:, :, sr * 10 + int(0.25 * sr)] = 1.0
        self.assertGreater(wav1.numel() * wav1.element_size(), 32 * 1024 * 1024)
        self.assertNotEqual(
            tsm._compute_audio_signature({"waveform": wav1, "sample_rate": sr}),
            tsm._compute_audio_signature({"waveform": wav2, "sample_rate": sr}),
        )

    def test_shorter_replacement_audio_preserves_second_half_edited_audio(self):
        """Replacing base audio with a shorter track must pad it before overlaying later edited audio."""
        p_name = "UnitTest_ShortBaseAudio"
        session = get_or_create_timeline_session(p_name)
        sr = 44100
        base_img = torch.zeros((48, 32, 32, 3), dtype=torch.float32)
        aud_2s = {"waveform": torch.full((1, 2, 2 * sr), 0.1, dtype=torch.float32), "sample_rate": sr}
        session.initialize_base(images=base_img, audio=aud_2s, fps=24.0, chunk_length=24)

        edited_2nd_sec = {"waveform": torch.full((1, 2, sr), 0.8, dtype=torch.float32), "sample_rate": sr}
        session.patch_chunk(
            chunk_index=1, start_frame=24, end_frame=48,
            edited_images=torch.full((24, 32, 32, 3), 0.5),
            edited_audio=edited_2nd_sec, seam_blend_frames=0,
        )

        # Replace with a 1s base audio track.
        aud_1s = {"waveform": torch.full((1, 2, sr), 0.3, dtype=torch.float32), "sample_rate": sr}
        self.assertTrue(session.initialize_base(images=base_img, audio=aud_1s, fps=24.0, chunk_length=24))
        self.assertEqual(session.master_audio["waveform"].shape[-1], 2 * sr)
        self.assertTrue(torch.allclose(session.master_audio["waveform"][..., :sr - 100], torch.tensor(0.3), atol=1e-4))
        self.assertTrue(torch.allclose(session.master_audio["waveform"][..., sr + 100:], torch.tensor(0.8), atol=1e-4))

    def test_tensor_mode_reset_chunk_restores_original_frames_and_audio(self):
        """Resetting a chunk in tensor mode must restore base frames and audio from versioned base file."""
        import engine.timeline_session_manager as tsm
        p_name = "UnitTest_TensorResetRestore"
        session = get_or_create_timeline_session(p_name)
        sr = 44100
        black = torch.zeros((48, 32, 32, 3), dtype=torch.float32)
        base_aud = {"waveform": torch.full((1, 2, 2 * sr), 0.1, dtype=torch.float32), "sample_rate": sr}
        session.initialize_base(images=black, audio=base_aud, fps=24.0, chunk_length=24)

        session.patch_chunk(
            chunk_index=0, start_frame=0, end_frame=24,
            edited_images=torch.ones((24, 32, 32, 3), dtype=torch.float32),
            edited_audio={"waveform": torch.full((1, 2, sr), 0.8, dtype=torch.float32), "sample_rate": sr},
            seam_blend_frames=0,
        )
        self.assertTrue(torch.allclose(session.master_frames[:24], torch.tensor(1.0), atol=0.02))
        self.assertTrue(torch.allclose(session.master_audio["waveform"][..., :sr], torch.tensor(0.8), atol=1e-4))

        self.assertTrue(session.reset_chunk(0))
        self.assertEqual(session.meta["coverage_ratio"], 0.0)
        self.assertTrue(torch.allclose(session.master_frames[:24], torch.tensor(0.0), atol=0.02))
        self.assertTrue(torch.allclose(session.master_audio["waveform"][..., :sr], torch.tensor(0.1), atol=1e-4))

        with tsm._SESSION_CACHE_LOCK:
            tsm._SESSION_CACHE.pop(p_name, None)
        reloaded = get_or_create_timeline_session(p_name)
        self.assertEqual(reloaded.meta["coverage_ratio"], 0.0)
        self.assertTrue(torch.allclose(reloaded.master_frames[:24], torch.tensor(0.0), atol=0.02))
        self.assertTrue(torch.allclose(reloaded.master_audio["waveform"][..., :sr], torch.tensor(0.1), atol=1e-4))

    def test_v211_stability_fixes(self):
        import threading
        from unittest.mock import patch
        import engine.timeline_session_manager as tsm

        p_name = "Test_v211_Stability"
        session = get_or_create_timeline_session(p_name)
        rgba_odd = torch.zeros((48, 33, 35, 4), dtype=torch.float32)
        rgba_odd[..., 0] = 0.2
        rgba_odd[..., 3] = 1.0
        session.initialize_base(images=rgba_odd, audio=None, fps=24.0, chunk_length=24)

        # 1. _fit_frames_u8 handles 0-frame tensors and strips alpha channel
        empty_fit = session._fit_frames_u8(torch.zeros((0, 16, 16, 3)), 4, 16, 16)
        self.assertEqual(tuple(empty_fit.shape), (4, 16, 16, 3))
        rgba_fit = session._fit_frames_u8(rgba_odd[:4], 4, 32, 34)
        self.assertEqual(tuple(rgba_fit.shape), (4, 32, 34, 3))

        # 2. Empty patch rejected explicitly
        with self.assertRaises(ValueError):
            session.patch_chunk(0, 0, 24, torch.zeros((0, 33, 35, 4)), seam_blend_frames=0)

        # 3. Open-interval cosine blend for default seam_blend_frames=2 actually blends (not [0, 1] jump)
        session.patch_chunk(0, 0, 24, torch.zeros((24, 33, 35, 4)), seam_blend_frames=0)
        session.patch_chunk(1, 24, 48, torch.ones((24, 33, 35, 4)), seam_blend_frames=2)
        self.assertGreater(float(session.master_frames[24].mean().item()), 0.1)
        self.assertLess(float(session.master_frames[24].mean().item()), 0.5)
        self.assertGreater(float(session.master_frames[25].mean().item()), 0.5)
        self.assertLess(float(session.master_frames[25].mean().item()), 0.9)

        # 4. Concurrent get_meta_snapshot & patch_chunk under session RLock
        errs = []

        def _reader():
            try:
                for _ in range(10):
                    snap = session.get_meta_snapshot()
                    self.assertIn("chunks", snap)
            except Exception as exc:
                errs.append(exc)

        t = threading.Thread(target=_reader)
        t.start()
        session.patch_chunk(0, 0, 24, torch.full((24, 33, 35, 4), 0.5), seam_blend_frames=0)
        t.join()
        self.assertEqual(errs, [])

        # 5. Short ffmpeg decode in _compose_range_frames_u8 fits to seg_len without mask mismatch
        session.meta["source_video_path"] = __file__
        session.meta["total_frames"] = 48
        session.meta["width"] = 34
        session.meta["height"] = 32
        session.master_frames = None
        short_frames = torch.full((18, 32, 34, 3), 64, dtype=torch.uint8)
        with patch.object(tsm, "extract_video_chunk_ffmpeg", return_value=short_frames):
            out = session._compose_range_frames_u8(0, 24, 32, 34, cache=False)
            self.assertEqual(tuple(out.shape), (24, 32, 34, 3))

        # 6. Missing edit fallback in get_previous_reference_frames returns is_edited=False
        session.meta["edits"] = [{
            "edit_id": "missing_edit",
            "file": "does_not_exist.safetensors",
            "start_frame": 0,
            "end_frame": 24,
        }]
        with patch.object(tsm, "extract_video_chunk_ffmpeg", return_value=torch.zeros((8, 32, 34, 3), dtype=torch.float32)):
            _, _, is_ed = session.get_previous_reference_frames(24, ref_frames_count=4)
            self.assertFalse(is_ed)

        # 7. Failed probe_video_info is not cached
        tsm._VIDEO_PROBE_CACHE.clear()
        with patch.object(tsm, "get_ffprobe_path", return_value="ffprobe"), \
             patch.object(tsm.subprocess, "run", side_effect=RuntimeError("transient")):
            bad = tsm.probe_video_info(__file__)
            self.assertEqual(bad["width"], 0)
            self.assertEqual(len(tsm._VIDEO_PROBE_CACHE), 0)


if __name__ == "__main__":
    unittest.main()


