"""Unit and integration tests for MiniMax Clip Bin system."""

import os
import sys
import json
import shutil
import tempfile
import types
import unittest
from unittest import mock
import torch

_repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

import nodes
from engine.clip_bin_manager import (
    load_project_index,
    rebuild_project_index,
    list_projects,
    tensor_to_pil,
    pil_to_tensor,
    delete_clip_asset,
    resolve_source_video_path,
)


def setup_temp_folder_paths():
    temp_dir = tempfile.mkdtemp(prefix="minimax_clip_bin_test_")
    dummy_folder_paths = types.ModuleType("folder_paths")
    dummy_folder_paths.get_output_directory = lambda: temp_dir
    sys.modules["folder_paths"] = dummy_folder_paths
    # Isolate from any real clip_bin_config.json the user may have configured.
    os.environ["MINIMAX_CLIP_BIN_DIR"] = temp_dir
    return temp_dir


class TestClipBin(unittest.TestCase):
    def test_explicit_root_in_auto_ignores_existing_clips(self):
        for picker_class in (nodes.MiniMaxClipBinPickerNode, nodes.MiniMaxClipBinTreePickerNode):
            with self.subTest(picker=picker_class.__name__), mock.patch.object(
                nodes, "load_project_index", return_value={"clips": [{"clip_id": "existing"}]}
            ), mock.patch.object(nodes, "load_clip_asset") as load:
                result = picker_class().pick_clip(clip_selection="initial")["result"]
                self.assertIsNone(result[0])
                self.assertEqual(result[3:6], ("", "[INITIAL_GENERATION]", ""))
                self.assertEqual(result[6]["project_name"], "Default_Project")
                self.assertIsNone(result[6]["prev_latent"])
                load.assert_not_called()
                with self.assertRaisesRegex(ValueError, "Strict Chaining requires a clip"):
                    picker_class().pick_clip(clip_selection="initial", mode="Strict Chaining")
                load.assert_not_called()

    def test_invalid_custom_clip_path_falls_back_to_project(self):
        temp_dir = setup_temp_folder_paths()
        try:
            bogus_dir = os.path.join(temp_dir, "loras", "h3", "pi")
            os.makedirs(bogus_dir, exist_ok=True)
            for picker_class in (nodes.MiniMaxClipBinPickerNode, nodes.MiniMaxClipBinTreePickerNode):
                with self.subTest(picker=picker_class.__name__):
                    result = picker_class().pick_clip(
                        project_name="黄蓉",
                        clip_selection="initial",
                        custom_clip_path=bogus_dir,
                    )["result"]
                    self.assertIsNone(result[0])
                    self.assertEqual(result[4], "[INITIAL_GENERATION]")
                    self.assertEqual(result[6]["project_name"], "黄蓉")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_clip_bin_saver_and_picker_with_images(self):
        temp_dir = setup_temp_folder_paths()
        try:
            # Mock AV Latent (MiniMax H3 format)
            v = torch.randn(1, 16, 7, 32, 32)
            a = torch.randn(1, 16, 2, 16)
            latent = nodes.pack_av_latent(v, a)


            # Mock images [B, H, W, C]
            images = torch.rand(24, 64, 64, 3, dtype=torch.float32)

            saver = nodes.MiniMaxClipBinSaverNode()
            res_save = saver.save_clip(
                latent=latent,
                project_name="SciFi_Film",
                shot_tag="Opening_Shot",
                rating=5,
                images=images,
                prompt="A spaceship descending through clouds",
                video_file_name="SciFi_001.mp4"
            )

            assert "result" in res_save and "ui" in res_save
            clip_id, preview_img, bin_path = res_save["result"]
            assert clip_id.startswith("clip_")
            assert "Opening_Shot" in clip_id
            assert os.path.isdir(bin_path)

            # Check files
            assert os.path.isfile(os.path.join(bin_path, "latent.safetensors"))
            assert os.path.isfile(os.path.join(bin_path, "first_frame.png"))
            assert os.path.isfile(os.path.join(bin_path, "tail_frame.png"))
            assert os.path.isfile(os.path.join(bin_path, "preview.png"))
            assert os.path.isfile(os.path.join(bin_path, "meta.json"))

            # Test Picker
            picker = nodes.MiniMaxClipBinPickerNode()
            res_pick = picker.pick_clip(
                project_name="SciFi_Film",
                filter_rating="All (1-5 ⭐)",
                clip_selection="latest"
            )

            assert "result" in res_pick and "ui" in res_pick
            out_latent, tail_frame, first_frame, prompt_str, loaded_id, lineage_json, clip_ctx, _ = res_pick["result"]

            assert loaded_id == clip_id
            assert prompt_str == "A spaceship descending through clouds"
            assert tail_frame.shape == (1, 64, 64, 3)
            assert first_frame.shape == (1, 64, 64, 3)
            assert clip_ctx["project_name"] == "SciFi_Film"
            assert clip_ctx["clip_id"] == clip_id
            assert clip_ctx["prev_latent"] is out_latent

            # Verify Saver auto-syncs project_name and parent_clip_id from clip_context
            res_save_2 = saver.save_clip(
                latent=latent,
                project_name="Default_Project",
                shot_tag="Auto (自动编号)",
                clip_context=clip_ctx,
            )
            clip_id_2, _, bin_path_2 = res_save_2["result"]
            assert "SciFi_Film" in bin_path_2
            with open(os.path.join(bin_path_2, "meta.json"), "r", encoding="utf-8") as mf:
                meta2 = json.load(mf)
            assert meta2["parent_clip_id"] == clip_id

            # Verify IS_CHANGED invalidates cache when new clip is saved
            sig_before = nodes.MiniMaxClipBinPickerNode.IS_CHANGED(project_name="SciFi_Film", clip_selection="latest")
            sig_same = nodes.MiniMaxClipBinPickerNode.IS_CHANGED(project_name="SciFi_Film", clip_selection="latest")
            self.assertEqual(sig_before, sig_same)
            saver.save_clip(latent=latent, project_name="SciFi_Film", shot_tag="Shot_3")
            sig_after = nodes.MiniMaxClipBinPickerNode.IS_CHANGED(project_name="SciFi_Film", clip_selection="latest")
            self.assertNotEqual(sig_before, sig_after)

            # Verify AV Latent integrity
            unpacked_v, unpacked_a = nodes._unpack_latent(out_latent)
            assert unpacked_v.shape == v.shape
            assert unpacked_a is not None and unpacked_a.shape == a.shape

            print("test_clip_bin_saver_and_picker_with_images passed!")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


    def test_clip_bin_saver_without_images_fallback(self):
        temp_dir = setup_temp_folder_paths()
        try:
            v = torch.randn(1, 16, 4, 16, 16)
            latent = nodes.pack_av_latent(v, None)

            saver = nodes.MiniMaxClipBinSaverNode()
            res_save = saver.save_clip(
                latent=latent,
                project_name="CyberCity",
                shot_tag="Neon_Alley",
                rating=3,
                images=None,
                prompt="Cyberpunk rain"
            )

            clip_id, preview_img, bin_path = res_save["result"]
            assert os.path.isfile(os.path.join(bin_path, "first_frame.png"))
            assert os.path.isfile(os.path.join(bin_path, "tail_frame.png"))
            assert preview_img.ndim == 4 and preview_img.shape[-1] == 3

            picker = nodes.MiniMaxClipBinPickerNode()
            res_pick = picker.pick_clip(
                project_name="CyberCity",
                filter_rating="All (1-5 ⭐)",
                clip_selection=clip_id
            )
            out_latent, tail_frame, first_frame, prompt_str, loaded_id, lineage_json, clip_ctx, _ = res_pick["result"]
            assert loaded_id == clip_id
            assert tail_frame.ndim == 4
            assert clip_ctx["project_name"] == "CyberCity"

            print("test_clip_bin_saver_without_images_fallback passed!")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


    def test_rating_filter(self):
        temp_dir = setup_temp_folder_paths()
        try:
            v = torch.randn(1, 16, 4, 16, 16)
            latent = nodes.pack_av_latent(v, None)
            saver = nodes.MiniMaxClipBinSaverNode()

            # Clip 1: rating 2 (bad take)
            res1 = saver.save_clip(latent=latent, project_name="RatingTest", shot_tag="BadTake", rating=2)
            id1 = res1["result"][0]

            # Clip 2: rating 5 (great take)
            res2 = saver.save_clip(latent=latent, project_name="RatingTest", shot_tag="GreatTake", rating=5)
            id2 = res2["result"][0]

            # Clip 3: rating 1 (trash)
            res3 = saver.save_clip(latent=latent, project_name="RatingTest", shot_tag="Trash", rating=1)
            id3 = res3["result"][0]

            picker = nodes.MiniMaxClipBinPickerNode()

            # Filter 5 stars with 'latest': Should skip id3 (rating 1) and pick id2 (rating 5)
            res_pick5 = picker.pick_clip(
                project_name="RatingTest",
                filter_rating="⭐⭐⭐⭐⭐ (5 ⭐)",
                clip_selection="latest"
            )
            assert res_pick5["result"][4] == id2

            # Filter All with 'latest': Should pick id3 (the most recent one)
            res_pick_all = picker.pick_clip(
                project_name="RatingTest",
                filter_rating="All (1-5 ⭐)",
                clip_selection="latest"
            )
            assert res_pick_all["result"][4] == id3

            print("test_rating_filter passed!")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


    def test_index_auto_rebuild(self):
        temp_dir = setup_temp_folder_paths()
        try:
            v = torch.randn(1, 16, 4, 16, 16)
            latent = nodes.pack_av_latent(v, None)
            saver = nodes.MiniMaxClipBinSaverNode()

            res = saver.save_clip(latent=latent, project_name="RebuildTest", shot_tag="Scene1", rating=4)
            clip_id = res["result"][0]

            # Delete the .bin_index.json
            from engine.clip_bin_manager import _get_index_path
            idx_path = _get_index_path("RebuildTest")
            assert os.path.isfile(idx_path)
            os.remove(idx_path)
            assert not os.path.isfile(idx_path)

            # Call load_project_index: it should auto rebuild
            idx = load_project_index("RebuildTest")
            assert idx["total_clips"] == 1
            assert idx["clips"][0]["clip_id"] == clip_id

            print("test_index_auto_rebuild passed!")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


    def test_auto_initial_and_chaining_unified_workflow(self):
        temp_dir = setup_temp_folder_paths()
        try:
            picker = nodes.MiniMaxClipBinPickerNode()
            saver = nodes.MiniMaxClipBinSaverNode()

            # 1. First run: Empty project with Auto mode -> should return Initial Mode (None latent)
            res_init = picker.pick_clip(
                project_name="UnifiedProject",
                mode="Auto (首段全新 / 后续自动接力)"
            )
            assert res_init["result"][0] is None
            assert res_init["result"][4] == "[INITIAL_GENERATION]"

            # 2. Save Clip 1 with Auto shot_tag -> should become Shot 1
            v1 = torch.randn(1, 16, 4, 16, 16)
            latent1 = nodes.pack_av_latent(v1, None)
            res_s1 = saver.save_clip(
                latent=latent1,
                project_name="UnifiedProject",
                shot_tag="Auto (自动编号)"
            )
            clip1_id = res_s1["result"][0]
            assert "Shot 1" in clip1_id or "Shot1" in clip1_id or "_Shot_1" in clip1_id or "Shot" in clip1_id

            # 3. Second run: Same project with Auto mode -> should automatically pick Clip 1!
            res_pick1 = picker.pick_clip(
                project_name="UnifiedProject",
                mode="Auto (首段全新 / 后续自动接力)"
            )
            assert res_pick1["result"][0] is not None
            assert res_pick1["result"][4] == clip1_id

            # 4. Save Clip 2 with Auto shot_tag -> should become Shot 2
            v2 = torch.randn(1, 16, 4, 16, 16)
            latent2 = nodes.pack_av_latent(v2, None)
            res_s2 = saver.save_clip(
                latent=latent2,
                project_name="UnifiedProject",
                shot_tag="Auto (自动编号)"
            )
            clip2_id = res_s2["result"][0]
            assert clip2_id != clip1_id

            # 5. Third run: Picks Clip 2
            res_pick2 = picker.pick_clip(
                project_name="UnifiedProject",
                mode="Auto (首段全新 / 后续自动接力)"
            )
            assert res_pick2["result"][4] == clip2_id

            print("test_auto_initial_and_chaining_unified_workflow passed!")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


    def test_safe_vae_decoders(self):
        class DummyVAE:
            def decode(self, samples):
                return torch.zeros((10, 64, 64, 3))

        safe_video_decoder = nodes.MiniMaxSafeVAEDecodeNode()
        safe_audio_decoder = nodes.MiniMaxSafeVAEDecodeAudioNode()
        vae = DummyVAE()

        # 1. Initial Generation Mode: samples is None -> Should gracefully return empty/None without crashing
        out_v_none = safe_video_decoder.decode(vae=vae, samples=None)
        assert isinstance(out_v_none, tuple)
        assert out_v_none[0].shape[0] == 0

        out_a_none = safe_audio_decoder.decode(vae=vae, samples=None)
        assert isinstance(out_a_none, tuple)
        assert out_a_none[0] is None

        # 2. Chaining Mode: samples is a valid joint AV latent -> Should decode properly
        v = torch.randn(1, 16, 4, 16, 16)
        a = torch.randn(1, 16, 2, 16)
        latent = nodes.pack_av_latent(v, a)

        out_v = safe_video_decoder.decode(vae=vae, samples=latent)
        assert out_v[0].shape[0] == 10

        # Audio decode
        class DummyAudioVAE:
            def decode(self, samples):
                return {"waveform": torch.zeros((1, 2, 16000)), "sample_rate": 32000}

        out_a = safe_audio_decoder.decode(vae=DummyAudioVAE(), samples=latent)
        assert out_a[0] is not None
        assert "waveform" in out_a[0]

        print("test_safe_vae_decoders passed!")


    def test_clip_bin_saver_video_file_name_from_vhs(self):
        temp_dir = setup_temp_folder_paths()
        try:
            # Create a mock video file in output/my_subfolder
            vhs_subfolder = os.path.join(temp_dir, "my_subfolder")
            os.makedirs(vhs_subfolder, exist_ok=True)
            mock_vhs_png = os.path.join(vhs_subfolder, "my_video_0001.png")
            mock_vhs_file = os.path.join(vhs_subfolder, "my_video_0001.mp4")
            with open(mock_vhs_png, "wb") as f:
                f.write(b"MOCK_PNG_IMAGE_CONTENT")
            with open(mock_vhs_file, "wb") as f:
                f.write(b"MOCK_MP4_CONTENT_12345")

            v = torch.randn(1, 16, 4, 16, 16)
            latent = nodes.pack_av_latent(v, None)

            saver = nodes.MiniMaxClipBinSaverNode()
            # VHS_VideoCombine outputs Filenames with both png and mp4: (True, [png, mp4])
            vhs_filenames = (True, ["my_subfolder/my_video_0001.png", "my_subfolder/my_video_0001.mp4"])
            res = saver.save_clip(
                latent=latent,
                project_name="VHSTest",
                shot_tag="Shot 1",
                rating=5,
                prompt="A majestic lion",
                video_file_name=vhs_filenames,
                save_video=True
            )
            clip_id = res["result"][0]
            bin_dir = res["result"][2]

            # Check meta.json
            meta_json = os.path.join(bin_dir, "meta.json")
            assert os.path.isfile(meta_json)
            with open(meta_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            assert data.get("prompt") == "A majestic lion"
            assert data.get("has_video") is True
            assert data.get("video_file") == "video.mp4"

            # Check physical archived video in clip_dir
            archived_video = os.path.join(bin_dir, "video.mp4")
            assert os.path.isfile(archived_video)
            with open(archived_video, "rb") as f:
                assert f.read() == b"MOCK_MP4_CONTENT_12345"

            # Test API enrichment
            from engine.clip_bin_api import get_project_clips_api
            api_data = get_project_clips_api("VHSTest")
            assert api_data["total_clips"] >= 1
            clip_item = next(c for c in api_data["clips"] if c["clip_id"] == clip_id)
            assert clip_item["has_video"] is True
            assert clip_item["video_file"] == "video.mp4"
            assert "video.mp4" in clip_item["video_url"]
            assert clip_item["video_url"].startswith("/minimax/clip_bin/asset?")
            assert "file=video.mp4" in clip_item["video_url"]

            print("test_clip_bin_saver_video_file_name_from_vhs passed!")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


    def test_clip_bin_saver_prefers_vhs_audio_video(self):
        temp_dir = setup_temp_folder_paths()
        try:
            latent = nodes.pack_av_latent(torch.zeros(1, 16, 4, 16, 16), None)
            for extension in (".mp4", ".webm", ".mov"):
                for save_output in (True, False):
                    with self.subTest(extension=extension, save_output=save_output):
                        silent = os.path.join(temp_dir, "clip" + extension)
                        muxed = os.path.join(temp_dir, "clip-audio" + extension)
                        with open(silent, "wb") as f:
                            f.write(b"silent video")
                        with open(muxed, "wb") as f:
                            f.write(b"video with audio")
                        filenames = (save_output, [os.path.join(temp_dir, "clip.png"), silent, muxed])
                        result = nodes.MiniMaxClipBinSaverNode().save_clip(
                            latent=latent,
                            project_name="VHSAudioTest",
                            shot_tag="Shot 1",
                            rating=5,
                            video_file_name=filenames,
                            save_video=True,
                        )
                        clip_dir = result["result"][2]
                        with open(os.path.join(clip_dir, "video" + extension), "rb") as f:
                            self.assertEqual(f.read(), b"video with audio")
                        with open(os.path.join(clip_dir, "meta.json"), encoding="utf-8") as f:
                            self.assertEqual(json.load(f)["associated_video_path"], os.path.basename(muxed))

                        # An explicit path still selects exactly that file.
                        self.assertEqual(resolve_source_video_path(silent), silent)
                        self.assertEqual(resolve_source_video_path(os.path.join(temp_dir, "clip.png")), muxed)
                        os.remove(muxed)
                        self.assertEqual(resolve_source_video_path(filenames), silent)
                        os.remove(silent)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_clip_bin_saver_auto_encode_video_from_images(self):
        temp_dir = setup_temp_folder_paths()
        try:
            v = torch.randn(1, 16, 4, 16, 16)
            latent = nodes.pack_av_latent(v, None)
            images = torch.rand(12, 64, 64, 3, dtype=torch.float32)
            audio = {"waveform": torch.zeros(1, 2, 16000), "sample_rate": 32000}

            saver = nodes.MiniMaxClipBinSaverNode()
            res = saver.save_clip(
                latent=latent,
                project_name="AutoEncodeTest",
                shot_tag="Shot 1",
                rating=4,
                images=images,
                audio=audio,
                prompt="A dancing robot",
                save_video=True
            )
            clip_id = res["result"][0]
            bin_dir = res["result"][2]

            # Check if ffmpeg encoded video.mp4
            archived_video = os.path.join(bin_dir, "video.mp4")
            if shutil.which("ffmpeg"):
                assert os.path.isfile(archived_video)
                assert os.path.getsize(archived_video) > 0
                with open(os.path.join(bin_dir, "meta.json"), "r", encoding="utf-8") as f:
                    data = json.load(f)
                assert data.get("has_video") is True

            print("test_clip_bin_saver_auto_encode_video_from_images passed!")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


    def test_delete_clip_asset(self):
        temp_dir = setup_temp_folder_paths()
        try:
            v = torch.randn(1, 16, 4, 16, 16)
            latent = nodes.pack_av_latent(v, None)
            saver = nodes.MiniMaxClipBinSaverNode()
            res = saver.save_clip(
                latent=latent,
                project_name="DeleteTest",
                shot_tag="Shot 1",
                rating=4,
            )
            clip_id = res["result"][0]
            bin_dir = res["result"][2]
            self.assertTrue(os.path.isdir(bin_dir))

            # Delete
            deleted = delete_clip_asset("DeleteTest", clip_id)
            self.assertTrue(deleted)
            self.assertFalse(os.path.isdir(bin_dir))

            # Check index updated
            idx = load_project_index("DeleteTest")
            self.assertEqual(len(idx.get("clips", [])), 0)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_clip_bin_saver_records_delivered_frames_and_latent_frames(self):
        temp_dir = setup_temp_folder_paths()
        try:
            # 72 latent steps = 243 latent frames; continuation decoded with Context AV VAE Decode = 204 frames
            v = torch.randn(1, 24, 72, 4, 4)
            a = torch.randn(1, 32, 2, 405)
            latent = nodes.pack_av_latent(v, a)
            latent["minimax_prefix_frames"] = 39
            cropped_images = torch.rand(204, 16, 16, 3, dtype=torch.float32)

            saver = nodes.MiniMaxClipBinSaverNode()
            res_cropped = saver.save_clip(
                latent=latent,
                project_name="FrameCountProj",
                shot_tag="Shot 2",
                images=cropped_images,
                save_video=False,
            )
            bin_dir = res_cropped["result"][2]
            with open(os.path.join(bin_dir, "meta.json"), "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.assertEqual(meta["frames"], 204)
            self.assertEqual(meta["latent_frames"], 243)
            self.assertEqual(meta["duration_seconds"], 8.5)
            self.assertEqual(meta["minimax_prefix_frames"], 39)

            # Without images, falls back to latent_frames (243)
            res_no_img = saver.save_clip(
                latent=latent,
                project_name="FrameCountProj",
                shot_tag="Shot 3",
                images=None,
                save_video=False,
            )
            with open(os.path.join(res_no_img["result"][2], "meta.json"), "r", encoding="utf-8") as f:
                meta_no_img = json.load(f)
            self.assertEqual(meta_no_img["frames"], 243)
            self.assertEqual(meta_no_img["latent_frames"], 243)

            # Single-frame thumbnail image must not overwrite multi-frame latent_frames
            thumb_img = torch.rand(1, 16, 16, 3, dtype=torch.float32)
            res_thumb = saver.save_clip(
                latent=latent,
                project_name="FrameCountProj",
                shot_tag="Shot 4",
                images=thumb_img,
                save_video=False,
            )
            with open(os.path.join(res_thumb["result"][2], "meta.json"), "r", encoding="utf-8") as f:
                meta_thumb = json.load(f)
            self.assertEqual(meta_thumb["frames"], 243)
            self.assertEqual(meta_thumb["latent_frames"], 243)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_mid_clip_branch_cut_picker_and_saver_preserve_parent(self):
        temp_dir = setup_temp_folder_paths()
        try:
            # Root clip: 37 latent steps (124f), 207 audio ticks
            v = torch.randn(1, 24, 37, 8, 8)
            a = torch.randn(1, 32, 2, 207)
            root_lat = nodes.pack_av_latent(v, a)
            root_img = torch.rand(124, 32, 32, 3, dtype=torch.float32)

            saver = nodes.MiniMaxClipBinSaverNode()
            root_id, _, root_dir = saver.save_clip(
                latent=root_lat,
                project_name="BranchCutProj",
                shot_tag="Shot 1",
                images=root_img,
                save_video=False,
            )["result"]

            picker = nodes.MiniMaxClipBinPickerNode()
            sig_full = picker.IS_CHANGED(project_name="BranchCutProj", clip_selection=root_id, branch_cut_frames=0)
            sig_cut = picker.IS_CHANGED(project_name="BranchCutProj", clip_selection=root_id, branch_cut_frames=73)
            self.assertNotEqual(sig_full, sig_cut)

            # Pick mid-clip cut at 73f (22 latent steps, 122 audio ticks)
            res_pick = picker.pick_clip(
                project_name="BranchCutProj",
                clip_selection=root_id,
                branch_cut_frames=73,
            )["result"]
            cut_lat, _, _, _, picked_id, _, clip_ctx, _ = res_pick
            self.assertEqual(picked_id, root_id)
            cut_v, cut_a = nodes._unpack_latent(cut_lat)
            self.assertEqual(cut_v.shape[2], 22)
            self.assertEqual(cut_a.shape[-1], 122)
            self.assertTrue(torch.equal(cut_v, v[:, :, :22]))
            self.assertEqual(clip_ctx["parent_end_steps"], 22)
            self.assertEqual(clip_ctx["parent_end_frames"], 73)

            # Full parent on disk remains untouched (37 steps)
            disk_v, disk_a, _, _, _ = nodes.load_clip_asset("BranchCutProj", root_id)
            self.assertEqual(disk_v.shape[2], 37)
            self.assertEqual(disk_a.shape[-1], 207)

            # Save child branch using clip_context -> persists parent_end_steps/frames on child
            child_v = torch.randn(1, 24, 37, 8, 8)
            child_v[:, :, :7] = cut_v[:, :, -7:]
            child_a = torch.randn(1, 32, 2, 207)
            child_a[..., :37] = cut_a[..., -37:]
            child_lat = nodes.pack_av_latent(child_v, child_a)
            child_lat["minimax_prefix_frames"] = 22
            _, _, child_dir = saver.save_clip(
                latent=child_lat,
                project_name="BranchCutProj",
                shot_tag="Shot 2B",
                clip_context=clip_ctx,
                save_video=False,
            )["result"]
            with open(os.path.join(child_dir, "meta.json"), "r", encoding="utf-8") as mf:
                child_meta = json.load(mf)
            self.assertEqual(child_meta["parent_clip_id"], root_id)
            self.assertEqual(child_meta["parent_end_steps"], 22)
            self.assertEqual(child_meta["parent_end_frames"], 73)

            # Manual parent override must NOT inherit stale cut metadata from clip_context
            _, _, override_dir = saver.save_clip(
                latent=child_lat,
                project_name="BranchCutProj",
                shot_tag="Shot Override",
                parent_clip_id="other_parent_id",
                clip_context=clip_ctx,
                save_video=False,
            )["result"]
            with open(os.path.join(override_dir, "meta.json"), "r", encoding="utf-8") as mf:
                ov_meta = json.load(mf)
            self.assertIsNone(ov_meta.get("parent_end_steps"))
            self.assertIsNone(ov_meta.get("parent_end_frames"))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_scene_cut_picker_saver_and_anchor_backfill_isolation(self):
        temp_dir = setup_temp_folder_paths()
        try:
            v1 = torch.randn(1, 24, 15, 8, 8)
            a1 = torch.randn(1, 32, 2, 70)
            lat1 = nodes.pack_av_latent(v1, a1)
            saver = nodes.MiniMaxClipBinSaverNode()
            c1_id, _, _ = saver.save_clip(
                latent=lat1,
                project_name="SceneCutProj",
                shot_tag="Scene1_Shot1",
                save_video=False,
            )["result"]

            picker = nodes.MiniMaxClipBinPickerNode()
            sig_plain = picker.IS_CHANGED(
                project_name="SceneCutProj",
                clip_selection="initial",
                scene_cut_after_id="",
            )
            sig_cut = picker.IS_CHANGED(
                project_name="SceneCutProj",
                clip_selection="initial",
                scene_cut_after_id=c1_id,
            )
            self.assertNotEqual(sig_plain, sig_cut)

            # Pick Scene Cut after Shot 1 -> zero latent carryover, sets scene_cut_parent_id
            cut_res = picker.pick_clip(
                project_name="SceneCutProj",
                mode="Auto (首段全新 / 后续自动接力)",
                clip_selection="initial",
                scene_cut_after_id=c1_id,
            )["result"]
            picked_lat, _, _, _, picked_id, cut_lineage, initial_ctx, _ = cut_res
            self.assertIsNone(picked_lat)
            self.assertEqual(picked_id, "[INITIAL_GENERATION]")
            self.assertEqual(initial_ctx["scene_cut_parent_id"], c1_id)
            self.assertIn(c1_id, cut_lineage)

            # Save Shot 2 in Scene 2 -> persists parent_clip_id=c1_id and link_type="scene_cut"
            v2 = torch.randn(1, 24, 15, 8, 8)
            a2 = torch.randn(1, 32, 2, 70)
            lat2 = nodes.pack_av_latent(v2, a2)
            c2_id, _, c2_dir = saver.save_clip(
                latent=lat2,
                project_name="SceneCutProj",
                shot_tag="Scene2_Shot1",
                clip_context=initial_ctx,
                save_video=False,
            )["result"]
            with open(os.path.join(c2_dir, "meta.json"), "r", encoding="utf-8") as mf:
                c2_meta = json.load(mf)
            self.assertEqual(c2_meta["parent_clip_id"], c1_id)
            self.assertEqual(c2_meta["link_type"], "scene_cut")

            # Picking Shot 2 (the scene_cut root itself) must NOT cross scene_cut into Scene 1!
            pick2 = picker.pick_clip(
                project_name="SceneCutProj",
                clip_selection=c2_id,
            )["result"]
            lat2_out, _, _, _, _, _, ctx2, _ = pick2
            self.assertEqual(ctx2["clip_id"], c2_id)
            self.assertNotIn(nodes.SINK_ANCHORS_KEY, lat2_out)

            # Save Shot 3 continuing Shot 2 (without sink anchors), then pick Shot 3 -> legacy backfill
            # must stop at Shot 2's scene_cut boundary so anchor comes from v2 (Scene 2), NOT v1 (Scene 1).
            v3 = torch.randn(1, 24, 15, 8, 8)
            a3 = torch.randn(1, 32, 2, 70)
            c3_id, _, _ = saver.save_clip(
                latent=nodes.pack_av_latent(v3, a3),
                project_name="SceneCutProj",
                shot_tag="Scene2_Shot2",
                parent_clip_id=c2_id,
                save_video=False,
            )["result"]
            pick3 = picker.pick_clip(
                project_name="SceneCutProj",
                clip_selection=c3_id,
            )["result"]
            lat3_out = pick3[0]
            anchors3 = lat3_out[nodes.SINK_ANCHORS_KEY]
            self.assertTrue(torch.equal(anchors3[0]["latent"], v2[:, :, :1]))
            self.assertFalse(torch.equal(anchors3[0]["latent"], v1[:, :, :1]))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_stale_clip_selection_auto_fallback_and_strict_error(self):
        temp_dir = setup_temp_folder_paths()
        try:
            v1 = torch.randn(1, 24, 15, 8, 8)
            a1 = torch.randn(1, 32, 2, 70)
            lat1 = nodes.pack_av_latent(v1, a1)
            saver = nodes.MiniMaxClipBinSaverNode()
            c1_id, _, _ = saver.save_clip(
                latent=lat1,
                project_name="StaleSelProj",
                shot_tag="Shot1",
                save_video=False,
            )["result"]

            picker = nodes.MiniMaxClipBinPickerNode()
            # Auto mode falls back to latest clip and ignores stale branch_cut_frames
            picked_auto = picker.pick_clip(
                project_name="StaleSelProj",
                mode="Auto (首段全新 / 后续自动接力)",
                clip_selection="clip_20260908_132221_438434_Shot1",
                branch_cut_frames=30,
            )["result"]
            lat_out, _, _, _, picked_id, _, ctx_out, _ = picked_auto
            self.assertEqual(picked_id, c1_id)
            self.assertEqual(ctx_out["clip_id"], c1_id)
            v_out, _ = nodes._unpack_latent(lat_out)
            self.assertEqual(int(v_out.shape[2]), 15)
            self.assertIsNone(ctx_out.get("parent_end_steps"))

            # Strict Chaining fails loudly with ValueError instead of FileNotFoundError
            with self.assertRaises(ValueError) as cm:
                picker.pick_clip(
                    project_name="StaleSelProj",
                    mode="Strict Chaining",
                    clip_selection="clip_20260908_132221_438434_Shot1",
                )
            self.assertIn("not found", str(cm.exception))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_clip_context_unpack_node_for_third_party_integration(self):
        temp_dir = setup_temp_folder_paths()
        try:
            unpack_node = nodes.MiniMaxClipContextUnpackNode()
            # 1. Empty inputs return safe defaults
            empty_out = unpack_node.unpack()
            self.assertEqual(
                empty_out,
                (None, "", "", "single_pass", True, False, 0, "", "", "", ""),
            )

            # 2. Build a 3-clip chain with prompts and video files on disk
            proj = "UnpackProj"
            saver = nodes.MiniMaxClipBinSaverNode()
            picker = nodes.MiniMaxClipBinPickerNode()
            v1, a1 = torch.randn(1, 24, 15, 8, 8), torch.randn(1, 32, 2, 70)
            c1, _, d1 = saver.save_clip(
                latent=nodes.pack_av_latent(v1, a1),
                project_name=proj, shot_tag="Shot1", prompt="Prompt 1", save_video=False,
            )["result"]
            c2, _, d2 = saver.save_clip(
                latent=nodes.pack_av_latent(v1, a1),
                project_name=proj, shot_tag="Shot2", prompt="Prompt 2", parent_clip_id=c1, save_video=False,
            )["result"]
            c3, _, d3 = saver.save_clip(
                latent=nodes.pack_av_latent(v1, a1),
                project_name=proj,
                shot_tag="Shot3",
                prompt="Prompt 3",
                parent_clip_id=c2,
                clip_context={"project_name": proj, "pass1_target_hw": [4, 4], "two_pass_mode": "truncated_x0"},
                save_video=False,
            )["result"]
            for cdir, cid in ((d1, c1), (d2, c2), (d3, c3)):
                with open(os.path.join(cdir, "video.mp4"), "wb") as fh:
                    fh.write(b"MP4")
                mp = os.path.join(cdir, "meta.json")
                with open(mp, "r", encoding="utf-8") as fh:
                    md = json.load(fh)
                md["has_video"] = True
                md["video_file"] = "video.mp4"
                with open(mp, "w", encoding="utf-8") as fh:
                    json.dump(md, fh)
            # Rebuild index so video_file is reflected in .bin_index.json
            from engine.clip_bin_manager import rebuild_project_index
            rebuild_project_index(proj)

            picked = picker.pick_clip(
                project_name=proj, clip_selection=c3, export_start_clip_id=c2,
            )["result"]
            lineage_str, clip_ctx = picked[5], picked[6]
            out = unpack_node.unpack(clip_context=clip_ctx)
            (prev_lat, p_out, cid_out, tp_mode, is_init, is_upg, cnt, ids, vpaths, prompts, ljson) = out
            self.assertIsNotNone(prev_lat)
            self.assertEqual(p_out, proj)
            self.assertEqual(cid_out, c3)
            self.assertEqual(tp_mode, "truncated_x0")
            self.assertFalse(is_init)
            self.assertFalse(is_upg)
            self.assertEqual(cnt, 2)
            self.assertEqual(ids, f"{c2}\n{c3}")
            vpath_list = vpaths.splitlines()
            self.assertEqual(len(vpath_list), 2)
            self.assertTrue(all(os.path.isabs(p) and os.path.isfile(p) for p in vpath_list))
            self.assertEqual(prompts, "Prompt 2\n\nPrompt 3")
            parsed_lj = json.loads(ljson)
            self.assertEqual(parsed_lj["end_clip_id"], c3)
            self.assertEqual(parsed_lj["start_clip_id"], c2)

            # 3. Lineage-only unpack (without clip_context) resolves full chain
            full_lineage = json.dumps({"project": proj, "start_clip_id": "", "end_clip_id": c3})
            lo = unpack_node.unpack(lineage=full_lineage)
            self.assertIsNone(lo[0])
            self.assertEqual(lo[1], proj)
            self.assertEqual(lo[2], c3)
            self.assertEqual(lo[3], "truncated_x0")
            self.assertFalse(lo[4])
            self.assertEqual(lo[6], 3)
            self.assertEqual(lo[7], f"{c1}\n{c2}\n{c3}")

            # 4. pass2_only upgrade & initial / scene_cut flags
            upg_out = unpack_node.unpack(clip_context={"project_name": proj, "clip_id": c3, "pass2_upgrade_clip_id": c3, "pass2_upgrade_project": proj})
            self.assertFalse(upg_out[4])
            self.assertTrue(upg_out[5])
            init_out = unpack_node.unpack(clip_context={"project_name": proj, "clip_id": "[INITIAL_GENERATION]", "link_type": "scene_cut"})
            self.assertTrue(init_out[4])
            self.assertFalse(init_out[5])
            self.assertNotEqual(
                unpack_node.IS_CHANGED(clip_context=clip_ctx),
                unpack_node.IS_CHANGED(lineage=lineage_str),
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

if __name__ == "__main__":
    unittest.main()




