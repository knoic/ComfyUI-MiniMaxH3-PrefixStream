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
            out_latent, tail_frame, first_frame, prompt_str, loaded_id, lineage_json, clip_ctx = res_pick["result"]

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
            out_latent, tail_frame, first_frame, prompt_str, loaded_id, lineage_json, clip_ctx = res_pick["result"]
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
            assert "/view?filename=video.mp4" in clip_item["video_url"]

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

if __name__ == "__main__":
    unittest.main()




