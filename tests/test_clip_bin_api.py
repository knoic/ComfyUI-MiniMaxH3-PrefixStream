"""Unit and integration tests for Clip Bin API and Web endpoints."""

import os
import sys
import shutil
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from engine.clip_bin_manager import save_clip_asset, get_project_dir
from engine.clip_bin_api import (
    get_project_clips_api,
    update_clip_rating_api,
    delete_clip_api,
    reparent_clip_api,
    rescan_project_api,
    register_clip_bin_routes,
)


class TestClipBinAPI(unittest.TestCase):
    def setUp(self):
        self._bin_root = tempfile.mkdtemp(prefix="minimax_clip_bin_api_")
        self.addCleanup(shutil.rmtree, self._bin_root, True)
        env_patch = patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": self._bin_root})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        self.project_name = "Test_API_Project"
        self.p_dir = get_project_dir(self.project_name)
        if os.path.exists(self.p_dir):
            shutil.rmtree(self.p_dir, ignore_errors=True)

    def tearDown(self):
        if os.path.exists(self.p_dir):
            shutil.rmtree(self.p_dir, ignore_errors=True)

    def test_get_project_clips_api_empty(self):
        data = get_project_clips_api(self.project_name)
        self.assertEqual(data["project_name"], self.project_name)
        self.assertEqual(data["total_clips"], 0)
        self.assertEqual(len(data["clips"]), 0)

    def test_get_project_clips_api_with_assets_and_ratings(self):
        video = torch.randn(1, 16, 7, 32, 32)
        audio = torch.randn(1, 8, 2, 16)
        images = torch.rand(4, 64, 64, 3)

        # 1. Save clip 1
        meta1, clip_dir1, _ = save_clip_asset(
            video_tensor=video,
            audio_tensor=audio,
            images=images,
            project_name=self.project_name,
            shot_tag="Shot 1_雨夜登场",
            prompt="cyberpunk rain",
            rating=4
        )

        # 2. Save clip 2
        meta2, clip_dir2, _ = save_clip_asset(
            video_tensor=video,
            audio_tensor=audio,
            images=images,
            project_name=self.project_name,
            shot_tag="Shot 2B_拔刀",
            prompt="samurai sword neon",
            rating=5,
            parent_clip_id=meta1.clip_id
        )

        # Test API list
        data = get_project_clips_api(self.project_name)
        self.assertEqual(data["total_clips"], 2)
        clips = data["clips"]
        self.assertEqual(clips[0]["clip_id"], meta2.clip_id)
        self.assertEqual(clips[0]["rating"], 5)
        self.assertEqual(clips[0]["shot_tag"], "Shot 2B_拔刀")
        self.assertEqual(clips[0]["parent_clip_id"], meta1.clip_id)
        self.assertTrue(clips[0]["thumbnail_url"].startswith("/minimax/clip_bin/asset?"))

        # Test rating update API
        success = update_clip_rating_api(self.project_name, meta1.clip_id, 5)
        self.assertTrue(success)

        # Re-fetch and verify rating updated
        data_after = get_project_clips_api(self.project_name)
        clip1_after = next(c for c in data_after["clips"] if c["clip_id"] == meta1.clip_id)
        self.assertEqual(clip1_after["rating"], 5)

        # Test rescan API
        rescan_data = rescan_project_api(self.project_name)
        self.assertEqual(rescan_data["total_clips"], 2)

        # Test delete clip API
        del_success = delete_clip_api(self.project_name, meta2.clip_id)
        self.assertTrue(del_success)
        data_after_del = get_project_clips_api(self.project_name)
        self.assertEqual(data_after_del["total_clips"], 1)
        self.assertEqual(data_after_del["clips"][0]["clip_id"], meta1.clip_id)

    def test_concurrent_multi_project_list_does_not_deadlock(self):
        import threading
        # Ensure two distinct projects exist on disk
        get_project_clips_api("Concurrent_Proj_A")
        get_project_clips_api("Concurrent_Proj_B")

        errors = []
        def worker(proj_name):
            try:
                for _ in range(25):
                    res = get_project_clips_api(proj_name)
                    assert "project_summaries" in res
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=worker, args=("Concurrent_Proj_A",))
        t2 = threading.Thread(target=worker, args=("Concurrent_Proj_B",))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        self.assertFalse(t1.is_alive() or t2.is_alive(), "Deadlock detected in concurrent get_project_clips_api")
        self.assertEqual(errors, [])

    def test_register_routes_safe_without_server(self):
        # Should execute cleanly without raising exception even when server is absent
        register_clip_bin_routes()

    def test_order_locks_generated_continuation_but_allows_linked_scene_cut(self):
        common = dict(video_tensor=torch.zeros(1, 16, 7, 8, 8), audio_tensor=None, images=None,
                      project_name=self.project_name, save_video=False)
        root, *_ = save_clip_asset(**common, shot_tag="Root")
        with_prefix = dict(continuation_state={"minimax_prefix_frames": 22})
        continuation, *_ = save_clip_asset(**common, **with_prefix, shot_tag="Continuation", parent_clip_id=root.clip_id)
        scene_cut, *_ = save_clip_asset(**common, **with_prefix, shot_tag="Scene cut", parent_clip_id=root.clip_id,
                                        link_type="scene_cut")
        standalone, *_ = save_clip_asset(**common, **with_prefix, shot_tag="Standalone")

        clips = {c["clip_id"]: c for c in get_project_clips_api(self.project_name)["clips"]}
        self.assertFalse(clips[continuation.clip_id]["order_editable"])
        self.assertTrue(clips[scene_cut.clip_id]["order_editable"])
        self.assertTrue(clips[standalone.clip_id]["order_editable"])
        with self.assertRaisesRegex(ValueError, "generation context"):
            reparent_clip_api(self.project_name, continuation.clip_id, scene_cut.clip_id)
        self.assertTrue(reparent_clip_api(self.project_name, scene_cut.clip_id, standalone.clip_id))
        clips = {c["clip_id"]: c for c in get_project_clips_api(self.project_name)["clips"]}
        self.assertEqual(clips[continuation.clip_id]["parent_clip_id"], root.clip_id)
        self.assertEqual(clips[scene_cut.clip_id]["parent_clip_id"], standalone.clip_id)

    def test_scene_cut_checks_h3_width_and_height_before_writing(self):
        def make(h, w):
            return save_clip_asset(video_tensor=torch.zeros(1, 24, 7, h, w), audio_tensor=None,
                                   images=None, project_name=self.project_name, save_video=False)[0].clip_id

        parent, child = make(6, 10), make(6, 10)
        self.assertTrue(reparent_clip_api(self.project_name, child, parent))
        for other in (make(10, 6), make(6, 12), make(8, 10)):
            with self.assertRaisesRegex(ValueError, "Resolution mismatch"):
                reparent_clip_api(self.project_name, child, other)
        saved = next(c for c in get_project_clips_api(self.project_name)["clips"] if c["clip_id"] == child)
        self.assertEqual(saved["parent_clip_id"], parent)

    def test_reparent_clip_api_attach_cycle_guard_and_detach(self):
        video = torch.randn(1, 16, 7, 32, 32)
        audio = torch.randn(1, 8, 2, 16)
        images = torch.rand(4, 64, 64, 3)

        meta1, *_ = save_clip_asset(
            video_tensor=video,
            audio_tensor=audio,
            images=images,
            project_name=self.project_name,
            shot_tag="Scene1",
            save_video=False,
        )
        meta2, *_ = save_clip_asset(
            video_tensor=video,
            audio_tensor=audio,
            images=images,
            project_name=self.project_name,
            shot_tag="Scene2",
            save_video=False,
        )

        # Attach Scene2 after Scene1 via scene_cut
        self.assertTrue(reparent_clip_api(self.project_name, meta2.clip_id, meta1.clip_id, link_type="scene_cut"))
        clips_after = {c["clip_id"]: c for c in get_project_clips_api(self.project_name)["clips"]}
        self.assertEqual(clips_after[meta2.clip_id]["parent_clip_id"], meta1.clip_id)
        self.assertEqual(clips_after[meta2.clip_id]["link_type"], "scene_cut")

        # Cycle guard: attaching Scene1 under its own descendant Scene2 must raise ValueError
        with self.assertRaises(ValueError):
            reparent_clip_api(self.project_name, meta1.clip_id, meta2.clip_id, link_type="scene_cut")

        # Detach Scene2 -> resets parent_clip_id=None and link_type="continue"
        self.assertTrue(reparent_clip_api(self.project_name, meta2.clip_id, "", link_type="continue"))
        clips_detached = {c["clip_id"]: c for c in get_project_clips_api(self.project_name)["clips"]}
        self.assertIsNone(clips_detached[meta2.clip_id]["parent_clip_id"])
        self.assertEqual(clips_detached[meta2.clip_id]["link_type"], "continue")


if __name__ == "__main__":
    unittest.main()
