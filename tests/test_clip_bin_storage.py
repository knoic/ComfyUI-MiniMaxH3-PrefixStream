"""Tests for the config-file driven media-library directory and clip asset serving."""

import asyncio
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import clip_bin_storage as storage
from engine.clip_bin_manager import (
    delete_clip_asset,
    get_base_bin_dir,
    get_project_dir,
    list_projects,
    save_clip_asset,
)
from engine.clip_bin_api import get_project_clips_api, register_clip_bin_routes, rename_clip_api, rescan_project_api
from engine.video_path_security import validate_video_path
from engine import timeline_session_manager as timeline
import nodes


class ClipBinStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="minimax_bin_storage_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "output"
        self.input = self.root / "input"
        self.comfy_temp = self.root / "temp"
        self.output.mkdir()
        self.input.mkdir()
        self.comfy_temp.mkdir()
        self.config_file = self.root / "config" / "clip_bin_config.json"

        folder_paths = types.SimpleNamespace(
            base_path=str(self.root),
            get_output_directory=lambda: str(self.output),
            get_input_directory=lambda: str(self.input),
            get_temp_directory=lambda: str(self.comfy_temp),
        )
        self.modules = patch.dict(sys.modules, {"folder_paths": folder_paths})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.env = patch.dict(os.environ, {storage.BIN_ROOT_ENV_VAR: ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.config_patch = patch.object(storage, "CONFIG_FILE_PATH", str(self.config_file))
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)

    def _write_config(self, value):
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        self.config_file.write_text(json.dumps({"clip_bin_dir": value}), encoding="utf-8")

    def test_default_root_when_config_missing_or_empty(self):
        default_root = os.path.normcase(os.path.realpath(self.output / "minimax_h3_bins"))
        self.assertEqual(os.path.normcase(get_base_bin_dir()), default_root)
        self.assertTrue((self.output / "minimax_h3_bins").is_dir())

        self._write_config("")
        self.assertEqual(os.path.normcase(get_base_bin_dir()), default_root)
        self._write_config("   ")
        self.assertEqual(os.path.normcase(get_base_bin_dir()), default_root)

    def test_config_file_selects_absolute_root(self):
        target = self.root / "media_store"
        self._write_config(str(target))
        root = get_base_bin_dir()
        self.assertEqual(os.path.normcase(root), os.path.normcase(os.path.realpath(target)))
        self.assertTrue(target.is_dir())

        project_dir = get_project_dir("ConfigProject")
        self.assertEqual(
            os.path.normcase(project_dir),
            os.path.normcase(os.path.realpath(target / "ConfigProject")),
        )
        self.assertEqual(list_projects(), ["ConfigProject"])

        video = torch.zeros(1, 16, 7, 8, 8)
        meta, clip_dir, _ = save_clip_asset(
            video_tensor=video, audio_tensor=None, images=None,
            project_name="ConfigProject", shot_tag="Cfg", save_video=False,
        )
        self.assertTrue(Path(clip_dir).is_dir())
        data = get_project_clips_api("ConfigProject")
        clip = next(c for c in data["clips"] if c["clip_id"] == meta.clip_id)
        self.assertTrue(clip["thumbnail_url"].startswith("/minimax/clip_bin/asset?"))

    def test_relative_config_path_resolves_against_comfy_base(self):
        self._write_config("relative_media")
        expected = os.path.realpath(self.root / "relative_media")
        self.assertEqual(os.path.normcase(get_base_bin_dir()), os.path.normcase(expected))
        self.assertTrue(Path(expected).is_dir())

    def test_invalid_config_falls_back_to_default(self):
        default_root = os.path.normcase(get_base_bin_dir())
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        for payload in ("{not json", "[]", json.dumps({"clip_bin_dir": 123})):
            self.config_file.write_text(payload, encoding="utf-8")
            self.assertEqual(os.path.normcase(get_base_bin_dir()), default_root)

    def test_config_parser_accepts_raw_windows_backslashes_and_posix_paths(self):
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        cases = [
            (r'{"clip_bin_dir": "F:\x\新建文件夹"}', r"F:\x\新建文件夹"),
            (r'{"clip_bin_dir": "F:\new\Media"}', r"F:\new\Media"),
            (r'{"clip_bin_dir": "F:\\x\\Media"}', r"F:\x\Media"),
            ('{"clip_bin_dir": "/data/MiniMaxMedia"}', "/data/MiniMaxMedia"),
        ]
        for payload, expected in cases:
            with self.subTest(payload=payload):
                self.config_file.write_text(payload, encoding="utf-8")
                self.assertEqual(storage.read_config_bin_dir(), expected)

    @unittest.skipUnless(os.name == "nt", "Windows-specific path resolution")
    def test_windows_single_backslash_temp_path_resolves(self):
        target = str(self.root / "win_media")
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        # Written with single backslashes on purpose: strict JSON would reject
        # or mis-decode this path.
        self.config_file.write_text('{"clip_bin_dir": "' + target + '"}', encoding="utf-8")
        root = get_base_bin_dir()
        self.assertEqual(os.path.normcase(root), os.path.normcase(os.path.realpath(target)))
        self.assertTrue(Path(target).is_dir())

    def test_foreign_platform_absolute_path_falls_back_to_default(self):
        default_root = os.path.normcase(get_base_bin_dir())
        foreign = "/home/user/media" if os.name == "nt" else r"F:\x\media"
        self._write_config(foreign)
        self.assertEqual(
            os.path.normcase(storage.get_bin_root(ensure=False)), default_root
        )

    def test_env_override_takes_precedence_over_config(self):
        config_root = self.root / "from_config"
        env_root = self.root / "from_env"
        self._write_config(str(config_root))
        with patch.dict(os.environ, {storage.BIN_ROOT_ENV_VAR: str(env_root)}):
            self.assertEqual(
                os.path.normcase(get_base_bin_dir()), os.path.normcase(os.path.realpath(env_root))
            )
        self.assertEqual(
            os.path.normcase(get_base_bin_dir()), os.path.normcase(os.path.realpath(config_root))
        )

    def test_runtime_config_change_drops_stale_timeline_session(self):
        root_a = self.root / "root_a"
        root_b = self.root / "root_b"
        self._write_config(str(root_a))
        session_a = timeline.get_or_create_timeline_session("ChangeProj")
        self.assertEqual(session_a.meta.get("total_frames"), 0)

        meta_dir = root_b / "ChangeProj" / ".timeline"
        meta_dir.mkdir(parents=True)
        (meta_dir / "session_meta.json").write_text(
            json.dumps({"project_name": "ChangeProj", "total_frames": 42}), encoding="utf-8"
        )
        self._write_config(str(root_b))
        session_b = timeline.get_or_create_timeline_session("ChangeProj")
        self.assertIsNot(session_b, session_a)
        self.assertEqual(session_b.meta.get("total_frames"), 42)

    def test_saver_with_external_root_mirrors_preview_to_temp(self):
        external = self.root / "external_media"
        self._write_config(str(external))
        latent = nodes.pack_av_latent(torch.zeros(1, 16, 7, 16, 16), None)
        images = torch.zeros(4, 64, 64, 3)
        saver = nodes.MiniMaxClipBinSaverNode()
        result = saver.save_clip(
            latent=latent,
            project_name="ExtSaver",
            shot_tag="Ext",
            images=images,
            save_video=False,
        )
        ui_images = result["ui"]["images"]
        self.assertEqual(len(ui_images), 1)
        entry = ui_images[0]
        self.assertEqual(entry["filename"], "preview.png")
        self.assertEqual(entry["type"], "temp")
        mirrored = Path(self.comfy_temp) / entry["subfolder"] / "preview.png"
        self.assertTrue(mirrored.is_file())
        self.assertTrue((external / "ExtSaver").is_dir())

    def test_delete_refuses_unindexed_or_metadata_less_folder(self):
        external = self.root / "external_media"
        self._write_config(str(external))
        project = Path(get_project_dir("Project"))
        fake = project / "not_a_clip"
        fake.mkdir()
        (fake / "data.txt").write_text("keep", encoding="utf-8")
        self.assertFalse(delete_clip_asset("Project", "not_a_clip"))
        self.assertTrue((fake / "data.txt").is_file())

        # A real saved clip can still be deleted.
        video = torch.zeros(1, 16, 7, 8, 8)
        meta, clip_dir, _ = save_clip_asset(
            video_tensor=video, audio_tensor=None, images=None,
            project_name="Project", shot_tag="Real", save_video=False,
        )
        self.assertTrue(delete_clip_asset("Project", meta.clip_id))
        self.assertFalse(Path(clip_dir).exists())

    def test_reset_clip_order_restores_original_link_after_rescan(self):
        project = "Storyboard"
        video = torch.zeros(1, 16, 7, 8, 8)
        common = dict(video_tensor=video, audio_tensor=None, images=None, project_name=project, save_video=False)
        shot4, *_ = save_clip_asset(**common, shot_tag="Shot 4")
        shot7, *_ = save_clip_asset(**common, shot_tag="Shot 7")
        moved, *_ = save_clip_asset(
            **common, shot_tag="Moved clip", parent_clip_id=shot4.clip_id, parent_end_steps=3, parent_end_frames=9,
        )
        original_order = {
            "parent_clip_id": shot4.clip_id, "link_type": "continue", "parent_end_steps": 3, "parent_end_frames": 9,
        }

        async def check_http():
            routes = web.RouteTableDef()
            server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes)))
            with patch.dict(sys.modules, {"server": server}):
                register_clip_bin_routes()
            app = web.Application()
            app.add_routes(routes)
            payload = {"project": project, "clip_id": moved.clip_id}

            async with TestClient(TestServer(app)) as client:
                for parent_id in (shot7.clip_id, ""):
                    response = await client.post("/minimax/clip_bin/reparent", json={**payload, "parent_clip_id": parent_id})
                    self.assertEqual(response.status, 200)
                    self.assertEqual((await response.json())["order"]["original_order"], original_order)

                rescanned = rescan_project_api(project)["clips"]
                moved_clip = next(c for c in rescanned if c["clip_id"] == moved.clip_id)
                self.assertEqual(moved_clip["original_order"], original_order)
                self.assertIsNone(moved_clip["parent_clip_id"])

                # The recorded parent cannot be restored while it would form a cycle.
                response = await client.post("/minimax/clip_bin/reparent", json={
                    "project": project, "clip_id": shot4.clip_id, "parent_clip_id": moved.clip_id,
                })
                self.assertEqual(response.status, 200)
                response = await client.post("/minimax/clip_bin/reparent/reset", json=payload)
                self.assertEqual(response.status, 400)
                response = await client.post("/minimax/clip_bin/reparent/reset", json={**payload, "clip_id": shot4.clip_id})
                self.assertEqual(response.status, 200)

                response = await client.post("/minimax/clip_bin/reparent/reset", json=payload)
                self.assertEqual(response.status, 200)
                self.assertEqual((await response.json())["order"], {
                    **original_order, "original_order": None, "order_editable": True,
                })
                restored = next(c for c in rescan_project_api(project)["clips"] if c["clip_id"] == moved.clip_id)
                self.assertEqual({k: restored[k] for k in original_order}, original_order)
                self.assertIsNone(restored["original_order"])

        asyncio.run(check_http())

    def test_rename_legacy_clip_keeps_assets_and_workflow_lookup(self):
        project = "Storyboard"
        meta, clip_dir, _ = save_clip_asset(
            video_tensor=torch.zeros(1, 16, 7, 8, 8), audio_tensor=None,
            images=torch.zeros(4, 32, 32, 3), project_name=project,
            shot_tag="Old shot", save_video=False,
        )
        clip_dir = Path(clip_dir)
        (clip_dir / "video.mp4").write_bytes(b"original-video")
        original = get_project_clips_api(project)["clips"][0]
        self.assertNotIn("display_name", original)

        async def check_http():
            routes = web.RouteTableDef()
            server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes)))
            with patch.dict(sys.modules, {"server": server}):
                register_clip_bin_routes()
            app = web.Application()
            app.add_routes(routes)

            name = "S03_SH02 · 开门"
            payload = {"project": project, "clip_id": meta.clip_id, "display_name": f"  {name}  "}
            async with TestClient(TestServer(app)) as client:
                response = await client.post("/minimax/clip_bin/rename", json=payload)
                self.assertEqual(response.status, 200)
                self.assertEqual(await response.json(), {"success": True, "display_name": name})
                renamed = get_project_clips_api(project)["clips"][0]
                self.assertEqual(renamed, {**original, "display_name": name})

                with patch("engine.clip_bin_api.save_project_index", side_effect=OSError("write failed")):
                    with self.assertRaises(OSError):
                        rename_clip_api(project, meta.clip_id, "Failed name")
                rescanned = rescan_project_api(project)["clips"][0]
                self.assertEqual(rescanned["display_name"], name)
                self.assertEqual(rescanned["video_url"], original["video_url"])
                picked = nodes.MiniMaxClipBinPickerNode().pick_clip(project_name=project, clip_selection="Old shot")
                self.assertEqual(picked["result"][4], meta.clip_id)

                response = await client.post("/minimax/clip_bin/rename", json={**payload, "display_name": None})
                self.assertEqual(response.status, 400)
                response = await client.post("/minimax/clip_bin/rename", json={**payload, "clip_id": "unknown_clip"})
                self.assertEqual(response.status, 404)
                response = await client.post("/minimax/clip_bin/rename", json={**payload, "display_name": ""})
                self.assertEqual(response.status, 200)
                self.assertEqual(rescan_project_api(project)["clips"][0]["display_name"], "")
                self.assertEqual((clip_dir / "video.mp4").read_bytes(), b"original-video")

        asyncio.run(check_http())

    def test_asset_urls_and_custom_root_video_access(self):
        external = self.root / "external_media"
        self._write_config(str(external))
        video = torch.zeros(1, 16, 7, 8, 8)
        images = torch.zeros(4, 32, 32, 3)
        meta, clip_dir, _ = save_clip_asset(
            video_tensor=video,
            audio_tensor=None,
            images=images,
            project_name="ExtProj",
            shot_tag="Ext",
            save_video=False,
        )
        clip_dir = Path(clip_dir)
        (clip_dir / "video.mp4").write_bytes(b"video-bytes")
        (clip_dir / "secret.png").write_bytes(b"secret-image")
        (clip_dir / "notes.mp4").write_bytes(b"not-a-clip-video")

        data = get_project_clips_api("ExtProj")
        clip = next(c for c in data["clips"] if c["clip_id"] == meta.clip_id)
        self.assertTrue(clip["thumbnail_url"].startswith("/minimax/clip_bin/asset?"))
        self.assertIn("project=ExtProj", clip["thumbnail_url"])
        self.assertIn("file=preview.png", clip["thumbnail_url"])
        # Not inside ComfyUI output, so no misleading relative subfolder is emitted.
        self.assertEqual(clip["subfolder"], "")

        # External library videos are only allowed for real clip video files.
        self.assertEqual(
            os.path.normcase(validate_video_path(str(clip_dir / "video.mp4"))),
            os.path.normcase(os.path.realpath(clip_dir / "video.mp4")),
        )
        with self.assertRaises(ValueError):
            validate_video_path(str(clip_dir / "notes.mp4"))
        outside_video = self.root / "outside.mp4"
        outside_video.write_bytes(b"outside")
        with self.assertRaises(ValueError):
            validate_video_path(str(outside_video))

        # A folder that looks like a clip but is not listed in the project index.
        unindexed = external / "ExtProj" / "unindexed_clip"
        unindexed.mkdir()
        (unindexed / "preview.png").write_bytes(b"fake")
        (unindexed / "meta.json").write_text(json.dumps({"clip_id": "unindexed_clip"}), encoding="utf-8")

        async def check_http():
            routes = web.RouteTableDef()
            server = types.SimpleNamespace(
                PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes))
            )
            with patch.dict(sys.modules, {"server": server}):
                register_clip_bin_routes()
            app = web.Application()
            app.add_routes(routes)
            async with TestClient(TestServer(app)) as client:
                response = await client.get("/minimax/clip_bin/asset", params={
                    "project": "ExtProj", "clip": meta.clip_id, "file": "preview.png",
                })
                self.assertEqual(response.status, 200)
                self.assertGreater(len(await response.read()), 0)

                response = await client.get("/minimax/clip_bin/asset", params={
                    "project": "ExtProj", "clip": meta.clip_id, "file": "video.mp4",
                })
                self.assertEqual(response.status, 200)
                self.assertEqual(await response.read(), b"video-bytes")

                for params, expected_status in (
                    ({"project": "ExtProj", "clip": meta.clip_id, "file": "meta.json"}, 403),
                    ({"project": "ExtProj", "clip": meta.clip_id, "file": ".."}, 400),
                    ({"project": "ExtProj", "clip": "..", "file": "preview.png"}, 404),
                    ({"project": "ExtProj", "clip": meta.clip_id, "file": "secret.png"}, 403),
                    ({"project": "ExtProj", "clip": "unindexed_clip", "file": "preview.png"}, 404),
                ):
                    response = await client.get("/minimax/clip_bin/asset", params=params)
                    self.assertEqual(response.status, expected_status, params)

                missing_project = get_project_dir("NeverCreated", ensure=False)
                response = await client.get("/minimax/clip_bin/asset", params={
                    "project": "NeverCreated", "clip": "clip_x", "file": "preview.png",
                })
                self.assertEqual(response.status, 404)
                self.assertFalse(os.path.exists(missing_project))

                # The storage-directory web endpoint is gone by design.
                response = await client.get("/minimax/clip_bin/storage")
                self.assertEqual(response.status, 404)
                response = await client.post("/minimax/clip_bin/storage", json={"root": ""})
                self.assertEqual(response.status, 404)

        asyncio.run(check_http())


if __name__ == "__main__":
    unittest.main()
