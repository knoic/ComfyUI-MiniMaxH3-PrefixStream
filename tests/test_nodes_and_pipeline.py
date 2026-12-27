"""Integration unit tests for ComfyUI custom nodes and pipeline."""

import sys
import os
import shutil
import tempfile
import unittest
import inspect
from unittest.mock import patch
import torch

_repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

import __init__ as pkg_init
import nodes


class TestNodesAndPipeline(unittest.TestCase):
    def test_node_mappings_consistency(self):
        """Verify all defined nodes in nodes.py are exported in __init__.py."""
        self.assertEqual(set(pkg_init.NODE_CLASS_MAPPINGS.keys()), set(nodes.NODE_CLASS_MAPPINGS.keys()))
        self.assertEqual(set(pkg_init.NODE_DISPLAY_NAME_MAPPINGS.keys()), set(nodes.NODE_DISPLAY_NAME_MAPPINGS.keys()))
        self.assertIn("MiniMaxSaveLatent", pkg_init.NODE_CLASS_MAPPINGS)
        self.assertIn("MiniMaxLoadLatent", pkg_init.NODE_CLASS_MAPPINGS)
        self.assertIn("MiniMaxTrimPrefix", pkg_init.NODE_CLASS_MAPPINGS)
        self.assertIn("MiniMaxLongVideoStitcher", pkg_init.NODE_CLASS_MAPPINGS)

    def test_config_node(self):
        cfg_node = nodes.MiniMaxPrefixCacheConfigNode()
        mode_choices = cfg_node.INPUT_TYPES()["required"]["cache_mode"][0]
        frame_choices = cfg_node.INPUT_TYPES()["required"]["continuation_frames"][0]
        self.assertEqual(mode_choices, [
            "Native Masked AV (Recommended)",
            "Safe Native (Fallback)",
        ])
        anchor_choices = cfg_node.INPUT_TYPES()["optional"]["anchor_sink_mode"][0]
        self.assertEqual(anchor_choices, [
            "Off (Default)",
            "Deep Sink (60s+ 相对锚定)",
            "Origin 1f (Global RoPE)",
            "Talking Head (口播模式)",
            "One-Take (智能刷新)",
            "Fixed Shot Keystone (固定机位防劣化)",
        ])
        self.assertIn("22", frame_choices)
        self.assertEqual(frame_choices[0], "39")
        self.assertEqual(sorted(int(f) for f in frame_choices), list(range(5, 193, 17)))
        (cfg,) = cfg_node.create_config(
            cache_mode="Native Masked AV (Recommended)",
            continuation_frames="39",
        )
        self.assertEqual(cfg.rolling_frames, 39)
        self.assertEqual(cfg.rolling_latent_frames, 12)
        self.assertTrue(cfg.is_native_masked_av_mode())
        self.assertFalse(cfg.is_cache_enabled())

    def test_applier_exposes_only_continuation_inputs(self):
        optional = nodes.MiniMaxPrefixCacheApplierNode.INPUT_TYPES()["optional"]
        self.assertEqual(set(optional), {"cache_config", "context_latent", "target_latent", "identity_latent", "continuation_model", "mask"})
        parameters = inspect.signature(nodes.MiniMaxPrefixCacheApplierNode.apply_cache).parameters
        self.assertFalse(any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()))
        self.assertTrue({"anchor_latent", "context_video_latent", "anchor_video_latent", "context_audio", "session"}.isdisjoint(parameters))

    def test_av_latent_pack_unpack(self):
        v = torch.randn(1, 24, 10, 16, 16)
        a = torch.randn(1, 32, 2, 16)

        latent_dict = nodes.pack_av_latent(v, a)
        unpacked_v, unpacked_a = nodes._unpack_latent(latent_dict)

        self.assertIsNotNone(unpacked_v)
        self.assertEqual(unpacked_v.shape, v.shape)
        self.assertIsNotNone(unpacked_a)
        self.assertEqual(unpacked_a.shape, a.shape)

    def test_save_and_load_latent_node(self):
        temp_dir = tempfile.mkdtemp(prefix="minimax_test_")
        try:
            import types
            dummy_folder_paths = types.ModuleType("folder_paths")
            dummy_folder_paths.get_output_directory = lambda: temp_dir
            sys.modules["folder_paths"] = dummy_folder_paths

            v = torch.randn(1, 24, 7, 16, 16)
            a = torch.randn(1, 32, 2, 11)
            original_latent = nodes.pack_av_latent(v, a)
            original_latent.update(minimax_video_start_step=12, minimax_audio_start_tick=65,
                                  minimax_identity_anchor=v[:, :, :1].clone())
            original_latent["minimax_identity_refs"] = [
                {"kind": "image", "latent": torch.randn(1, 24, 1, 4, 4), "latent_h": 4, "latent_w": 4},
                {"kind": "image", "latent": torch.randn(1, 24, 1, 6, 8), "latent_h": 6, "latent_w": 8},
            ]

            save_node = nodes.MiniMaxSaveLatentNode()
            saved_path, info = save_node.save(
                latent=original_latent,
                filename_prefix="test_clip/seg",
                clip_index=1
            )
            self.assertTrue(os.path.exists(saved_path))
            self.assertIn("frames", info)

            load_node = nodes.MiniMaxLoadLatentNode()
            loaded_latent, loaded_path, load_info = load_node.load(
                latent_path=saved_path,
                clip_index=1
            )
            self.assertEqual(loaded_path, saved_path)
            lv, la = nodes._unpack_latent(loaded_latent)
            self.assertEqual(loaded_latent["minimax_video_start_step"], 12)
            self.assertEqual(loaded_latent["minimax_audio_start_tick"], 65)
            self.assertTrue(torch.equal(loaded_latent["minimax_identity_anchor"], v[:, :, :1]))
            self.assertEqual(len(loaded_latent["minimax_identity_refs"]), 2)
            for before, after in zip(original_latent["minimax_identity_refs"], loaded_latent["minimax_identity_refs"]):
                self.assertTrue(torch.equal(before["latent"], after["latent"]))
                self.assertEqual(before["latent_w"], after["latent_w"])
            self.assertEqual(lv.shape, v.shape)
            if la is not None:
                self.assertEqual(la.shape, a.shape)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_trim_node_pixel_and_waveform(self):
        trim_node = nodes.MiniMaxTrimPrefixLatentNode()
        images = torch.ones((48, 32, 32, 3), dtype=torch.float32)
        audio = {"waveform": torch.ones((1, 2, 64000)), "sample_rate": 32000}

        out_img, out_aud, _ = trim_node.trim(
            trim_frames=24,
            images=images,
            audio=audio,
            fps=24.0
        )
        self.assertEqual(out_img.shape[0], 24)
        self.assertEqual(out_aud["waveform"].shape[-1], 32000)

    def test_trim_node_initial_clip_guard(self):
        """When cache_config is provided but session is None and no noise_mask is present, preserve initial clip."""
        trim_node = nodes.MiniMaxTrimPrefixLatentNode()
        cfg_node = nodes.MiniMaxPrefixCacheConfigNode()
        (cfg,) = cfg_node.create_config(continuation_frames="39")

        images = torch.ones((50, 32, 32, 3), dtype=torch.float32)
        v = torch.randn(1, 24, 15, 16, 16)
        latent_initial = nodes.pack_av_latent(v, None)

        out_img, _, _ = trim_node.trim(
            trim_frames=0,  # auto mode
            images=images,
            latent=latent_initial,
            cache_config=cfg,
            session=None,
        )
        # Should preserve all 50 frames because it is initial clip
        self.assertEqual(out_img.shape[0], 50)

    def test_long_video_stitcher_node(self):
        stitcher = nodes.MiniMaxLongVideoStitcherNode()
        prev_img = torch.ones((30, 64, 64, 3), dtype=torch.float32)
        curr_img = torch.ones((25, 64, 64, 3), dtype=torch.float32)
        prev_aud = {"waveform": torch.zeros((1, 2, 32000)), "sample_rate": 32000}
        curr_aud = {"waveform": torch.zeros((1, 2, 32000)), "sample_rate": 32000}

        out_img, out_aud, total_f = stitcher.stitch(
            trim_frames=10,
            crossfade_frames=2,
            prev_images=prev_img,
            curr_images=curr_img,
            prev_audio=prev_aud,
            curr_audio=curr_aud,
            fps=24.0,
        )
        self.assertEqual(out_img.shape[0], 45)
        self.assertEqual(total_f, 45)
        self.assertIsNotNone(out_aud)
        self.assertIn("waveform", out_aud)

    def test_clip_bin_tree_picker_node(self):
        # 1. Verify existence and inheritance
        self.assertIn("MiniMaxClipBinTreePicker", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("MiniMaxClipBinTreePicker", nodes.NODE_DISPLAY_NAME_MAPPINGS)
        tree_node = nodes.MiniMaxClipBinTreePickerNode()
        picker_node = nodes.MiniMaxClipBinPickerNode()

        # 2. Check input types and widget order
        picker_types = picker_node.INPUT_TYPES()
        tree_types = tree_node.INPUT_TYPES()

        # Both must keep required fields identically ordered
        self.assertEqual(list(picker_types["required"].keys()), ["project_name", "mode", "filter_rating", "clip_selection"])
        self.assertEqual(list(tree_types["required"].keys()), ["project_name", "mode", "filter_rating", "clip_selection"])

        # Appending widgets preserves existing workflow widget indices.
        original = list(picker_types["optional"])
        self.assertEqual(original[-5:], ["view_mode", "export_replacement", "bridge_selection", "mask_locks", "sampling_stage"])
        self.assertEqual(list(tree_types["optional"]), original + ["video_vae", "audio_vae"])
        for port in ("video_vae", "audio_vae"):
            self.assertEqual(tree_types["optional"][port][0], "VAE")

        self.assertIn("Mask Edit (遮罩重绘)", tree_types["required"]["mode"][0])
        self.assertEqual(tree_node.RETURN_NAMES[7], "video_frames")
        # Check default view_mode settings
        self.assertEqual(picker_types["optional"]["view_mode"][1]["default"], "Deck (卡片流)")
        self.assertEqual(tree_types["optional"]["view_mode"][1]["default"], "Tree (关系树)")

        # 3. Test backward-compatibility: call without view_mode (as old workflow would)
        with tempfile.TemporaryDirectory(prefix="minimax_picker_test_") as temp_dir, patch.dict(
            os.environ, {"MINIMAX_CLIP_BIN_DIR": temp_dir}
        ):
            res1 = picker_node.pick_clip(project_name="Test_Empty_Proj_1", mode="Auto (首段全新 / 后续自动接力)")
            self.assertIn("result", res1)
            self.assertEqual(res1["result"][4], "[INITIAL_GENERATION]")

            # 4. Call tree picker with view_mode explicitly passed
            res2 = tree_node.pick_clip(project_name="Test_Empty_Proj_2", mode="Auto (首段全新 / 后续自动接力)", view_mode="Tree (关系树)")
            self.assertIn("result", res2)
            self.assertEqual(res2["result"][4], "[INITIAL_GENERATION]")

    def test_workflow_graph_integrity(self):
        import json
        workflow_files = [
            os.path.join(_repo_dir, "examples", "MiniMaxH3_PrefixStream_v1.0.json"),
            os.path.join(_repo_dir, "examples", "MiniMaxH3_LatentChain_ContinuousDecode.json"),
        ]
        for wf_file in workflow_files:
            self.assertTrue(os.path.exists(wf_file), f"Workflow file not found at {wf_file}")
            with open(wf_file, "r", encoding="utf-8") as f:
                wf = json.load(f)
            nodes_dict = {n["id"]: n for n in wf.get("nodes", [])}
            links_dict = {l[0]: l for l in wf.get("links", []) if l}
            for nid, n in nodes_dict.items():
                ntype = n.get("type")
                if ntype in nodes.NODE_CLASS_MAPPINGS:
                    current = nodes.NODE_CLASS_MAPPINGS[ntype].INPUT_TYPES()
                    allowed = set(current.get("required", {})) | set(current.get("optional", {}))
                    self.assertTrue(
                        {inp["name"] for inp in n.get("inputs", [])} <= allowed,
                        f"{os.path.basename(wf_file)} node {nid} ({ntype}) has unknown inputs",
                    )
                for slot, inp in enumerate(n.get("inputs", [])):
                    lid = inp.get("link")
                    if lid is not None:
                        self.assertIn(lid, links_dict, f"Link {lid} on Node {nid} slot {slot} missing from global links!")
                        l = links_dict[lid]
                        self.assertEqual((l[3], l[4]), (nid, slot), f"Link {lid} target mismatch!")

    def test_locales_node_defs_cover_all_nodes(self):
        import json, re
        expected_keys = set(nodes.NODE_CLASS_MAPPINGS.keys())
        cjk_re = re.compile(r"[\u4e00-\u9fff]")

        for node_key, display_name in nodes.NODE_DISPLAY_NAME_MAPPINGS.items():
            self.assertFalse(cjk_re.search(display_name), f"NODE_DISPLAY_NAME_MAPPINGS[{node_key}] contains CJK: {display_name}")

        locale_data = {}
        for lang in ("zh", "en"):
            locale_path = os.path.join(_repo_dir, "locales", lang, "nodeDefs.json")
            self.assertTrue(os.path.exists(locale_path), f"Missing locale file: {locale_path}")
            with open(locale_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertIsInstance(data, dict)
            locale_data[lang] = data
            missing = expected_keys - set(data.keys())
            self.assertEqual(missing, set(), f"locales/{lang}/nodeDefs.json missing nodes: {missing}")

            if lang == "en":
                self.assertFalse(
                    cjk_re.search(json.dumps(data, ensure_ascii=False)),
                    "locales/en/nodeDefs.json must not contain CJK characters",
                )

            for node_key in expected_keys:
                entry = data[node_key]
                self.assertTrue(entry.get("display_name"), f"locales/{lang} missing display_name for {node_key}")
                self.assertTrue(entry.get("description"), f"locales/{lang} missing description for {node_key}")
                cls = nodes.NODE_CLASS_MAPPINGS[node_key]
                spec = cls.INPUT_TYPES()
                expected_inputs = (set(spec.get("required", {})) | set(spec.get("optional", {}))) - {"video_latent"}
                inputs_dict = entry.get("inputs", {})
                for inp_key in expected_inputs:
                    inp_entry = inputs_dict.get(inp_key, {})
                    self.assertTrue(inp_entry.get("name"), f"locales/{lang} {node_key}.inputs.{inp_key} missing name")
                    self.assertTrue(inp_entry.get("tooltip"), f"locales/{lang} {node_key}.inputs.{inp_key} missing tooltip")
                rnames = getattr(cls, "RETURN_NAMES", getattr(cls, "RETURN_TYPES", ()))
                outputs_dict = entry.get("outputs", {})
                for out_idx in range(len(rnames)):
                    out_entry = outputs_dict.get(str(out_idx), {})
                    self.assertTrue(out_entry.get("name"), f"locales/{lang} {node_key}.outputs.{out_idx} missing name")
                    self.assertTrue(out_entry.get("tooltip"), f"locales/{lang} {node_key}.outputs.{out_idx} missing tooltip")

        self.assertEqual(set(locale_data["zh"].keys()), set(locale_data["en"].keys()))

    def test_example_workflows_bilingual_and_no_hardcoded_cjk_ports(self):
        import json, re
        cjk_re = re.compile(r"[\u4e00-\u9fff]")
        ascii_word_re = re.compile(r"[A-Za-z]{2,}")
        examples_dir = os.path.join(_repo_dir, "examples")
        wf_files = sorted(f for f in os.listdir(examples_dir) if f.endswith(".json"))
        self.assertGreaterEqual(len(wf_files), 7)
        for fname in wf_files:
            with open(os.path.join(examples_dir, fname), "r", encoding="utf-8") as fh:
                wf = json.load(fh)
            for g in wf.get("groups", []):
                gt = str(g.get("title") or "")
                if cjk_re.search(gt):
                    self.assertTrue(ascii_word_re.search(gt), f"{fname}: group title not bilingual: {gt!r}")
            for n in wf.get("nodes", []):
                for arr in (n.get("inputs", []), n.get("outputs", [])):
                    for item in arr or []:
                        if isinstance(item, dict):
                            ln = str(item.get("localized_name") or "")
                            self.assertFalse(cjk_re.search(ln), f"{fname}: node {n.get('id')} has hardcoded CJK localized_name: {ln!r}")
                nt = str(n.get("title") or "")
                if cjk_re.search(nt):
                    self.assertTrue(ascii_word_re.search(nt), f"{fname}: node {n.get('id')} title not bilingual: {nt!r}")
                if n.get("type") in ("Note", "MarkdownNote"):
                    body = str((n.get("widgets_values") or [""])[0] or "")
                    if cjk_re.search(body):
                        self.assertTrue(ascii_word_re.search(body), f"{fname}: note {n.get('id')} body not bilingual")


if __name__ == "__main__":
    unittest.main()
