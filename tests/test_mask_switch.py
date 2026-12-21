"""The storyboard switches queued branches without changing stored links."""

from copy import deepcopy
import unittest

from engine.clip_frames import MASK_MODE, route_storyboard_prompt


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


class MaskSwitchTests(unittest.TestCase):
    def setUp(self):
        self.graph = {
            "vae": node("VAELoader"),
            "picker": node("MiniMaxClipBinTreePicker", mode="Auto", video_vae=["vae", 0]),
            "target": node("MiniMaxH3ReferenceToVideo", vae=["vae", 0]),
            "loader": node("FutureSegmentModel"),
            "track": node("VideoSegmenter", images=["picker", 7], model=["loader", 0]),
            "preview": node("TrackingPreview", tracks=["track", 0], images=["picker", 7]),
            "extract": node("ChooseObjects", data=["track", 0]),
            "editor": node("InteractiveEditor", masks=["extract", 0], images=["picker", 7]),
            "expand": node("MaskGrow", mask=["editor", 0]),
            "mask_view": node("Preview", mask=["expand", 0]),
            "apply": node("MiniMaxPrefixCacheApplier", context_latent=["picker", 0],
                          target_latent=["target", 1], mask=["expand", 0]),
            "sample": node("SamplerCustomAdvanced", latent_image=["apply", 3]),
            "decode": node("Decode", samples=["sample", 0], vae=["vae", 0]),
            "save": node("Save", image=["decode", 0]),
            "unrelated": node("Preview", image=["picker", 1]),
        }

    def route(self, **extra):
        original = deepcopy(self.graph)
        result = route_storyboard_prompt(dict(prompt=self.graph, **extra))["prompt"]
        self.assertEqual(original, self.graph)
        for n in result.values():
            for link in n["inputs"].values():
                if isinstance(link, list):
                    self.assertIn(link[0], result)
        return result

    def test_toggle_twice_in_one_graph(self):
        for mode in ("Auto (首段全新 / 后续自动接力)", "Strict Chaining", "Force Initial"):
            self.graph["picker"]["inputs"]["mode"] = mode
            graph = self.route()
            self.assertNotIn("mask", graph["apply"]["inputs"])
            self.assertNotIn("frames_requested", graph["picker"]["inputs"])
            self.assertEqual(set(graph), {"vae", "picker", "target", "apply", "sample", "decode", "save", "unrelated"})
            self.graph["picker"]["inputs"]["mode"] = MASK_MODE
            graph = self.route()
            self.assertEqual(set(graph), set(self.graph))
            self.assertTrue(graph["picker"]["inputs"]["frames_requested"])
            self.assertEqual(graph["apply"]["inputs"]["mask"], ["expand", 0])

    def test_independent_preview_and_shared_resources(self):
        self.graph["another"] = node("ModelConsumer", model=["loader", 0])
        self.graph["frames"] = node("ImagePreview", images=["picker", 7])
        graph = self.route()
        self.assertIn("loader", graph)
        self.assertIn("frames", graph)
        self.assertNotIn("editor", graph)
        self.assertNotIn("track", graph)
        self.assertTrue(graph["picker"]["inputs"]["frames_requested"])

    def test_preview_helpers_do_not_pull_tracking_back_in(self):
        self.graph["label"] = node("TextLabel", text="A")
        self.graph["preview"]["inputs"]["caption"] = ["label", 0]
        graph = self.route()
        self.assertNotIn("track", graph)
        self.assertNotIn("frames_requested", graph["picker"]["inputs"])
        self.graph["preview"]["inputs"]["result"] = ["decode", 0]
        self.assertIn("track", self.route())

    def test_numeric_partial_target_preserves_preview_and_its_frames(self):
        self.graph["42"] = self.graph.pop("preview")
        graph = self.route(partial_execution_targets=[42])
        self.assertIn("42", graph)
        self.assertIn("track", graph)
        self.assertTrue(graph["picker"]["inputs"]["frames_requested"])
        self.graph["picker"]["inputs"]["mode"] = MASK_MODE
        request = route_storyboard_prompt(dict(prompt=self.graph, partial_execution_targets=[42]))
        self.assertEqual(request["partial_execution_targets"], ["42"])

    def test_explicit_preview_and_shared_applier(self):
        graph = self.route(partial_execution_targets=["preview"])
        self.assertIn("track", graph)
        self.assertNotIn("editor", graph)
        self.assertTrue(graph["picker"]["inputs"]["frames_requested"])
        self.graph["other"] = node("MiniMaxClipBinTreePicker", mode=MASK_MODE)
        self.graph["editing"] = node("MiniMaxPrefixCacheApplier", context_latent=["other", 0], mask=["expand", 0])
        graph = self.route()
        self.assertIn("editor", graph)
        self.assertIn("mask", graph["editing"]["inputs"])
        self.assertNotIn("mask", graph["apply"]["inputs"])

    def test_independent_image_join_keeps_both_inputs(self):
        self.graph["composite"] = node("Composite", image=["decode", 0], mask=["expand", 0])
        self.graph["other_save"] = node("Save", image=["composite", 0])
        graph = self.route()
        self.assertIn("composite", graph)
        self.assertIn("other_save", graph)
        self.assertIn("editor", graph)

    def test_external_mask_and_standalone_target(self):
        self.graph = {
            "picker": node("MiniMaxClipBinTreePicker", mode="Auto"),
            "external": node("AnyMask"),
            "apply": node("MiniMaxPrefixCacheApplier", context_latent=["picker", 0], mask=["external", 0]),
        }
        self.assertNotIn("external", self.route())
        self.graph["apply"]["inputs"] = dict(target_latent=["picker", 0], mask=["external", 0])
        self.assertEqual(self.route(), self.graph)

    def test_another_socket_of_the_same_loader_stays_live(self):
        self.graph = {
            "picker": node("MiniMaxClipBinTreePicker", mode="Auto"),
            "image": node("LoadImage"),
            "apply": node("MiniMaxPrefixCacheApplier", context_latent=["picker", 0], mask=["image", 1]),
            "preview": node("PreviewImage", images=["image", 0]),
            "mask_preview": node("PreviewMask", mask=["image", 1]),
        }
        graph = self.route()
        self.assertEqual(set(graph), {"picker", "image", "apply", "preview"})

    def test_frame_driven_splitter_preserves_independent_save(self):
        self.graph["split"] = node("ImageAndMask", images=["picker", 7])
        self.graph["expand"] = node("MaskGrow", mask=["split", 1])
        self.graph["keep"] = node("SaveImage", images=["split", 0])
        self.graph["also_keep"] = node("CustomExport", tracks=["split", 1])
        self.graph["record"] = node("SaveWithPreview", mask=["split", 1])
        self.graph["split_preview"] = node("PreviewImage", images=["split", 0])
        graph = self.route()
        self.assertIn("keep", graph)
        self.assertIn("also_keep", graph)
        self.assertIn("record", graph)
        self.assertIn("split_preview", graph)
        self.assertIn("split", graph)
        self.assertNotIn("expand", graph)
        self.assertNotIn("mask_view", graph)
        self.assertNotIn("mask", graph["apply"]["inputs"])
        self.assertTrue(graph["picker"]["inputs"]["frames_requested"])
