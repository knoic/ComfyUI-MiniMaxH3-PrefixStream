import unittest
from copy import deepcopy

import numpy as np

from tools.av_history_lab import early_ambience_copy, split_history_graph


def node(name, **inputs):
    return {"class_type": name, "inputs": inputs}


class AudioHistoryLabTests(unittest.TestCase):
    def test_only_temporary_tail_changes(self):
        audio = np.arange(32 * 2 * 263).reshape(1, 32, 2, 263)
        guide = early_ambience_copy(audio, 66, 65)
        self.assertFalse(np.shares_memory(audio, guide))
        np.testing.assert_array_equal(guide[..., -65:], audio[..., 1:66])
        np.testing.assert_array_equal(guide[..., :-65], audio[..., :-65])
        for cuts in [(64, 65), (200, 65), (65, 0)]:
            with self.assertRaises(ValueError):
                early_ambience_copy(audio, *cuts)

    def setUp(self):
        self.prompt = {
            "1": node("MiniMaxClipBinTreePicker", clip_selection="s09", project_name="source"),
            "2": node("MiniMaxPrefixCacheApplier", context_latent=["1", 0], target_latent=["ref", 1]),
            "3": node("BasicScheduler", model=["2", 0]),
            "4": node("ExtendIntermediateSigmas", sigmas=["3", 0]),
            "5": node("BasicGuider", model=["2", 0], conditioning=["2", 1]),
            "6": node("KSamplerSelect", sampler_name="euler"),
            "79": node("SamplerCustomAdvanced", noise=["seed", 0], guider=["5", 0],
                       sampler=["6", 0], sigmas=["4", 0], latent_image=["2", 3]),
            "80": node("PrefixStreamClipBinSaver", latent=["79", 0], clip_context=["1", 6]),
        }
        self.picker = node("MiniMaxClipBinTreePicker", clip_selection="s09", project_name="guide")

    def test_resume_noisy_output_with_real_prefix_and_no_new_noise(self):
        original = deepcopy(self.prompt)
        graph = split_history_graph(self.prompt, self.picker)
        self.assertEqual(self.prompt, original)
        self.assertEqual(graph["80"], original["80"])
        low = graph["79"]["inputs"]
        self.assertEqual(graph[low["noise"][0]]["class_type"], "DisableNoise")
        self.assertEqual(graph["2"]["inputs"]["context_latent"], ["1", 0])
        high_id, slot = graph["2"]["inputs"]["target_latent"]
        self.assertEqual(slot, 0)
        high = graph[high_id]["inputs"]
        self.assertEqual(high["noise"], ["seed", 0])
        self.assertEqual(high["sigmas"], [low["sigmas"][0], 0])
        self.assertEqual(low["sigmas"][1], 1)
        first = high["latent_image"][0]
        self.assertEqual(graph["3"]["inputs"]["model"], [first, 0])
        self.assertEqual(graph[graph[first]["inputs"]["context_latent"][0]], self.picker)

    def test_reject_mismatched_history_or_sampler(self):
        self.picker["inputs"]["clip_selection"] = "other"
        with self.assertRaisesRegex(ValueError, "same parent"):
            split_history_graph(self.prompt, self.picker)
        self.prompt["6"]["inputs"]["sampler_name"] = "heun"
        with self.assertRaisesRegex(ValueError, "Euler"):
            split_history_graph(self.prompt, self.picker)
