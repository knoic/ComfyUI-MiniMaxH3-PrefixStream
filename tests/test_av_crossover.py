import unittest

import numpy as np

from tools.probe_av_crossover import split_stream


class CrossoverTest(unittest.TestCase):
    def setUp(self):
        base = np.ones((1, 2, 8, 3), dtype=np.float32)
        video = base.copy()
        audio = base.copy()
        video[:, :, :2] += 0.125
        video[:, :, 2:] += 0.5
        audio[:, :, 2:] -= 0.25
        both = video + audio - base
        both[:, :, -2:] += 0.5
        self.streams = [base, video, audio, both]

    def test_conditional_effects(self):
        result = split_stream(self.streams, 2, "video")
        self.assertAlmostEqual(result["input"], 0.125)
        self.assertAlmostEqual(result["body"]["video_only"], 0.5)
        self.assertAlmostEqual(result["outgoing_tail"]["interaction"], 0.5)
        self.assertAlmostEqual(result["outgoing_tail"]["video_given_audio"], 1)

    def test_audio_crossing_keeps_output_labels(self):
        x, v, a, va = self.streams
        result = split_stream([x, a, v, va], 2, "audio")
        self.assertAlmostEqual(result["body"]["video_only"], 0.25)
        self.assertAlmostEqual(result["body"]["audio_only"], 0.5)

    def test_rejects_contaminated_or_identical_inputs(self):
        with self.assertRaisesRegex(ValueError, "Uncontrolled"):
            split_stream(self.streams, 2, "audio")
        with self.assertRaisesRegex(ValueError, "Missing"):
            split_stream(self.streams[:1] * 4, 2, "video")
