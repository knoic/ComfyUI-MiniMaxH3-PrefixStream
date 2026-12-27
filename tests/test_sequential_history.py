"""CPU checks for the strictly forward handover experiments."""
import unittest

import torch

from tools.probe_h3_propagation import replay_prefix
from tools.probe_sequential_history import History
from tools.probe_vae_handover import measure


class SequentialHistoryTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(1, 24, 22, 12, 12, generator=torch.Generator().manual_seed(17))
        self.history = History(12)

    def test_record_and_read_only_tail(self):
        parent = self.x.clone()
        parent[:, :, -12:] = self.x[:, :, :12]
        for sigma in (.8, .7, .5):
            self.history.record(parent, torch.zeros_like(parent), sigma)
        self.assertEqual(len(self.history.frames), 2)
        parent.zero_()
        self.assertTrue(torch.equal(self.history.frames[-1][1], self.x[:, :, :12]))
        self.assertIs(self.history.read(self.x, 1, threshold=.003), self.x)
        with self.assertRaises(ValueError):
            self.history.record(parent, parent, .6)

    def test_gain_does_not_touch_seam_or_new_rows(self):
        fixed = self.x[:, :, :12].clone()
        for sigma in (.7, .5):
            self.history.record(fixed, torch.zeros_like(fixed), sigma)
        noisy = self.x.clone()
        noisy[:, :, :12] *= 1.30
        original = noisy.clone()
        y = self.history.read(noisy, 1, threshold=.003)
        self.assertTrue(torch.equal(noisy, original))
        self.assertTrue(torch.equal(y[:, :, 10:], original[:, :, 10:]))
        self.assertFalse(torch.equal(y, original))
        self.assertIs(self.history.read(noisy, 0), noisy)
        self.assertIs(History(12).read(noisy, 1), noisy)

    def test_chord_read_does_not_modify_outer_mask(self):
        mask = torch.ones_like(self.x[:, :1])
        mask[:, :, :12] = 0
        replay, inner = replay_prefix(self.x, mask, torch.zeros_like(self.x[:, :, :12]), .75, 2)
        torch.testing.assert_close(replay[:, :, :10], self.x[:, :, :10] * .25)
        self.assertTrue(torch.equal(replay[:, :, 10:], self.x[:, :, 10:]))
        self.assertTrue(torch.all(inner[:, :, :10] == 1))
        self.assertTrue(torch.all(mask[:, :, :12] == 0))

    def test_joint_decode_measurement(self):
        left = torch.zeros(3, 22, 8, 8)
        joint = torch.zeros(3, 39, 8, 8)
        joint[:, 21:] = 1
        values = measure(left, joint)
        self.assertEqual(values["preview"]["seam"], 1)
        self.assertEqual(values["joint"]["seam"], 0)
        self.assertEqual(values["joint"]["peak"], 1)
        self.assertEqual(values["last5_mae"], [0, 0, 0, 0, 1])
