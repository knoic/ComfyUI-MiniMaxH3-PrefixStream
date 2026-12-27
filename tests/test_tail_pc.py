"""Checks for the offline minor-component handover probe."""
import unittest
import torch

from tools.probe_tail_pc import centered, distance, limit_minor, moments, replay


class TailPcTests(unittest.TestCase):
    def setUp(self):
        self.root = torch.randn(1, 24, 47, 8, 8, dtype=torch.double,
                                generator=torch.Generator().manual_seed(6))
        self.tail = self.root[:, :, -12:]

    def test_identity_and_scene_envelope(self):
        for start in range(0, 36, 5):
            v = self.root[:, :, start:start+12]
            self.assertTrue(torch.equal(replay(v, self.tail, scene=self.root)[0], v))
        self.assertEqual(distance(self.tail, self.tail), [0., 0.])

    def test_minor_projection(self):
        z = self.tail * 2 + 1
        result, _ = limit_minor(z, self.tail)
        ev, basis = torch.linalg.eigh(moments(self.tail)[0])
        before, after = [basis.T @ centered(t) for t in (z, result)]
        torch.testing.assert_close(after[16:], before[16:])
        torch.testing.assert_close(result.mean((2, 3, 4)), z.mean((2, 3, 4)))
        ratios = after[:16].square().mean(1) / ev[:16]
        self.assertLessEqual(float(ratios.max()), 1.100001)
        self.assertAlmostEqual(float(ratios.sum()), 16.3)

    def test_ramp_and_prefix_safety(self):
        z = self.tail.clone() * 2
        original = z.clone()
        result, _ = replay(z, self.tail)
        self.assertTrue(torch.equal(z, original))
        self.assertTrue(torch.equal(result[:, :, -2:], z[:, :, -2:]))
        self.assertFalse(torch.equal(result[:, :, :-2], z[:, :, :-2]))
