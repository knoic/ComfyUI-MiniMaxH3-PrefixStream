import unittest

import torch

from tools.probe_cycle_residual import score, shift_mean


class CycleResidualTests(unittest.TestCase):
    def test_change_is_constant_and_skips_motion_tail(self):
        x = torch.randn((1, 24, 12, 16, 16), generator=torch.Generator().manual_seed(3))
        y = x * .7 + .2
        original = x.clone()
        result = shift_mean(x, y, .25)
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(torch.equal(result[:, :, -2:], x[:, :, -2:]))
        center = lambda t: t - t.mean((-1, -2), keepdim=True)
        torch.testing.assert_close(center(result), center(x))
        torch.testing.assert_close(result[:, :, :-2].mean((-1, -2)),
                                   (.75 * x + .25 * y)[:, :, :-2].mean((-1, -2)))

    def test_score_ignores_leading_cycle_and_end_padding(self):
        x = torch.ones(1, 24, 12, 4, 4)
        y = x.clone()
        y[:, :, :5] = 0
        y[:, :, 10:] = 0
        self.assertEqual(score(x, y, x)["first"], 0.)
        self.assertAlmostEqual(score(x, x * .75, x * .5)["first"], .25)
        self.assertEqual(score(x, x * .75, x * .5)["difference"], 0.)
