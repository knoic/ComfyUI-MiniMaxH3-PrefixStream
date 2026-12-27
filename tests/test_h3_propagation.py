"""CPU invariants for the CUDA propagation experiment."""
import unittest

import torch

from tools.probe_h3_propagation import dual_path, flat_copy, intervention, replace_prefix, rms


class PropagationTests(unittest.TestCase):
    def test_dual_path_mass_and_seam(self):
        # Identity values expose every key's resulting attention mass.
        q = torch.zeros(1, 1, 14, 14)
        v = torch.eye(14)[None, None]
        original = torch.full_like(v, 1 / 14)
        span = (1, 4, 5, 9, 10)
        out = dual_path(original, q, q, v, span, .35)
        torch.testing.assert_close(out.sum(-1), torch.ones_like(out[..., 0]))
        self.assertTrue(torch.equal(out[:, :, :10], original[:, :, :10]))
        self.assertTrue(torch.equal(out[..., 9:], original[..., 9:]))
        self.assertGreater(out[0, 0, 10, 7], 1 / 14)
        self.assertGreater(out[0, 0, 13, 1], 1 / 14)
        torch.testing.assert_close(out[0, 0, 13, 7], original[0, 0, 13, 7])
        self.assertIs(dual_path(original, q, q, v, span, 0), original)
        self.assertIs(dual_path(original, q, q, v, (0, 0, 5, 9, 10), .35), original)

    def test_prefix_replacement_boundaries(self):
        span = (1, 3, 6, 16, 18)
        cache = {}
        source = torch.ones(1, 2, 20, 3)
        replace_prefix(source, source * 2, span, cache, "save")
        source.zero_()
        for mode, start, end in (("old", 6, 12), ("recent", 12, 16), ("KV", 6, 16),
                                 ("K", 6, 16), ("V", 6, 16), ("", 6, 6)):
            with self.subTest(mode=mode):
                k, v = source.clone(), source.clone()
                replace_prefix(k, v, span, cache, mode)
                expected = source.clone()
                expected[:, :, start:end] = 1
                torch.testing.assert_close(k, source if mode == "V" else expected)
                torch.testing.assert_close(v, source if mode == "K" else expected * 2)

    def test_layer_ranges(self):
        for name, selected in (("before20", range(20)), ("after20", range(20, 50)),
                               ("band30", range(30, 40)), ("dirty", [])):
            self.assertEqual([i for i in range(50) if intervention(name, i) == "KV"], list(selected))

    def test_flat_copy_preserves_input_seam_and_body(self):
        x = torch.randn((1, 24, 22, 16, 16), generator=torch.Generator().manual_seed(42))
        original = x.clone()
        y = flat_copy(x, 12)
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(torch.equal(y[:, :, 10:], x[:, :, 10:]))
        self.assertLessEqual(float(rms(y[:, :, :12] - x[:, :, :12]) / rms(x[:, :, :12])), 0.000501)
