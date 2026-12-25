"""Unit tests for closed-loop audio latent anchor."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.audio_latent_anchor import apply_audio_latent_anchor


class TestAudioLatentAnchor(unittest.TestCase):
    def test_preserves_prefix_and_reduces_channel_drift(self):
        torch.manual_seed(11)
        root = torch.randn(1, 32, 2, 120) * 0.5
        gen = root.clone()
        # Inject strong channel-mean drift and 1.3x RMS runaway on generated body
        drift = torch.linspace(-0.2, 0.2, 32).view(1, 32, 1, 1)
        gen[..., 40:] = (gen[..., 40:] * 1.30) + drift
        orig = gen.clone()

        out, st = apply_audio_latent_anchor(gen, root, prefix_audio_ticks=40, mean_strength=0.70, std_strength=0.40)
        self.assertTrue(st["applied"])
        self.assertTrue(torch.equal(gen, orig), "must not mutate input")
        self.assertTrue(torch.equal(out[..., :40], orig[..., :40]), "prefix must stay bit-exact")

        before_l2 = float((orig[..., 48:].mean((0, 2, 3)) - root.mean((0, 2, 3))).norm().item())
        after_l2 = float((out[..., 48:].mean((0, 2, 3)) - root.mean((0, 2, 3))).norm().item())
        self.assertLess(after_l2, before_l2 * 0.4)

    def test_quiet_passage_is_never_amplified(self):
        torch.manual_seed(12)
        root = torch.randn(1, 32, 2, 120) * 0.5
        quiet = torch.randn(1, 32, 2, 120) * 0.05
        out, st = apply_audio_latent_anchor(quiet, root, prefix_audio_ticks=20, mean_strength=0.0, std_strength=0.80)
        self.assertTrue(st["applied"])
        self.assertLessEqual(float(out[..., 28:].std().item()), float(quiet[..., 28:].std().item()) + 1e-5)


if __name__ == "__main__":
    unittest.main()
