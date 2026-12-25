import math
import unittest
import torch

from pipeline.audio_stabilizer import stabilize_audio_waveform, suppress_quiet_pause_hiss


class TestAudioV61Clean(unittest.TestCase):
    def test_speech_harmonic_preserved_and_pause_noise_reduced_without_buzz_cliff(self):
        torch.manual_seed(0)
        sr = 32000
        t = torch.arange(sr * 4, dtype=torch.float32) / sr
        # 2s clean harmonic speech (220Hz + harmonics) + 2s noisy quiet pause
        speech = (
            0.12 * torch.sin(2 * math.pi * 220 * t)
            + 0.06 * torch.sin(2 * math.pi * 440 * t)
            + 0.03 * torch.sin(2 * math.pi * 1100 * t)
        )
        env = torch.zeros_like(t)
        env[: sr * 2] = 1.0
        noise = torch.randn_like(t) * 0.004
        w = (speech * env + noise).unsqueeze(0)  # [1, T]

        out = stabilize_audio_waveform(
            w, sample_rate=sr, highpass_rumble=True, suppress_pause_hiss=True, level_long_chain=False,
        )
        # Active speech region [0.2s .. 1.8s] virtually bit-identical (>99.5% correlation)
        a0, a1 = int(0.2 * sr), int(1.8 * sr)
        orig_s, out_s = w[0, a0:a1], out[0, a0:a1]
        corr = float((orig_s @ out_s) / (orig_s.norm() * out_s.norm() + 1e-8))
        self.assertGreater(corr, 0.995)

        # Silent pause region [2.3s .. 3.7s] noise floor reduced by >40%
        q0, q1 = int(2.3 * sr), int(3.7 * sr)
        rms_in = float(w[0, q0:q1].square().mean().sqrt())
        rms_out = float(out[0, q0:q1].square().mean().sqrt())
        self.assertLess(rms_out, rms_in * 0.60)
        # Never hard-gated to 0 (natural room tone preserved >= 40%)
        self.assertGreater(rms_out, rms_in * 0.40)


if __name__ == "__main__":
    unittest.main()
