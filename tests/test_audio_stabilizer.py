"""Comprehensive unit tests for Acoustic Anti-Runaway Stabilizer."""

import os
import sys
import unittest
import math
from types import SimpleNamespace
import torch

_repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

from pipeline.audio_stabilizer import (
    remove_dc_offset,
    tame_high_frequency_screech,
    stabilize_dynamic_range,
    soft_knee_limiter,
    stabilize_audio_waveform,
    balance_inter_clip_gain,
)
import nodes


class AudioStabilizerTests(unittest.TestCase):
    def test_dc_offset_removal(self):
        # Signal with heavy DC bias (+0.5)
        w = torch.sin(torch.linspace(0, 10, 1000)) + 0.5
        clean = remove_dc_offset(w.unsqueeze(0).unsqueeze(0))
        self.assertAlmostEqual(float(clean.mean().item()), 0.0, places=5)

    def test_soft_knee_limiter_strictly_bounds_peaks(self):
        # Massive blowout signal with peaks up to +100.0 and -100.0
        wild_peaks = torch.tensor([-100.0, -10.0, -2.0, -0.9, 0.0, 0.9, 2.0, 10.0, 100.0])
        ceiling = 0.95
        limited = soft_knee_limiter(wild_peaks, threshold=0.85, ceiling=ceiling)
        max_abs = float(limited.abs().max().item())
        self.assertLessEqual(max_abs, ceiling)
        # Linear range below threshold (0.85) should be unchanged
        torch.testing.assert_close(limited[4], wild_peaks[4])

    def test_dynamic_range_sliding_agc_preserves_front_and_tames_tail(self):
        # 14s signal: 0s-7s normal amplitude 0.35; 10s-14s runaway exploding to 8.5
        sr = 32000
        t = torch.linspace(0, 14, 14 * sr)
        sig = torch.sin(2 * math.pi * 333 * t) * 0.35
        runaway_mask = t > 10.0
        sig[runaway_mask] *= torch.exp((t[runaway_mask] - 10.0) * 0.8)
        w = sig.unsqueeze(0).unsqueeze(0)  # [1, 1, T]

        stabilized = stabilize_dynamic_range(w, sample_rate=sr, max_escalation=2.5)

        # 1. Front (0-7s) must NOT be attenuated (must not become hollow)
        front_orig_peak = float(w[..., :7*sr].abs().max().item())
        front_stab_peak = float(stabilized[..., :7*sr].abs().max().item())
        self.assertAlmostEqual(front_stab_peak, front_orig_peak, places=3)

        # 2. Back (10-14s) runaway must be compressed
        back_stab_peak = float(stabilized[..., 10*sr:].abs().max().item())
        self.assertLess(back_stab_peak, 1.2)

    def test_high_frequency_screech_tamer_attenuates_snake_whistling(self):
        sr = 32000
        t = torch.linspace(0, 1, sr)
        speech = 0.3 * torch.sin(2 * math.pi * 300 * t)
        screech = 0.8 * torch.sin(2 * math.pi * 11000 * t)  # high frequency whistle
        w = (speech + screech).unsqueeze(0).unsqueeze(0)

        cleaned = tame_high_frequency_screech(w, sample_rate=sr)

        spec_orig = torch.fft.rfft(w).abs()
        spec_clean = torch.fft.rfft(cleaned).abs()
        idx_300 = int(300 / (sr / len(t)))
        idx_11k = int(11000 / (sr / len(t)))

        # Speech (300Hz) power preserved
        torch.testing.assert_close(spec_clean[..., idx_300], spec_orig[..., idx_300], rtol=1e-3, atol=1e-3)
        # Whistle (11kHz) attenuated by at least 10 dB
        attenuation_db = 20 * math.log10(float(spec_clean[..., idx_11k].item() / spec_orig[..., idx_11k].item()))
        self.assertLess(attenuation_db, -10.0)

    def test_decode_audio_chunked_with_stabilizer(self):
        from pipeline.latent_stitcher import decode_audio_chunked
        sr = 32000
        t = torch.linspace(0, 14, 14 * sr)
        sig = torch.sin(2 * math.pi * 333 * t) * 0.35
        sig[t > 10.0] *= 10.0  # blowout peak ~3.5
        raw_samples = sig.unsqueeze(-1).unsqueeze(0)  # [1, T, 1]

        vae = SimpleNamespace(decode=lambda _: raw_samples, audio_sample_rate=sr)
        audio_out = decode_audio_chunked(vae, torch.zeros(1, 32, 2, 4), global_normalize=True)
        self.assertIsNotNone(audio_out)
        self.assertEqual(audio_out["sample_rate"], sr)
        w = audio_out["waveform"]
        self.assertLessEqual(float(w.abs().max().item()), 0.95)
        self.assertGreater(float(w[..., :7 * sr].abs().max().item()), 0.20)

    def test_stabilize_audio_waveform_anti_clip_ceiling(self):
        raw = torch.tensor([[-5.0, -1.5, 0.0, 1.5, 5.0]]).unsqueeze(0)
        out = stabilize_audio_waveform(raw, sample_rate=32000, anti_clip=True, ceiling=0.95)
        self.assertIsNotNone(out)
        self.assertLessEqual(float(out.abs().max().item()), 0.95)

    def test_inter_clip_gain_balance(self):
        sr = 32000
        prev_w = torch.full((1, 1, sr), 0.3)
        curr_w = torch.full((1, 1, sr), 1.5)  # 5x jump
        balanced = balance_inter_clip_gain(prev_w, curr_w, sample_rate=sr)
        # Head of curr_w should be pulled down closer to prev_w
        head_val = float(balanced[..., 0].abs().item())
        self.assertLess(head_val, 0.8)

    def test_highpass_subbass_rumble(self):
        from pipeline.audio_stabilizer import highpass_subbass_rumble
        sr = 32000
        t = torch.linspace(0, 1, sr)
        rumble = 0.5 * torch.sin(2 * math.pi * 25 * t)
        voice = 0.3 * torch.sin(2 * math.pi * 300 * t)
        w = (rumble + voice).unsqueeze(0).unsqueeze(0)
        out = highpass_subbass_rumble(w, sample_rate=sr, cutoff_hz=70.0)
        sp_in = torch.fft.rfft(w).abs().view(-1)
        sp_out = torch.fft.rfft(out).abs().view(-1)
        self.assertLess(float(sp_out[25] / sp_in[25]), 0.35)
        self.assertGreater(float(sp_out[300] / sp_in[300]), 0.99)

    def test_suppress_quiet_pause_hiss_preserves_speech(self):
        from pipeline.audio_stabilizer import suppress_quiet_pause_hiss
        sr = 32000
        t = torch.linspace(0, 2, 2 * sr)
        # First 1s: quiet pause with HF hiss; second 1s: loud speech with sibilant
        hiss = 0.008 * torch.sin(2 * math.pi * 10000 * t)
        speech = 0.25 * torch.sin(2 * math.pi * 400 * t) + 0.05 * torch.sin(2 * math.pi * 10000 * t)
        w = torch.where(t < 1.0, hiss, speech).unsqueeze(0).unsqueeze(0)
        out = suppress_quiet_pause_hiss(w, sample_rate=sr)
        quiet_in = float(w[..., : sr - 2000].square().mean().sqrt())
        quiet_out = float(out[..., : sr - 2000].square().mean().sqrt())
        loud_in = float(w[..., sr + 2000 :].square().mean().sqrt())
        loud_out = float(out[..., sr + 2000 :].square().mean().sqrt())
        # Studio broadband downward expander caps pause attenuation (~-5.7 dB + >8.5kHz soften)
        # to eliminate the narrowband electromagnetic buzz cliff while preserving loud speech.
        self.assertLess(quiet_out, quiet_in * 0.60)
        self.assertAlmostEqual(loud_out, loud_in, delta=0.005)

    def test_level_long_window_rms(self):
        from pipeline.audio_stabilizer import level_long_window_rms
        sr = 32000
        t = torch.linspace(0, 24, 24 * sr)
        env = torch.where(t < 12.0, torch.full_like(t, 0.22), torch.full_like(t, 0.08))
        w = (env * torch.sin(2 * math.pi * 300 * t)).unsqueeze(0).unsqueeze(0)
        out = level_long_window_rms(w, sample_rate=sr, window_sec=6.0)
        rms1 = float(out[..., : 8 * sr].square().mean().sqrt())
        rms2 = float(out[..., 16 * sr :].square().mean().sqrt())
        self.assertLess(rms1 / rms2, 2.0)


if __name__ == "__main__":
    unittest.main()
