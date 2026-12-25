import unittest
import torch

from pipeline.one_take import history_scores, root_interior_framing_score
from pipeline.latent_stitcher import decode_audio_chunked


class _StepOffsetAudioVAE:
    """Mock BigVGAN VAE that adds a per-chunk DC offset to simulate chunk-edge mismatch."""

    audio_sample_rate = 32000

    def __init__(self):
        self.calls = 0

    def decode(self, latent: torch.Tensor):
        self.calls += 1
        ticks = int(latent.shape[-1])
        n = ticks * 800  # 32000 Hz / 40 Hz = 800 samples/tick
        # Smooth sine + tiny chunk-dependent offset so un-crossfaded concat would jump
        t = torch.arange(n, dtype=torch.float32)
        wav = 0.2 * torch.sin(2 * 3.14159265 * 220.0 * t / 32000.0) + (0.05 if self.calls % 2 == 0 else -0.05)
        return wav.view(1, 1, n).expand(1, 2, n).clone()


class TestV62Principled(unittest.TestCase):
    def test_root_interior_framing_catches_shot2_camera_move(self):
        g = torch.Generator().manual_seed(7)
        root = torch.randn(1, 24, 37, 16, 16, generator=g)
        # Static shot: tail equals interior
        static_root = root[:, :, :1].repeat(1, 1, 37, 1, 1)
        hist_static = static_root[:, :, -12:].clone()
        sc_s = history_scores(static_root, hist_static)
        self.assertAlmostEqual(sc_s[2], 1.0, places=4)
        self.assertGreater(root_interior_framing_score(static_root, hist_static), 0.99)

        # Moving Shot 1: interior [5:12] differs strongly from tail [-12:]
        moving_root = root.clone()
        hist_moving = moving_root[:, :, -12:].clone()
        sc_m = history_scores(moving_root, hist_moving)
        self.assertAlmostEqual(sc_m[2], 1.0, places=4)  # tautology on Shot 2!
        isim = root_interior_framing_score(moving_root, hist_moving)
        self.assertIsNotNone(isim)
        self.assertLess(isim, 0.35)

    def test_decode_audio_chunked_2ms_halo_crossfade_smooths_boundary(self):
        vae = _StepOffsetAudioVAE()
        lat = torch.zeros(1, 32, 2, 120)
        out = decode_audio_chunked(vae, lat, core_ticks=50, halo_ticks=10, global_normalize=False)
        wav = out["waveform"]
        # Total length strictly preserved: 120 ticks * 800 = 96000 samples
        self.assertEqual(int(wav.shape[-1]), 96000)
        # Boundary at tick 50 -> sample 40000: jump without crossfade would be ~0.10
        jump = float((wav[0, 0, 40000] - wav[0, 0, 39999]).abs().item())
        self.assertLess(jump, 0.02)

    def test_one_take_drift_guard_blocks_false_positive_corridor_match(self):
        from unittest import mock
        import nodes
        from engine.h3_grid import KVCacheConfig
        from pipeline.anchor_sink import ONE_TAKE_MODE
        from pipeline.closed_loop_21d_anchor import CLOSED_LOOP_21D_WRAPPER_KEY

        class _MockMP:
            def __init__(self):
                self.wrappers = {}
                self.model_options = {"transformer_options": {}}
            def clone(self):
                c = _MockMP()
                c.wrappers = {k: dict(v) for k, v in self.wrappers.items()}
                c.model_options = {"transformer_options": dict(self.model_options.get("transformer_options") or {})}
                return c
            def add_wrapper_with_key(self, wp, key, fn):
                self.wrappers.setdefault(wp, {})[key] = fn
            def remove_wrappers_with_key(self, wp, key):
                if wp in self.wrappers:
                    self.wrappers[wp].pop(key, None)

        g = torch.Generator().manual_seed(11)
        root = torch.randn(1, 24, 37, 8, 8, generator=g)
        src = nodes.pack_av_latent(root, torch.zeros(1, 32, 2, 263))
        tgt = nodes.pack_av_latent(torch.zeros_like(root), torch.zeros(1, 32, 2, 263))
        cond = [[torch.zeros(1), {}]]
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        with mock.patch.object(nodes, "_require_native_masked_av_support"), mock.patch.object(
            nodes, "_talking_head_root", return_value=root
        ), mock.patch.object(nodes, "_talking_head_root_audio", return_value=None), mock.patch.object(
            nodes, "RefreshV2"
        ) as mock_rv2:
            mock_rv2.return_value.patch.side_effect = lambda m, *a, **kw: (m,)
            # Bamboo corridor false positive: framing=0.668 >= 0.65 BUT drift=0.813 > 0.35 -> MUST skip CL21D!
            with mock.patch.object(nodes, "history_scores", return_value=(0.813, 0.992, 0.668, 0.901)):
                m_bam, _, _, _ = applier.apply_cache(
                    _MockMP(), cond, KVCacheConfig(anchor_sink_mode=ONE_TAKE_MODE, rolling_frames=39), src, tgt
                )
                has_cl = any(CLOSED_LOOP_21D_WRAPPER_KEY in d for d in m_bam.wrappers.values())
                self.assertFalse(has_cl)
            # Same-scene minor head turn: framing=0.72, drift=0.20 <= 0.35 -> MUST keep CL21D!
            with mock.patch.object(nodes, "history_scores", return_value=(0.20, 0.90, 0.72, 0.90)):
                m_turn, _, _, _ = applier.apply_cache(
                    _MockMP(), cond, KVCacheConfig(anchor_sink_mode=ONE_TAKE_MODE, rolling_frames=39), src, tgt
                )
                has_cl = any(CLOSED_LOOP_21D_WRAPPER_KEY in d for d in m_turn.wrappers.values())
                self.assertTrue(has_cl)


if __name__ == "__main__":
    unittest.main()
