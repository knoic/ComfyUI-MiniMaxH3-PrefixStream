import unittest
import torch

from pipeline.root_ref2a import (
    ROOT_REF2A_TAG,
    append_root_audio_ref,
    has_external_audio_reference,
    select_root_audio_window,
)


class TestRootRef2A(unittest.TestCase):
    def _make_root_audio(self, total_ticks: int = 240) -> torch.Tensor:
        g = torch.Generator().manual_seed(42)
        a = torch.randn(1, 32, 2, total_ticks, generator=g) * 0.1
        # Inject active speech modulation in ticks [80:170]
        a[..., 80:170] = torch.randn(1, 32, 2, 90, generator=g) * 0.6
        return a

    def test_selects_active_speech_window(self):
        a = self._make_root_audio(240)
        res = select_root_audio_window(a, target_ticks=80)
        self.assertIsNotNone(res)
        s0, count = res
        self.assertEqual(count, 80)
        self.assertGreaterEqual(s0, 72)
        self.assertLessEqual(s0, 96)

    def test_append_schema_has_no_video_latent_key_and_is_idempotent(self):
        a = self._make_root_audio(200)
        cond = [[torch.zeros(1, 16, 32), {"minimax_refs": [{"kind": "image", "latent_h": 8, "latent_w": 8, "latent": torch.zeros(1, 24, 1, 8, 8)}]}]]
        out1, info1 = append_root_audio_ref(cond, a, ref_ticks=80)
        self.assertIsNotNone(info1)
        self.assertEqual(len(cond[0][1]["minimax_refs"]), 1)  # original unmutated
        refs1 = out1[0][1]["minimax_refs"]
        self.assertEqual(len(refs1), 2)
        aud_blk = refs1[-1]
        self.assertEqual(aud_blk["kind"], "audio")
        self.assertEqual(aud_blk["ref_audio_t"], 80)
        self.assertNotIn("latent", aud_blk)
        self.assertTrue(aud_blk[ROOT_REF2A_TAG])
        self.assertEqual(tuple(aud_blk["audio_latent"].shape), (1, 32, 2, 80))
        self.assertFalse(has_external_audio_reference(out1))

        # Idempotent re-append replaces old tagged block instead of duplicating
        out2, info2 = append_root_audio_ref(out1, a, ref_ticks=40)
        self.assertIsNotNone(info2)
        self.assertEqual(len(out2[0][1]["minimax_refs"]), 2)
        self.assertEqual(out2[0][1]["minimax_refs"][-1]["ref_audio_t"], 40)

    def test_skips_when_external_audio_ref_present(self):
        a = self._make_root_audio(200)
        cond = [[torch.zeros(1, 16, 32), {"minimax_refs": [{"kind": "audio", "ref_audio_t": 40, "audio_latent": torch.zeros(1, 32, 2, 40)}]}]]
        self.assertTrue(has_external_audio_reference(cond))
        out, info = append_root_audio_ref(cond, a, ref_ticks=80)
        self.assertIsNone(info)
        self.assertEqual(len(out[0][1]["minimax_refs"]), 1)


if __name__ == "__main__":
    unittest.main()
