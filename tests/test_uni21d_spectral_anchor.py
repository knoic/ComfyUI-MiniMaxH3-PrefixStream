import sys
import types
import unittest
from unittest import mock

import torch

from pipeline.anchor_sink import _H3_LATENT_RGB_FACTORS
from pipeline.uni21d_spectral_anchor import (
    UNI21D_WRAPPER_KEY,
    attach_uni21d_spectral_anchor_wrapper,
    compute_uni21d_baseline,
    compute_uni21d_step_correction,
)


class _DummyPatcher:
    def __init__(self):
        self.wrappers = {}
        self.removed = []

    def clone(self):
        return self

    def remove_wrappers_with_key(self, kind, key):
        self.removed.append((kind, key))
        self.wrappers.pop((kind, key), None)

    def add_wrapper_with_key(self, kind, key, fn):
        self.wrappers[(kind, key)] = fn


class _DummySampler:
    def __init__(self, name="sample_euler"):
        def fn():
            pass

        fn.__name__ = name
        self.sampler_function = fn


class TestUni21DSpectralAnchor(unittest.TestCase):
    def _make_root(self, seed=42, t=47, h=12, w=12):
        gen = torch.Generator().manual_seed(seed)
        return torch.randn(1, 24, t, h, w, generator=gen)

    def test_orthogonality_to_3d_rgb_and_drift_reduction(self):
        root = self._make_root(seed=10, t=47, h=12, w=12)
        baseline = compute_uni21d_baseline(root)
        self.assertIsNotNone(baseline)

        u_rgb, _ = torch.linalg.qr(_H3_LATENT_RGB_FACTORS.float())
        p3 = u_rgb @ u_rgb.T

        # Inject systematic 21D mean drift (+0.4 on ch 16, +0.35 on ch 22) and scale inflation on ch 14..23
        x0_body = root[:, :, 12:].clone()
        x0_body[:, 16] += 0.40
        x0_body[:, 22] += 0.35
        x0_body[:, 14:] *= 1.25

        # First observation initializes prev_state and returns None
        delta0, prev_state, stats0 = compute_uni21d_step_correction(x0_body, baseline, prefix_steps=12, prev_state=None)
        self.assertIsNone(delta0)
        self.assertFalse(stats0["applied"])

        # Second consistent observation applies correction strictly orthogonal to 3D RGB
        delta1, _, stats1 = compute_uni21d_step_correction(x0_body, baseline, prefix_steps=12, prev_state=prev_state)
        self.assertIsNotNone(delta1)
        self.assertTrue(stats1["applied"])
        self.assertEqual(stats1["phases"], 5)

        rgb_leak = torch.einsum("cd,bdthw->bcthw", p3, delta1).abs().max().item()
        self.assertLess(rgb_leak, 1e-5)

        # Verify correction reduces mean drift norm and keeps seam ramp in [0.25, 1.0]
        p21 = baseline["p21"]
        before_err = (torch.einsum("cd,bdthw->bcthw", p21, x0_body - root[:, :, 12:])).mean(dim=(0, 2, 3, 4)).norm()
        after_err = (torch.einsum("cd,bdthw->bcthw", p21, x0_body + delta1 - root[:, :, 12:])).mean(dim=(0, 2, 3, 4)).norm()
        self.assertLess(after_err.item(), before_err.item())

        # Step 0 has non-zero softer ramp (0.25x of interior mean shift scale)
        x_const = root[:, :, 12:].clone()
        x_const[:, 16] += 0.40
        _, prev_c, _ = compute_uni21d_step_correction(x_const, baseline, 12, None)
        d_c, _, _ = compute_uni21d_step_correction(x_const, baseline, 12, prev_c)
        self.assertIsNotNone(d_c)
        self.assertGreater(d_c[:, :, 0].abs().mean().item(), 0.0)
        self.assertLess(d_c[:, :, 0].abs().mean().item(), d_c[:, :, 10].abs().mean().item())

    def test_scene_cut_and_cosine_gate_skips(self):
        root = self._make_root(seed=20, t=47, h=12, w=12)
        baseline = compute_uni21d_baseline(root)

        x_a = root[:, :, 12:].clone()
        x_a[:, 16] += 0.30
        _, prev, _ = compute_uni21d_step_correction(x_a, baseline, 12, None)

        # Opposite drift direction fails cosine >= 0.65
        x_opp = root[:, :, 12:].clone()
        x_opp[:, 16] -= 0.30
        delta_opp, _, stats_opp = compute_uni21d_step_correction(x_opp, baseline, 12, prev)
        self.assertIsNone(delta_opp)
        self.assertFalse(stats_opp["applied"])

        # Huge coarse scene jump fails relative < 0.30
        x_jump = -5.0 * x_a
        x_jump[:, 16] += 0.30
        delta_jump, _, stats_jump = compute_uni21d_step_correction(x_jump, baseline, 12, prev)
        self.assertIsNone(delta_jump)
        self.assertFalse(stats_jump["applied"])

        # Large 21D mean drift vs root (scene change) bypasses even across consecutive consistent steps
        x_far = root[:, :, 12:].clone()
        x_far[:, 16] += 2.2
        _, prev_far, _ = compute_uni21d_step_correction(x_far, baseline, 12, None)
        delta_far, _, stats_far = compute_uni21d_step_correction(x_far, baseline, 12, prev_far)
        self.assertIsNone(delta_far)
        self.assertFalse(stats_far["applied"])

    def test_wrapper_prefix_restore_stale_clear_and_non_euler_bypass(self):
        root = self._make_root(seed=30, t=47, h=8, w=8)
        patcher = _DummyPatcher()

        # Disabled clears stale keys without re-attaching
        attach_uni21d_spectral_anchor_wrapper(patcher, root, prefix_steps=12, gain=0.0)
        self.assertEqual(len(patcher.wrappers), 0)
        self.assertTrue(any(k == UNI21D_WRAPPER_KEY for _, k in patcher.removed))

        # Attach active wrapper
        attach_uni21d_spectral_anchor_wrapper(patcher, root, prefix_steps=12, gain=0.75)
        diff_fn = next(fn for (kind, key), fn in patcher.wrappers.items() if "diff" in str(kind).lower() and key == UNI21D_WRAPPER_KEY)
        outer_fn = next(fn for (kind, key), fn in patcher.wrappers.items() if "outer" in str(kind).lower() and key == UNI21D_WRAPPER_KEY)

        fake_utils = types.SimpleNamespace(
            unpack_latents=lambda flat, shapes: [flat[:, :1], flat[:, 1:]],
            pack_latents=lambda parts: (torch.cat(parts, dim=1), [tuple(p.shape) for p in parts]),
        )
        fake_comfy = types.SimpleNamespace(utils=fake_utils)

        # Fake video [1, 24, 47, 8, 8] flattened into dummy pack interface
        vid = root.clone()
        prefix_orig = vid[:, :, :12].clone()
        dm = torch.ones(1, 1, 47, 8, 8)
        dm[:, :, :12] = 0.0
        sigmas = torch.tensor([1.0, 0.9837, 0.9601, 0.9231, 0.8575, 0.7064, 0.2069, 0.0])

        calls = {"modified": 0}

        def run_with_solver(solver_name):
            calls["modified"] = 0
            def diff_exec(x, timestep, context, transformer_options, **kw):
                v = torch.zeros_like(x[0])
                v[:, 16, 12:] = -0.35 / max(float(timestep.flatten()[0]) / 1000.0, 1e-4)
                return [v, torch.zeros_like(x[1])]

            def outer_exec(noise, latent_image, sampler, sig_in, *args, **kwargs):
                cur = latent_image.clone()
                for s in sig_in[:-1]:
                    out = diff_fn(diff_exec, [cur, torch.zeros(1, 32, 2, 10)], s.view(1) * 1000.0, None, {}, denoise_mask=dm)
                    expected = 0.35 / max(float(s), 1e-4)
                    if abs(out[0][:, 16, 12:].abs().mean().item() - expected) > 1e-4:
                        calls["modified"] += 1
                # Corrupt prefix intentionally to verify bit-exact restore
                res = cur.clone()
                res[:, :, :12] += 0.25
                return res

            fake_utils.unpack_latents = lambda flat, shapes: [flat]
            fake_utils.pack_latents = lambda parts: (parts[0], [tuple(parts[0].shape)])
            return outer_fn(
                outer_exec,
                torch.zeros_like(vid),
                vid.clone(),
                _DummySampler(solver_name),
                sigmas,
                latent_shapes=[tuple(vid.shape)],
            )

        with mock.patch.dict(sys.modules, {"comfy.utils": fake_utils, "comfy": fake_comfy}):
            out_euler = run_with_solver("sample_euler")
            self.assertTrue(torch.equal(out_euler[:, :, :12], prefix_orig))
            self.assertGreater(calls["modified"], 0)

            out_other = run_with_solver("sample_dpmpp_2m")
            self.assertEqual(calls["modified"], 0)
            self.assertEqual(out_other.shape, vid.shape)


if __name__ == "__main__":
    unittest.main()
