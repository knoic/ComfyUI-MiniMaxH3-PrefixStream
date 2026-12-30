"""Comprehensive unit and integration tests for MiniMax H3 Two-Pass (二采) support."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

REPO = Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO.parents[1]
for p in (str(REPO), str(COMFY_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

if "--cpu" not in sys.argv:
    sys.argv.append("--cpu")

import comfy.utils
import comfy.sampler_helpers
from comfy.samplers import KSamplerX0Inpaint
from comfy.k_diffusion.sampling import sample_euler
from comfy.model_base import MiniMaxH3
from comfy.model_sampling import CONST
from comfy.ldm.minimax.model import MiniMaxH3Model, time_shift_sigma
from comfy.patcher_extension import WrappersMP

from engine.clip_bin_manager import (
    PASS2_LATENT_FILENAME,
    load_clip_asset,
    save_clip_asset,
)
from engine.continuation_state import PASS1_VIDEO_KEY, decode_state, encode_state
from safetensors.torch import load_file as st_load
from pipeline.anchor_sink import (
    ONE_TAKE_MODE,
    TALKING_HEAD_MODE,
    ANCHOR_SINK_MODES,
    extract_root_spectral_baseline,
    extract_sink_anchors,
    make_bridge_outer_sample_wrapper,
    make_keystone_outer_sample_wrapper,
    make_root_calibrated_outer_sample_wrapper,
)
from pipeline.audio_latent_anchor import attach_audio_latent_anchor_wrapper
from pipeline.closed_loop_21d_anchor import (
    INLOOP_CL21D_WRAPPER_KEY,
    attach_closed_loop_21d_anchor_wrapper,
    attach_inloop_cl21d_wrapper,
)
from pipeline.one_take_guard import attach_onetake_invariant_guard_wrapper
from pipeline.ref2v_latent_inject import ROOT_REF2V_TAG
from pipeline.refresh_auto import make_auto
from pipeline.root_photo_anchor import attach_root_photo_anchor_wrapper
from pipeline.two_pass import (
    PASS2_AUDIO_MODES,
    SINK_ANCHOR_TAG,
    TWO_PASS_CTX_KEY,
    adapt_conditioning_for_pass2,
    attach_pass_tracker_wrapper,
    extract_sigmas_from_outer_args,
    get_model_two_pass_ctx,
    is_final_sigma_grid,
    is_partial_refine_grid,
    resize_video_latent,
    resolve_pass2_latent_hw,
)
from pipeline.uni21d_spectral_anchor import attach_uni21d_spectral_anchor_wrapper

PLUGIN_SPEC = importlib.util.spec_from_file_location("prefixstream_two_pass_nodes", REPO / "nodes.py")
nodes = importlib.util.module_from_spec(PLUGIN_SPEC)
PLUGIN_SPEC.loader.exec_module(nodes)


class _FakeModelPatcher:
    def __init__(self, tag="base", wrappers=None, model_options=None, object_patches=None):
        self.tag = tag
        self.wrappers = {k: dict(v) for k, v in (wrappers or {}).items()}
        self.model_options = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in (model_options or {}).items()
        }
        self.object_patches = dict(object_patches or {})

    def clone(self):
        return _FakeModelPatcher(
            tag=self.tag,
            wrappers=self.wrappers,
            model_options=self.model_options,
            object_patches=self.object_patches,
        )

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {})[key] = wrapper

    def remove_wrappers_with_key(self, wrapper_type, key):
        if wrapper_type in self.wrappers:
            self.wrappers[wrapper_type].pop(key, None)


class _FakeUpscaleModel:
    def __init__(self):
        self.calls = []
        self.load_device = torch.device("cpu")

    def model_dtype(self):
        return torch.float32

    class _Inner:
        def __init__(self, parent):
            self.parent = parent

        def memory_required(self, shape, size):
            return 0

        def __call__(self, x, size):
            self.parent.calls.append((tuple(x.shape), tuple(size)))
            t, th, tw = size
            # Deterministic trilinear upscale + distinguishable residual marker
            return torch.nn.functional.interpolate(
                x.float(), size=(t, th, tw), mode="trilinear", align_corners=False
            ) + 0.123

    @property
    def model(self):
        return self._Inner(self)


def _find_mode(substr):
    for m in ANCHOR_SINK_MODES:
        if substr.lower() in m.lower():
            return m
    raise AssertionError(f"Mode matching {substr!r} not found in {ANCHOR_SINK_MODES}")


def _make_av_video_audio(t=22, h=16, w=24, audio_t=122, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(1, 24, t, h, w, generator=g)
    a = torch.randn(1, 32, 2, audio_t, generator=g)
    return v, a


class TestTwoPass(unittest.TestCase):
    def test_sigma_predicates_and_resolution_resolver(self):
        self.assertTrue(is_final_sigma_grid(None))
        self.assertTrue(is_final_sigma_grid(torch.tensor([1.0, 0.5, 0.0])))
        self.assertTrue(is_final_sigma_grid(torch.tensor([0.65, 0.30, 1e-5])))
        self.assertFalse(is_final_sigma_grid(torch.tensor([1.0, 0.85, 0.65])))
        self.assertFalse(is_final_sigma_grid([1.0, 0.72]))

        self.assertFalse(is_partial_refine_grid(torch.tensor([1.0, 0.5, 0.0])))
        self.assertTrue(is_partial_refine_grid(torch.tensor([0.65, 0.35, 0.0])))
        self.assertFalse(is_partial_refine_grid(None))

        # extract sigmas from positional args[3] or kwargs["sigmas"]
        s = torch.tensor([1.0, 0.65])
        self.assertIs(extract_sigmas_from_outer_args(("n", "l", "smp", s), {}), s)
        self.assertIs(extract_sigmas_from_outer_args(("n", "l"), {"sigmas": s}), s)

        # Explicit W/H snapped to 32px -> latent /16
        self.assertEqual(resolve_pass2_latent_hw(12, 20, width=850, height=490), (30, 54))
        # Width only preserves aspect ratio
        h_lat, w_lat = resolve_pass2_latent_hw(20, 36, width=864, height=0)
        self.assertEqual((h_lat, w_lat), (30, 54))
        # Same-res factor=1.0 ignores parent_hw
        self.assertEqual(resolve_pass2_latent_hw(20, 36, upscale_factor=1.0, parent_hw=(30, 54)), (20, 36))
        # Shot 1 1.5x upscale: (20, 36) = 320x576 -> 480x864 = (30, 54)
        self.assertEqual(resolve_pass2_latent_hw(20, 36, upscale_factor=1.5), (30, 54))
        # Shot 2 auto-matches parent_hw even if upscale_factor differs
        self.assertEqual(resolve_pass2_latent_hw(20, 36, upscale_factor=2.0, parent_hw=(30, 54)), (30, 54))

    def test_outer_sample_wrappers_skip_intermediate_split_sigmas(self):
        v_root, a_root = _make_av_video_audio(t=22, h=12, w=12, audio_t=122, seed=1)
        v_noisy = v_root + 0.8 * torch.randn_like(v_root)
        # Shift 21D channels within same-scene envelope so active outer anchors mutate cleanly
        v_noisy[:, 5:, 7:] += 0.15
        a_noisy = a_root + 1.2 * torch.randn_like(a_root)
        packed, shapes = comfy.utils.pack_latents([v_noisy, a_noisy])
        sampler_euler = SimpleNamespace(sampler_function=sample_euler)
        mid_sigmas = torch.tensor([1.0, 0.85, 0.65])
        end_sigmas = torch.tensor([0.65, 0.35, 0.0])

        def exec_return(*args, **kwargs):
            return packed.clone()

        # 1. ClosedLoop21D
        m_cl = attach_closed_loop_21d_anchor_wrapper(_FakeModelPatcher(), v_root, prefix_steps=7, enabled=True)
        w_cl = next(iter(m_cl.wrappers[WrappersMP.OUTER_SAMPLE].values()))
        out_mid = w_cl(exec_return, None, packed, sampler_euler, mid_sigmas, latent_shapes=shapes)
        out_end = w_cl(exec_return, None, packed, sampler_euler, end_sigmas, latent_shapes=shapes)
        self.assertTrue(torch.equal(out_mid, packed))
        self.assertFalse(torch.equal(out_end, packed))

        # 2. RootPhoto
        m_rp = attach_root_photo_anchor_wrapper(_FakeModelPatcher(), v_root, prefix_steps=7, strength=1.0)
        w_rp = next(iter(m_rp.wrappers[WrappersMP.OUTER_SAMPLE].values()))
        out_mid = w_rp(exec_return, None, packed, sampler_euler, mid_sigmas, latent_shapes=shapes)
        self.assertTrue(torch.equal(out_mid, packed))

        # 3. OneTakeGuard
        m_ot = attach_onetake_invariant_guard_wrapper(_FakeModelPatcher(), v_root, prefix_steps=7, enabled=True)
        w_ot = next(iter(m_ot.wrappers[WrappersMP.OUTER_SAMPLE].values()))
        out_mid = w_ot(exec_return, None, packed, sampler_euler, mid_sigmas, latent_shapes=shapes)
        self.assertTrue(torch.equal(out_mid, packed))

        # 4. AudioLatentAnchor
        m_al = attach_audio_latent_anchor_wrapper(_FakeModelPatcher(), a_root, prefix_audio_ticks=37, enabled=True)
        w_al = next(iter(m_al.wrappers[WrappersMP.OUTER_SAMPLE].values()))
        out_mid = w_al(exec_return, None, packed, sampler_euler, mid_sigmas, latent_shapes=shapes)
        out_end = w_al(exec_return, None, packed, sampler_euler, end_sigmas, latent_shapes=shapes)
        self.assertTrue(torch.equal(out_mid, packed))
        self.assertFalse(torch.equal(out_end, packed))

        # 5. AnchorSink RootCalib / Keystone / BridgeCalib
        spec = extract_root_spectral_baseline(v_root)
        w_rc = make_root_calibrated_outer_sample_wrapper(spec, prefix_steps=7, spectral_clamp_strength=1.0)
        self.assertTrue(torch.equal(w_rc(exec_return, None, packed, sampler_euler, mid_sigmas, latent_shapes=shapes), packed))

        w_ks = make_keystone_outer_sample_wrapper(v_root[:, :, :1], v_root[:, :, :5], prefix_steps=7)
        self.assertTrue(torch.equal(w_ks(exec_return, None, packed, sampler_euler, mid_sigmas, latent_shapes=shapes), packed))
        out_ks_end = w_ks(exec_return, None, packed, sampler_euler, end_sigmas, latent_shapes=shapes)
        self.assertFalse(torch.equal(out_ks_end, packed))

        w_br = make_bridge_outer_sample_wrapper(lead_steps=7, keep_steps=17, strength=1.0)
        self.assertTrue(torch.equal(w_br(exec_return, None, packed, sampler_euler, mid_sigmas, latent_shapes=shapes), packed))

        # 6. RefreshAuto must NOT overwrite prefix on intermediate pass, and MUST bypass on spatial mismatch
        _, refresh_outer = make_auto(v_root, v_root[:, :, :12], prefix=12, total=22, mode="Off", first=2, last=0, gap=0, full_middle=False)
        clean_orig = torch.zeros_like(v_noisy)
        clean_packed, _ = comfy.utils.pack_latents([clean_orig, a_noisy])
        out_r_mid = refresh_outer(exec_return, None, clean_packed, sampler_euler, mid_sigmas, latent_shapes=shapes)
        self.assertTrue(torch.equal(out_r_mid, packed))
        out_r_end = refresh_outer(exec_return, None, clean_packed, sampler_euler, end_sigmas, latent_shapes=shapes)
        self.assertTrue(torch.equal(comfy.utils.unpack_latents(out_r_end, shapes)[0][:, :, :12], clean_orig[:, :, :12]))

        # Spatial mismatch bypass in RefreshAuto
        v_hi = resize_video_latent(v_noisy, 18, 18)
        hi_packed, hi_shapes = comfy.utils.pack_latents([v_hi, a_noisy])
        out_r_hi = refresh_outer(lambda *a, **kw: hi_packed.clone(), None, hi_packed, sampler_euler, end_sigmas, latent_shapes=hi_shapes)
        self.assertTrue(torch.equal(out_r_hi, hi_packed))

        # 7. Uni21D must NOT restore prefix on intermediate pass, and MUST bypass on spatial mismatch
        m_u = attach_uni21d_spectral_anchor_wrapper(_FakeModelPatcher(), v_root, prefix_steps=7, gain=0.75)
        w_u = m_u.wrappers[WrappersMP.OUTER_SAMPLE]["minimax_h3_uni21d_spectral_anchor"]
        out_u_mid = w_u(exec_return, None, clean_packed, sampler_euler, mid_sigmas, latent_shapes=shapes)
        self.assertTrue(torch.equal(out_u_mid, packed))
        out_u_hi = w_u(lambda *a, **kw: hi_packed.clone(), None, hi_packed, sampler_euler, end_sigmas, latent_shapes=hi_shapes)
        self.assertTrue(torch.equal(out_u_hi, hi_packed))

    def test_inloop_cl21d_short_pass2_final_v7_step(self):
        v_root, _ = _make_av_video_audio(t=22, h=12, w=12, audio_t=122, seed=2)
        m = attach_inloop_cl21d_wrapper(_FakeModelPatcher(), v_root, prefix_steps=7, enabled=True)
        diff_w = m.wrappers[WrappersMP.DIFFUSION_MODEL][INLOOP_CL21D_WRAPPER_KEY]
        outer_w = m.wrappers[WrappersMP.OUTER_SAMPLE][INLOOP_CL21D_WRAPPER_KEY]
        sampler_euler = SimpleNamespace(sampler_function=sample_euler)

        # Short Pass-2 schedule [0.65, 0.40, 0.18, 0.0]: step index 2 (sigma=0.18) should hit V7-Final log
        short_p2 = torch.tensor([0.65, 0.40, 0.18, 0.0])
        v_cur = v_root.clone()
        v_cur[:, 3:12, 7:] += 0.15
        v_cur[:, :, 7::2] *= 1.15

        def fake_exec(x, timestep, context, transformer_options, **kw):
            return [torch.zeros_like(x[0]), torch.zeros_like(x[1])]

        def run_steps(sigmas):
            def body(*args, **kwargs):
                for s in sigmas[:-1]:
                    diff_w(fake_exec, [v_cur, torch.zeros(1, 32, 2, 122)], torch.tensor([s.item() * 1000.0]), None, {})
                return v_cur
            outer_w(body, None, v_cur, sampler_euler, sigmas)

        with self.assertLogs("minimax_prefix_stream", level="INFO") as cm_p2:
            run_steps(short_p2)
        self.assertTrue(any("[InLoop-V7-Final]" in line for line in cm_p2.output), cm_p2.output)

        # Intermediate SplitSigmas Pass 1 [1.0, 0.85, 0.70]: must NOT trigger V7-Final
        mid_p1 = torch.tensor([1.0, 0.85, 0.70])
        with self.assertLogs("minimax_prefix_stream", level="INFO") as cm_p1:
            run_steps(mid_p1)
        self.assertFalse(any("[InLoop-V7-Final]" in line for line in cm_p1.output), cm_p1.output)

    def test_two_pass_initial_shot_upscale_and_audio_modes(self):
        v1, a1 = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=3)
        kf_lat = torch.randn(1, 24, 1, 12, 20)
        cond = [[torch.zeros(1, 2, 4), {"minimax_keyframes": [{"resolved_frame_index": 0, "latent": kf_lat}]}]]
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        prep = nodes.MiniMaxSecondPassPrepareNode()

        cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(continuation_frames="22")
        m_p1, c_p1, _, lat_p1 = applier.apply_cache(
            _FakeModelPatcher("m1"), cond, cache_config=cfg, target_latent=nodes.pack_av_latent(v1, a1)
        )
        # Single-pass / Pass-1 LATENT stays completely clean; context lives on model.model_options
        self.assertNotIn(TWO_PASS_CTX_KEY, lat_p1)
        self.assertIsNotNone(get_model_two_pass_ctx(m_p1))
        # Simulate Pass 1 ending cleanly at sigma=0
        rt_w = m_p1.wrappers[WrappersMP.OUTER_SAMPLE]["minimax_h3_pass_tracker"]
        p1_out_samples = rt_w(lambda *a, **kw: v1, None, v1, None, torch.tensor([1.0, 0.5, 0.0]))
        lat_p1_done = dict(lat_p1, samples=nodes._pack_nested_streams(p1_out_samples, a1))

        up_model = _FakeUpscaleModel()
        m_p2, c_p2, lat_p2, ctx_p2 = prep.prepare(
            m_p1, c_p1, lat_p1_done, upscale_model=up_model, upscale_factor=1.5, audio_mode=PASS2_AUDIO_MODES[0]
        )
        self.assertIsNone(ctx_p2)
        self.assertEqual(len(up_model.calls), 2)  # video + user keyframe
        v2, a2 = nodes._unpack_latent(lat_p2)
        self.assertEqual(tuple(v2.shape[3:]), (18, 30))
        self.assertTrue(torch.equal(a2, a1))
        self.assertTrue(PASS1_VIDEO_KEY in lat_p2)
        self.assertEqual(tuple(lat_p2[PASS1_VIDEO_KEY].shape), tuple(v1.shape))
        self.assertNotIn(TWO_PASS_CTX_KEY, lat_p2)
        self.assertIsNone(get_model_two_pass_ctx(m_p2))
        # User keyframe resized to Pass 2 resolution
        self.assertEqual(tuple(c_p2[0][1]["minimax_keyframes"][0]["latent"].shape[-2:]), (18, 30))
        # Auto locks ALL audio because Pass 1 ended cleanly at sigma=0
        vm, am = nodes._unpack_latent({"samples": lat_p2["noise_mask"]})
        self.assertTrue((vm == 1.0).all())
        self.assertTrue((am == 0.0).all())
        self.assertNotIn("minimax_h3_pass_tracker", m_p2.wrappers.get(WrappersMP.OUTER_SAMPLE, {}))

        # Bilinear fallback without upscale_model + SplitSigmas (sigma_end=0.65) keeps audio unlocked
        m_p1_s, c_p1_s, _, lat_p1_s = applier.apply_cache(
            _FakeModelPatcher("m1"), cond, cache_config=cfg, target_latent=nodes.pack_av_latent(v1, a1)
        )
        rt_ws = m_p1_s.wrappers[WrappersMP.OUTER_SAMPLE]["minimax_h3_pass_tracker"]
        rt_ws(lambda *a, **kw: v1, None, v1, None, torch.tensor([1.0, 0.8, 0.65]))
        _, _, lat_p2_s, _ = prep.prepare(
            m_p1_s, c_p1_s, lat_p1_s, upscale_model=None, upscale_factor=1.5, audio_mode=PASS2_AUDIO_MODES[0]
        )
        # No masks needed when initial SplitSigmas Pass 2 denoises both video & audio freely
        self.assertNotIn("noise_mask", lat_p2_s)

        # Force-lock audio even on SplitSigmas
        _, _, lat_p2_lock, _ = prep.prepare(
            m_p1_s, c_p1_s, lat_p1_s, upscale_model=None, upscale_factor=1.5, audio_mode=PASS2_AUDIO_MODES[1]
        )
        _, am_lock = nodes._unpack_latent({"samples": lat_p2_lock["noise_mask"]})
        self.assertTrue((am_lock == 0.0).all())

    def test_two_pass_continuation_bit_exact_highres_prefix_and_clip_bin_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": tmp}):
            proj = "TwoPassTest"
            applier = nodes.MiniMaxPrefixCacheApplierNode()
            prep = nodes.MiniMaxSecondPassPrepareNode()
            picker = nodes.MiniMaxClipBinTreePickerNode()
            cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(
                continuation_frames="22",
                anchor_sink_mode=ONE_TAKE_MODE,
            )

            # Shot 1: Low-Res (12x20) -> High-Res (18x30)
            v1_lo, a1 = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=10)
            cond = [[torch.zeros(1, 2, 4), {}]]
            m1, c1, _, l1 = applier.apply_cache(
                _FakeModelPatcher("m1"), cond, cache_config=cfg, target_latent=nodes.pack_av_latent(v1_lo, a1)
            )
            m1.wrappers[WrappersMP.OUTER_SAMPLE]["minimax_h3_pass_tracker"](
                lambda *a, **kw: v1_lo, None, v1_lo, None, torch.tensor([1.0, 0.5, 0.0])
            )
            _, _, l1_p2, _ = prep.prepare(m1, c1, l1, upscale_factor=1.5)
            v1_hi, _ = nodes._unpack_latent(l1_p2)
            self.assertEqual(tuple(v1_hi.shape[3:]), (18, 30))

            meta1, clip_dir1, _ = save_clip_asset(
                v1_hi, a1, images=None, project_name=proj, shot_tag="Shot1",
                save_video=False, continuation_state=l1_p2,
            )
            # Disk isolation: latent.safetensors strictly stores Pass 1 Low-Res; pass2_latent.safetensors stores Pass 2 High-Res
            p1_file = os.path.join(clip_dir1, "latent.safetensors")
            p2_file = os.path.join(clip_dir1, PASS2_LATENT_FILENAME)
            self.assertTrue(os.path.isfile(p1_file))
            self.assertTrue(os.path.isfile(p2_file))
            raw_p1_tensors = st_load(p1_file, device="cpu")
            raw_p2_tensors = st_load(p2_file, device="cpu")
            self.assertNotIn(PASS1_VIDEO_KEY, raw_p1_tensors)
            self.assertTrue(torch.equal(raw_p1_tensors["video"], v1_lo))
            self.assertTrue(torch.equal(raw_p2_tensors["video"], v1_hi))

            # load_clip_asset prefers Pass 2 High-Res and exposes Pass 1 Low-Res via meta[PASS1_VIDEO_KEY]
            loaded_v1, _, _, _, loaded_meta1 = load_clip_asset(proj, meta1.clip_id)
            self.assertTrue(torch.equal(loaded_v1, v1_hi))
            self.assertIn(PASS1_VIDEO_KEY, loaded_meta1)
            self.assertTrue(torch.equal(loaded_meta1[PASS1_VIDEO_KEY], v1_lo))

            # Shot 2: Pick Shot 1, Pass 1 at Low-Res (12x20)
            loaded_dict = picker.pick_clip(project_name=proj, mode="Auto (首段全新 / 后续自动接力)", clip_selection=meta1.clip_id)["result"][0]
            v2_tgt, a2_tgt = torch.zeros(1, 24, 22, 12, 20), torch.zeros(1, 32, 2, 122)
            m2_p1, c2_p1, _, l2_p1 = applier.apply_cache(
                _FakeModelPatcher("m1"), cond, cache_config=cfg,
                context_latent=loaded_dict, target_latent=nodes.pack_av_latent(v2_tgt, a2_tgt),
            )
            self.assertNotIn(TWO_PASS_CTX_KEY, l2_p1)
            self.assertIsNotNone(get_model_two_pass_ctx(m2_p1))
            # Pass 1 prefix MUST match native cached v1_lo tail bit-exact!
            v2_p1_out, _ = nodes._unpack_latent(l2_p1)
            self.assertTrue(torch.equal(v2_p1_out[:, :, :7], v1_lo[:, :, -7:]))

            # Third-party sampler compatibility: strip ALL extra keys from first_pass_latent
            m2_p1.wrappers[WrappersMP.OUTER_SAMPLE]["minimax_h3_pass_tracker"](
                lambda *a, **kw: v2_p1_out, None, v2_p1_out, None, torch.tensor([1.0, 0.5, 0.0])
            )
            stripped_l2_p1 = {"samples": l2_p1["samples"]}
            p2_custom_model = _FakeModelPatcher("m_pass2")
            m2_p2, c2_p2, l2_p2, _ = prep.prepare(
                m2_p1, c2_p1, stripped_l2_p1, pass2_model=p2_custom_model, upscale_factor=2.0
            )
            v2_hi, _ = nodes._unpack_latent(l2_p2)
            self.assertEqual(tuple(v2_hi.shape[3:]), (18, 30))
            # Bit-exact High-Res parent prefix!
            self.assertEqual(float((v2_hi[:, :, :7] - v1_hi[:, :, -7:]).abs().max().item()), 0.0)
            # Wrapper transferred to pass2_model and context cleared
            self.assertEqual(m2_p2.tag, "m_pass2")
            self.assertIsNone(get_model_two_pass_ctx(m2_p2))
            self.assertIn(WrappersMP.OUTER_SAMPLE, m2_p2.wrappers)
            # Root ref2v refreshed to High-Res (18x30)
            r2v_refs = [r for r in c2_p2[0][1].get("minimax_refs", []) if r.get(ROOT_REF2V_TAG)]
            self.assertTrue(all((r["latent_h"], r["latent_w"]) == (18, 30) for r in r2v_refs))

            # Snapshot High-Res pass2_latent before deleting sidecar so legacy fallback tests High-Res downscaling
            hi_res_p2_dict = dict(picker.pick_clip(project_name=proj, mode="Auto (首段全新 / 后续自动接力)", clip_selection=meta1.clip_id)["result"][8])

            # Deleting pass2_latent.safetensors degrades load_clip_asset cleanly back to Pass 1
            os.remove(p2_file)
            deg_v1, _, _, _, deg_meta1 = load_clip_asset(proj, meta1.clip_id)
            self.assertTrue(torch.equal(deg_v1, v1_lo))
            self.assertNotIn(PASS1_VIDEO_KEY, deg_meta1)

            # Single-pass clip does NOT create pass2_latent.safetensors
            meta_sp, sp_dir, _ = save_clip_asset(
                v2_hi, a2_tgt, images=None, project_name=proj, shot_tag="SinglePass",
                save_video=False, continuation_state={},
            )
            self.assertFalse(os.path.isfile(os.path.join(sp_dir, PASS2_LATENT_FILENAME)))

            # Legacy embedded minimax_pass1_video still decodes cleanly via decode_state
            legacy_decoded = decode_state({PASS1_VIDEO_KEY: v1_lo}, {})
            self.assertTrue(torch.equal(legacy_decoded[PASS1_VIDEO_KEY], v1_lo))
            enc_tensors, _ = encode_state({PASS1_VIDEO_KEY: v1_lo})
            self.assertNotIn(PASS1_VIDEO_KEY, enc_tensors)

            # Legacy fallback when minimax_pass1_video is absent
            legacy_dict = dict(hi_res_p2_dict)
            legacy_dict.pop("minimax_clip_source", None)
            legacy_dict.pop(PASS1_VIDEO_KEY, None)
            _, _, _, l2_leg = applier.apply_cache(
                _FakeModelPatcher("m1"), cond, cache_config=cfg,
                context_latent=legacy_dict, target_latent=nodes.pack_av_latent(v2_tgt, a2_tgt),
            )
            v2_leg_out, _ = nodes._unpack_latent(l2_leg)
            expected_down = resize_video_latent(v1_hi[:, :, -7:], 12, 20)
            torch.testing.assert_close(v2_leg_out[:, :, :7], expected_down, atol=1e-5, rtol=1e-5)

            # Save Shot 2 and verify sidecar + lineage metadata
            meta2, clip_dir2, _ = save_clip_asset(
                v2_hi, a2_tgt, images=None, project_name=proj, shot_tag="Shot2",
                parent_clip_id=meta1.clip_id, save_video=False, continuation_state=l2_p2,
            )
            self.assertEqual(meta2.video_shape, list(v2_hi.shape))
            self.assertTrue(os.path.isfile(os.path.join(clip_dir2, PASS2_LATENT_FILENAME)))

    def test_two_pass_branch_cut_trims_pass1_video(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": tmp}):
            proj = "BranchCutTwoPass"
            v_hi, a = _make_av_video_audio(t=32, h=18, w=30, audio_t=178, seed=20)
            v_lo = resize_video_latent(v_hi, 12, 20)
            meta, _, _ = save_clip_asset(
                v_hi, a, images=None, project_name=proj, shot_tag="Shot1",
                save_video=False, continuation_state={PASS1_VIDEO_KEY: v_lo},
            )
            picker = nodes.MiniMaxClipBinTreePickerNode()
            res = picker.pick_clip(
                project_name=proj, mode="Auto (首段全新 / 后续自动接力)",
                clip_selection=meta.clip_id, branch_cut_frames=56,
            )["result"]
            self.assertEqual(len(res), 9)
            loaded_p1, loaded_p2 = res[0], res[8]
            v_cut_p1, _ = nodes._unpack_latent(loaded_p1)
            v_cut_p2, _ = nodes._unpack_latent(loaded_p2)
            self.assertLess(v_cut_p1.shape[2], 32)
            self.assertEqual(int(v_cut_p1.shape[2]), int(v_cut_p2.shape[2]))
            self.assertEqual(tuple(v_cut_p1.shape[3:]), (12, 20))
            self.assertEqual(tuple(v_cut_p2.shape[3:]), (18, 30))
            self.assertNotIn(PASS1_VIDEO_KEY, loaded_p1)

    def test_two_pass_bridge_restores_both_highres_sides(self):
        v_left_hi, a_left = _make_av_video_audio(t=22, h=18, w=30, audio_t=122, seed=30)
        v_right_hi, a_right = _make_av_video_audio(t=22, h=18, w=30, audio_t=122, seed=31)
        ctx = nodes.pack_av_latent(v_left_hi, a_left)
        ctx["minimax_bridge_context"] = {
            "mode": "tail_connect",
            "project": "BridgeTwoPass",
            "left_clip_id": "left",
            "rejoin_clip_id": "right",
            "is_loop": True,
            "right_video": v_right_hi[:, :, :5].clone(),
            "right_audio": a_right[..., :28].clone(),
            "right_phase": 0,
            "bridge_rejoin_overlap_frames": 22,
        }
        cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(continuation_frames="22", loop_mode="Mask + Keyframe")
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        prep = nodes.MiniMaxSecondPassPrepareNode()
        v_tgt, a_tgt = torch.zeros(1, 24, 22, 12, 20), torch.zeros(1, 32, 2, 122)
        m1, c1, _, l1 = applier.apply_cache(
            _FakeModelPatcher("m1"), [[torch.zeros(1, 2, 4), {}]],
            cache_config=cfg, context_latent=ctx, target_latent=nodes.pack_av_latent(v_tgt, a_tgt),
        )
        m2, c2, l2, _ = prep.prepare(m1, c1, l1, upscale_factor=1.5)
        v2, _ = nodes._unpack_latent(l2)
        self.assertEqual(tuple(v2.shape[3:]), (18, 30))
        keep_steps = l2["minimax_bridge"]["keep_steps"]
        lead_steps = 7
        self.assertEqual(float((v2[:, :, :lead_steps] - v_left_hi[:, :, -lead_steps:]).abs().max().item()), 0.0)
        self.assertEqual(float((v2[:, :, keep_steps:] - v_right_hi[:, :, :5]).abs().max().item()), 0.0)
        for cond, latent in [(c1, l1), (c2, l2)]:
            video, _ = nodes._unpack_latent(latent)
            guide, = cond[0][1]["minimax_keyframes"]
            self.assertEqual(guide["resolved_frame_index"], latent["minimax_bridge"]["keep_frames"])
            self.assertTrue(torch.equal(guide["latent"], video[:, :, keep_steps:keep_steps + 1]))

    def test_loop_guide_respects_user_keyframe(self):
        from pipeline.continuation_orchestrator import add_loop_keyframe

        right = torch.randn(1, 24, 7, 4, 6)
        user = {"resolved_frame_index": 84, "latent": torch.zeros_like(right[:, :, :1])}
        cond = [[torch.ones(1, 4, 8), {"minimax_keyframes": [user]}]]
        result = add_loop_keyframe(cond, right, 25)
        self.assertEqual(result[0][1]["minimax_keyframes"], [user])
        self.assertIs(result[0][0], cond[0][0])
        self.assertIs(add_loop_keyframe(cond, right, 27), cond)

    def test_two_pass_mask_edit_passthrough(self):
        v_hi, a = _make_av_video_audio(t=22, h=18, w=30, audio_t=122, seed=40)
        mask = torch.zeros(73, 18 * 16, 30 * 16)
        mask[:, 64:160, 80:240] = 1.0
        cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(continuation_frames="22", mask_crop="Auto")
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        prep = nodes.MiniMaxSecondPassPrepareNode()
        m1, c1, _, l1 = applier.apply_cache(
            _FakeModelPatcher("m1"), [[torch.zeros(1, 2, 4), {}]],
            cache_config=cfg, target_latent=nodes.pack_av_latent(v_hi, a), mask=mask,
        )
        orig_shape = tuple(nodes._unpack_latent(l1)[0].shape)
        m2, c2, l2, _ = prep.prepare(m1, c1, l1, pass2_model=_FakeModelPatcher("m2"), upscale_factor=2.0)
        self.assertEqual(m2.tag, "m2")
        self.assertIn("minimax_edit", l2)
        self.assertEqual(tuple(nodes._unpack_latent(l2)[0].shape), orig_shape)
        restored = nodes._restore_edit(l2)
        self.assertEqual(tuple(nodes._unpack_latent(restored)[0].shape), tuple(v_hi.shape))

    def test_two_pass_deep_sink_and_keystone_cross_res(self):
        v1_hi, a1 = _make_av_video_audio(t=22, h=18, w=30, audio_t=122, seed=50)
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        prep = nodes.MiniMaxSecondPassPrepareNode()
        for mode_substr in ("Deep Sink", "Fixed Shot Keystone"):
            mode = _find_mode(mode_substr)
            cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(
                continuation_frames="22", anchor_sink_mode=mode,
            )
            ctx = nodes.pack_av_latent(v1_hi, a1)
            v_tgt, a_tgt = torch.zeros(1, 24, 22, 12, 20), torch.zeros(1, 32, 2, 122)
            m1, c1, _, l1 = applier.apply_cache(
                _FakeModelPatcher("m1"), [[torch.zeros(1, 2, 4), {}]],
                cache_config=cfg, context_latent=ctx, target_latent=nodes.pack_av_latent(v_tgt, a_tgt),
            )
            m2, c2, l2, _ = prep.prepare(m1, c1, l1, upscale_factor=1.5)
            v2, _ = nodes._unpack_latent(l2)
            self.assertEqual(tuple(v2.shape[3:]), (18, 30), mode)
            if "Deep Sink" in mode:
                self.assertEqual(float((v2[:, :, :7] - v1_hi[:, :, -7:]).abs().max().item()), 0.0, mode)
                sinks = [kf for kf in c2[0][1].get("minimax_keyframes", []) if kf.get(SINK_ANCHOR_TAG)]
                self.assertTrue(sinks and all(tuple(kf["latent"].shape[-2:]) == (18, 30) for kf in sinks), mode)

    def test_same_res_two_pass_native_euler_integration(self):
        torch.manual_seed(7)
        video = torch.randn(1, 24, 22, 4, 4)
        audio = torch.randn(1, 32, 2, 122)
        cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(
            continuation_frames="22", audio_continuation_mode="Masked Prefix",
        )
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        prep = nodes.MiniMaxSecondPassPrepareNode()
        _, cond, _, masked = applier.apply_cache(
            object(), [], cache_config=cfg,
            context_latent=nodes.pack_av_latent(video, audio),
            target_latent=nodes.pack_av_latent(torch.zeros_like(video), torch.zeros_like(audio)),
        )
        streams = nodes._unpack_latent(masked)
        clean, shapes = comfy.utils.pack_latents([streams[0], streams[1]])
        masks = [comfy.sampler_helpers.prepare_mask(m, s.shape, "cpu")
                 for m, s in zip(masked["noise_mask"].unbind(), streams)]
        mask, _ = comfy.utils.pack_latents(masks)

        h3 = SimpleNamespace(latent_shapes=shapes, diffusion_model=SimpleNamespace(patch_size=(1, 2, 2)),
                             audio_scale=lambda: 1.0,
                             model_sampling=SimpleNamespace(shift=12.0, audio_shift=3.0))
        h3._pool_masks_to_token_grid = lambda ms: MiniMaxH3._pool_masks_to_token_grid(h3, ms)
        h3._token_grid_masks = lambda m, ss: MiniMaxH3._token_grid_masks(h3, m, ss)
        h3.scale_latent_inpaint = lambda **kw: MiniMaxH3.scale_latent_inpaint(h3, **kw)

        class _DetDenoiser:
            inner_model = h3
            model_patcher = SimpleNamespace(get_model_object=lambda _: SimpleNamespace(noise_scale=1.0))

            def __call__(self, x, sigma, **kwargs):
                vm, am = h3._token_grid_masks(mask, shapes)
                dit = SimpleNamespace(
                    _forward=lambda inputs, *a, **kw: [torch.full_like(t, 0.1) for t in inputs],
                    sigma_shift_video=12.0, sigma_shift_audio=3.0,
                )
                vel = MiniMaxH3Model.forward(
                    dit, comfy.utils.unpack_latents(x, shapes), sigma * 1000, torch.zeros(1),
                    minimax_payload={"audio_scale": 1.0}, denoise_mask=vm, audio_denoise_mask=am,
                )
                return CONST.calculate_denoised(None, sigma, comfy.utils.pack_latents(vel)[0], x)

        full_sigmas = time_shift_sigma(torch.linspace(1, 0, 9), 1.0, 12.0)
        s1, s2 = full_sigmas[:5], full_sigmas[4:]
        # SplitSigmas two-pass
        k1 = KSamplerX0Inpaint(_DetDenoiser(), s1)
        k1.latent_image = clean
        k1.noise = torch.randn_like(clean)
        mid = sample_euler(k1, k1.noise.clone(), s1, extra_args={"denoise_mask": mask}, disable=True)
        k2 = KSamplerX0Inpaint(_DetDenoiser(), s2)
        k2.latent_image = clean
        k2.noise = torch.zeros_like(clean)
        res = sample_euler(k2, mid, s2, extra_args={"denoise_mask": mask}, disable=True)
        torch.testing.assert_close(res[mask == 0], clean[mask == 0], atol=1e-6, rtol=0)

        # Full+Refine with Pass-2 audio locked
        p1_parts = comfy.utils.unpack_latents(res, shapes)
        p1_dict = nodes.pack_av_latent(p1_parts[0], p1_parts[1], masked)
        p1_dict[TWO_PASS_CTX_KEY] = {
            "is_initial": False, "prefix_steps": 7, "prefix_frames": 22,
            "source_video_tail_hi": video[:, :, -7:], "runtime": {"ended_clean": True}, "cfg": cfg,
        }
        _, _, p2_dict, _ = prep.prepare(object(), cond, p1_dict, upscale_factor=1.0, audio_mode=PASS2_AUDIO_MODES[0])
        p2_streams = nodes._unpack_latent(p2_dict)
        p2_clean, p2_shapes = comfy.utils.pack_latents(p2_streams)
        p2_masks = [comfy.sampler_helpers.prepare_mask(m, s.shape, "cpu")
                    for m, s in zip(p2_dict["noise_mask"].unbind(), p2_streams)]
        p2_mask, _ = comfy.utils.pack_latents(p2_masks)
        mask = p2_mask
        kr = KSamplerX0Inpaint(_DetDenoiser(), s2)
        kr.latent_image = p2_clean
        kr.noise = torch.randn_like(p2_clean)
        res2 = sample_euler(kr, s2[0] * kr.noise + (1 - s2[0]) * p2_clean, s2, extra_args={"denoise_mask": p2_mask}, disable=True)
        res2_v, res2_a = comfy.utils.unpack_latents(res2, p2_shapes)
        torch.testing.assert_close(res2_v[:, :, :7], video[:, :, -7:], atol=1e-6, rtol=0)
        torch.testing.assert_close(res2_a, p1_parts[1], atol=1e-6, rtol=0)

    def test_splitsigmas_intermediate_pass_preserves_exact_prefix_with_const_scaling(self):
        from comfy.model_sampling import CONST

        torch.manual_seed(123)
        v_clean = torch.randn(1, 24, 12, 8, 8)
        a_clean = torch.randn(1, 32, 2, 40)
        vm = torch.ones(1, 1, 12, 8, 8)
        vm[:, :, :5] = 0.0
        am = torch.ones(1, 1, 2, 40)
        am[..., :16] = 0.0

        # Simulate packed AV tensors as passed through ComfyUI OUTER_SAMPLE
        v_flat = v_clean.flatten(1)
        a_flat = a_clean.flatten(1)
        clean_packed = torch.cat([v_flat, a_flat], dim=1)
        vm_flat = vm.expand_as(v_clean).flatten(1)
        am_flat = am.expand_as(a_clean).flatten(1)
        mask_packed = torch.cat([vm_flat, am_flat], dim=1)

        s1 = torch.tensor([1.0, 0.85, 0.65])
        s2 = torch.tensor([0.65, 0.30, 0.0])
        noise = torch.randn_like(clean_packed)
        const_ms = CONST()

        def _fake_outer_exec(noise_in, lat_img, sampler, sigmas, *a, **kw):
            # Emulate KSamplerX0Inpaint + CONST.inverse_noise_scaling(sigma_end) baking noise into frozen prefix
            dm = kw.get("denoise_mask")
            if dm is None and len(a) >= 1:
                dm = a[0]
            x = noise_in.clone()
            s_end = sigmas[-1]
            # Body gets denoised slightly while frozen prefix retains raw lat_img (before inverse_noise_scaling)
            if dm is not None:
                x = torch.where(dm <= 1e-6, lat_img, lat_img + 0.1 * (noise_in - lat_img))
            else:
                x = lat_img + 0.1 * (noise_in - lat_img)
            if float(s_end) > 0.0:
                return const_ms.inverse_noise_scaling(s_end, x)
            return x

        rt = {}
        mp = attach_pass_tracker_wrapper(_FakeModelPatcher("split"), rt)
        tracker = mp.wrappers[WrappersMP.OUTER_SAMPLE]["minimax_h3_pass_tracker"]

        mid = tracker(_fake_outer_exec, noise, clean_packed, None, s1, mask_packed)
        self.assertFalse(rt["ended_clean"])
        # Frozen prefix in `mid` MUST match clean_packed bit-exact despite CONST.inverse_noise_scaling!
        self.assertEqual(float((mid[mask_packed == 0] - clean_packed[mask_packed == 0]).abs().max().item()), 0.0)
        # Body should still carry the intermediate scaled value (not overwritten)
        self.assertGreater(float((mid[mask_packed == 1] - clean_packed[mask_packed == 1]).abs().max().item()), 0.1)

        # Stage 2 receives `mid` as latent_image with DisableNoise (zeros)
        final = tracker(_fake_outer_exec, torch.zeros_like(clean_packed), mid, None, s2, mask_packed)
        self.assertTrue(rt["ended_clean"])
        split_idx = v_flat.shape[1]
        v_out = final[:, :split_idx].view_as(v_clean)
        a_out = final[:, split_idx:].view_as(a_clean)
        self.assertEqual(float((v_out[:, :, :5] - v_clean[:, :, :5]).abs().max().item()), 0.0)
        self.assertEqual(float((a_out[..., :16] - a_clean[..., :16]).abs().max().item()), 0.0)

    def test_dual_ports_upgrade_revert_and_stage_routing(self):
        from engine.clip_bin_manager import delete_pass2_for_clip, rebuild_project_index
        from engine.clip_frames import route_storyboard_prompt

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": tmp}):
            proj = "DualPortProj"
            saver = nodes.MiniMaxClipBinSaverNode()
            picker = nodes.MiniMaxClipBinTreePickerNode()
            std_picker = nodes.MiniMaxClipBinPickerNode()
            applier = nodes.MiniMaxPrefixCacheApplierNode()
            prep = nodes.MiniMaxSecondPassPrepareNode()
            cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(continuation_frames="22")

            # Verify slot stability: TreePicker slot 7 = video_frames, slot 8 = pass2_latent; Picker slot 7 = pass2_latent
            self.assertEqual(picker.RETURN_NAMES[7], "video_frames")
            self.assertEqual(picker.RETURN_NAMES[8], "pass2_latent")
            self.assertEqual(std_picker.RETURN_NAMES[7], "pass2_latent")

            # 1. Saver with PASS1_VIDEO_KEY (legacy standalone path) + same-res Pass 2
            v1_lo, a1 = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=60)
            v1_hi, _ = _make_av_video_audio(t=22, h=18, w=30, audio_t=122, seed=61)
            v1_ref, _ = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=62)
            out1 = saver.save_clip(
                latent={"samples": v1_ref, PASS1_VIDEO_KEY: v1_lo},
                project_name=proj,
                shot_tag="SameResP2",
                save_video=False,
            )["result"]
            cid_same = out1[0]
            self.assertTrue(os.path.isfile(os.path.join(out1[2], PASS2_LATENT_FILENAME)))
            idx = rebuild_project_index(proj)
            rec = next(c for c in idx["clips"] if c["clip_id"] == cid_same)
            self.assertTrue(rec["has_pass2"])
            self.assertEqual(rec["pass1_resolution"], [320, 192])
            self.assertEqual(rec["pass2_resolution"], [320, 192])

            # Delete Pass 2 reverts cleanly
            reverted = delete_pass2_for_clip(proj, cid_same)
            self.assertFalse(reverted["has_pass2"])
            self.assertIsNone(reverted["pass2_resolution"])
            self.assertFalse(os.path.isfile(os.path.join(out1[2], PASS2_LATENT_FILENAME)))
            self.assertTrue(os.path.isfile(os.path.join(out1[2], "latent.safetensors")))

            # Picker falls back to Pass 1 on pass2_latent slot when sidecar is missing
            p_res = picker.pick_clip(project_name=proj, clip_selection=cid_same)["result"]
            self.assertTrue(torch.equal(nodes._unpack_latent(p_res[0])[0], v1_lo))
            self.assertTrue(torch.equal(nodes._unpack_latent(p_res[8])[0], v1_lo))

            # 2. In-place pass2_only upgrade on root draft via Single-Bus (first_pass_latent=None)
            upg_pick = picker.pick_clip(
                project_name=proj, clip_selection=cid_same, sampling_stage="pass2_only"
            )["result"]
            m_u, c_u, _, l_u = applier.apply_cache(
                _FakeModelPatcher("mu"), [[torch.zeros(1, 2, 4), {}]],
                cache_config=cfg, context_latent=upg_pick[0],
            )
            _, _, l_u_p2, ctx_u_p2 = prep.prepare(
                m_u, c_u, first_pass_latent=None, clip_context=upg_pick[6], upscale_factor=1.5
            )
            self.assertIsNone(ctx_u_p2["prev_latent"])
            self.assertEqual(ctx_u_p2["clip_id"], "[INITIAL_GENERATION]")
            self.assertEqual(tuple(nodes._unpack_latent(l_u_p2)[0].shape[3:]), (18, 30))
            v_u_hi = v1_hi
            upg_save = saver.save_clip(
                latent={"samples": v_u_hi},
                clip_context=ctx_u_p2,
                project_name=proj,
                save_video=False,
            )["result"]
            self.assertEqual(upg_save[0], cid_same)
            self.assertTrue(os.path.isfile(os.path.join(out1[2], PASS2_LATENT_FILENAME)))
            self.assertTrue(torch.equal(st_load(os.path.join(out1[2], "latent.safetensors"))["video"], v1_lo))
            self.assertTrue(torch.equal(st_load(os.path.join(out1[2], PASS2_LATENT_FILENAME))["video"], v_u_hi))

            # 3. In-place pass2_only upgrade on continuation shot restores parent High-Res prefix & prev_latent
            v2_lo, a2 = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=63)
            out2 = saver.save_clip(
                latent=nodes.pack_av_latent(v2_lo, a2),
                clip_context={"project_name": proj, "clip_id": cid_same},
                project_name=proj,
                shot_tag="ChildDraft",
                save_video=False,
            )["result"]
            cid_child = out2[0]
            # Write prefix_frames into child's meta.json to emulate continuation
            meta_p = os.path.join(out2[2], "meta.json")
            with open(meta_p, "r", encoding="utf-8") as fh:
                m_child = json.load(fh)
            m_child["minimax_prefix_frames"] = 22
            with open(meta_p, "w", encoding="utf-8") as fh:
                json.dump(m_child, fh)
            upg_child = picker.pick_clip(
                project_name=proj, clip_selection=cid_child, sampling_stage="pass2_only"
            )["result"]
            self.assertIsNotNone(upg_child[6]["prev_latent"])
            mc, cc, _, lc = applier.apply_cache(
                _FakeModelPatcher("mc"), [[torch.zeros(1, 2, 4), {}]],
                cache_config=cfg, context_latent=upg_child[0],
            )
            _, _, lc_p2, ctx_c_p2 = prep.prepare(
                mc, cc, first_pass_latent=None, clip_context=upg_child[6], upscale_factor=1.5
            )
            self.assertEqual(ctx_c_p2["clip_id"], cid_same)
            self.assertIsNotNone(ctx_c_p2["prev_latent"])
            self.assertEqual(tuple(nodes._unpack_latent(ctx_c_p2["prev_latent"])[0].shape[3:]), (18, 30))
            vc_p2, _ = nodes._unpack_latent(lc_p2)
            self.assertEqual(tuple(vc_p2.shape[3:]), (18, 30))
            self.assertEqual(float((vc_p2[:, :, :7] - v_u_hi[:, :, -7:]).abs().max().item()), 0.0)

            # 4. MASK_MODE returns delivered High-Res video on slot 0
            mask_res = picker.pick_clip(
                project_name=proj, mode=nodes.MASK_MODE, clip_selection=cid_same
            )["result"]
            self.assertEqual(tuple(nodes._unpack_latent(mask_res[0])[0].shape[3:]), (18, 30))

        # 5. route_storyboard_prompt pass1_only & pass2_only routing (Single-Bus)
        base_graph = {
            "1": {"class_type": "MiniMaxClipBinTreePicker", "inputs": {"mode": "Auto", "sampling_stage": "two_pass"}},
            "2": {"class_type": "MiniMaxPrefixCacheApplier", "inputs": {"context_latent": ["1", 0], "model": ["10", 0], "conditioning": ["11", 0]}},
            "3": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["2", 1]}},
            "4": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["3", 0], "latent_image": ["2", 3]}},
            "5": {"class_type": "LatentUpscaleModelLoader", "inputs": {}},
            "6": {"class_type": "MiniMaxSecondPassPrepare", "inputs": {"model": ["2", 0], "conditioning": ["2", 1], "first_pass_latent": ["4", 0], "clip_context": ["1", 6], "upscale_model": ["5", 0]}},
            "7": {"class_type": "BasicGuider", "inputs": {"model": ["6", 0], "conditioning": ["6", 1]}},
            "8": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["7", 0], "latent_image": ["6", 2]}},
            "9": {"class_type": "MiniMaxContextAVVAEDecode", "inputs": {"curr_latent": ["8", 0], "clip_context": ["6", 3]}},
            "10": {"class_type": "UNETLoader", "inputs": {}},
            "11": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {}},
            "12": {"class_type": "PrefixStreamClipBinSaver", "inputs": {"latent": ["8", 0], "images": ["9", 0], "clip_context": ["6", 3]}},
        }
        p2_noop = route_storyboard_prompt({"prompt": base_graph})["prompt"]
        self.assertIn("4", p2_noop)
        self.assertIn("8", p2_noop)

        g1 = {k: dict(v, inputs=dict(v["inputs"])) for k, v in base_graph.items()}
        g1["1"]["inputs"]["sampling_stage"] = "pass1_only"
        r1 = route_storyboard_prompt({"prompt": g1})["prompt"]
        self.assertNotIn("6", r1)
        self.assertNotIn("8", r1)
        self.assertNotIn("5", r1)
        self.assertEqual(r1["9"]["inputs"]["curr_latent"], ["4", 0])
        self.assertEqual(r1["9"]["inputs"]["clip_context"], ["1", 6])
        self.assertEqual(r1["12"]["inputs"]["latent"], ["4", 0])
        self.assertEqual(r1["12"]["inputs"]["clip_context"], ["1", 6])

        # bridge_selection (tail_connect / two-sided regenerate) must still honor pass1_only,
        # while keeping pass2_only guarded (upgrade applies to a single clip, not a new bridge).
        bridge_json = json.dumps({"mode": "tail_connect", "project": "P", "left_clip_id": "a", "rejoin_clip_id": "a"})
        gb1 = {k: dict(v, inputs=dict(v["inputs"])) for k, v in base_graph.items()}
        gb1["1"]["inputs"]["bridge_selection"] = bridge_json
        gb1["1"]["inputs"]["sampling_stage"] = "pass1_only"
        rb1 = route_storyboard_prompt({"prompt": gb1})["prompt"]
        self.assertNotIn("6", rb1)
        self.assertNotIn("8", rb1)
        self.assertNotIn("5", rb1)
        self.assertEqual(rb1["9"]["inputs"]["curr_latent"], ["4", 0])
        self.assertEqual(rb1["9"]["inputs"]["clip_context"], ["1", 6])
        self.assertEqual(rb1["12"]["inputs"]["latent"], ["4", 0])
        self.assertEqual(rb1["12"]["inputs"]["clip_context"], ["1", 6])

        gb2 = {k: dict(v, inputs=dict(v["inputs"])) for k, v in base_graph.items()}
        gb2["1"]["inputs"]["bridge_selection"] = bridge_json
        gb2["1"]["inputs"]["sampling_stage"] = "pass2_only"
        rb2 = route_storyboard_prompt({"prompt": gb2})["prompt"]
        self.assertIn("4", rb2)
        self.assertIn("6", rb2)
        self.assertIn("8", rb2)

        g2 = {k: dict(v, inputs=dict(v["inputs"])) for k, v in base_graph.items()}
        g2["1"]["inputs"]["sampling_stage"] = "pass2_only"
        r2 = route_storyboard_prompt({"prompt": g2})["prompt"]
        self.assertNotIn("4", r2)
        self.assertNotIn("3", r2)
        self.assertNotIn("first_pass_latent", r2["6"]["inputs"])
        self.assertEqual(r2["6"]["inputs"]["clip_context"], ["1", 6])
        self.assertEqual(r2["9"]["inputs"]["clip_context"], ["6", 3])
        self.assertEqual(r2["12"]["inputs"]["clip_context"], ["6", 3])
        self.assertEqual(r2["12"]["inputs"]["latent"], ["8", 0])

        # Legacy graph without clip_context on SecondPassPrepare still routes pass2_only via applier[3]
        legacy_graph = {k: dict(v, inputs=dict(v["inputs"])) for k, v in base_graph.items()}
        legacy_graph["6"]["inputs"].pop("clip_context")
        legacy_graph["9"]["inputs"]["clip_context"] = ["1", 6]
        legacy_graph["12"]["inputs"]["clip_context"] = ["1", 6]
        legacy_graph["1"]["inputs"]["sampling_stage"] = "pass2_only"
        rl = route_storyboard_prompt({"prompt": legacy_graph})["prompt"]
        self.assertNotIn("4", rl)
        self.assertEqual(rl["6"]["inputs"]["first_pass_latent"], ["2", 3])

    def test_example_twopass_workflow_five_zones_and_single_bus(self):
        wf_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "MiniMaxH3_PrefixStream_TwoPass.json")
        with open(wf_path, "r", encoding="utf-8") as fh:
            wf = json.load(fh)
        self.assertEqual(len(wf.get("groups", [])), 5)
        self.assertEqual(len(wf.get("nodes", [])), 43)
        nodes_by_id = {n["id"]: n for n in wf["nodes"]}
        self.assertNotIn(385, nodes_by_id)
        savers = [n for n in wf["nodes"] if n["type"] in ("PrefixStreamClipBinSaver", "MiniMaxClipBinSaver")]
        self.assertEqual([n["id"] for n in savers], [376])

        for n in wf["nodes"]:
            seen_widget = False
            for idx, inp in enumerate(n.get("inputs") or []):
                if "widget" in inp:
                    seen_widget = True
                else:
                    self.assertFalse(seen_widget, f"Node {n['id']} ({n['type']}) port '{inp['name']}' at slot {idx} follows a widget")

        # Verify zero pairwise bounding-box overlaps and real minimum sizes for TreePicker/ConfigStudio
        picker = nodes_by_id[368]
        config_node = nodes_by_id[366]
        self.assertGreaterEqual(picker["size"][0], 1120)
        self.assertGreaterEqual(picker["size"][1], 860)
        self.assertGreaterEqual(config_node["size"][0], 436)
        self.assertGreaterEqual(config_node["size"][1], 860)
        nlist = wf["nodes"]
        for i in range(len(nlist)):
            a = nlist[i]
            ax1, ay1 = a["pos"]
            ax2, ay2 = ax1 + a["size"][0], ay1 + a["size"][1]
            for j in range(i + 1, len(nlist)):
                b = nlist[j]
                bx1, by1 = b["pos"]
                bx2, by2 = bx1 + b["size"][0], by1 + b["size"][1]
                self.assertTrue(
                    ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1,
                    f"Overlap between node {a['id']} ({a['type']}) and {b['id']} ({b['type']})",
                )

        # Verify 9-output TreePicker without hardcoded English labels on slots 7 & 8, plus VAE inputs wired to #82/#84
        self.assertEqual([o["name"] for o in picker["outputs"]][7:], ["video_frames", "pass2_latent"])
        self.assertNotIn("label", picker["outputs"][7])
        self.assertNotIn("label", picker["outputs"][8])
        links_by_id = {l[0]: l for l in wf["links"]}
        self.assertEqual(picker["inputs"][0]["name"], "video_vae")
        self.assertEqual(picker["inputs"][1]["name"], "audio_vae")
        self.assertEqual(links_by_id[picker["inputs"][0]["link"]][1:3], [82, 0])
        self.assertEqual(links_by_id[picker["inputs"][1]["link"]][1:3], [84, 0])

        # Verify Single-Bus chain: 79 -> 381.first_pass_latent, 368[6] -> 381.clip_context,
        # 381[3] -> 379.clip_context & 376.clip_context, 384[0] -> 376.latent
        prep = nodes_by_id[381]
        saver = nodes_by_id[376]
        decode = nodes_by_id[379]
        prep_ports = [i for i in prep["inputs"] if "widget" not in i]
        self.assertEqual([i["name"] for i in prep_ports], [
            "model", "conditioning", "first_pass_latent", "clip_context", "upscale_model", "pass2_model"
        ])
        for p in prep_ports[:5]:
            self.assertIsNotNone(p["link"], f"Top 5 port '{p['name']}' on node 381 should be wired")
        self.assertEqual(links_by_id[prep_ports[2]["link"]][1:3], [79, 0])
        self.assertEqual(links_by_id[prep_ports[3]["link"]][1:3], [368, 6])
        self.assertEqual([o["name"] for o in prep["outputs"]], ["model", "conditioning", "latent", "clip_context"])

        saver_ports = [i for i in saver["inputs"] if "widget" not in i]
        self.assertEqual([i["name"] for i in saver_ports], [
            "latent", "clip_context", "images", "video_file_name", "prompt"
        ])
        self.assertEqual(links_by_id[saver_ports[0]["link"]][1:3], [384, 0])
        self.assertEqual(links_by_id[saver_ports[1]["link"]][1:3], [381, 3])
        dec_ctx = next(i for i in decode["inputs"] if i["name"] == "clip_context")
        self.assertEqual(links_by_id[dec_ctx["link"]][1:3], [381, 3])

    def test_single_bus_auto_checkpoint_dedup_and_prompt_backfill(self):
        from engine.clip_bin_manager import load_project_index

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": tmp}):
            nodes._PASS1_CHECKPOINT_CACHE.clear()
            proj = "SingleBusProj"
            saver = nodes.MiniMaxClipBinSaverNode()
            prep = nodes.MiniMaxSecondPassPrepareNode()

            # Shot 1: two_pass auto-checkpoints Pass 1 inside SecondPassPrepare & forwards enriched clip_context
            v1_lo, a1 = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=70)
            v1_hi, _ = _make_av_video_audio(t=22, h=18, w=30, audio_t=122, seed=71)
            lat1 = nodes.pack_av_latent(v1_lo, a1)
            ctx_in = {"project_name": proj, "clip_id": "[INITIAL_GENERATION]", "prev_latent": None}
            _, _, l1_p2, ctx_out1 = prep.prepare(
                _FakeModelPatcher("raw"), [[torch.zeros(1, 2, 4), {}]],
                first_pass_latent=lat1, clip_context=ctx_in, upscale_factor=1.5,
            )
            cid1 = ctx_out1["pass2_upgrade_clip_id"]
            self.assertTrue(cid1)
            cdir1 = os.path.join(tmp, proj, cid1)
            self.assertTrue(os.path.isfile(os.path.join(cdir1, "latent.safetensors")))
            self.assertFalse(os.path.isfile(os.path.join(cdir1, PASS2_LATENT_FILENAME)))
            self.assertEqual(tuple(nodes._unpack_latent(l1_p2)[0].shape[3:]), (18, 30))

            # Re-running SecondPassPrepare with the SAME cached tensor (e.g. different upscale_factor) reuses cid1
            _, _, _, ctx_out1_retry = prep.prepare(
                _FakeModelPatcher("raw"), [[torch.zeros(1, 2, 4), {}]],
                first_pass_latent=lat1, clip_context=ctx_in, upscale_factor=1.25,
            )
            self.assertEqual(ctx_out1_retry["pass2_upgrade_clip_id"], cid1)
            self.assertEqual(len(load_project_index(proj)["clips"]), 1)

            # Single Saver upgrades cid1 in place with Pass-2 HD and backfills prompt
            out_cid1 = saver.save_clip(
                latent={"samples": v1_hi},
                clip_context=ctx_out1,
                project_name=proj,
                prompt="hero shot prompt",
                save_video=False,
            )["result"][0]
            self.assertEqual(out_cid1, cid1)
            self.assertEqual(len(load_project_index(proj)["clips"]), 1)
            self.assertTrue(torch.equal(st_load(os.path.join(cdir1, "latent.safetensors"))["video"], v1_lo))
            self.assertTrue(torch.equal(st_load(os.path.join(cdir1, PASS2_LATENT_FILENAME))["video"], v1_hi))
            with open(os.path.join(cdir1, "meta.json"), "r", encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["prompt"], "hero shot prompt")

            # Shot 2 continuation via pass2_only (first_pass_latent=None) loads from disk and restores parent HD prefix
            v2_lo, a2 = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=72)
            lat2_p1 = nodes.pack_av_latent(v2_lo, a2)
            lat2_p1["minimax_prefix_frames"] = 22
            ctx_in2 = {"project_name": proj, "clip_id": cid1, "prev_latent": nodes.pack_av_latent(v1_hi, a1)}
            _, _, l2_p2, ctx_out2 = prep.prepare(
                _FakeModelPatcher("raw2"), [[torch.zeros(1, 2, 4), {}]],
                first_pass_latent=lat2_p1, clip_context=ctx_in2, upscale_factor=1.5,
            )
            cid2 = ctx_out2["pass2_upgrade_clip_id"]
            self.assertNotEqual(cid2, cid1)
            self.assertEqual(ctx_out2["clip_id"], cid1)
            v2_p2, _ = nodes._unpack_latent(l2_p2)
            self.assertEqual(tuple(v2_p2.shape[3:]), (18, 30))
            self.assertEqual(float((v2_p2[:, :, :7] - v1_hi[:, :, -7:]).abs().max().item()), 0.0)
            self.assertEqual(len(load_project_index(proj)["clips"]), 2)

    def test_pass1_preview_preserve_restore_on_demand_decode_and_api(self):
        from engine.clip_bin_manager import (
            save_pass2_for_existing_clip,
            delete_pass2_for_clip,
            render_pass1_preview_for_clip,
        )
        from engine.clip_bin_api import get_project_clips_api, _clip_asset_names

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": tmp}):
            proj = "Pass1PreviewProj"
            v1_lo, a1 = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=80)
            v1_hi, _ = _make_av_video_audio(t=22, h=18, w=30, audio_t=122, seed=81)
            imgs_p1 = torch.full((4, 16, 16, 3), 0.25, dtype=torch.float32)
            imgs_p2 = torch.full((4, 16, 16, 3), 0.75, dtype=torch.float32)

            meta1, cdir1, _ = save_clip_asset(
                v1_lo, a1, images=imgs_p1, project_name=proj, shot_tag="P1Prev", save_video=False,
                continuation_state={"minimax_identity_anchor": v1_lo[:, :, :1].clone()},
            )
            # Simulate an existing Pass-1 draft video + frames on disk
            p1_vid_path = os.path.join(cdir1, "video.mp4")
            with open(p1_vid_path, "wb") as fh:
                fh.write(b"PASS1_VIDEO_BYTES")
            meta_json = os.path.join(cdir1, "meta.json")
            with open(meta_json, "r", encoding="utf-8") as fh:
                md = json.load(fh)
            md["has_video"] = True
            md["video_file"] = "video.mp4"
            with open(meta_json, "w", encoding="utf-8") as fh:
                json.dump(md, fh)

            # Upgrading to Pass 2 preserves video_pass1.mp4 & pass1_first_frame.png / pass1_tail_frame.png
            save_pass2_for_existing_clip(
                project_name=proj, clip_id=meta1.clip_id, video_tensor=v1_hi,
                images=imgs_p2, save_video=False,
            )
            p1_bak = os.path.join(cdir1, "video_pass1.mp4")
            self.assertTrue(os.path.isfile(p1_bak))
            with open(p1_bak, "rb") as fh:
                self.assertEqual(fh.read(), b"PASS1_VIDEO_BYTES")
            self.assertTrue(os.path.isfile(os.path.join(cdir1, "pass1_first_frame.png")))
            self.assertTrue(os.path.isfile(os.path.join(cdir1, "pass1_tail_frame.png")))

            # API exposes Pass-1/Pass-2 byte sizes and preview URLs, and whitelists Pass-1 assets
            api_data = get_project_clips_api(proj)
            c_api = next(c for c in api_data["clips"] if c["clip_id"] == meta1.clip_id)
            self.assertTrue(c_api["has_pass1_latent"])
            self.assertGreater(c_api["pass1_latent_bytes"], 0)
            self.assertTrue(c_api["has_pass2_latent"])
            self.assertGreater(c_api["pass2_latent_bytes"], 0)
            self.assertTrue(c_api["has_pass1_video"])
            self.assertIn("video_pass1.mp4", c_api["pass1_video_url"])
            allowed = _clip_asset_names(c_api)
            self.assertIn("video_pass1.mp4", allowed)
            self.assertIn("pass1_first_frame.png", allowed)
            self.assertIn("pass1_tail_frame.png", allowed)

            # Deleting Pass 2 restores Pass-1 video.mp4 cleanly
            with open(p1_vid_path, "wb") as fh:
                fh.write(b"PASS2_VIDEO_BYTES")
            reverted = delete_pass2_for_clip(proj, meta1.clip_id)
            self.assertFalse(reverted["has_pass2"])
            self.assertEqual(reverted["video_file"], "video.mp4")
            with open(p1_vid_path, "rb") as fh:
                self.assertEqual(fh.read(), b"PASS1_VIDEO_BYTES")

            # On-demand Pass-1 preview decode (removes backup first, verifies decode + idempotency)
            os.remove(p1_bak)
            decode_calls = []

            def _fake_decode(video_vae, curr_latent, audio_vae=None, prev_latent=None):
                decode_calls.append(curr_latent)
                return torch.full((4, 16, 16, 3), 0.4, dtype=torch.float32), None, {"output_frames": 4}

            def _fake_encode(images, output_mp4_path, fps=24.0, audio_dict=None):
                with open(output_mp4_path, "wb") as fh:
                    fh.write(b"DECODED_P1_MP4")
                return True

            with mock.patch("pipeline.latent_stitcher.decode_single_clip_with_context", side_effect=_fake_decode), \
                 mock.patch("engine.clip_bin_manager.encode_images_to_mp4", side_effect=_fake_encode):
                res1 = render_pass1_preview_for_clip(proj, meta1.clip_id, video_vae=object())
                self.assertEqual(res1["pass1_video_file"], "video_pass1.mp4")
                json.dumps(res1)  # Must remain strictly JSON-serializable (no decoded Tensor state leaked)
                self.assertIn("minimax_identity_anchor", decode_calls[0])
                self.assertEqual(len(decode_calls), 1)
                # Second call is idempotent (reuses existing video_pass1.mp4 without re-decoding)
                res2 = render_pass1_preview_for_clip(proj, meta1.clip_id, video_vae=object())
                self.assertEqual(res2["pass1_video_file"], "video_pass1.mp4")
                self.assertEqual(len(decode_calls), 1)

    def test_mode2_truncated_x0_skips_pass1_ckpt_and_derives_clean_lowres_on_save(self):
        from engine.clip_bin_manager import load_project_index
        from pipeline.two_pass import set_model_two_pass_ctx

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": tmp}):
            nodes._PASS1_CHECKPOINT_CACHE.clear()
            proj = "Mode2Proj"
            prep = nodes.MiniMaxSecondPassPrepareNode()
            saver = nodes.MiniMaxClipBinSaverNode()

            v1_blur, a1_noisy = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=90)
            v2_clean_hi, a2_clean = _make_av_video_audio(t=22, h=18, w=30, audio_t=122, seed=91)
            m_mode2 = set_model_two_pass_ctx(_FakeModelPatcher("m2"), {
                "is_initial": True,
                "runtime": {"sigma_start": 1.0, "sigma_end": 0.9231, "steps": 4, "ended_clean": False},
            })
            ctx_in = {"project_name": proj, "clip_id": "[INITIAL_GENERATION]", "prev_latent": None}
            _, _, l2_prep, ctx_out = prep.prepare(
                m_mode2, [[torch.zeros(1, 2, 4), {}]],
                first_pass_latent=nodes.pack_av_latent(v1_blur, a1_noisy),
                clip_context=ctx_in,
                upscale_factor=1.5,
                audio_mode=PASS2_AUDIO_MODES[0],
            )
            # NO intermediate Pass-1 checkpoint created!
            self.assertEqual(len(load_project_index(proj)["clips"]), 0)
            self.assertNotIn("pass2_upgrade_clip_id", ctx_out)
            self.assertEqual(ctx_out["pass1_target_hw"], [12, 20])
            self.assertNotIn(PASS1_VIDEO_KEY, l2_prep)
            self.assertNotIn("noise_mask", l2_prep)  # Auto keeps audio unlocked for joint denoise

            # Even if third-party Pass-2 sampler strips latent dict keys, Single-Bus clip_context preserves pass1_target_hw
            cid, _, cdir = saver.save_clip(
                latent=nodes.pack_av_latent(v2_clean_hi, a2_clean),
                clip_context=ctx_out,
                project_name=proj,
                shot_tag="Mode2Shot",
                save_video=False,
            )["result"]
            self.assertEqual(len(load_project_index(proj)["clips"]), 1)
            p1_tensors = st_load(os.path.join(cdir, "latent.safetensors"))
            p2_tensors = st_load(os.path.join(cdir, PASS2_LATENT_FILENAME))
            self.assertEqual(tuple(p1_tensors["video"].shape[3:]), (12, 20))
            self.assertEqual(tuple(p2_tensors["video"].shape[3:]), (18, 30))
            self.assertTrue(torch.equal(p2_tensors["video"], v2_clean_hi))
            self.assertTrue(torch.equal(p1_tensors["audio"], a2_clean))
            # Derived low-res video comes from converged v2_clean_hi, NOT unconverged v1_blur!
            self.assertGreater(float((p1_tensors["video"] - v1_blur).abs().max().item()), 1e-3)

    def test_mode3_continuous_split_skips_pass1_ckpt_and_guards_stage_routing(self):
        from engine.clip_bin_manager import load_project_index
        from engine.clip_frames import route_storyboard_prompt
        from pipeline.two_pass import set_model_two_pass_ctx

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": tmp}):
            nodes._PASS1_CHECKPOINT_CACHE.clear()
            proj = "Mode3Proj"
            prep = nodes.MiniMaxSecondPassPrepareNode()
            saver = nodes.MiniMaxClipBinSaverNode()

            v_xt, a_xt = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=92)
            v_final, a_final = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=93)
            m_mode3 = set_model_two_pass_ctx(_FakeModelPatcher("m3"), {
                "is_initial": True,
                "runtime": {"sigma_start": 1.0, "sigma_end": 0.5, "steps": 4, "ended_clean": False},
            })
            ctx_in = {"project_name": proj, "clip_id": "[INITIAL_GENERATION]", "prev_latent": None}
            _, _, l2_prep, ctx_out = prep.prepare(
                m_mode3, [[torch.zeros(1, 2, 4), {}]],
                first_pass_latent=nodes.pack_av_latent(v_xt, a_xt),
                clip_context=ctx_in,
                upscale_factor=1.0,
                audio_mode=PASS2_AUDIO_MODES[0],
            )
            self.assertEqual(len(load_project_index(proj)["clips"]), 0)
            self.assertNotIn("pass2_upgrade_clip_id", ctx_out)
            self.assertNotIn("pass1_target_hw", ctx_out)
            self.assertNotIn(PASS1_VIDEO_KEY, l2_prep)
            self.assertNotIn("minimax_pass1_target_hw", l2_prep)
            self.assertTrue(torch.equal(nodes._unpack_latent(l2_prep)[0], v_xt))

            cid, _, cdir = saver.save_clip(
                latent=nodes.pack_av_latent(v_final, a_final),
                clip_context=ctx_out,
                project_name=proj,
                shot_tag="Mode3Shot",
                save_video=False,
            )["result"]
            self.assertEqual(len(load_project_index(proj)["clips"]), 1)
            self.assertTrue(os.path.isfile(os.path.join(cdir, "latent.safetensors")))
            self.assertFalse(os.path.isfile(os.path.join(cdir, PASS2_LATENT_FILENAME)))

        # DisableNoise guard prevents pass1_only / pass2_only from breaking continuous split
        split_graph = {
            "1": {"class_type": "MiniMaxClipBinTreePicker", "inputs": {"mode": "Auto", "sampling_stage": "pass1_only"}},
            "2": {"class_type": "MiniMaxPrefixCacheApplier", "inputs": {"context_latent": ["1", 0], "model": ["10", 0], "conditioning": ["11", 0]}},
            "3": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["2", 1]}},
            "4": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["3", 0], "latent_image": ["2", 3]}},
            "5": {"class_type": "DisableNoise", "inputs": {}},
            "6": {"class_type": "MiniMaxSecondPassPrepare", "inputs": {"model": ["2", 0], "conditioning": ["2", 1], "first_pass_latent": ["4", 0], "clip_context": ["1", 6]}},
            "7": {"class_type": "BasicGuider", "inputs": {"model": ["6", 0], "conditioning": ["6", 1]}},
            "8": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["5", 0], "guider": ["7", 0], "latent_image": ["6", 2]}},
            "9": {"class_type": "MiniMaxContextAVVAEDecode", "inputs": {"curr_latent": ["8", 0], "clip_context": ["6", 3]}},
            "10": {"class_type": "UNETLoader", "inputs": {}},
            "11": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {}},
            "12": {"class_type": "PrefixStreamClipBinSaver", "inputs": {"latent": ["8", 0], "images": ["9", 0], "clip_context": ["6", 3]}},
        }
        r_p1 = route_storyboard_prompt({"prompt": split_graph})["prompt"]
        self.assertIn("4", r_p1)
        self.assertIn("6", r_p1)
        self.assertIn("8", r_p1)

        g_p2 = {k: dict(v, inputs=dict(v["inputs"])) for k, v in split_graph.items()}
        g_p2["1"]["inputs"]["sampling_stage"] = "pass2_only"
        r_p2 = route_storyboard_prompt({"prompt": g_p2})["prompt"]
        self.assertIn("4", r_p2)
        self.assertIn("8", r_p2)
        self.assertEqual(r_p2["6"]["inputs"]["first_pass_latent"], ["4", 0])

    def test_example_mode2_and_mode3_workflows_integrity(self):
        examples_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples")
        for fname in (
            "MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json",
            "MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json",
        ):
            with open(os.path.join(examples_dir, fname), "r", encoding="utf-8") as fh:
                wf = json.load(fh)
            self.assertEqual(len(wf.get("groups", [])), 5, fname)
            nodes_by_id = {n["id"]: n for n in wf["nodes"]}
            links_by_id = {l[0]: l for l in wf["links"]}
            for lid, (_, src, sslot, dst, dslot, _) in links_by_id.items():
                self.assertIn(lid, nodes_by_id[src]["outputs"][sslot].get("links") or [], f"{fname}: src {lid}")
                self.assertEqual(nodes_by_id[dst]["inputs"][dslot].get("link"), lid, f"{fname}: dst {lid}")
            for n in wf["nodes"]:
                seen_widget = False
                for inp in n.get("inputs") or []:
                    if "widget" in inp:
                        seen_widget = True
                    else:
                        self.assertFalse(seen_widget, f"{fname}: node {n['id']} port '{inp['name']}' after widget")
            nlist = wf["nodes"]
            for i in range(len(nlist)):
                a = nlist[i]
                ax1, ay1 = a["pos"]
                ax2, ay2 = ax1 + a["size"][0], ay1 + a["size"][1]
                for j in range(i + 1, len(nlist)):
                    b = nlist[j]
                    bx1, by1 = b["pos"]
                    bx2, by2 = bx1 + b["size"][0], by1 + b["size"][1]
                    self.assertTrue(
                        ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1,
                        f"{fname}: overlap {a['id']} vs {b['id']}",
                    )

            picker = nodes_by_id[368]
            self.assertEqual(picker["inputs"][0]["name"], "video_vae")
            self.assertEqual(picker["inputs"][1]["name"], "audio_vae")
            self.assertEqual(links_by_id[picker["inputs"][0]["link"]][1:3], [82, 0])
            self.assertEqual(links_by_id[picker["inputs"][1]["link"]][1:3], [84, 0])

            prep = nodes_by_id[381]
            s2 = nodes_by_id[384]
            if "TruncatedX0" in fname:
                self.assertIn(386, nodes_by_id)  # SplitSigmas
                self.assertIn(387, nodes_by_id)  # BasicScheduler
                self.assertEqual(nodes_by_id[386]["type"], "SplitSigmas")
                self.assertEqual(nodes_by_id[387]["type"], "BasicScheduler")
                self.assertEqual(links_by_id[nodes_by_id[387]["inputs"][0]["link"]][1:3], [381, 0])
                self.assertEqual(links_by_id[prep["inputs"][2]["link"]][1:3], [79, 1])  # denoised_output!
                self.assertEqual(links_by_id[s2["inputs"][3]["link"]][1:3], [387, 0])
            else:
                self.assertIn(386, nodes_by_id)  # SplitSigmas
                self.assertIn(388, nodes_by_id)  # DisableNoise
                self.assertEqual(nodes_by_id[388]["type"], "DisableNoise")
                self.assertEqual(prep["widgets_values"][0], 1.0)
                self.assertEqual(links_by_id[prep["inputs"][2]["link"]][1:3], [79, 0])
                self.assertEqual(links_by_id[s2["inputs"][0]["link"]][1:3], [388, 0])
                self.assertEqual(links_by_id[s2["inputs"][3]["link"]][1:3], [386, 1])

    def test_asset_url_cache_bust_and_rebuild_excludes_video_pass1(self):
        import time
        from urllib.parse import parse_qs, urlparse
        from engine.clip_bin_api import get_project_clips_api
        from engine.clip_bin_manager import rebuild_project_index

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": tmp}):
            proj = "CacheBustProj"
            v1_lo, a1 = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=94)
            meta1, cdir1, _ = save_clip_asset(
                v1_lo, a1, images=None, project_name=proj, shot_tag="CBShot", save_video=False
            )
            # Only video_pass1.mp4 exists (no primary video.mp4): rebuild must NOT promote video_pass1.mp4
            p1_bak = os.path.join(cdir1, "video_pass1.mp4")
            with open(p1_bak, "wb") as fh:
                fh.write(b"P1_BACKUP")
            idx = rebuild_project_index(proj)
            rec = next(c for c in idx["clips"] if c["clip_id"] == meta1.clip_id)
            self.assertFalse(rec.get("has_video"))
            self.assertEqual(rec.get("pass1_video_file"), "video_pass1.mp4")

            api_before = next(c for c in get_project_clips_api(proj)["clips"] if c["clip_id"] == meta1.clip_id)
            self.assertFalse(api_before["has_video"])
            self.assertTrue(api_before["has_pass1_video"])
            v1_q = parse_qs(urlparse(api_before["pass1_video_url"]).query).get("v")
            self.assertTrue(v1_q and v1_q[0].isdigit())

            # Updating video.mp4 updates cache-busting `v=` token
            vid_path = os.path.join(cdir1, "video.mp4")
            with open(vid_path, "wb") as fh:
                fh.write(b"V1")
            api_v1 = next(c for c in get_project_clips_api(proj)["clips"] if c["clip_id"] == meta1.clip_id)
            tok1 = parse_qs(urlparse(api_v1["video_url"]).query)["v"][0]
            time.sleep(0.01)
            with open(vid_path, "wb") as fh:
                fh.write(b"V2_LONGER")
            os.utime(vid_path, ns=(time.time_ns() + 10_000_000, time.time_ns() + 10_000_000))
            api_v2 = next(c for c in get_project_clips_api(proj)["clips"] if c["clip_id"] == meta1.clip_id)
            tok2 = parse_qs(urlparse(api_v2["video_url"]).query)["v"][0]
            self.assertNotEqual(tok1, tok2)

    def test_pass1_preview_inference_mode_skips_audio_vae_and_oom_tiled_fallback(self):
        from engine.clip_bin_manager import render_pass1_preview_for_clip, _TiledVAEProxy

        class _FakeTiledVAE:
            first_stage_model = None

            def __init__(self):
                self.tiled_calls = 0

            def decode(self, samples):
                return torch.zeros((4, 16, 16, 3))

            def decode_tiled(self, samples, tile_x=512, tile_y=512, overlap=64):
                self.tiled_calls += 1
                return torch.full((4, 16, 16, 3), 0.5)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": tmp}):
            proj = "OomFallbackProj"
            v_parent, a_p = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=95)
            v_child, a_c = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=96)
            p_meta, _, _ = save_clip_asset(v_parent, a_p, images=None, project_name=proj, shot_tag="P", save_video=False)
            c_meta, c_dir, _ = save_clip_asset(
                v_child, a_c, images=None, project_name=proj, shot_tag="C",
                parent_clip_id=p_meta.clip_id, save_video=False,
            )
            # Mark an existing Pass-2 video.mp4 on disk so render_pass1_preview skips audio_vae
            with open(os.path.join(c_dir, "video.mp4"), "wb") as fh:
                fh.write(b"PASS2_WITH_AUDIO")
            meta_p = os.path.join(c_dir, "meta.json")
            with open(meta_p, "r", encoding="utf-8") as fh:
                md = json.load(fh)
            md["has_video"] = True
            md["video_file"] = "video.mp4"
            with open(meta_p, "w", encoding="utf-8") as fh:
                json.dump(md, fh)

            attempts = []

            def _oom_then_tiled(video_vae, curr_latent, audio_vae=None, prev_latent=None):
                self.assertFalse(torch.is_grad_enabled(), "Pass-1 preview must decode inside inference_mode")
                self.assertIsNone(audio_vae, "Should skip audio_vae when Pass-2 video exists for ffmpeg mux")
                attempts.append((prev_latent is not None, isinstance(video_vae, _TiledVAEProxy)))
                if len(attempts) <= 2:
                    raise RuntimeError("CUDA out of memory.")
                return video_vae.decode(None), None, {"output_frames": 4}

            def _fake_encode(images, output_mp4_path, fps=24.0, audio_dict=None):
                with open(output_mp4_path, "wb") as fh:
                    fh.write(b"P1_TILED_MP4")
                return True

            fake_vae = _FakeTiledVAE()
            with mock.patch("pipeline.latent_stitcher.decode_single_clip_with_context", side_effect=_oom_then_tiled), \
                 mock.patch("engine.clip_bin_manager.encode_images_to_mp4", side_effect=_fake_encode), \
                 mock.patch("engine.clip_bin_manager._mux_audio_into_mp4", return_value=True) as mux_mock, \
                 mock.patch("engine.clip_bin_manager._free_comfy_vram") as free_mock:
                res = render_pass1_preview_for_clip(proj, c_meta.clip_id, video_vae=fake_vae, audio_vae=object())
            self.assertEqual(res["pass1_video_file"], "video_pass1.mp4")
            self.assertEqual(attempts, [(True, False), (False, False), (False, True)])
            self.assertEqual(fake_vae.tiled_calls, 1)
            self.assertGreaterEqual(free_mock.call_count, 2)
            mux_mock.assert_called_once()

    def test_two_pass_mode_metadata_and_api_across_all_three_modes(self):
        from engine.clip_bin_api import get_project_clips_api
        from engine.clip_bin_manager import delete_pass2_for_clip
        from pipeline.two_pass import set_model_two_pass_ctx

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": tmp}):
            proj = "ModeMetaProj"
            v_lo, a = _make_av_video_audio(t=22, h=12, w=20, audio_t=122, seed=201)
            v_hi, _ = _make_av_video_audio(t=22, h=18, w=30, audio_t=122, seed=202)
            saver = nodes.MiniMaxClipBinSaverNode()
            prep = nodes.MiniMaxSecondPassPrepareNode()

            # Mode 1: full_refine -> recorded in clip_context, meta.json, API, and cleared on delete_pass2
            m1_clean = set_model_two_pass_ctx(_FakeModelPatcher("m1"), {"is_initial": True, "runtime": {"ended_clean": True, "sigma_end": 0.0}, "cfg": 1.0})
            _, _, lat_p1_m1, ctx_m1 = prep.prepare(
                model=m1_clean,
                conditioning=[],
                first_pass_latent=nodes.pack_av_latent(v_lo, a),
                clip_context={"project_name": proj, "clip_id": "[INITIAL_GENERATION]"},
                upscale_factor=1.5,
            )
            self.assertEqual(lat_p1_m1["minimax_two_pass_mode"], "full_refine")
            self.assertEqual(ctx_m1["two_pass_mode"], "full_refine")
            cid1, _, cdir1 = saver.save_clip(
                latent={**nodes.pack_av_latent(v_hi, a), PASS1_VIDEO_KEY: v_lo},
                project_name=proj,
                shot_tag="Mode1",
                clip_context={**ctx_m1, "pass2_upgrade_clip_id": None},
                save_video=False,
            )["result"]
            # Upgrade path via saved_cid in lat_p1_m1
            upg_cid = lat_p1_m1["minimax_pass2_upgrade_clip_id"]
            saver.save_clip(
                latent={**nodes.pack_av_latent(v_hi, a), "minimax_pass2_upgrade_clip_id": upg_cid, "minimax_pass2_upgrade_project": proj},
                project_name=proj,
                clip_context=ctx_m1,
                save_video=False,
            )
            api_m1 = {c["clip_id"]: c for c in get_project_clips_api(proj)["clips"]}
            self.assertEqual(api_m1[upg_cid]["two_pass_mode"], "full_refine")
            self.assertEqual(api_m1[cid1]["two_pass_mode"], "full_refine")
            reverted = delete_pass2_for_clip(proj, upg_cid)
            self.assertIsNone(reverted["two_pass_mode"])

            # Mode 2: truncated_x0 (ended_clean=False, is_upscaling=True)
            m2_trunc = set_model_two_pass_ctx(_FakeModelPatcher("m2"), {"is_initial": True, "runtime": {"ended_clean": False, "sigma_end": 0.9231}, "cfg": 1.0})
            _, _, lat_p2_m2, ctx_m2 = prep.prepare(
                model=m2_trunc,
                conditioning=[],
                first_pass_latent=nodes.pack_av_latent(v_lo, a),
                clip_context={"project_name": proj, "clip_id": "[INITIAL_GENERATION]"},
                upscale_factor=1.5,
            )
            self.assertEqual(lat_p2_m2["minimax_two_pass_mode"], "truncated_x0")
            self.assertEqual(ctx_m2["two_pass_mode"], "truncated_x0")
            cid2, _, _ = saver.save_clip(
                latent=nodes.pack_av_latent(v_hi, a),
                project_name=proj,
                shot_tag="Mode2",
                clip_context=ctx_m2,
                save_video=False,
            )["result"]

            # Mode 3: split_warmup (ended_clean=False, is_upscaling=False)
            m3_split = set_model_two_pass_ctx(_FakeModelPatcher("m3"), {"is_initial": True, "runtime": {"ended_clean": False, "sigma_end": 0.9}, "cfg": 1.0})
            _, _, lat_p2_m3, ctx_m3 = prep.prepare(
                model=m3_split,
                conditioning=[],
                first_pass_latent=nodes.pack_av_latent(v_lo, a),
                clip_context={"project_name": proj, "clip_id": "[INITIAL_GENERATION]"},
                upscale_factor=1.0,
            )
            self.assertEqual(lat_p2_m3["minimax_two_pass_mode"], "split_warmup")
            self.assertEqual(ctx_m3["two_pass_mode"], "split_warmup")
            cid3, _, _ = saver.save_clip(
                latent=nodes.pack_av_latent(v_lo, a),
                project_name=proj,
                shot_tag="Mode3",
                clip_context=ctx_m3,
                save_video=False,
            )["result"]

            api_all = {c["clip_id"]: c for c in get_project_clips_api(proj)["clips"]}
            self.assertEqual(api_all[cid2]["two_pass_mode"], "truncated_x0")
            self.assertTrue(api_all[cid2]["has_pass2"])
            self.assertEqual(api_all[cid3]["two_pass_mode"], "split_warmup")
            self.assertFalse(api_all[cid3]["has_pass2"])
            self.assertIsNone(api_all[upg_cid]["two_pass_mode"])

    def test_h3_2d_upscaler_loader_sharpness_chunking_and_prepare(self):
        from safetensors.torch import save_file as st_save
        from pipeline.two_pass import set_model_two_pass_ctx
        from pipeline.h3_latent_upscaler import (
            VideoLatentResizer2D,
            detect_h3_upscaler_kind,
            load_h3_latent_upscaler,
        )

        # Verify 3D checkpoint key detection
        fake_3d_sd = {
            "in_blocks.0.emb_layers.1.weight": torch.zeros(64, 64),
            "conv_in.weight": torch.zeros(32, 24, 3, 3, 3),
        }
        self.assertEqual(detect_h3_upscaler_kind(fake_3d_sd), "3d")

        # Build compact synthetic 2d_conv_v1 checkpoint with tier_dim=32 & learned_up k=2
        torch.manual_seed(123)
        net = VideoLatentResizer2D(
            in_channels=24,
            channels=32,
            in_blocks=2,
            out_blocks=2,
            temporal_every=2,
            use_dual_scale=True,
            use_coord=False,
            use_se=False,
            use_large_kernel=True,
            large_kernel_size=7,
            large_kernel_every=3,
            use_post_refine=False,
            dual_embed_freq=16,
            embed_dim=64,
            tier_dim=32,
            learned_upsample_ks=[2],
            use_multiscale_temporal=False,
            temporal_kernel=5,
        )
        # Non-zero tier columns and block output projections so sharpness modulates output
        with torch.no_grad():
            net.resizer.embed.linear[0].weight[:, 64:].normal_(0.0, 0.2)
            for blk in list(net.resizer.in_blocks) + list(net.resizer.out_blocks):
                if hasattr(blk, "out_layers"):
                    blk.out_layers[-1].weight.normal_(0.0, 0.05)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = os.path.join(tmp, "minimax_h3_latent_upscaler_2d_conv_v1_test.safetensors")
            st_save({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, ckpt_path)

            handle = load_h3_latent_upscaler(
                ckpt_path,
                sharpness=2,
                precision="fp32",
                temporal_chunking="single pass",
                chunk_frames=4,
                force_unload=False,
            )
            self.assertEqual(handle.arch, "2d")
            self.assertTrue(handle.supports_sharpness)
            self.assertEqual(handle.default_sharpness, 2)

            v_in, a_in = _make_av_video_audio(t=10, h=8, w=12, audio_t=56, seed=7)

            # 2.0x exercises PixelShuffle(k=2); 1.5x exercises bilinear mid-upsample fallback
            out_2x_s1 = handle.upscale(v_in, (10, 16, 24), sharpness=1)
            out_2x_s6 = handle.upscale(v_in, (10, 16, 24), sharpness=6)
            out_15x_s2 = handle.upscale(v_in, (10, 12, 18), sharpness=2)
            self.assertEqual(tuple(out_2x_s1.shape), (1, 24, 10, 16, 24))
            self.assertEqual(tuple(out_15x_s2.shape), (1, 24, 10, 12, 18))
            self.assertTrue(torch.isfinite(out_2x_s1).all())
            self.assertTrue(torch.isfinite(out_2x_s6).all())
            self.assertTrue(torch.isfinite(out_15x_s2).all())
            diff_s1_s6 = float((out_2x_s1 - out_2x_s6).abs().max().item())
            self.assertGreater(diff_s1_s6, 1e-4, f"Expected sharpness 1 vs 6 difference, got {diff_s1_s6}")

            # Temporal chunking matches single pass numerically
            handle_chunked = load_h3_latent_upscaler(
                ckpt_path,
                sharpness=2,
                precision="fp32",
                temporal_chunking="chunked",
                chunk_frames=4,
                force_unload=False,
            )
            out_single = handle.upscale(v_in, (10, 16, 24), sharpness=2)
            out_chunked = handle_chunked.upscale(v_in, (10, 16, 24), sharpness=2)
            self.assertLess(float((out_single - out_chunked).abs().max().item()), 1e-4)

            # Missing key fails hard instead of silently keeping random weights
            bad_sd = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
            bad_sd.pop("resizer.conv_out.weight")
            bad_path = os.path.join(tmp, "bad_2d.safetensors")
            st_save(bad_sd, bad_path)
            with self.assertRaises(RuntimeError):
                load_h3_latent_upscaler(bad_path, precision="fp32")

            # Loader node schema + execution (mocking folder_paths resolution to ckpt_path)
            loader = nodes.MiniMaxH3LatentUpscaleLoaderNode()
            self.assertEqual(loader.RETURN_TYPES, ("LATENT_UPSCALE_MODEL",))
            self.assertIn("sharpness", loader.INPUT_TYPES()["optional"])
            loaded_handle, = loader.load(model_name=ckpt_path, sharpness=3, precision="fp32", force_unload=False)
            self.assertEqual(loaded_handle.default_sharpness, 3)

            # SecondPassPrepare no longer exposes a duplicate sharpness input; it defers to the loader handle
            prep = nodes.MiniMaxSecondPassPrepareNode()
            self.assertNotIn("sharpness", prep.INPUT_TYPES()["optional"])
            loader_s1, = loader.load(model_name=ckpt_path, sharpness=1, precision="fp32", force_unload=False)
            loader_s6, = loader.load(model_name=ckpt_path, sharpness=6, precision="fp32", force_unload=False)
            self.assertEqual(loader_s1.default_sharpness, 1)
            self.assertEqual(loader_s6.default_sharpness, 6)
            kf_lat = torch.randn(1, 24, 1, 8, 12)
            cond = [[torch.zeros(1, 2, 4), {"minimax_keyframes": [{"resolved_frame_index": 0, "latent": kf_lat}]}]]
            m_p1 = set_model_two_pass_ctx(_FakeModelPatcher("m1"), {"is_initial": True, "runtime": {"ended_clean": True}})
            _, c_s1, l_s1, _ = prep.prepare(
                m_p1, cond, nodes.pack_av_latent(v_in, a_in),
                upscale_model=loader_s1, upscale_factor=2.0,
            )
            _, c_s6, l_s6, _ = prep.prepare(
                m_p1, cond, nodes.pack_av_latent(v_in, a_in),
                upscale_model=loader_s6, upscale_factor=2.0,
            )
            v_s1, _ = nodes._unpack_latent(l_s1)
            v_s6, _ = nodes._unpack_latent(l_s6)
            self.assertGreater(float((v_s1 - v_s6).abs().max().item()), 1e-4)
            self.assertGreater(
                float((c_s1[0][1]["minimax_keyframes"][0]["latent"] - c_s6[0][1]["minimax_keyframes"][0]["latent"]).abs().max().item()),
                1e-4,
            )
            # Runner proxy matches handle.upscale directly
            proxy_out = loaded_handle.model(v_in, (10, 16, 24))
            expected_s3 = handle.upscale(v_in, (10, 16, 24), sharpness=3)
            self.assertTrue(torch.allclose(proxy_out, expected_s3, atol=1e-5))

    def test_pass2_exposure_anchor_and_ext_ref_lighting_attenuation(self):
        from engine.h3_grid import KVCacheConfig
        from pipeline.root_photo_anchor import (
            PASS2_PHOTO_ANCHOR_WRAPPER_KEY,
            ROOT_PHOTO_ANCHOR_WRAPPER_KEY,
        )
        from pipeline.two_pass import set_model_two_pass_ctx

        prep = nodes.MiniMaxSecondPassPrepareNode()
        v1_lo, a1 = _make_av_video_audio(t=22, h=8, w=12, audio_t=122, seed=101)
        ext_ref = {"kind": "video", "latent": v1_lo[:, :, :7].clone(), "latent_h": 8, "latent_w": 12}
        ext_cond = [[torch.zeros(1, 2, 4), {"minimax_refs": [ext_ref]}]]

        # 1. Initial shot Pass 2 attaches PASS2_PHOTO_ANCHOR_WRAPPER_KEY on OUTER_SAMPLE
        m_init = set_model_two_pass_ctx(_FakeModelPatcher("init"), {
            "is_initial": True,
            "runtime": {"ended_clean": True},
        })
        out_m_init, _, _, _ = prep.prepare(
            m_init, [[torch.zeros(1, 2, 4), {}]], nodes.pack_av_latent(v1_lo, a1), upscale_factor=1.5
        )
        self.assertTrue(
            any(PASS2_PHOTO_ANCHOR_WRAPPER_KEY in w for w in out_m_init.wrappers.values()),
            "Initial Pass 2 must attach Pass-2 exposure preservation wrapper",
        )

        # 2. Continuation Pass 2 (clean Pass 1 + ext ref_video): RootPhoto stays ON,
        #    while ref_lighting_balance -> 1.0 and dit_feature_guard -> 0.0 (no double darkening).
        cfg_cont = KVCacheConfig(
            anchor_sink_mode="One-Take (智能刷新)",
            rolling_frames=22,
            dit_feature_guard=0.55,
            ref_lighting_balance=1.6,
        )
        m_cont = set_model_two_pass_ctx(_FakeModelPatcher("cont"), {
            "is_initial": False,
            "is_bridge": False,
            "prefix_steps": 7,
            "prefix_frames": 22,
            "parent_hw": (12, 18),
            "scene_root_hi": torch.randn(1, 24, 22, 12, 18),
            "source_video_tail_hi": torch.randn(1, 24, 7, 12, 18),
            "runtime": {"ended_clean": True},
            "cfg": cfg_cont,
        })
        captured = {}

        def _spy_anchor(m, **kw):
            captured.update(kw)
            return m

        with mock.patch.object(nodes, "attach_anchor_sink_wrapper", side_effect=_spy_anchor):
            out_m_cont, _, _, _ = prep.prepare(
                m_cont, ext_cond, nodes.pack_av_latent(v1_lo, a1), upscale_factor=1.5
            )
        self.assertTrue(
            any(ROOT_PHOTO_ANCHOR_WRAPPER_KEY in w for w in out_m_cont.wrappers.values()),
            "Continuation Pass 2 with external ref_video must keep RootPhotoAnchor active",
        )
        self.assertEqual(captured.get("dit_feature_guard", 0.0), 0.0)
        self.assertEqual(captured.get("ref_lighting_balance", 1.0), 1.0)
        # Original cfg object must remain unmutated
        self.assertAlmostEqual(cfg_cont.dit_feature_guard, 0.55)
        self.assertAlmostEqual(cfg_cont.ref_lighting_balance, 1.6)

        # 3. Truncated Pass 1 (ended_clean=False): Pass 2 keeps user ref_lighting_balance & dit_feature_guard
        m_trunc = set_model_two_pass_ctx(_FakeModelPatcher("trunc"), {
            "is_initial": False,
            "is_bridge": False,
            "prefix_steps": 7,
            "prefix_frames": 22,
            "parent_hw": (12, 18),
            "scene_root_hi": torch.randn(1, 24, 22, 12, 18),
            "source_video_tail_hi": torch.randn(1, 24, 7, 12, 18),
            "runtime": {"ended_clean": False},
            "cfg": cfg_cont,
        })
        captured.clear()
        with mock.patch.object(nodes, "attach_anchor_sink_wrapper", side_effect=_spy_anchor):
            prep.prepare(m_trunc, ext_cond, nodes.pack_av_latent(v1_lo, a1), upscale_factor=1.5)
        self.assertAlmostEqual(captured.get("dit_feature_guard", 0.0), 0.55)
        self.assertAlmostEqual(captured.get("ref_lighting_balance", 1.0), 1.6)

    def test_talking_head_root_pass1_recovers_native_p1_from_picker_and_disk(self):
        p1_root = torch.randn(1, 24, 22, 12, 18)
        p2_root = torch.randn(1, 24, 22, 24, 36)
        a_root = torch.zeros(1, 32, 2, 122)

        idx_same = {"clips": [{"clip_id": "root", "parent_clip_id": None, "link_type": "continue"}]}
        ctx_picker = nodes.pack_av_latent(p1_root, a_root)
        ctx_picker["minimax_clip_source"] = {"project": "P", "clip_id": "root"}
        # Picker strips PASS1_VIDEO_KEY from out_latent; helper must recover native P1 from samples directly
        with mock.patch.object(nodes, "load_project_index", return_value=idx_same), \
             mock.patch.object(nodes, "load_clip_pass_pair", side_effect=AssertionError("disk read not needed")):
            got = nodes._talking_head_root_pass1(ctx_picker, (12, 18))
        self.assertTrue(got is not None and torch.equal(got, p1_root))

        # Child continuation: helper must fetch native P1 via load_clip_pass_pair (even when root has no P2 or P1 key)
        idx_child = {"clips": [
            {"clip_id": "root", "parent_clip_id": None, "link_type": "continue"},
            {"clip_id": "child", "parent_clip_id": "root", "link_type": "continue"},
        ]}
        ctx_child = nodes.pack_av_latent(torch.randn(1, 24, 22, 12, 18), a_root)
        ctx_child["minimax_clip_source"] = {"project": "P", "clip_id": "child"}
        with mock.patch.object(nodes, "load_project_index", return_value=idx_child), \
             mock.patch.object(nodes, "load_clip_pass_pair", return_value=(p1_root, p2_root, a_root, None, None, {})):
            got_child = nodes._talking_head_root_pass1(ctx_child, (12, 18))
        self.assertTrue(got_child is not None and torch.equal(got_child, p1_root))

    def test_bridge_audit_skip_steps_mutual_exclusion_and_short_prefix(self):
        from engine.h3_grid import KVCacheConfig
        from pipeline import latent_stitcher as ls
        from pipeline.root_photo_anchor import (
            PASS2_PHOTO_ANCHOR_WRAPPER_KEY,
            ROOT_PHOTO_ANCHOR_WRAPPER_KEY,
            attach_root_photo_anchor_wrapper,
        )
        from pipeline.two_pass import set_model_two_pass_ctx

        # 1. load_tail_connect_context and load_bridge_context expose right_skip_steps and right_phase.
        rv, ra = _make_av_video_audio(t=22, h=8, w=12, audio_t=122, seed=201)
        ov, oa = _make_av_video_audio(t=22, h=8, w=12, audio_t=122, seed=202)
        lv, la = _make_av_video_audio(t=22, h=8, w=12, audio_t=122, seed=203)
        lv[:, :, 15:22] = ov[:, :, :7]
        ov[:, :, 15:22] = rv[:, :, :7]
        lv_lat = nodes.pack_av_latent(lv, la)
        ov_lat = nodes.pack_av_latent(ov, oa)
        rv_lat = nodes.pack_av_latent(rv, ra)
        idx_tail = {"clips": [{"clip_id": "rejoin", "parent_clip_id": None, "link_type": "continue"}]}
        idx_br = {"clips": [
            {"clip_id": "left", "parent_clip_id": None, "link_type": "continue"},
            {"clip_id": "orig", "parent_clip_id": "left", "link_type": "continue", "parent_end_steps": 22, "minimax_prefix_frames": 22},
            {"clip_id": "rejoin", "parent_clip_id": "orig", "link_type": "continue", "parent_end_steps": 22, "minimax_prefix_frames": 22},
        ]}
        with mock.patch.object(ls, "load_project_index", return_value=idx_tail), \
             mock.patch.object(ls, "_load_lineage_entry", return_value=rv_lat):
            tc = ls.load_tail_connect_context("P", None, "rejoin")
        self.assertIn("right_skip_steps", tc)
        self.assertIn("right_phase", tc)
        self.assertEqual(tc["right_skip_steps"], 0)
        self.assertEqual(tc["right_phase"], 0)

        with mock.patch.object(ls, "load_project_index", return_value=idx_br), \
             mock.patch.object(ls, "_load_lineage_entry", side_effect=[ov_lat, rv_lat]):
            bc = ls.load_bridge_context("P", lv_lat, "orig", "rejoin", "left")
        self.assertIn("right_skip_steps", bc)
        self.assertIn("right_phase", bc)
        self.assertEqual(bc["right_skip_steps"], 7)
        self.assertEqual(bc["right_phase"], 2)

        # 2. Bridge Pass 2: mutual exclusion when spectral_clamp > 0 vs enabled when spectral_clamp == 0.
        prep = nodes.MiniMaxSecondPassPrepareNode()
        v1_br, a1_br = _make_av_video_audio(t=22, h=8, w=12, audio_t=122, seed=204)
        for clamp_val, expect_pass2_photo in ((0.5, False), (0.0, True)):
            cfg_br = KVCacheConfig(spectral_clamp_strength=clamp_val)
            m_br = set_model_two_pass_ctx(_FakeModelPatcher("br"), {
                "is_initial": False,
                "is_bridge": True,
                "lead_steps": 2,
                "keep_steps": 15,
                "parent_hw": (12, 18),
                "left_video_hi": torch.randn(1, 24, 2, 12, 18),
                "right_video_hi": torch.randn(1, 24, 7, 12, 18),
                "runtime": {"ended_clean": True},
                "cfg": cfg_br,
            })
            out_m_br, _, _, _ = prep.prepare(
                m_br, [[torch.zeros(1, 2, 4), {}]], nodes.pack_av_latent(v1_br, a1_br), upscale_factor=1.5
            )
            has_p2_photo = any(PASS2_PHOTO_ANCHOR_WRAPPER_KEY in w for w in out_m_br.wrappers.values())
            self.assertEqual(has_p2_photo, expect_pass2_photo)
            has_br_calib = any("minimax_h3_bridge_calib_outer" in w for w in out_m_br.wrappers.values())
            self.assertEqual(has_br_calib, clamp_val > 0.0)

        # 3. Non-initial continuation with scene_root_hi=None and prefix_steps=2 attaches Pass-2 exposure anchor.
        m_short = set_model_two_pass_ctx(_FakeModelPatcher("short"), {
            "is_initial": False,
            "is_bridge": False,
            "prefix_steps": 2,
            "prefix_frames": 5,
            "parent_hw": (12, 18),
            "scene_root_hi": None,
            "source_video_tail_hi": torch.randn(1, 24, 2, 12, 18),
            "runtime": {"ended_clean": True},
            "cfg": KVCacheConfig(rolling_frames=5),
        })
        out_m_short, _, _, _ = prep.prepare(
            m_short, [[torch.zeros(1, 2, 4), {}]], nodes.pack_av_latent(v1_br, a1_br), upscale_factor=1.5
        )
        self.assertTrue(any(PASS2_PHOTO_ANCHOR_WRAPPER_KEY in w for w in out_m_short.wrappers.values()))

        # 4. Bridge Pass 1 clears any stale ROOT_PHOTO_ANCHOR_WRAPPER_KEY on model.
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        stale_m = attach_root_photo_anchor_wrapper(_FakeModelPatcher("stale"), rv, prefix_steps=7, strength=0.85)
        self.assertTrue(any(ROOT_PHOTO_ANCHOR_WRAPPER_KEY in w for w in stale_m.wrappers.values()))
        ctx_br = nodes.pack_av_latent(lv, la)
        ctx_br["minimax_bridge_context"] = bc
        tgt_br = nodes.pack_av_latent(torch.zeros(1, 24, 22, 8, 12), torch.zeros(1, 32, 2, 122))
        with mock.patch.object(nodes, "_require_native_masked_av_support"):
            out_p1_br, _, _, _ = applier.apply_cache(
                stale_m, [[torch.zeros(1, 2, 4), {}]], KVCacheConfig(anchor_sink_mode="Off (Default)"), ctx_br, tgt_br
            )
        self.assertFalse(any(ROOT_PHOTO_ANCHOR_WRAPPER_KEY in w for w in out_p1_br.wrappers.values()))

    def test_bridge_mixed_pass_tail_connect_p1_and_pass2_only_rejoin(self):
        from engine.h3_grid import KVCacheConfig
        from pipeline.continuation_orchestrator import build_bridge_exposure_ref
        from pipeline.root_photo_anchor import PASS2_PHOTO_ANCHOR_WRAPPER_KEY
        from pipeline.two_pass import get_model_two_pass_ctx, set_model_two_pass_ctx

        # 1. tail_connect Pass 1 recovers left native P1 via _load_clip_pass1_video even without PASS1_VIDEO_KEY.
        left_p2 = torch.full((1, 24, 22, 16, 24), -0.44)
        left_p1 = torch.full((1, 24, 22, 8, 12), -0.34)
        left_a = torch.zeros(1, 32, 2, 122)
        right_p2 = torch.full((1, 24, 11, 16, 24), -0.44)
        right_p1 = torch.full((1, 24, 22, 8, 12), -0.34)
        right_a = torch.zeros(1, 32, 2, 65)
        ctx_tc = nodes.pack_av_latent(left_p2, left_a)
        ctx_tc["minimax_clip_source"] = {"project": "P", "clip_id": "left", "has_pass2": True}
        ctx_tc["minimax_bridge_context"] = {
            "mode": "tail_connect",
            "left_clip_id": "left",
            "rejoin_clip_id": "rejoin",
            "project": "P",
            "right_video": right_p2,
            "right_audio": right_a,
            "right_frames": 36,
            "right_phase": 0,
            "right_skip_steps": 0,
            "left_has_pass2": True,
            "right_has_pass2": True,
        }
        tgt_tc = nodes.pack_av_latent(torch.zeros(1, 24, 22, 8, 12), torch.zeros(1, 32, 2, 122))
        applier = nodes.MiniMaxPrefixCacheApplierNode()
        def _fake_load_p1(proj, cid, expected_t=None, target_hw=None):
            return left_p1 if cid == "left" else right_p1
        with mock.patch.object(nodes, "_require_native_masked_av_support"), \
             mock.patch.object(nodes, "_load_clip_pass1_video", side_effect=_fake_load_p1), \
             mock.patch.object(nodes, "_load_clip_pass2_video", return_value=left_p2):
            m_tc, _, _, masked_tc = applier.apply_cache(
                _FakeModelPatcher("tc"), [[torch.zeros(1, 2, 4), {}]], KVCacheConfig(rolling_frames=5), ctx_tc, tgt_tc
            )
        out_v_tc, _ = nodes._unpack_latent(masked_tc)
        self.assertTrue(torch.equal(out_v_tc[:, :, :2], left_p1[:, :, -2:]))
        tc_ctx = get_model_two_pass_ctx(m_tc)
        self.assertTrue(tc_ctx["left_hi_is_p2"])
        self.assertTrue(tc_ctx["right_hi_is_p2"])

        # 2. Mixed-pass build_bridge_exposure_ref isolates the P2 side only.
        v_mix = torch.zeros(1, 24, 22, 16, 24)
        v_mix[:, :, :2] = -0.44
        v_mix[:, :, 15:] = -0.34
        b_left_only, ph_left_only = build_bridge_exposure_ref(
            v_mix, lead_steps=2, keep_steps=15, use_left=True, use_right=False
        )
        self.assertEqual(tuple(b_left_only.shape[2:]), (2, 16, 24))
        self.assertEqual(ph_left_only, (0, 1))

        prep = nodes.MiniMaxSecondPassPrepareNode()
        v1_mix, a1_mix = _make_av_video_audio(t=22, h=8, w=12, audio_t=122, seed=301)
        m_mix = set_model_two_pass_ctx(_FakeModelPatcher("mix"), {
            "is_initial": False,
            "is_bridge": True,
            "lead_steps": 2,
            "keep_steps": 15,
            "parent_hw": (16, 24),
            "left_video_hi": v_mix[:, :, :2],
            "right_video_hi": v_mix[:, :, 15:],
            "left_hi_is_p2": True,
            "right_hi_is_p2": False,
            "runtime": {"ended_clean": True},
            "cfg": KVCacheConfig(),
        })
        out_m_mix, _, _, _ = prep.prepare(
            m_mix, [[torch.zeros(1, 2, 4), {}]], nodes.pack_av_latent(v1_mix, a1_mix), upscale_factor=2.0
        )
        self.assertTrue(any(PASS2_PHOTO_ANCHOR_WRAPPER_KEY in w for w in out_m_mix.wrappers.values()))

        # 3. _build_pass2_ctx_from_clip preserves bridge_rejoin_clip_id and keeps trimmed T unchanged in Pass 2.
        p1_br = torch.randn(1, 24, 35, 8, 12)
        p_parent = torch.randn(1, 24, 37, 16, 24)
        p_rejoin = torch.randn(1, 24, 22, 16, 24)
        def _fake_load_asset(proj, cid, prefer_pass2=True):
            if cid == "parent_clip":
                return p_parent, None, None, None, {"has_pass2": True, "minimax_video_start_step": 0}
            return p_rejoin, None, None, None, {"has_pass2": True, "minimax_video_start_step": 0}
        with mock.patch.object(nodes, "load_clip_asset", side_effect=_fake_load_asset):
            br_upg_ctx = nodes._build_pass2_ctx_from_clip(
                "P",
                "bridge_clip",
                p1_br,
                {
                    "parent_clip_id": "parent_clip",
                    "link_type": "continue",
                    "parent_end_steps": 37,
                    "minimax_prefix_frames": 5,
                    "bridge_rejoin_clip_id": "rejoin_clip",
                    "bridge_rejoin_overlap_frames": 0,
                },
            )
        self.assertTrue(br_upg_ctx["is_bridge"])
        self.assertEqual(br_upg_ctx["lead_steps"], 2)
        self.assertEqual(br_upg_ctx["keep_steps"], 35)
        self.assertEqual(tuple(br_upg_ctx["right_video_hi"].shape), (1, 24, 11, 16, 24))
        self.assertEqual(br_upg_ctx["right_ref_phase"], 0)
        m_upg = set_model_two_pass_ctx(_FakeModelPatcher("upg"), br_upg_ctx)
        out_m_upg, _, out_l_upg, _ = prep.prepare(
            m_upg, [[torch.zeros(1, 2, 4), {}]], nodes.pack_av_latent(p1_br, torch.zeros(1, 32, 2, 198)), upscale_factor=2.0
        )
        out_v_upg, _ = nodes._unpack_latent(out_l_upg)
        self.assertEqual(int(out_v_upg.shape[2]), 35)
        self.assertTrue(torch.equal(out_v_upg[:, :, :2], p_parent[:, :, -2:]))
        self.assertTrue(any(PASS2_PHOTO_ANCHOR_WRAPPER_KEY in w for w in out_m_upg.wrappers.values()))


if __name__ == "__main__":
    unittest.main()
