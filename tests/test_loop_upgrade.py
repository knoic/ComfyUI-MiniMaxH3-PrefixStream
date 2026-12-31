"""Unit tests for seamless-loop upgrades (guidance, keyframe coord, seam repair, audio xfade, selector)."""
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.h3_grid import FRAME_PER_TOKEN, latent_steps_to_pixel_frames
from pipeline.continuation_orchestrator import add_loop_keyframe, clear_all_continuation_wrappers
from pipeline.loop_guidance import (
    LOOP_CONVERGENCE_ACTIVE_KEY,
    LOOP_SIGMA_VALUE_KEY,
    LOOP_SIGMA_WRAPPER_KEY,
    attach_loop_convergence_wrapper,
    clear_loop_convergence_patches,
    loop_sigma_weight,
)
from pipeline.loop_seam import blend_loop_audio, repair_loop_video


class _DummyAttn(nn.Module):
    def __init__(self, hidden: int = 32, heads: int = 2):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.qkv_proj = nn.Linear(hidden, hidden * 3, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x, rope_freqs=None, transformer_options={}):
        s = x.shape[0]
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        q = self.q_norm(q.view(s, self.heads, self.head_dim)).transpose(0, 1).unsqueeze(0)
        k = self.k_norm(k.view(s, self.heads, self.head_dim)).transpose(0, 1).unsqueeze(0)
        v = v.view(s, self.heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.squeeze(0).transpose(0, 1).reshape(s, -1))


class _DummyBlock(nn.Module):
    def __init__(self, hidden: int = 32, heads: int = 2):
        super().__init__()
        self.attn = _DummyAttn(hidden, heads)


class _DummyDM(nn.Module):
    def __init__(self, n_blocks: int = 36):
        super().__init__()
        self.blocks = nn.ModuleList([_DummyBlock() for _ in range(n_blocks)])


class _FakeModelPatcher:
    def __init__(self, n_blocks: int = 36):
        self.model = types.SimpleNamespace(diffusion_model=_DummyDM(n_blocks))
        self.model_options = {"transformer_options": {}}
        self.object_patches = {}
        self.wrappers = {}

    def clone(self):
        c = _FakeModelPatcher.__new__(_FakeModelPatcher)
        c.model = self.model
        c.model_options = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in self.model_options.items()
        }
        if "transformer_options" in c.model_options:
            c.model_options["transformer_options"] = dict(c.model_options["transformer_options"])
        c.object_patches = dict(self.object_patches)
        c.wrappers = {k: dict(v) for k, v in self.wrappers.items()}
        return c

    def get_model_object(self, name: str):
        if name == "diffusion_model":
            return self.model.diffusion_model
        raise KeyError(name)

    def add_object_patch(self, key: str, value):
        self.object_patches[key] = value

    def add_wrapper_with_key(self, outer_key, key, fn):
        self.wrappers.setdefault(str(outer_key), {})[key] = fn

    def remove_wrappers_with_key(self, outer_key, key):
        self.wrappers.get(str(outer_key), {}).pop(key, None)


class TestLoopUpgrade(unittest.TestCase):
    def test_add_loop_keyframe_exact_wrap_frame(self):
        right = torch.randn(1, 24, 5, 4, 6)
        cond = [[torch.ones(1, 2, 4), {}]]
        out = add_loop_keyframe(cond, right, 25)
        guide, = out[0][1]["minimax_keyframes"]
        self.assertEqual(guide["resolved_frame_index"], latent_steps_to_pixel_frames(25))
        self.assertTrue(torch.equal(guide["latent"], right[:, :, :1]))
        # Legacy opt-out still works when explicitly requested.
        out_legacy = add_loop_keyframe(cond, right, 25, exact_wrap=False)
        self.assertEqual(out_legacy[0][1]["minimax_keyframes"][0]["resolved_frame_index"], latent_steps_to_pixel_frames(25) - 1)

    def test_loop_convergence_sigma_gating_and_cleanup(self):
        self.assertEqual(loop_sigma_weight(0.10, 0.20, 0.95), 0.0)
        self.assertEqual(loop_sigma_weight(0.20, 0.20, 0.95), 0.0)
        self.assertAlmostEqual(loop_sigma_weight(0.575, 0.20, 0.95), 0.5, places=3)
        self.assertEqual(loop_sigma_weight(0.95, 0.20, 0.95), 1.0)
        self.assertEqual(loop_sigma_weight(1.00, 0.20, 0.95), 1.0)

        torch.manual_seed(7)
        mp = _FakeModelPatcher(n_blocks=36)
        patched = attach_loop_convergence_wrapper(
            mp, lead_steps=3, keep_steps=10, strength=1.9, block_range=(8, 12), lighting_balance=1.6
        )
        self.assertTrue(patched.model_options["transformer_options"][LOOP_CONVERGENCE_ACTIVE_KEY])
        self.assertIn(LOOP_SIGMA_WRAPPER_KEY, patched.wrappers.get("diffusion_model", {}))
        # Zero slow per-block object_patches (runs 100% through native optimized_attention_override).
        self.assertEqual(len(patched.object_patches), 0)
        ov = patched.model_options["transformer_options"].get("optimized_attention_override")
        self.assertIsNotNone(ov)

        layout = types.SimpleNamespace(
            seq_len=17,
            signature=(4, 13, 2, 2, 10),
            segments=[(0, 4, "text"), (4, 17, "video")],
        )
        q = torch.ones(1, 2, 17, 4)
        k_in = torch.ones(1, 2, 17, 4)
        v = torch.ones(1, 2, 17, 4)
        seen = {}

        def _capture(fq, fk, fv, heads, *args, **kwargs):
            seen["k"] = fk
            return fv

        # Low sigma on structural block 8: exact no-op.
        topts_low = {
            "minimax_h3_layout": layout,
            "block_index": 8,
            LOOP_CONVERGENCE_ACTIVE_KEY: True,
            LOOP_SIGMA_VALUE_KEY: 0.10,
        }
        ov(_capture, q, k_in, v, 2, skip_reshape=True, transformer_options=topts_low)
        self.assertTrue(torch.equal(seen["k"], k_in))

        # High sigma on structural block 8: boost right [14:17], soften left [4:7], keep text/body unchanged.
        topts_high = {
            "minimax_h3_layout": layout,
            "block_index": 8,
            LOOP_CONVERGENCE_ACTIVE_KEY: True,
            LOOP_SIGMA_VALUE_KEY: 0.95,
        }
        ov(_capture, q, k_in, v, 2, skip_reshape=True, transformer_options=topts_high)
        self.assertGreater(float(seen["k"][:, :, 14:17].mean().item()), 1.05)
        self.assertLess(float(seen["k"][:, :, 4:7].mean().item()), 0.95)
        self.assertTrue(torch.all(seen["k"][:, :, :4] == 1.0))
        self.assertTrue(torch.all(seen["k"][:, :, 7:14] == 1.0))

        # Lighting block 31 also steers via native K-steering when lighting_balance > 1.0.
        topts_light = {
            "minimax_h3_layout": layout,
            "block_index": 31,
            LOOP_CONVERGENCE_ACTIVE_KEY: True,
            LOOP_SIGMA_VALUE_KEY: 0.95,
        }
        ov(_capture, q, k_in, v, 2, skip_reshape=True, transformer_options=topts_light)
        self.assertGreater(float(seen["k"][:, :, 14:17].mean().item()), 1.03)
        self.assertLess(float(seen["k"][:, :, 4:7].mean().item()), 0.97)

        # Cleanup removes wrapper, override, flags, and leaves zero patches.
        cleaned = clear_all_continuation_wrappers(patched)
        self.assertFalse(cleaned.model_options["transformer_options"][LOOP_CONVERGENCE_ACTIVE_KEY])
        self.assertNotIn("optimized_attention_override", cleaned.model_options["transformer_options"])
        self.assertNotIn(LOOP_SIGMA_WRAPPER_KEY, cleaned.wrappers.get("diffusion_model", {}))
        self.assertEqual(len(cleaned.object_patches), 0)

    def test_repair_loop_video_v2_moving_object_and_thresholds(self):
        # 1. Synthetic moving ball with 7px wrap mismatch + gain/bias illumination jump
        h, w, t = 128, 128, 34
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        def _ball(cx, cy, gain=1.0, bias=0.0):
            bg = 0.25 + 0.1 * np.sin(xx / 12.0) * np.cos(yy / 12.0)
            r2 = (xx - cx) ** 2 + (yy - cy) ** 2
            m = np.exp(-r2 / (2 * 14.0 ** 2))
            img = np.stack([bg * (1 - m) + 0.85 * m, bg * (1 - m) + 0.35 * m, bg * (1 - m) + 0.20 * m], axis=-1)
            return np.clip(img * gain + bias, 0.0, 1.0).astype(np.float32)

        vid = torch.from_numpy(np.stack([
            _ball(40.0 + 2.5 * f if f < t // 2 else 40.0 + 2.5 * (t - f) + 7.0, 64.0, 1.0 + (0.06 if f >= t // 2 else 0.0), 0.03 if f >= t // 2 else 0.0)
            for f in range(t)
        ], axis=0))
        orig_jump = float((vid[0] - vid[-1]).abs().mean().item())
        orig_luma = float(abs(vid[0].mean().item() - vid[-1].mean().item()))
        v_rep = vid.clone()
        self.assertTrue(repair_loop_video(v_rep))
        new_jump = float((v_rep[0] - v_rep[-1]).abs().mean().item())
        new_luma = float(abs(v_rep[0].mean().item() - v_rep[-1].mean().item()))
        self.assertLess(new_jump, orig_jump * 0.20)
        self.assertLess(new_luma, 0.002)
        self.assertLess(new_luma, orig_luma * 0.10)

        # 2. Mild jump (~1.18x) previously skipped by 1.3x dead-zone is now repaired
        mild = torch.full((48, 32, 32, 3), 0.40)
        ramp = torch.linspace(0.0, 0.010, 48).view(-1, 1, 1, 1)
        mild = (mild + ramp).clamp(0.0, 1.0)
        # Ensure interior step ~0.00021, wrap ~0.010 (well above 1.06x); construct exact 1.18x ratio
        seq = torch.linspace(0.30, 0.30 + 47 * 0.010, 48).view(-1, 1, 1, 1).repeat(1, 32, 32, 3)
        seq = torch.cat([seq, seq.flip(0)], dim=0)  # 96f smooth ping-pong
        seq[-1] = seq[0] + 0.0118  # jump = 0.0118 vs normal ~ 0.010 -> ratio ~1.18x
        self.assertTrue(repair_loop_video(seq))
        self.assertLess(float((seq[0] - seq[-1]).abs().mean().item()), 0.0118)

        # 3. Large jump (0.20, previously aborted by >0.15 cap) is now repaired cleanly
        big = torch.full((40, 32, 32, 3), 0.30)
        big[-10:] = 0.50  # jump = 0.20 > 0.15
        self.assertTrue(repair_loop_video(big))
        self.assertLess(float((big[0] - big[-1]).abs().mean().item()), 0.05)

        # 4. Already-smooth loop stays untouched
        smooth = torch.linspace(0.2, 0.8, 24).view(-1, 1, 1, 1).repeat(1, 24, 24, 3)
        smooth = torch.cat([smooth, smooth.flip(0)], dim=0)
        smooth_orig = smooth.clone()
        self.assertFalse(repair_loop_video(smooth))
        self.assertTrue(torch.equal(smooth, smooth_orig))

    def test_blend_loop_audio_correlation_adaptive_no_dip_or_bump(self):
        sr = 32000
        torch.manual_seed(123)
        # Uncorrelated ambience (old linear cosine dipped -3 dB!)
        amb = torch.randn(1, 2, sr * 2) * 0.25
        out_amb = blend_loop_audio(amb, sr // 4, sr + sr // 4, sr)
        self.assertEqual(out_amb.shape[-1], sr)
        rms_ref = float(amb[..., sr // 2:sr // 2 + 3200].pow(2).mean().sqrt().item())
        rms_seam = float(torch.cat([out_amb[..., -320:], out_amb[..., :320]], dim=-1).pow(2).mean().sqrt().item())
        dip_amb_db = abs(20.0 * math.log10(max(rms_seam, 1e-6) / max(rms_ref, 1e-6)))
        self.assertLess(dip_amb_db, 1.0)

        # Coherent 220Hz sine (pure equal-power would bump +3 dB!)
        t = torch.arange(sr * 2, dtype=torch.float32) / sr
        tone = torch.sin(2.0 * math.pi * 220.0 * t).view(1, 1, -1).expand(1, 2, -1).contiguous()
        out_tone = blend_loop_audio(tone, sr // 4, sr + sr // 4, sr)
        self.assertEqual(out_tone.shape[-1], sr)
        rms_t_ref = float(tone[..., sr // 2:sr // 2 + 3200].pow(2).mean().sqrt().item())
        rms_t_seam = float(torch.cat([out_tone[..., -320:], out_tone[..., :320]], dim=-1).pow(2).mean().sqrt().item())
        bump_tone_db = abs(20.0 * math.log10(max(rms_t_seam, 1e-6) / max(rms_t_ref, 1e-6)))
        self.assertLess(bump_tone_db, 1.0)

    def test_select_loop_take_penalizes_tail_snap_and_audio_jump(self):
        from pipeline.latent_stitcher import select_loop_take

        class TokenVAE:
            def decode(self, video):
                counts = torch.tensor([FRAME_PER_TOKEN[i % 5] for i in range(video.shape[2])])
                return video[0, :3].movedim(0, -1).repeat_interleave(counts, dim=0)

        def _take(snap_val: float, aud_jump: float):
            v = torch.full((1, 24, 32, 2, 2), 0.30)
            v[:, :, 22] = snap_val  # inside tail approach window before keep=25
            a = torch.full((1, 32, 2, 179), 0.30)
            a[..., 142:] = 0.30 + aud_jump
            return dict(
                samples=(v, a),
                minimax_bridge=dict(
                    is_loop=True,
                    project="loop",
                    left_clip_id="nine",
                    rejoin_clip_id="one",
                    prefix_frames=39,
                    keep_steps=25,
                    keep_ticks=142,
                ),
            )

        clean = _take(0.30, 0.0)
        snappy = _take(0.85, 0.0)
        aud_bad = _take(0.30, 0.60)
        chosen, report = select_loop_take(TokenVAE(), [("Snap", snappy), ("AudBad", aud_bad), ("Clean", clean)])
        self.assertIs(chosen, clean)
        self.assertIn("Selected Clean", report)
        self.assertIn("snap=", report)
        self.assertIn("aud=", report)

    def test_add_loop_keyframe_multiframe_av_snapping(self):
        right_v = torch.randn(1, 24, 12, 4, 6)
        right_a = torch.randn(1, 32, 2, 65)
        cond = [[torch.ones(1, 2, 4), {}]]

        # 7 steps = 22f -> round(22 * 40 / 24) = 37 ticks
        out7 = add_loop_keyframe(cond, right_v, 25, right_audio=right_a, guide_steps=7)
        g7, = out7[0][1]["minimax_keyframes"]
        self.assertEqual(g7["resolved_frame_index"], latent_steps_to_pixel_frames(25))
        self.assertEqual(g7["latent"].shape[2], 7)
        self.assertEqual(g7["audio_latent"].shape, (1, 32, 2, 37))

        # 5 steps is invalid -> snaps down to 2 steps (5f) -> round(5 * 40 / 24) = 8 ticks
        out5 = add_loop_keyframe(cond, right_v, 25, right_audio=right_a, guide_steps=5)
        g5, = out5[0][1]["minimax_keyframes"]
        self.assertEqual(g5["latent"].shape[2], 2)
        self.assertEqual(g5["audio_latent"].shape, (1, 32, 2, 8))

        # 1 step -> single image guide, no audio_latent
        out1 = add_loop_keyframe(cond, right_v, 25, right_audio=right_a, guide_steps=1)
        g1, = out1[0][1]["minimax_keyframes"]
        self.assertEqual(g1["latent"].shape[2], 1)
        self.assertNotIn("audio_latent", g1)

    def test_compute_loop_spans_includes_cond_tokens(self):
        from pipeline.loop_guidance import _compute_loop_spans

        layout = types.SimpleNamespace(
            signature=(4, 13, 2, 2, 10),
            segments=[(0, 4, "text"), (4, 10, "cond"), (10, 12, "cond_audio"), (12, 25, "video")],
        )
        spans = _compute_loop_spans(layout, lead_steps=3, keep_steps=10, device=torch.device("cpu"))
        self.assertIsNotNone(spans)
        frame_tokens, q_start, q_end, ki, ci = spans
        self.assertEqual(frame_tokens, 1)
        # Expect right video [12+10..12+13) = [22,23,24] plus cond [4,5,6,7,8,9]
        self.assertEqual(sorted(ki.tolist()), [4, 5, 6, 7, 8, 9, 22, 23, 24])
        self.assertEqual(ci.tolist(), [12, 13, 14])
        self.assertEqual((q_start, q_end), (16, 22))

    def test_seamless_loop_pass1_pass2_parity_and_env_overrides(self):
        import os
        import nodes
        from pipeline.loop_guidance import resolve_seamless_loop_params

        torch.manual_seed(21)
        v_left_hi = torch.randn(1, 24, 12, 18, 30)
        a_left = torch.randn(1, 32, 2, 65)
        v_right_hi = torch.randn(1, 24, 12, 18, 30)
        a_right = torch.randn(1, 32, 2, 65)
        ctx = {
            "samples": (v_left_hi, a_left),
            "minimax_clip_source": {"project": "LoopP", "clip_id": "left", "has_pass2": True},
        }
        ctx["minimax_bridge_context"] = {
            "left_video": v_left_hi[:, :, -7:].clone(),
            "left_audio": a_left[..., -37:].clone(),
            "keep_steps": 25,
            "keep_ticks": 142,
            "keep_frames": 85,
            "prefix_frames": 22,
            "left_end_steps": 12,
            "left_end_frames": 39,
            "left_clip_id": "left",
            "left_has_pass2": True,
            "right_has_pass2": True,
            "project": "LoopP",
            "original_clip_id": "orig",
            "rejoin_clip_id": "right",
            "is_loop": True,
            "right_video": v_right_hi[:, :, :12].clone(),
            "right_audio": a_right[..., :65].clone(),
            "right_phase": 0,
            "bridge_rejoin_overlap_frames": 22,
        }
        env = {
            "MINIMAX_LOOP_GUIDE_STEPS": "7",
            "MINIMAX_LOOP_AUDIO_GUIDE": "1",
            "MINIMAX_LOOP_LEFT_ANCHOR": "1",
            "MINIMAX_LOOP_CONVERGENCE_STRENGTH": "1.6",
            "MINIMAX_LOOP_PHOTO_STRENGTH": "0.35",
        }
        with patch.dict(os.environ, env, clear=False):
            p = resolve_seamless_loop_params()
            self.assertEqual(p["guide_steps"], 7)
            self.assertTrue(p["audio_guide"])
            self.assertTrue(p["left_anchor"])
            self.assertAlmostEqual(p["convergence_strength"], 1.6, places=5)
            self.assertAlmostEqual(p["photo_strength"], 0.35, places=5)

            cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(
                continuation_frames="22", loop_mode="Seamless Loop"
            )
            applier = nodes.MiniMaxPrefixCacheApplierNode()
            prep = nodes.MiniMaxSecondPassPrepareNode()
            v_tgt, a_tgt = torch.zeros(1, 24, 25, 12, 20), torch.zeros(1, 32, 2, 142)
            m1, c1, _, l1 = applier.apply_cache(
                _FakeModelPatcher(), [[torch.zeros(1, 2, 4), {}]],
                cache_config=cfg, context_latent=ctx, target_latent=nodes.pack_av_latent(v_tgt, a_tgt),
            )
            m2, c2, l2, _ = prep.prepare(m1, c1, l1, upscale_factor=1.5)
            for cond, latent in ((c1, l1), (c2, l2)):
                kfs = cond[0][1].get("minimax_keyframes") or []
                self.assertEqual(len(kfs), 2)
                self.assertEqual(kfs[0]["resolved_frame_index"], latent_steps_to_pixel_frames(5))
                self.assertEqual(kfs[0]["latent"].shape[2], 2)
                self.assertEqual(kfs[0]["audio_latent"].shape, (1, 32, 2, 8))
                self.assertEqual(kfs[1]["resolved_frame_index"], latent["minimax_bridge"]["keep_frames"])
                self.assertEqual(kfs[1]["latent"].shape[2], 7)
                self.assertEqual(kfs[1]["audio_latent"].shape, (1, 32, 2, 37))
            self.assertTrue(m1.model_options["transformer_options"].get(LOOP_CONVERGENCE_ACTIVE_KEY))
            self.assertTrue(m2.model_options["transformer_options"].get(LOOP_CONVERGENCE_ACTIVE_KEY))
            cleaned = clear_all_continuation_wrappers(m2)
            self.assertFalse(cleaned.model_options["transformer_options"].get(LOOP_CONVERGENCE_ACTIVE_KEY))
            loop_leftovers = [
                k for k, v in cleaned.object_patches.items()
                if getattr(getattr(v, "__func__", v), "_minimax_h3_loop_attn", False)
                or any(f"blocks.{b}." in k for b in range(8, 30))
            ]
            self.assertEqual(loop_leftovers, [])

    def test_blend_loop_audio_wsola_antiphase_and_interior(self):
        sr = 32000
        t = torch.arange(sr * 4, dtype=torch.float32) / sr
        drone = (
            0.3 * torch.sin(2.0 * math.pi * 220.0 * t)
            + 0.2 * torch.sin(2.0 * math.pi * 330.0 * t)
            + 0.1 * torch.sin(2.0 * math.pi * 440.0 * t)
        )
        wav = torch.stack([drone, drone * 0.9], dim=0).unsqueeze(0)
        start = sr // 2
        end = start + int(2.00227 * sr)
        raw = wav[..., start:end]
        out = blend_loop_audio(wav, start, end, sr)
        self.assertEqual(out.shape, raw.shape)
        self.assertTrue(torch.equal(out[..., 1280:-1280], raw[..., 1280:-1280]))

        m = int(0.02 * sr)
        seam_e = float(torch.cat([out[..., -m:], out[..., :m]], dim=-1).pow(2).mean().item())
        ref_e = float(torch.cat([out[..., -4 * m:-2 * m], out[..., 2 * m:4 * m]], dim=-1).pow(2).mean().item())
        dip_db = 10.0 * math.log10(max(seam_e, 1e-12) / max(ref_e, 1e-12))
        self.assertLess(abs(dip_db), 1.0)
        raw_click = float((raw[..., 0] - raw[..., -1]).abs().mean().item())
        out_click = float((out[..., 0] - out[..., -1]).abs().mean().item())
        self.assertLess(out_click, raw_click * 0.25)

    def test_blend_loop_audio_circular_halo_rms_and_declick(self):
        sr = 32000
        t = torch.arange(sr * 2, dtype=torch.float32) / sr
        sig = 0.25 * torch.sin(2.0 * math.pi * 240.0 * t)
        # Audible ~10 dB loudness step from tail (0.25) to head (0.08), both > 0.005
        sig[:sr] *= 0.32
        body_orig = torch.stack([sig, sig], dim=0).unsqueeze(0)
        pad = sr // 4
        halo = torch.cat([body_orig[..., -pad:], body_orig, body_orig[..., :pad]], dim=-1)
        out = blend_loop_audio(halo, pad, pad + body_orig.shape[-1], sr)
        self.assertEqual(out.shape, body_orig.shape)
        self.assertTrue(torch.equal(out[..., 1280:-1280], body_orig[..., 1280:-1280]))

        m = int(0.01 * sr)
        r_t_raw = float(body_orig[..., -m:].pow(2).mean().sqrt().item())
        r_h_raw = float(body_orig[..., :m].pow(2).mean().sqrt().item())
        r_t_out = float(out[..., -m:].pow(2).mean().sqrt().item())
        r_h_out = float(out[..., :m].pow(2).mean().sqrt().item())
        db_raw = 20.0 * abs(math.log10((r_h_raw + 1e-7) / (r_t_raw + 1e-7)))
        db_out = 20.0 * abs(math.log10((r_h_out + 1e-7) / (r_t_out + 1e-7)))
        self.assertGreater(db_raw, 9.0)
        self.assertLess(db_out, min(3.5, db_raw - 5.0))

        m2 = int(0.02 * sr)
        seam_e = float(torch.cat([out[..., -m2:], out[..., :m2]], dim=-1).pow(2).mean().item())
        ref_e = float(torch.cat([out[..., -4 * m2:-2 * m2], out[..., 2 * m2:4 * m2]], dim=-1).pow(2).mean().item())
        mid_dip_db = 10.0 * math.log10(max(seam_e, 1e-12) / max(ref_e, 1e-12))
        self.assertLess(abs(mid_dip_db), 1.5)

        click_out = float((out[..., 0] - out[..., -1]).abs().mean().item())
        self.assertLess(click_out, 0.01)

    def test_add_loop_keyframe_bidirectional_exact_rope_alignment(self):
        from comfy.ldm.minimax.model import PackedLayout

        left_v = torch.randn(1, 24, 7, 4, 6)
        left_a = torch.randn(1, 32, 2, 37)
        right_v = torch.randn(1, 24, 12, 4, 6)
        right_a = torch.randn(1, 32, 2, 65)
        cond = [[torch.ones(1, 2, 4), {}]]
        out = add_loop_keyframe(
            cond,
            right_v,
            50,
            left_video=left_v,
            right_audio=right_a,
            guide_steps=7,
            left_audio=left_a,
            left_guide_steps=2,
        )
        kfs = out[0][1]["minimax_keyframes"]
        self.assertEqual(len(kfs), 2)
        self.assertEqual(kfs[0]["resolved_frame_index"], 17)
        self.assertEqual(kfs[0]["latent"].shape[2], 2)
        self.assertEqual(kfs[0]["audio_latent"].shape, (1, 32, 2, 8))
        self.assertEqual(kfs[1]["resolved_frame_index"], 170)
        self.assertEqual(kfs[1]["latent"].shape[2], 7)
        self.assertEqual(kfs[1]["audio_latent"].shape, (1, 32, 2, 37))

        lay = PackedLayout(text_len=16, latent_t=62, latent_h=4, latent_w=6, audio_t=352, keyframes=kfs)
        frame_tok = (4 // 2) * (6 // 2)
        va, vb, _ = next(s for s in lay.segments if s[2] == "video")
        conds = [s for s in lay.segments if s[2] == "cond"]
        self.assertEqual(len(conds), 2)
        v_t = lay.position_ids[va:vb:frame_tok, 0]
        l_t = lay.position_ids[conds[0][0]:conds[0][1]:frame_tok, 0]
        r_t = lay.position_ids[conds[1][0]:conds[1][1]:frame_tok, 0]
        self.assertLess(float((v_t[5:7] - l_t).abs().max().item()), 1e-6)
        self.assertLess(float((v_t[50:57] - r_t).abs().max().item()), 1e-6)

    def test_compute_loop_spans_routes_left_and_right_cond(self):
        from comfy.ldm.minimax.model import PackedLayout
        from pipeline.loop_guidance import _compute_loop_spans

        kfs = [
            {"resolved_frame_index": 17, "latent": torch.zeros(1, 24, 2, 4, 6), "audio_latent": torch.zeros(1, 32, 2, 8)},
            {"resolved_frame_index": 170, "latent": torch.zeros(1, 24, 7, 4, 6), "audio_latent": torch.zeros(1, 32, 2, 37)},
        ]
        lay = PackedLayout(text_len=16, latent_t=62, latent_h=4, latent_w=6, audio_t=352, keyframes=kfs)
        spans = _compute_loop_spans(lay, lead_steps=7, keep_steps=50, device=torch.device("cpu"))
        self.assertIsNotNone(spans)
        frame_tokens, q_start, q_end, ki, ci = spans
        conds = [s for s in lay.segments if s[2] == "cond"]
        va, _, _ = next(s for s in lay.segments if s[2] == "video")
        left_toks = set(range(conds[0][0], conds[0][1]))
        right_toks = set(range(conds[1][0], conds[1][1]))
        ci_set = set(ci.tolist())
        ki_set = set(ki.tolist())
        self.assertTrue(left_toks.issubset(ci_set))
        self.assertTrue(left_toks.isdisjoint(ki_set))
        self.assertTrue(right_toks.issubset(ki_set))
        self.assertTrue(right_toks.isdisjoint(ci_set))
        self.assertEqual(frame_tokens, 6)
        self.assertTrue(va < q_start < q_end)

    def test_snap_loop_keep_steps_to_av_grid(self):
        from engine.h3_grid import AV_RESONANCE_FRAMES, snap_loop_keep_steps_to_av_grid

        # Standard 17k prior frames can snap cleanly to a 51-frame resonance.
        snapped = snap_loop_keep_steps_to_av_grid(680, 50)
        self.assertEqual(snapped % 5, 0)
        self.assertEqual((680 + latent_steps_to_pixel_frames(snapped)) % AV_RESONANCE_FRAMES, 0)
        self.assertEqual(snapped, 55)  # 680 + 187 = 867 = 17 * 51

        # Off-grid prior (e.g. Wang Xi 702f = 90 + 4*153, 702 % 17 == 5) has no mod-51 solution -> unchanged.
        self.assertEqual(snap_loop_keep_steps_to_av_grid(702, 50), 50)

    def test_ring_seam_window_and_bell_masks(self):
        from pipeline.loop_ring_refine import build_ring_seam_masks, resolve_ring_seam_window

        self.assertIsNone(resolve_ring_seam_window(14))
        for body_t, exp_win in ((15, 12), (22, 22), (31, 22), (32, 32), (60, 32)):
            spec = resolve_ring_seam_window(body_t)
            self.assertIsNotNone(spec)
            self.assertEqual(spec["win_steps"], exp_win)
            self.assertEqual(spec["tail_steps"] % 5, 0)
            self.assertEqual(spec["win_steps"] % 5, 2)
            self.assertEqual(spec["tail_audio_ticks"] + spec["head_audio_ticks"], spec["win_audio_ticks"])

            vm, am = build_ring_seam_masks(
                (1, 24, spec["win_steps"], 4, 6),
                (1, 32, 2, spec["win_audio_ticks"]),
                spec,
            )
            self.assertEqual(tuple(vm.shape), (1, 1, spec["win_steps"], 4, 6))
            self.assertEqual(tuple(am.shape), (1, 1, 2, spec["win_audio_ticks"]))
            v1 = vm[0, 0, :, 0, 0]
            ll, lr, cl, cr, ts, hs, ws = (
                spec["lock_left"],
                spec["lock_right"],
                spec["core_left"],
                spec["core_right"],
                spec["tail_steps"],
                spec["head_steps"],
                spec["win_steps"],
            )
            self.assertGreater(cl, cr)
            self.assertEqual(cr, 1)
            self.assertEqual(lr, hs - 2)
            self.assertTrue(torch.all(v1[:ll] == 0.0))
            self.assertTrue(torch.all(v1[ws - lr:] == 0.0))
            self.assertTrue(torch.all(v1[ts - cl:ts + cr] == 1.0))
            # Monotonic tail ramp (0 -> 1) and 1-step head ramp ([0.5]) preventing hard-cut discontinuity
            left_ramp = v1[ll:ts - cl].tolist()
            right_ramp = v1[ts + cr:ws - lr].tolist()
            self.assertGreater(len(left_ramp), 0)
            self.assertTrue(all(0.0 < a < b < 1.0 for a, b in zip(left_ramp, left_ramp[1:])))
            self.assertEqual(len(right_ramp), 1)
            self.assertAlmostEqual(right_ramp[0], 0.5, places=6)
            a1 = am[0, 0, 0]
            self.assertEqual(float(a1[0].item()), 0.0)
            self.assertEqual(float(a1[-1].item()), 0.0)
            self.assertEqual(float(a1.max().item()), 1.0)

    def test_ring_seam_prepare_conditioning_strips_keyframes(self):
        from pipeline.loop_ring_refine import prepare_ring_conditioning

        emb = torch.randn(1, 4, 8)
        refs = [{"kind": "image", "latent_h": 4, "latent_w": 6}]
        pos = [[emb, {"minimax_keyframes": [{"resolved_frame_index": 0}], "minimax_refs": refs, "tag": "keep"}]]
        clean_pos, clean_neg = prepare_ring_conditioning(pos)
        self.assertNotIn("minimax_keyframes", clean_pos[0][1])
        self.assertEqual(clean_pos[0][1]["minimax_refs"], refs)
        self.assertEqual(clean_pos[0][1]["tag"], "keep")
        # Original conditioning dict untouched.
        self.assertIn("minimax_keyframes", pos[0][1])
        self.assertEqual(len(clean_neg), 1)
        self.assertEqual(tuple(clean_neg[0][0].shape), tuple(emb.shape))
        self.assertTrue(torch.all(clean_neg[0][0] == 0.0))

    def test_ring_seam_refine_non_destructive_and_outer_lock(self):
        from pipeline.continuation_orchestrator import unpack_av_streams
        from pipeline.loop_ring_refine import refine_closed_loop_ring_seam

        def mock_sample(model, noise, steps, cfg, sampler_name, scheduler, pos, neg, latent_image, denoise=0.0, noise_mask=None, seed=0):
            lv, la = unpack_av_streams({"samples": latent_image})
            mv, ma = unpack_av_streams({"samples": noise_mask})
            self.assertEqual(cfg, 1.0)
            self.assertGreater(denoise, 0.0)
            # Smooth center across seam + deliberately corrupt outer locked anchors to test bit-exact restore
            rv = lv.clone()
            rv[:, :, 14] = 0.5 * (lv[:, :, 14] + lv[:, :, 15])
            rv[:, :, 15] = 0.5 * (lv[:, :, 14] + lv[:, :, 15])
            rv[:, :, :5] = lv[:, :, :5] + 9.0
            rv[:, :, -15:] = lv[:, :, -15:] - 9.0
            ra = la.clone()
            ra = ra * (1.0 - ma) + 0.5 * ma
            ra[..., :5] = la[..., :5] + 7.0
            ra[..., -5:] = la[..., -5:] - 7.0
            return (rv, ra)

        for body_v_start, total_t, body_a_start, total_a in ((0, 40, 0, 226), (10, 50, 57, 283)):
            cv = torch.full((1, 24, total_t, 4, 6), 0.25)
            cv[:, :, body_v_start + 20:] = 0.85
            ca = torch.full((1, 32, 2, total_a), 0.20)
            ca[..., body_a_start + 100:] = 0.80
            cv_orig = cv.clone()
            ca_orig = ca.clone()

            out_v, out_a, info = refine_closed_loop_ring_seam(
                cv, ca,
                body_v_start=body_v_start,
                body_a_start=body_a_start,
                model=_FakeModelPatcher(),
                positive=[[torch.ones(1, 2, 4), {"minimax_keyframes": [{}]}]],
                denoise=0.45,
                steps=4,
                seed=123,
                sample_fn=mock_sample,
            )
            self.assertTrue(info["applied"])
            self.assertTrue(info["audio_refined"])
            self.assertLess(info["seam_l1_after"], info["seam_l1_before"])
            # Inputs untouched (non-destructive).
            self.assertTrue(torch.equal(cv, cv_orig))
            self.assertTrue(torch.equal(ca, ca_orig))
            # Outer locked slices bit-exact (tail[:5] and head[2:] with no +9/-9 corruption leaked).
            self.assertTrue(torch.equal(out_v[:, :, -15:-15 + 5], cv_orig[:, :, -15:-15 + 5]))
            self.assertTrue(torch.equal(out_v[:, :, body_v_start + 2:body_v_start + 17], cv_orig[:, :, body_v_start + 2:body_v_start + 17]))
            # Seam values updated.
            self.assertAlmostEqual(float(out_v[:, :, -1].mean().item()), 0.55, places=5)
            self.assertAlmostEqual(float(out_v[:, :, body_v_start].mean().item()), 0.55, places=5)
            # Audio outer locks restored.
            self.assertTrue(torch.equal(out_a[..., -85:-80], ca_orig[..., -85:-80]))
            self.assertTrue(torch.equal(out_a[..., body_a_start + 93 - 5:body_a_start + 93], ca_orig[..., body_a_start + 93 - 5:body_a_start + 93]))

    def test_lineage_decode_ring_seam_refine_uses_refined_halo(self):
        import os
        import tempfile
        from engine.clip_bin_manager import save_clip_asset
        from pipeline.continuation_orchestrator import unpack_av_streams
        from pipeline.latent_stitcher import decode_clip_bin_lineage_range
        from pipeline.loop_ring_refine import refine_closed_loop_ring_seam as real_refine

        class CapturingVideoVAE:
            def __init__(self):
                self.last_input = None

            def decode(self, samples):
                self.last_input = samples.clone()
                frames = []
                for step in range(samples.shape[2]):
                    count = 1 if step % 5 == 0 else 4
                    frames.append(samples[0, 0, step:step + 1].unsqueeze(-1).repeat(count, 1, 1, 3))
                return torch.cat(frames, dim=0)

        class CapturingAudioVAE:
            def __init__(self):
                self.last_input = None

            def decode(self, latent):
                self.last_input = latent.clone()
                return torch.ones((1, 2, latent.shape[-1] * 800), dtype=torch.float32)

        def mock_sample(model, noise, steps, cfg, sampler_name, scheduler, pos, neg, latent_image, denoise=0.0, noise_mask=None, seed=0):
            lv, la = unpack_av_streams({"samples": latent_image})
            mv, ma = unpack_av_streams({"samples": noise_mask})
            rv = torch.where(mv == 1.0, torch.full_like(lv, 0.50), lv)
            ra = torch.where(ma == 1.0, torch.full_like(la, 0.50), la)
            return (rv, ra)

        def wrapped_refine(*args, **kwargs):
            kwargs["sample_fn"] = mock_sample
            return real_refine(*args, **kwargs)

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(sys.modules, {
            "folder_paths": types.SimpleNamespace(get_output_directory=lambda: temp_dir),
        }), patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": temp_dir}):
            project = "RingRefineProj"
            v0 = torch.full((1, 24, 27, 2, 2), 0.25)
            a0 = torch.full((1, 32, 2, 150), 0.25)
            m0, *_ = save_clip_asset(v0, a0, None, project_name=project, shot_tag="Root", save_video=False)
            v1 = torch.full((1, 24, 25, 2, 2), 0.75)
            v1[:, :, :12] = v0[:, :, -12:]
            a1 = torch.full((1, 32, 2, 140), 0.75)
            a1[..., :65] = a0[..., -65:]
            m1, *_ = save_clip_asset(
                v1, a1, None, project_name=project, shot_tag="LoopEnd",
                parent_clip_id=m0.clip_id, save_video=False,
                continuation_state={"minimax_prefix_frames": 39},
                bridge_links={"prefix_frames": 39, "original_clip_id": None, "rejoin_clip_id": m0.clip_id, "bridge_rejoin_overlap_frames": 0},
            )

            v_vae, a_vae = CapturingVideoVAE(), CapturingAudioVAE()
            with patch("pipeline.latent_stitcher.refine_closed_loop_ring_seam", side_effect=wrapped_refine):
                _, _, info = decode_clip_bin_lineage_range(
                    project_name=project,
                    end_clip_id=m1.clip_id,
                    video_vae=v_vae,
                    audio_vae=a_vae,
                    use_context_halo=True,
                    ring_seam_model=_FakeModelPatcher(),
                    ring_seam_positive=[[torch.ones(1, 2, 4), {}]],
                    ring_seam_denoise=0.45,
                    ring_seam_steps=4,
                    ring_seam_seed=7,
                )

            self.assertTrue(info["closed_loop"])
            self.assertTrue(info["ring_seam_refined"])
            # Trailing halo passed to VAE (last 5 steps) must match refined head (0.50), NOT raw rj_v (0.25).
            self.assertAlmostEqual(float(v_vae.last_input[:, :, -5].mean().item()), 0.50, places=5)
            self.assertAlmostEqual(float(v_vae.last_input[:, :, 5].mean().item()), 0.50, places=5)
            # On-disk root Clip Bin asset must remain untouched (0.25).
            from engine.clip_bin_manager import load_clip_asset
            disk_v0, disk_a0, *_ = load_clip_asset(project, m0.clip_id)
            self.assertTrue(torch.all(disk_v0 == 0.25))
            self.assertTrue(torch.all(disk_a0 == 0.25))

    def test_lineage_decode_minimal_and_loop_refine_node_split(self):
        import nodes

        lin_opt = nodes.MiniMaxClipBinLineageDecodeNode.INPUT_TYPES()["optional"]
        self.assertEqual(set(lin_opt.keys()), {"audio_vae", "use_context_halo", "repair_loop_seam"})
        self.assertTrue(lin_opt["repair_loop_seam"][1]["default"])

        self.assertIn("MiniMaxClipBinLoopRefineDecode", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("MiniMaxClipBinLoopRefineDecode", nodes.NODE_DISPLAY_NAME_MAPPINGS)
        ref_cls = nodes.NODE_CLASS_MAPPINGS["MiniMaxClipBinLoopRefineDecode"]
        ref_inputs = ref_cls.INPUT_TYPES()
        self.assertEqual(
            set(ref_inputs["required"].keys()),
            {"model", "positive", "video_vae", "lineage", "refine_strength"},
        )
        self.assertEqual(
            set(ref_inputs["optional"].keys()),
            {"audio_vae", "repair_loop_seam", "seed"},
        )
        self.assertAlmostEqual(ref_inputs["required"]["refine_strength"][1]["default"], 0.55, places=5)
        self.assertTrue(ref_inputs["optional"]["repair_loop_seam"][1]["default"])

        s_a = ref_cls.IS_CHANGED(lineage="", refine_strength=0.55, seed=0)
        s_b = ref_cls.IS_CHANGED(lineage="", refine_strength=0.65, seed=0)
        s_c = ref_cls.IS_CHANGED(lineage="", refine_strength=0.55, seed=42)
        self.assertNotEqual(s_a, s_b)
        self.assertNotEqual(s_a, s_c)

    def test_two_sided_regenerate_bridge_phase2_exact_rope_and_parity(self):
        import os
        import nodes
        from comfy.ldm.minimax.model import PackedLayout

        # 1. Direct add_loop_keyframe check for regenerate bridge (keep_steps=47, right_phase=2 -> offset 3 -> step 50 / f170)
        left_v = torch.randn(1, 24, 7, 4, 6)
        left_a = torch.randn(1, 32, 2, 37)
        right_v = torch.randn(1, 24, 12, 4, 6)
        right_a = torch.randn(1, 32, 2, 65)
        out = add_loop_keyframe(
            [[torch.ones(1, 2, 4), {}]],
            right_v,
            47,
            left_video=left_v,
            right_audio=right_a,
            guide_steps=7,
            left_audio=left_a,
            left_guide_steps=2,
            right_phase=2,
        )
        kfs = out[0][1]["minimax_keyframes"]
        self.assertEqual(len(kfs), 2)
        self.assertEqual(kfs[0]["resolved_frame_index"], 17)
        self.assertEqual(kfs[0]["latent"].shape[2], 2)
        self.assertEqual(kfs[0]["audio_latent"].shape, (1, 32, 2, 8))
        self.assertEqual(kfs[1]["resolved_frame_index"], 170)
        self.assertEqual(kfs[1]["latent"].shape[2], 7)
        self.assertTrue(torch.equal(kfs[1]["latent"], right_v[:, :, 3:10]))
        self.assertEqual(kfs[1]["audio_latent"].shape, (1, 32, 2, 37))
        self.assertTrue(torch.equal(kfs[1]["audio_latent"], right_a[..., 20:57]))

        lay = PackedLayout(text_len=16, latent_t=59, latent_h=4, latent_w=6, audio_t=335, keyframes=kfs)
        frame_tok = (4 // 2) * (6 // 2)
        va, vb, _ = next(s for s in lay.segments if s[2] == "video")
        conds = [s for s in lay.segments if s[2] == "cond"]
        self.assertEqual(len(conds), 2)
        v_t = lay.position_ids[va:vb:frame_tok, 0]
        l_t = lay.position_ids[conds[0][0]:conds[0][1]:frame_tok, 0]
        r_t = lay.position_ids[conds[1][0]:conds[1][1]:frame_tok, 0]
        self.assertLess(float((v_t[5:7] - l_t).abs().max().item()), 1e-6)
        self.assertLess(float((v_t[50:57] - r_t).abs().max().item()), 1e-6)

        # 2. P1 regression: non-loop bridges (is_loop=False) stay on Original even when loop_mode="Seamless Loop"
        torch.manual_seed(33)
        v_left_hi = torch.randn(1, 24, 12, 18, 30)
        a_left = torch.randn(1, 32, 2, 65)
        v_right_hi = torch.randn(1, 24, 12, 18, 30)
        a_right = torch.randn(1, 32, 2, 65)
        ctx = {
            "samples": (v_left_hi, a_left),
            "minimax_clip_source": {"project": "BridgeP", "clip_id": "left", "has_pass2": True},
        }
        base_bridge = {
            "left_video": v_left_hi[:, :, -7:].clone(),
            "left_audio": a_left[..., -37:].clone(),
            "keep_steps": 27,
            "keep_ticks": 152,
            "keep_frames": latent_steps_to_pixel_frames(27),
            "prefix_frames": 22,
            "left_end_steps": 12,
            "left_end_frames": 39,
            "left_clip_id": "left",
            "left_has_pass2": True,
            "right_has_pass2": True,
            "rejoin_clip_id": "right",
            "is_loop": False,
            "right_video": v_right_hi.clone(),
            "right_audio": a_right.clone(),
            "right_phase": 2,
            "bridge_rejoin_overlap_frames": 22,
        }
        env = {
            "MINIMAX_LOOP_GUIDE_STEPS": "7",
            "MINIMAX_LOOP_AUDIO_GUIDE": "1",
            "MINIMAX_LOOP_LEFT_ANCHOR": "1",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(
                continuation_frames="22", loop_mode="Seamless Loop"
            )
            applier = nodes.MiniMaxPrefixCacheApplierNode()
            prep = nodes.MiniMaxSecondPassPrepareNode()
            v_tgt, a_tgt = torch.zeros(1, 24, 27, 12, 20), torch.zeros(1, 32, 2, 152)

            for orig_id in ("orig", None):
                ctx_nonloop = dict(ctx, minimax_bridge_context=dict(base_bridge, original_clip_id=orig_id))
                m1, c1, _, l1 = applier.apply_cache(
                    _FakeModelPatcher(), [[torch.zeros(1, 2, 4), {}]],
                    cache_config=cfg, context_latent=ctx_nonloop, target_latent=nodes.pack_av_latent(v_tgt, a_tgt),
                )
                m2, c2, l2, _ = prep.prepare(m1, c1, l1, upscale_factor=1.5)
                for cond, lat in ((c1, l1), (c2, l2)):
                    self.assertFalse(cond[0][1].get("minimax_keyframes"))
                    from pipeline.continuation_orchestrator import unpack_av_streams
                    vv, _ = unpack_av_streams(lat)
                    self.assertEqual(vv.shape[2], 27 + 12)  # untrimmed right frozen tail
                from pipeline.two_pass import get_model_two_pass_ctx
                self.assertEqual((get_model_two_pass_ctx(m1) or {})["loop_mode"], "Original")
                self.assertFalse(m1.model_options["transformer_options"].get(LOOP_CONVERGENCE_ACTIVE_KEY))
                self.assertFalse(m2.model_options["transformer_options"].get(LOOP_CONVERGENCE_ACTIVE_KEY))

            # 3. Same-scene loop (is_loop=True) with right_phase=2 enters Seamless Loop cleanly in Pass 1 & Pass 2
            ctx_loop = dict(ctx, minimax_bridge_context=dict(base_bridge, original_clip_id="orig", is_loop=True))
            m1, c1, _, l1 = applier.apply_cache(
                _FakeModelPatcher(), [[torch.zeros(1, 2, 4), {}]],
                cache_config=cfg, context_latent=ctx_loop, target_latent=nodes.pack_av_latent(v_tgt, a_tgt),
            )
            m2, c2, l2, _ = prep.prepare(m1, c1, l1, upscale_factor=1.5)
            for cond in (c1, c2):
                kfs_p = cond[0][1].get("minimax_keyframes") or []
                self.assertEqual(len(kfs_p), 2)
                self.assertEqual(kfs_p[0]["resolved_frame_index"], 17)
                self.assertEqual(kfs_p[0]["latent"].shape[2], 2)
                self.assertEqual(kfs_p[1]["resolved_frame_index"], latent_steps_to_pixel_frames(30))
                self.assertEqual(kfs_p[1]["latent"].shape[2], 7)
            self.assertTrue(m1.model_options["transformer_options"].get(LOOP_CONVERGENCE_ACTIVE_KEY))
            self.assertTrue(m2.model_options["transformer_options"].get(LOOP_CONVERGENCE_ACTIVE_KEY))
            cleaned = clear_all_continuation_wrappers(m2)
            self.assertFalse(cleaned.model_options["transformer_options"].get(LOOP_CONVERGENCE_ACTIVE_KEY))

    def test_trim_seamless_bridge_right_tail_grid_and_pass2_parity(self):
        import os
        import nodes
        from pipeline.continuation_orchestrator import trim_seamless_bridge_right_tail, unpack_av_streams

        rv12 = torch.randn(1, 24, 12, 4, 6)
        ra65 = torch.randn(1, 32, 2, 65)
        tv50, ta50 = trim_seamless_bridge_right_tail(50, rv12, ra65)
        self.assertEqual(tv50.shape[2], 7)
        self.assertEqual((50 + tv50.shape[2]) % 5, 2)
        self.assertEqual(ta50.shape[-1], 37)

        rv11 = torch.randn(1, 24, 11, 4, 6)
        tv52, ta52 = trim_seamless_bridge_right_tail(52, rv11, ra65)
        self.assertEqual(tv52.shape[2], 5)
        self.assertEqual((52 + tv52.shape[2]) % 5, 2)

        # End-to-end Pass 1 + Pass 2 keeps full R7+L2 guides while trimming frozen tail & using 0 slow block patches.
        torch.manual_seed(44)
        v_left_hi = torch.randn(1, 24, 12, 18, 30)
        a_left = torch.randn(1, 32, 2, 65)
        v_right_hi = torch.randn(1, 24, 12, 18, 30)
        a_right = torch.randn(1, 32, 2, 65)
        ctx = {
            "samples": (v_left_hi, a_left),
            "minimax_clip_source": {"project": "FastP", "clip_id": "left", "has_pass2": True},
        }
        ctx["minimax_bridge_context"] = {
            "left_video": v_left_hi[:, :, -7:].clone(),
            "left_audio": a_left[..., -37:].clone(),
            "keep_steps": 25,
            "keep_ticks": 142,
            "keep_frames": latent_steps_to_pixel_frames(25),
            "prefix_frames": 22,
            "left_end_steps": 12,
            "left_end_frames": 39,
            "left_clip_id": "left",
            "left_has_pass2": True,
            "right_has_pass2": True,
            "original_clip_id": "orig",
            "rejoin_clip_id": "right",
            "is_loop": True,
            "right_video": v_right_hi.clone(),
            "right_audio": a_right.clone(),
            "right_phase": 0,
            "bridge_rejoin_overlap_frames": 22,
        }
        env = {
            "MINIMAX_LOOP_GUIDE_STEPS": "7",
            "MINIMAX_LOOP_AUDIO_GUIDE": "1",
            "MINIMAX_LOOP_LEFT_ANCHOR": "1",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(
                continuation_frames="22", loop_mode="Seamless Loop"
            )
            applier = nodes.MiniMaxPrefixCacheApplierNode()
            prep = nodes.MiniMaxSecondPassPrepareNode()
            v_tgt, a_tgt = torch.zeros(1, 24, 25, 12, 20), torch.zeros(1, 32, 2, 142)
            m1, c1, _, l1 = applier.apply_cache(
                _FakeModelPatcher(), [[torch.zeros(1, 2, 4), {}]],
                cache_config=cfg, context_latent=ctx, target_latent=nodes.pack_av_latent(v_tgt, a_tgt),
            )
            m2, c2, l2, _ = prep.prepare(m1, c1, l1, upscale_factor=1.5)
            v1_out, _ = unpack_av_streams(l1)
            v2_out, _ = unpack_av_streams(l2)
            self.assertEqual(v1_out.shape[2], 32)  # keep=25 + trim_r=7 (instead of 37)
            self.assertEqual(v2_out.shape[2], 32)
            for cond in (c1, c2):
                kfs_p = cond[0][1].get("minimax_keyframes") or []
                self.assertEqual(len(kfs_p), 2)
                self.assertEqual(kfs_p[0]["latent"].shape[2], 2)
                self.assertEqual(kfs_p[1]["latent"].shape[2], 7)
                self.assertEqual(kfs_p[1]["audio_latent"].shape, (1, 32, 2, 37))
            # Zero slow LSE attention object_patches on blocks 8..47!
            self.assertEqual(len(m1.object_patches), 0)
            self.assertEqual(len(m2.object_patches), 0)
            self.assertIsNotNone(m1.model_options["transformer_options"].get("optimized_attention_override"))
            self.assertIsNotNone(m2.model_options["transformer_options"].get("optimized_attention_override"))

    def test_comfy_kitchen_container_function_preserved_and_steered(self):
        class DummyContainer:
            __slots__ = ("tensor",)

            def __init__(self, tensor):
                self.tensor = tensor

            def peek(self):
                if self.tensor is None:
                    raise RuntimeError("already consumed")
                return self.tensor

            def take(self):
                t = self.peek()
                self.tensor = None
                return t

        layout = types.SimpleNamespace(
            seq_len=17,
            signature=(4, 13, 2, 2, 10),
            segments=[(0, 4, "text"), (4, 17, "video")],
        )
        q = torch.ones(1, 2, 17, 4)
        k_in = torch.ones(1, 2, 17, 4)
        v = torch.ones(1, 2, 17, 4)

        # Case 1: ModelAttentionBackend("comfy kitchen attention") override with container_function
        seen = {}

        def fake_ck_containers(qc, kc, vc, heads, *args, **kwargs):
            seen["qc"] = qc
            seen["kc"] = kc
            seen["vc"] = vc
            seen["k_val"] = kc.peek().clone()
            return vc.take()

        def prev_ck_override(func, fq, fk, fv, heads, *args, **kwargs):
            return func(fq, fk, fv, heads, *args, **kwargs)

        prev_ck_override.container_function = fake_ck_containers

        mp1 = _FakeModelPatcher(n_blocks=36)
        mp1.model_options["transformer_options"]["optimized_attention_override"] = prev_ck_override
        patched1 = attach_loop_convergence_wrapper(
            mp1, lead_steps=3, keep_steps=10, strength=1.50, block_range=(8, 30), lighting_balance=1.60
        )
        ov1 = patched1.model_options["transformer_options"]["optimized_attention_override"]
        self.assertTrue(hasattr(ov1, "container_function"))

        # Structural block 12
        topts_s = {
            "minimax_h3_layout": layout,
            "block_index": 12,
            LOOP_CONVERGENCE_ACTIVE_KEY: True,
            LOOP_SIGMA_VALUE_KEY: 0.95,
        }
        qc, kc, vc = DummyContainer(q), DummyContainer(k_in), DummyContainer(v)
        ov1.container_function(qc, kc, vc, 2, skip_reshape=True, transformer_options=topts_s)
        self.assertIs(seen["qc"], qc)
        self.assertIsInstance(seen["kc"], DummyContainer)
        self.assertIsNotNone(seen["qc"].peek())
        self.assertIsNotNone(seen["kc"].peek())
        self.assertTrue(torch.all(k_in == 1.0))  # CPU input untouched (cloned)
        self.assertAlmostEqual(float(seen["k_val"][:, :, 14:17].mean().item()), 1.08, places=5)
        self.assertAlmostEqual(float(seen["k_val"][:, :, 4:7].mean().item()), 1.0 / 1.05, places=5)
        self.assertTrue(torch.all(seen["k_val"][:, :, :4] == 1.0))
        self.assertTrue(torch.all(seen["k_val"][:, :, 7:14] == 1.0))

        # Lighting block 31
        topts_l = {
            "minimax_h3_layout": layout,
            "block_index": 31,
            LOOP_CONVERGENCE_ACTIVE_KEY: True,
            LOOP_SIGMA_VALUE_KEY: 0.95,
        }
        ov1.container_function(DummyContainer(q), DummyContainer(k_in), DummyContainer(v), 2, skip_reshape=True, transformer_options=topts_l)
        self.assertAlmostEqual(float(seen["k_val"][:, :, 14:17].mean().item()), 1.072, places=5)
        self.assertAlmostEqual(float(seen["k_val"][:, :, 4:7].mean().item()), 1.0 / 1.048, places=5)

        # Non-target block 2
        topts_n = {
            "minimax_h3_layout": layout,
            "block_index": 2,
            LOOP_CONVERGENCE_ACTIVE_KEY: True,
            LOOP_SIGMA_VALUE_KEY: 0.95,
        }
        kc_noop = DummyContainer(k_in)
        ov1.container_function(DummyContainer(q), kc_noop, DummyContainer(v), 2, skip_reshape=True, transformer_options=topts_n)
        self.assertIs(seen["kc"], kc_noop)
        self.assertTrue(torch.equal(seen["k_val"], k_in))

        # Cleanup restores prev_ck_override and its container_function
        cleaned1 = clear_loop_convergence_patches(patched1)
        restored = cleaned1.model_options["transformer_options"]["optimized_attention_override"]
        self.assertIs(restored, prev_ck_override)
        self.assertIs(getattr(restored, "container_function", None), fake_ck_containers)

        # Case 2: Global --use-ck-attention (prev_override=None, optimized_attention.container_function set)
        global_seen = {}

        def fake_global_containers(qc, kc, vc, heads, *args, **kwargs):
            global_seen["kc"] = kc
            global_seen["k_val"] = kc.peek().clone()
            return vc.take()

        def fake_opt_attn(fq, fk, fv, heads, *args, **kwargs):
            return fv

        fake_opt_attn.container_function = fake_global_containers
        fake_attn_mod = types.SimpleNamespace(optimized_attention=fake_opt_attn)
        fake_modules = types.SimpleNamespace(attention=fake_attn_mod)
        fake_ldm = types.SimpleNamespace(modules=fake_modules)
        fake_comfy = types.SimpleNamespace(ldm=fake_ldm)
        with patch.dict(sys.modules, {
            "comfy": fake_comfy,
            "comfy.ldm": fake_ldm,
            "comfy.ldm.modules": fake_modules,
            "comfy.ldm.modules.attention": fake_attn_mod,
        }):
            mp2 = _FakeModelPatcher(n_blocks=36)
            patched2 = attach_loop_convergence_wrapper(
                mp2, lead_steps=3, keep_steps=10, strength=1.50, block_range=(8, 30), lighting_balance=1.60
            )
            ov2 = patched2.model_options["transformer_options"]["optimized_attention_override"]
            self.assertTrue(hasattr(ov2, "container_function"))
            ov2.container_function(DummyContainer(q), DummyContainer(k_in), DummyContainer(v), 2, skip_reshape=True, transformer_options=topts_s)
            self.assertAlmostEqual(float(global_seen["k_val"][:, :, 14:17].mean().item()), 1.08, places=5)
            self.assertAlmostEqual(float(global_seen["k_val"][:, :, 4:7].mean().item()), 1.0 / 1.05, places=5)

            # Case 3: prev_override WITHOUT container_function (e.g. Sol-Attn) while global HAS it -> must NOT bypass prev_override
            def prev_sol_override(func, fq, fk, fv, heads, *args, **kwargs):
                return func(fq, fk, fv, heads, *args, **kwargs)

            mp3 = _FakeModelPatcher(n_blocks=36)
            mp3.model_options["transformer_options"]["optimized_attention_override"] = prev_sol_override
            patched3 = attach_loop_convergence_wrapper(
                mp3, lead_steps=3, keep_steps=10, strength=1.50, block_range=(8, 30), lighting_balance=1.60
            )
            ov3 = patched3.model_options["transformer_options"]["optimized_attention_override"]
            self.assertFalse(hasattr(ov3, "container_function"))

    def test_non_root_closed_loop_lead_halo_uses_loop_tail_not_prior_clip(self):
        import os
        import tempfile
        from engine.clip_bin_manager import save_clip_asset
        from pipeline.latent_stitcher import decode_clip_bin_lineage_range

        class CapturingVideoVAE:
            def __init__(self):
                self.last_input = None

            def decode(self, samples):
                self.last_input = samples.clone()
                frames = []
                for step in range(samples.shape[2]):
                    count = 1 if step % 5 == 0 else 4
                    frames.append(samples[0, 0, step:step + 1].unsqueeze(-1).repeat(count, 1, 1, 3))
                return torch.cat(frames, dim=0)

        class CapturingAudioVAE:
            def __init__(self):
                self.last_input = None

            def decode(self, latent):
                self.last_input = latent.clone()
                # Preserve latent magnitude in decoded waveform so lead halo value is verifiable.
                return latent[:, :1, 0, :].repeat_interleave(800, dim=-1).expand(1, 2, -1).clone()

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(sys.modules, {
            "folder_paths": types.SimpleNamespace(get_output_directory=lambda: temp_dir),
        }), patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": temp_dir}):
            project = "NonRootLoopProj"
            # Clip0 (prior outside loop): 0.10 (25 steps = 85f)
            v0 = torch.full((1, 24, 25, 2, 2), 0.10)
            a0 = torch.full((1, 32, 2, 142), 0.10)
            m0, *_ = save_clip_asset(v0, a0, None, project_name=project, shot_tag="Prior", save_video=False)

            # Clip1 (loop start): 0.40, inherits 15 steps (51f, phase-0 aligned) from Clip0 -> visible 10 steps (34f)
            v1 = torch.full((1, 24, 25, 2, 2), 0.40)
            v1[:, :, :15] = v0[:, :, -15:]
            a1 = torch.full((1, 32, 2, 142), 0.40)
            a1[..., :85] = a0[..., -85:]
            m1, *_ = save_clip_asset(
                v1, a1, None, project_name=project, shot_tag="LoopStart",
                parent_clip_id=m0.clip_id, save_video=False,
                continuation_state={"minimax_prefix_frames": 51},
            )

            # Clip2 (loop end, rejoins Clip1): 0.80, inherits 10 steps (34f) from Clip1
            v2 = torch.full((1, 24, 20, 2, 2), 0.80)
            v2[:, :, :10] = v1[:, :, -10:]
            a2 = torch.full((1, 32, 2, 113), 0.80)
            a2[..., :57] = a1[..., -57:]
            m2, *_ = save_clip_asset(
                v2, a2, None, project_name=project, shot_tag="LoopEnd",
                parent_clip_id=m1.clip_id, save_video=False,
                continuation_state={"minimax_prefix_frames": 34},
                bridge_links={"prefix_frames": 34, "original_clip_id": None, "rejoin_clip_id": m1.clip_id, "bridge_rejoin_overlap_frames": 0},
            )

            v_vae, a_vae = CapturingVideoVAE(), CapturingAudioVAE()
            _, _, info = decode_clip_bin_lineage_range(
                project_name=project,
                start_clip_id=m1.clip_id,
                end_clip_id=m2.clip_id,
                video_vae=v_vae,
                audio_vae=a_vae,
                use_context_halo=True,
                repair_loop_seam=True,
            )
            self.assertTrue(info["closed_loop"])
            # Lead 5 video halo steps immediately before visible step 0 MUST come from Clip2 tail (0.80), NOT Clip0 (0.10)!
            self.assertTrue(torch.allclose(v_vae.last_input[:, :, :5], torch.full_like(v_vae.last_input[:, :, :5], 0.80)))
            # Visible step 0 is the first non-prefix step of Clip1 (0.40).
            self.assertTrue(torch.allclose(v_vae.last_input[:, :, 5:6], torch.full_like(v_vae.last_input[:, :, 5:6], 0.40)))
            # Lead audio halo ticks immediately before visible audio MUST come from Clip2 tail (0.80), NOT Clip0 (0.10)!
            lead_a_ticks = int(round(17 * 40 / 24))  # 28 ticks for 5-step (17f) lead halo
            self.assertTrue(torch.allclose(a_vae.last_input[..., :lead_a_ticks], torch.full_like(a_vae.last_input[..., :lead_a_ticks], 0.80)))
            self.assertTrue(torch.allclose(a_vae.last_input[..., lead_a_ticks:lead_a_ticks + 1], torch.full_like(a_vae.last_input[..., lead_a_ticks:lead_a_ticks + 1], 0.40)))

    def test_clip_bin_pass2_upgrade_restores_seamless_loop_and_trims_cleanly(self):
        import os
        import tempfile
        import nodes
        from engine.clip_bin_manager import save_clip_asset
        from pipeline.continuation_orchestrator import unpack_av_streams

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(sys.modules, {
            "folder_paths": types.SimpleNamespace(get_output_directory=lambda: temp_dir),
        }), patch.dict(os.environ, {"MINIMAX_CLIP_BIN_DIR": temp_dir}):
            project = "Pass2LoopUpgradeProj"
            v1 = torch.randn(1, 24, 25, 12, 20)
            a1 = torch.randn(1, 32, 2, 142)
            m1, *_ = save_clip_asset(v1, a1, None, project_name=project, shot_tag="Root", save_video=False)

            v2 = torch.randn(1, 24, 25, 8, 12)
            a2 = torch.randn(1, 32, 2, 142)
            m2, *_ = save_clip_asset(
                v2, a2, None, project_name=project, shot_tag="LoopEnd",
                parent_clip_id=m1.clip_id, save_video=False,
                parent_end_steps=25, parent_end_frames=85,
                continuation_state={"minimax_prefix_frames": 22, "minimax_prefix_audio_ticks": 37},
                bridge_links={
                    "prefix_frames": 22,
                    "original_clip_id": None,
                    "rejoin_clip_id": m1.clip_id,
                    "bridge_rejoin_overlap_frames": 0,
                },
            )

            cfg, = nodes.MiniMaxPrefixCacheConfigNode().create_config(
                continuation_frames="22", loop_mode="Seamless Loop"
            )
            meta_dict = {
                "parent_clip_id": m1.clip_id,
                "link_type": "continue",
                "parent_end_steps": 25,
                "parent_end_frames": 85,
                "minimax_prefix_frames": 22,
                "minimax_prefix_audio_ticks": 37,
                "bridge_rejoin_clip_id": m1.clip_id,
                "bridge_rejoin_overlap_frames": 0,
            }
            br_ctx = nodes._build_pass2_ctx_from_clip(project, m2.clip_id, v2, meta_dict, cfg=cfg)
            self.assertTrue(br_ctx["is_loop"])
            self.assertEqual(br_ctx["loop_mode"], "Seamless Loop")
            self.assertTrue(br_ctx["use_loop_keyframe"])
            self.assertTrue(br_ctx["append_right_for_pass2"])

            from pipeline.two_pass import set_model_two_pass_ctx
            m_upg = set_model_two_pass_ctx(_FakeModelPatcher(n_blocks=36), br_ctx)
            prep = nodes.MiniMaxSecondPassPrepareNode()
            out_m, out_c, out_l, _ = prep.prepare(
                m_upg,
                [[torch.zeros(1, 2, 4), {}]],
                nodes.pack_av_latent(v2, a2),
                upscale_factor=1.5,
            )
            out_v, out_a = unpack_av_streams(out_l)
            out_vm, _ = unpack_av_streams({"samples": out_l["noise_mask"]})
            self.assertEqual(out_v.shape[2], 32)  # keep=25 + right=7 (% 5 == 2)
            self.assertEqual(out_a.shape[-1], int(round(latent_steps_to_pixel_frames(32) * 40 / 24)))
            self.assertEqual(out_l["minimax_bridge"]["keep_steps"], 25)
            self.assertEqual(out_l["minimax_bridge"]["keep_ticks"], 142)
            self.assertTrue(torch.all(out_vm[:, :, :7] == 0.0))
            self.assertTrue(torch.all(out_vm[:, :, 25:] == 0.0))
            kfs = out_c[0][1].get("minimax_keyframes") or []
            self.assertEqual(len(kfs), 2)
            self.assertEqual(kfs[0]["latent"].shape[2], 2)
            self.assertEqual(kfs[1]["latent"].shape[2], 7)
            self.assertTrue(out_m.model_options["transformer_options"].get(LOOP_CONVERGENCE_ACTIVE_KEY))

    def test_v211_loop_routing_and_wsola_slice_parity(self):
        from engine.clip_frames import _is_pass2_boundary
        from pipeline.loop_seam import blend_loop_audio

        # 1. MiniMaxLoopTakeSelector is treated as a Pass-2 boundary so pass1_only never drops take selection
        self.assertTrue(_is_pass2_boundary({"class_type": "MiniMaxLoopTakeSelector"}))

        # 2. Local-cand WSOLA blend produces finite exact-period output and keeps interior bit-exact
        sr = 32000
        t = torch.arange(sr * 2, dtype=torch.float32) / float(sr)
        wav = torch.sin(2.0 * math.pi * 220.0 * t).unsqueeze(0).unsqueeze(0).repeat(1, 2, 1)
        start, end = 16000, 48000
        out = blend_loop_audio(wav, start, end, sr)
        self.assertEqual(tuple(out.shape), (1, 2, end - start))
        self.assertTrue(bool(torch.isfinite(out).all()))
        radius = round(0.04 * sr)
        self.assertTrue(torch.equal(out[..., radius:-radius], wav[..., start + radius:end - radius]))


if __name__ == "__main__":
    unittest.main()
