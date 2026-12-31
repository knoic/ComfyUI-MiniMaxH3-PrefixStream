"""Unit tests for v2.10.0 anti-degradation upgrades:
- Deep Split-Anchor Joint-AV Attention & Body-Only Tail Value Cleansing
- Exact block_index routing (TokenRefiner immune, blocks 46-47 covered)
- v7 Full-Trajectory Manifold Closure (eigen-floor, cross-subspace, p0..p4, chroma, pullback guard)
- Quiet-pause persistent narrowband tonal whine suppressor (active speech bit-exact)
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from pipeline.audio_stabilizer import stabilize_audio_waveform, suppress_quiet_tonal_whine
from pipeline.midblock_attn_sink import (
    attach_midblock_attn_sink_wrapper,
    cleanse_tail_values_on_manifold,
    split_ref_and_audio_segments,
)
from pipeline.one_take_guard import (
    DEFAULT_OT_ID_BLOCKS,
    ONETAKE_INVARIANT_WRAPPER_KEY,
    _get_subspace_ops,
    apply_scene_invariant_onetake_guard,
    attach_onetake_invariant_guard_wrapper,
    attach_onetake_seam_identity_attn_wrapper,
)
from pipeline.root_ref2a import has_active_speech
from pipeline.v7_manifold_closure import apply_v7_manifold_closure


class _DummyPatcher:
    def __init__(self):
        self.model_options = {"transformer_options": {}}
        self._wrappers = {}

    def clone(self):
        c = _DummyPatcher()
        c.model_options = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in self.model_options.items()
        }
        c._wrappers = {k: dict(v) for k, v in self._wrappers.items()}
        return c

    def add_wrapper_with_key(self, key, name, fn):
        self._wrappers.setdefault(key, {})[name] = fn

    def remove_wrappers_with_key(self, key, name):
        self._wrappers.get(key, {}).pop(name, None)


def test_split_ref_and_audio_segments_separates_char_ref2v_and_ref2a():
    layout = SimpleNamespace(
        signature=(16, 16, 8, 8, 32),
        segments=[
            (0, 16, "text"),
            (16, 40, "ref_img"),   # external char sheet (24 != 16 frame_tokens)
            (40, 152, "ref_img"),  # same-scene Ref2V (7 * 16 = 112)
            (152, 232, "ref_audio"),
            (232, 296, "audio"),
            (296, 552, "video"),
        ],
    )
    char_i, r2v_i, r2a_i = split_ref_and_audio_segments(layout, frame_tokens=16, device=torch.device("cpu"))
    assert char_i is not None and int(char_i[0]) == 16 and int(char_i[-1]) == 39
    assert r2v_i is not None and int(r2v_i[0]) == 40 and int(r2v_i[-1]) == 151
    assert r2a_i is not None and int(r2a_i[0]) == 152 and int(r2a_i[-1]) == 231


def test_cleanse_tail_values_on_manifold_pulls_matched_tokens_without_mutating_v():
    torch.manual_seed(0)
    k = torch.randn(1, 2, 40, 16)
    v = torch.randn(1, 2, 40, 16)
    r2v_i = torch.arange(0, 16)
    ci_tail = torch.arange(20, 28)
    # Make tail keys strongly match r2v keys
    k[:, :, ci_tail] = k[:, :, :8] + 0.01 * torch.randn(1, 2, 8, 16)
    v_orig = v.clone()
    v_clean = cleanse_tail_values_on_manifold(k, v, r2v_i, ci_tail, tau=0.65, beta=0.50)
    assert torch.equal(v, v_orig)
    dist_before = (v[:, :, ci_tail] - v[:, :, :8]).norm().item()
    dist_after = (v_clean - v[:, :, :8]).norm().item()
    assert dist_after < dist_before * 0.65


def test_unified_split_av_exact_block_index_ignores_token_refiner_and_hits_block_47():
    torch.manual_seed(42)
    patcher = _DummyPatcher()
    patched = attach_midblock_attn_sink_wrapper(
        patcher, prefix_steps=6, enabled=True, unified_split_av=True,
    )
    ov = patched.model_options["transformer_options"]["optimized_attention_override"]

    # seq: text(8) + char(10) + ref2v(3*4=12) + ref_audio(8) + audio(24) + video(12*4=48) = 110
    layout = SimpleNamespace(
        signature=(8, 12, 4, 4, 12),
        segments=[
            (0, 8, "text"),
            (8, 18, "ref_img"),
            (18, 30, "ref_img"),
            (30, 38, "ref_audio"),
            (38, 62, "audio"),
            (62, 110, "video"),
        ],
    )
    called_fallback = []

    def dummy_fn(q, k, v, heads, **kw):
        called_fallback.append(q.shape[2])
        return torch.zeros_like(q)

    # 1. TokenRefiner call (no block_index, short text sequence) must fall back cleanly
    q_txt = torch.randn(1, 4, 8, 16)
    ov(
        dummy_fn, q_txt, q_txt, q_txt, 4, skip_reshape=True, skip_output_reshape=True,
        transformer_options={"minimax_h3_ref_lighting_active": True, "minimax_h3_layout": layout},
    )
    assert called_fallback == [8]

    # 2. Exact block_index=47 must execute split-AV rebalancing (NOT fall back) and keep prefix bit-exact
    q = torch.randn(1, 4, 110, 16)
    k = torch.randn(1, 4, 110, 16)
    v = torch.randn(1, 4, 110, 16)
    out = ov(
        dummy_fn, q, k, v, 4, skip_reshape=True, skip_output_reshape=True,
        transformer_options={
            "block_index": 47,
            "minimax_h3_ref_lighting_active": True,
            "minimax_h3_layout": layout,
        },
    )
    assert len(called_fallback) == 1  # block 47 ran fused LSE path, not fallback!
    assert out.shape == (1, 4, 110, 16)
    assert torch.isfinite(out).all()


def test_v7_manifold_closure_preserves_prefix_and_bypasses_pullback():
    torch.manual_seed(7)
    r = torch.randn(1, 24, 25, 8, 8)
    x = r.clone()
    # Inject covariance collapse/inflation + drift on generated body [12:]
    x[:, :, 12:] = r[:, :, 12:] * 0.72 + 0.05 * torch.randn_like(r[:, :, 12:])
    out, st = apply_v7_manifold_closure(x, r, prefix_steps=12)
    assert st["v7_applied"] is True
    assert torch.equal(out[:, :, :12], x[:, :, :12])  # Prefix bit-exact!
    assert torch.isfinite(out).all()

    # Extreme scene cut / pullback must auto-bypass
    x_cut = x.clone()
    x_cut[:, :, 12:] = x[:, :, 12:] + 2.5
    out_cut, st_cut = apply_v7_manifold_closure(x_cut, r, prefix_steps=12)
    assert st_cut["v7_applied"] is False
    assert torch.equal(out_cut, x_cut)


def test_quiet_tonal_whine_notch_crushes_pause_carrier_and_preserves_speech():
    sr = 32000
    t = torch.arange(sr * 4, dtype=torch.float32) / sr
    # 0..2s active speech-like signal (RMS ~ 0.12), 2..4s quiet pause with 3144 Hz tonal carrier!
    speech = 0.15 * torch.sin(2.0 * math.pi * 240.0 * t) + 0.08 * torch.sin(2.0 * math.pi * 1200.0 * t)
    speech[sr * 2 :] = 0.0
    torch.manual_seed(3)
    noise_floor = 0.0005 * torch.randn_like(t)
    whine = 0.003 * torch.sin(2.0 * math.pi * 3144.0 * t)
    whine[: sr * 2] = 0.0
    wav = (speech + noise_floor + whine).view(1, 1, -1)

    cleaned = suppress_quiet_tonal_whine(wav, sample_rate=sr)
    # Active speech interior (0.3s..1.7s) must be bit-exact untouched!
    sp_diff = (cleaned[0, 0, int(0.3 * sr) : int(1.7 * sr)] - wav[0, 0, int(0.3 * sr) : int(1.7 * sr)]).abs().max().item()
    assert sp_diff == 0.0

    # Pause 3144 Hz carrier power must be heavily attenuated (> 85% power drop)
    p_before = torch.fft.rfft(wav[0, 0, int(2.3 * sr) : int(3.7 * sr)]).abs().pow(2)
    p_after = torch.fft.rfft(cleaned[0, 0, int(2.3 * sr) : int(3.7 * sr)]).abs().pow(2)
    assert float(p_after.max() / p_before.max()) < 0.15

    # Integrated inside stabilize_audio_waveform(suppress_pause_hiss=True)
    full = stabilize_audio_waveform(wav, sample_rate=sr, suppress_pause_hiss=True)
    assert full.shape == wav.shape and torch.isfinite(full).all()


def test_onetake_scene_invariant_guard_preserves_prefix_and_global_color():
    torch.manual_seed(11)
    r = torch.randn(1, 24, 25, 10, 10)
    # Completely different scene color/mean (+2.0 shift in every channel!) + temporal boil
    x = torch.randn(1, 24, 25, 10, 10) + 2.0
    x[:, :, 12::2] += 0.35 * torch.randn_like(x[:, :, 12::2])
    out, st = apply_scene_invariant_onetake_guard(x, r, prefix_steps=12)
    assert st["ot_inv_applied"] is True
    assert torch.equal(out[:, :, :12], x[:, :, :12])  # Prefix bit-exact!
    # Strictly zero global mean/color shift across scenes (scene-invariant!)
    mean_shift = (out[:, :, 12:].mean(dim=(2, 3, 4)) - x[:, :, 12:].mean(dim=(2, 3, 4))).abs().max().item()
    assert mean_shift < 1e-4

    # Exact texture-complexity scale invariance (0.4x sky -> 4.0x dense forest must NOT be softened/sharpened!)
    for scale_x in (0.4, 2.5, 4.0):
        xs = torch.randn(1, 24, 25, 16, 16) * scale_x
        os_, _ = apply_scene_invariant_onetake_guard(
            xs, r, prefix_steps=12, boil21_strength=0.0, rgb_boil_strength=0.0
        )
        rel_diff = (os_[:, :, 12:] - xs[:, :, 12:]).norm() / xs[:, :, 12:].norm()
        assert float(rel_diff) < 0.02, f"scale_x={scale_x} distorted by {float(rel_diff):.4f}"


def test_onetake_seam_continuity_and_ac_identity_attention():
    torch.manual_seed(19)
    patcher = _DummyPatcher()
    patched = attach_onetake_seam_identity_attn_wrapper(patcher, prefix_steps=6, enabled=True)
    ov = patched.model_options["transformer_options"]["optimized_attention_override"]
    layout = SimpleNamespace(
        signature=(8, 12, 4, 4, 12),
        segments=[
            (0, 8, "text"),
            (8, 18, "ref_img"),    # external char sheet
            (18, 26, "ref_audio"), # One-Take voice-safe Ref2A
            (26, 50, "audio"),
            (50, 98, "video"),     # 12 steps * 4 tokens
        ],
    )
    q = torch.randn(1, 4, 98, 16)
    k = torch.randn(1, 4, 98, 16)
    v = torch.randn(1, 4, 98, 16)
    # Block 10 (seam lock) and Block 36 (AC identity + Ref2A) must both run fused LSE cleanly
    for b_idx in (10, 36):
        out = ov(
            lambda *a, **kw: torch.zeros_like(q),
            q, k, v, 4, skip_reshape=True, skip_output_reshape=True,
            transformer_options={"block_index": b_idx, "minimax_h3_layout": layout},
        )
        assert out.shape == q.shape and torch.isfinite(out).all()


def test_has_active_speech_distinguishes_voice_from_flat_ambience():
    torch.manual_seed(5)
    # Flat low-modulation ambient noise -> False
    flat_amb = 0.05 * torch.randn(1, 32, 2, 120)
    assert has_active_speech(flat_amb) is False
    # Speech-like modulated bursts + quiet pauses -> True
    speech_lat = 0.05 * torch.randn(1, 32, 2, 120)
    speech_lat[..., 20:90] = 1.2 * torch.randn(1, 32, 2, 70)
    assert has_active_speech(speech_lat) is True


def test_quiet_tonal_whine_crushes_multibin_cluster_in_short_pause_and_spares_white_noise():
    sr = 32000
    t = torch.arange(sr * 4, dtype=torch.float32) / sr
    # Speech with a short 200ms inter-sentence pause [2.00s..2.20s] containing a 3100+3250 Hz cluster
    speech = 0.14 * torch.sin(2.0 * math.pi * 240.0 * t) + 0.07 * torch.sin(2.0 * math.pi * 1200.0 * t)
    p0, p1 = int(2.00 * sr), int(2.20 * sr)
    speech[p0:p1] = 0.0
    torch.manual_seed(17)
    noise_floor = 0.0005 * torch.randn_like(t)
    cluster = 0.003 * (torch.sin(2.0 * math.pi * 3100.0 * t) + torch.sin(2.0 * math.pi * 3250.0 * t))
    cluster[:p0] = 0.0
    cluster[p1:] = 0.0
    wav = (speech + noise_floor + cluster).view(1, 1, -1)

    cleaned = suppress_quiet_tonal_whine(wav, sample_rate=sr)
    # Active speech interior away from pause edges must remain bit-exact
    sp_left = (cleaned[0, 0, int(0.3 * sr) : int(1.7 * sr)] - wav[0, 0, int(0.3 * sr) : int(1.7 * sr)]).abs().max().item()
    sp_right = (cleaned[0, 0, int(2.5 * sr) : int(3.7 * sr)] - wav[0, 0, int(2.5 * sr) : int(3.7 * sr)]).abs().max().item()
    assert sp_left == 0.0 and sp_right == 0.0

    # Short pause multi-bin cluster power must drop sharply (> 90% drop)
    mid0, mid1 = int(2.06 * sr), int(2.14 * sr)
    p_before = torch.fft.rfft(wav[0, 0, mid0:mid1]).abs().pow(2)
    p_after = torch.fft.rfft(cleaned[0, 0, mid0:mid1]).abs().pow(2)
    assert float(p_after.max() / p_before.max()) < 0.10

    # Pure flat white-noise pause must remain 0.0 bit-exact
    wn_pause = 0.002 * torch.randn_like(t)
    wav_wn = (speech + wn_pause).view(1, 1, -1)
    cleaned_wn = suppress_quiet_tonal_whine(wav_wn, sample_rate=sr)
    assert float((cleaned_wn - wav_wn).abs().max().item()) == 0.0


def test_v7_eigen_upper_cap_false_leaves_inflated_modes_and_lifts_collapsed():
    torch.manual_seed(23)
    r = torch.randn(1, 24, 25, 10, 10)
    # Test 1: purely inflated body (eigenvalues > 1.5) with eigen_upper_cap=False -> exact zero eigen delta
    x_hi = r.clone()
    x_hi[:, :, 12:] = r[:, :, 12:] * 1.4
    out_hi, st_hi = apply_v7_manifold_closure(
        x_hi, r, prefix_steps=12,
        eigen_strength=1.0, eigen_upper_cap=False,
        cross_strength=0.0, p0_p4_strength=0.0, rgb_boil_strength=0.0, chroma_strength=0.0,
        slope_guard_strength=0.0, chroma_field_strength=0.0, y_std_cap_strength=0.0, cbcr_cross_strength=0.0,
    )
    assert st_hi["v7_applied"] is True
    assert float((out_hi - x_hi).abs().max().item()) < 1e-4

    # Test 2: moderately collapsed body (lam ~ 0.64) with eigen_upper_cap=False -> still lifted!
    x_lo = r.clone()
    x_lo[:, :, 12:] = r[:, :, 12:] * 0.80
    out_lo, st_lo = apply_v7_manifold_closure(
        x_lo, r, prefix_steps=12,
        eigen_strength=1.0, eigen_upper_cap=False,
        cross_strength=0.0, p0_p4_strength=0.0, rgb_boil_strength=0.0, chroma_strength=0.0,
        slope_guard_strength=0.0, chroma_field_strength=0.0, y_std_cap_strength=0.0, cbcr_cross_strength=0.0,
    )
    assert st_lo["v7_applied"] is True
    assert float(out_lo[:, :, 12:].std().item()) > float(x_lo[:, :, 12:].std().item())


def test_onetake_exact_pinv_roundtrip_and_id_blocks():
    _, _, f_mat, p_mat = _get_subspace_ops(torch.device("cpu"))
    err = float((p_mat @ f_mat - torch.eye(3)).abs().max().item())
    assert err < 1e-5, f"expected exact pinv(F), got max err {err:.2e}"
    assert 14 not in DEFAULT_OT_ID_BLOCKS and 18 not in DEFAULT_OT_ID_BLOCKS
    assert 22 in DEFAULT_OT_ID_BLOCKS and 47 in DEFAULT_OT_ID_BLOCKS


def test_onetake_invariant_wrapper_skips_early_steps_and_applies_outer_preserving_prefix():
    torch.manual_seed(31)
    ref = torch.randn(1, 24, 25, 10, 10)
    patcher = _DummyPatcher()
    patched = attach_onetake_invariant_guard_wrapper(patcher, ref_video=ref, prefix_steps=12, enabled=True)
    dm_wrap = patched._wrappers["diffusion_model"][ONETAKE_INVARIANT_WRAPPER_KEY]
    outer_wrap = patched._wrappers["outer_sample"][ONETAKE_INVARIANT_WRAPPER_KEY]

    # Early layout steps (sigma = 0.984, 0.960, 0.923, 0.858 > 0.75) must be bit-exact no-ops
    sigmas = torch.tensor([1.0, 0.984, 0.960, 0.923, 0.858, 0.706, 0.207, 0.0], dtype=torch.float32)
    sampler = SimpleNamespace(sampler_function=SimpleNamespace(__name__="sample_euler"))
    x_in = torch.randn(1, 24, 25, 10, 10)
    v_raw = torch.randn(1, 24, 25, 10, 10)
    x_final = ref.clone()
    x_final[:, :, 12:] = torch.randn(1, 24, 13, 10, 10)
    x_final[:, :, 12::2] += 0.35 * torch.randn_like(x_final[:, :, 12::2])

    early_diffs = []
    late_diffs = []

    def _exec(noise, latent_image, smplr, sg, *args, **kwargs):
        for s_val in (0.984, 0.960, 0.923, 0.858, 0.706, 0.207):
            out = dm_wrap(lambda *a, **kw: [v_raw.clone()], [x_in.clone()], torch.tensor([s_val * 1000.0]), None, {})
            d = float((out[0] - v_raw).abs().max().item())
            if s_val > 0.75:
                early_diffs.append(d)
            else:
                late_diffs.append(d)
        return x_final.clone()

    outer_out = outer_wrap(_exec, None, x_final, sampler, sigmas)
    assert all(d == 0.0 for d in early_diffs), f"early steps perturbed: {early_diffs}"
    assert any(d > 0.0 for d in late_diffs), f"expected late steps (sigma<=0.75) to apply: {late_diffs}"
    assert torch.equal(outer_out[:, :, :12], x_final[:, :, :12])
    assert float((outer_out[:, :, 12:] - x_final[:, :, 12:]).abs().max().item()) > 0.0

