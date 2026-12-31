"""Unit tests for mass-matched Paired-KV soft cleansing and zero-NFE tail overshoot filter."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.midblock_attn_sink import (
    _split_av_rebalance_group,
    cleanse_tail_kv_soft_on_manifold,
)
from engine.continuation_state import TAIL_OVERSHOOT_KEY, decode_state, encode_state
from pipeline.tail_overshoot_filter import (
    TAIL_OVERSHOOT_RESTORE_KEY,
    TAIL_OVERSHOOT_WRAPPER_KEY,
    TailForecastBuffer,
    attach_latest_tail_overshoot_if_matching,
    attach_prefix_restore_outer_wrapper,
    attach_tail_forecast_recorder_wrapper,
    clear_tail_forecast_registry,
    filter_prefix_tail_overshoot,
    register_tail_forecast,
    resolve_child_tail_overshoot_payload,
)


class _DummyPatcher:
    def __init__(self):
        self.wrappers = {}

    def clone(self):
        cp = _DummyPatcher()
        cp.wrappers = {k: dict(v) for k, v in self.wrappers.items()}
        return cp

    def remove_wrappers_with_key(self, stage, key):
        if stage in self.wrappers:
            self.wrappers[stage].pop(key, None)

    def add_wrapper_with_key(self, stage, key, fn):
        self.wrappers.setdefault(stage, {})[key] = fn


def test_cleanse_tail_kv_soft_pulls_paired_kv_without_mutation():
    torch.manual_seed(0)
    k = torch.randn(1, 4, 24, 16)
    v = torch.randn(1, 4, 24, 16)
    # Force tail tokens [16..19] close to ref tokens [0..3]
    k[:, :, 16:20] = k[:, :, 0:4] + 0.05 * torch.randn(1, 4, 4, 16)
    k_orig, v_orig = k.clone(), v.clone()
    r2v_i = torch.arange(0, 8, dtype=torch.long)
    ci_tail = torch.arange(16, 22, dtype=torch.long)

    kc, vc = cleanse_tail_kv_soft_on_manifold(k, v, r2v_i, ci_tail, tau=0.65, beta=0.50, temp=0.05, topk=4)
    assert torch.equal(k, k_orig)
    assert torch.equal(v, v_orig)
    assert kc.shape == (1, 4, 6, 16) and vc.shape == (1, 4, 6, 16)
    assert torch.isfinite(kc).all() and torch.isfinite(vc).all()
    # Matched tail tokens move strictly closer to ref neighborhood in BOTH K and V
    assert (kc[:, :, :4] - k[:, :, :4]).norm() < (k[:, :, 16:20] - k[:, :, :4]).norm()
    assert (vc[:, :, :4] - v[:, :, :4]).norm() < (v[:, :, 16:20] - v[:, :, :4]).norm()


def test_cleanse_tail_kv_soft_beta_zero_is_exact_identity():
    torch.manual_seed(1)
    k = torch.randn(1, 2, 16, 8)
    v = torch.randn(1, 2, 16, 8)
    r2v_i = torch.arange(0, 4, dtype=torch.long)
    ci_tail = torch.arange(8, 12, dtype=torch.long)
    kc, vc = cleanse_tail_kv_soft_on_manifold(k, v, r2v_i, ci_tail, beta=0.0)
    assert torch.equal(kc, k.index_select(2, ci_tail))
    assert torch.equal(vc, v.index_select(2, ci_tail))


def test_split_av_rebalance_group_with_paired_kv_tail_vc_is_finite():
    torch.manual_seed(2)
    q = torch.randn(1, 4, 24, 16)
    k = torch.randn(1, 4, 24, 16)
    v = torch.randn(1, 4, 24, 16)
    k[:, :, 8:12] = k[:, :, 0:4] + 0.02 * torch.randn(1, 4, 4, 16)
    r2v_i = torch.arange(0, 4, dtype=torch.long)
    ci_tail = torch.arange(8, 12, dtype=torch.long)
    out = _split_av_rebalance_group(
        q, k, v,
        r2v_i=r2v_i,
        char_i=None,
        ci_tail=ci_tail,
        r2v_bal_h=torch.full((1, 4, 1, 1), 1.5),
        tail_scale_h=torch.full((1, 4, 1, 1), 0.6),
        char_bal=1.0,
        q_range=(16, 24),
        frame_tokens=4,
        do_tail_vc=True,
        tail_vc_beta=0.40,
        tail_vc_tau=0.65,
    )
    assert out is not None and out.shape == q.shape
    assert torch.isfinite(out).all()
    # Seam/prefix rows [0..15] untouched relative to base SDPA when no audio_q_range
    # Just verify no NaNs and non-trivial change on body rows [16..23]
    out_novc = _split_av_rebalance_group(
        q, k, v,
        r2v_i=r2v_i,
        char_i=None,
        ci_tail=ci_tail,
        r2v_bal_h=torch.full((1, 4, 1, 1), 1.5),
        tail_scale_h=torch.full((1, 4, 1, 1), 0.6),
        char_bal=1.0,
        q_range=(16, 24),
        frame_tokens=4,
        do_tail_vc=False,
    )
    assert out_novc is not None
    assert (out[:, :, 16:] - out_novc[:, :, 16:]).abs().max().item() > 1e-4


def test_tail_forecast_buffer_monotonic_and_invalidates_on_restart():
    buf = TailForecastBuffer(tail_steps=4, parent_clip_id="clip_A")
    x = torch.randn(1, 24, 10, 8, 8)
    v = torch.randn_like(x)
    assert buf.record(x, v, 0.8) is True
    assert not buf.is_ready()
    assert buf.record(x, v, 0.5) is True
    assert buf.is_ready()
    assert buf.record(x, v, 0.2) is True
    payload = buf.to_payload()
    assert payload is not None
    assert payload["parent_clip_id"] == "clip_A"
    assert abs(payload["sigma0"] - 0.5) < 1e-6
    assert abs(payload["sigma1"] - 0.2) < 1e-6
    assert payload["x0_prev"].shape == (1, 24, 4, 8, 8)
    assert payload["x0_prev"].dtype == torch.float32
    # Non-monotonic sigma invalidates buffer
    assert buf.record(x, v, 0.3) is False
    assert not buf.is_ready()
    assert buf.to_payload() is None


def test_filter_prefix_tail_overshoot_suppresses_late_flat_hf_surge_and_protects_seam():
    torch.manual_seed(3)
    base = torch.zeros(1, 24, 12, 16, 16)
    # Alternating checkerboard HF pattern (pure 3x3 fine, zero smooth gradient -> flat=1.0!)
    yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    checker = (((yy + xx) % 2).float() * 2.0 - 1.0).view(1, 1, 1, 16, 16)
    h_pat = checker * 0.20
    x0_prev = base + h_pat * 1.00
    x0_last = base + h_pat * 1.01  # tiny 1% prior step
    prefix_final = base + h_pat * 1.25  # sudden 24% late-step overshoot!
    prefix_orig = prefix_final.clone()

    out, stats = filter_prefix_tail_overshoot(prefix_final, x0_prev, x0_last, strength=1.0, keep_recent=2, threshold=0.003)
    assert torch.equal(prefix_final, prefix_orig)
    assert stats["overshoot_applied"] is True
    # Last 2 steps must remain BIT-EXACT!
    assert torch.equal(out[:, :, -2:], prefix_final[:, :, -2:])
    # Earlier flat region overshoot attenuated toward x0_last
    assert (out[:, :, :-2] - x0_last[:, :, :-2]).abs().mean() < (prefix_final[:, :, :-2] - x0_last[:, :, :-2]).abs().mean()


def test_filter_prefix_tail_overshoot_skips_clean_and_linear_growth():
    yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    checker = (((yy + xx) % 2).float() * 2.0 - 1.0).view(1, 1, 1, 16, 16)
    h_pat = checker * 0.20
    # Steady 10% growth per step -> excess <= 0 -> exact passthrough!
    x0_prev = h_pat * 1.00
    x0_last = h_pat * 1.10
    prefix_final = h_pat * 1.20
    out, stats = filter_prefix_tail_overshoot(prefix_final, x0_prev, x0_last, strength=1.0, keep_recent=2, threshold=0.003)
    assert stats["overshoot_applied"] is False
    assert torch.equal(out, prefix_final)


def test_attach_tail_forecast_recorder_wrapper_euler_only():
    buf = TailForecastBuffer(tail_steps=4, parent_clip_id="clip_P")
    mp = _DummyPatcher()
    patched = attach_tail_forecast_recorder_wrapper(mp, buf, enabled=True)
    outer_fn = patched.wrappers["outer_sample"][TAIL_OVERSHOOT_WRAPPER_KEY]
    diff_fn = patched.wrappers["diffusion_model"][TAIL_OVERSHOOT_WRAPPER_KEY]

    sigmas = torch.tensor([1.0, 0.75, 0.50, 0.25, 0.0])
    x = torch.randn(1, 24, 6, 8, 8)
    v = torch.randn_like(x)

    def _run_euler(noise, latent, sampler, s_grid):
        for s in s_grid[:-1]:
            res = diff_fn(lambda a, b, c: [v], [x], torch.tensor([s.item() * 1000.0]), None)
            assert torch.equal(res[0], v)

    sampler_euler = SimpleNamespace(sampler_function=SimpleNamespace(__name__="sample_euler"))
    outer_fn(_run_euler, None, None, sampler_euler, sigmas)
    assert buf.is_ready()
    payload = buf.to_payload()
    assert payload is not None
    # Skipped final step (0.25) -> recorded last two pre-final steps (0.75, 0.50)!
    assert abs(payload["sigma0"] - 0.75) < 1e-6
    assert abs(payload["sigma1"] - 0.50) < 1e-6

    # Non-Euler solver resets and bypasses safely
    sampler_other = SimpleNamespace(sampler_function=SimpleNamespace(__name__="sample_dpmpp_2m"))
    outer_fn(_run_euler, None, None, sampler_other, sigmas)
    assert not buf.is_ready()


def test_continuation_state_tail_overshoot_roundtrip_and_legacy_compat():
    # Legacy clip without tail overshoot stays cleanly compatible
    t_empty, m_empty = encode_state({})
    s_empty = decode_state(t_empty, m_empty)
    assert TAIL_OVERSHOOT_KEY not in s_empty

    x0_prev = torch.randn(1, 24, 12, 8, 8)
    x0_last = torch.randn(1, 24, 12, 8, 8)
    state_in = {
        TAIL_OVERSHOOT_KEY: {
            "parent_clip_id": "clip_parent",
            "tail_steps": 12,
            "sigma0": 0.5,
            "sigma1": 0.25,
            "x0_prev": x0_prev,
            "x0_last": x0_last,
        }
    }
    tensors, meta = encode_state(state_in)
    restored = decode_state(tensors, meta)
    assert TAIL_OVERSHOOT_KEY in restored
    ov = restored[TAIL_OVERSHOOT_KEY]
    assert ov["parent_clip_id"] == "clip_parent"
    assert ov["tail_steps"] == 12
    assert abs(ov["sigma0"] - 0.5) < 1e-6
    assert abs(ov["sigma1"] - 0.25) < 1e-6
    assert torch.equal(ov["x0_prev"], x0_prev)
    assert torch.equal(ov["x0_last"], x0_last)


def test_registry_fingerprint_match_and_mismatch_safety():
    clear_tail_forecast_registry()
    torch.manual_seed(7)
    final_v = torch.randn(1, 24, 20, 8, 8)
    payload = {
        "parent_clip_id": None,
        "tail_steps": 12,
        "sigma0": 0.6,
        "sigma1": 0.3,
        "x0_prev": torch.randn(1, 24, 12, 8, 8),
        "x0_last": torch.randn(1, 24, 12, 8, 8),
    }
    assert register_tail_forecast(final_v, payload) is True

    # Different latent must NOT match
    other_v = torch.randn(1, 24, 20, 8, 8)
    st_miss = attach_latest_tail_overshoot_if_matching({}, other_v)
    assert TAIL_OVERSHOOT_KEY not in st_miss

    # Exact final video (even cast through bfloat16!) matches and pops cleanly
    st_hit = attach_latest_tail_overshoot_if_matching({}, final_v.to(torch.bfloat16))
    assert TAIL_OVERSHOOT_KEY in st_hit
    assert st_hit[TAIL_OVERSHOOT_KEY]["tail_steps"] == 12
    # Popped after consumption
    st_second = attach_latest_tail_overshoot_if_matching({}, final_v)
    assert TAIL_OVERSHOOT_KEY not in st_second


def test_packed_outer_sample_record_and_restore_with_latent_shapes():
    """Verify OUTER_SAMPLE flat packed AV tensors (with kwargs['latent_shapes']) register and restore cleanly."""
    import sys
    from pathlib import Path
    comfy_root = str(Path(__file__).resolve().parents[3])
    if comfy_root not in sys.path:
        sys.path.insert(0, comfy_root)
    import comfy.utils
    from pipeline.tail_overshoot_filter import (
        TAIL_OVERSHOOT_RESTORE_KEY,
        attach_prefix_restore_outer_wrapper,
    )

    clear_tail_forecast_registry()
    torch.manual_seed(11)
    v_clean_pref = torch.randn(1, 24, 6, 8, 8)
    v_final = torch.randn(1, 24, 14, 8, 8)
    a_final = torch.randn(1, 32, 2, 20)
    packed, shapes = comfy.utils.pack_latents([v_final, a_final])

    buf = TailForecastBuffer(tail_steps=6)
    mp = _DummyPatcher()
    mp = attach_tail_forecast_recorder_wrapper(mp, buf, enabled=True)
    mp = attach_prefix_restore_outer_wrapper(mp, v_clean_pref, prefix_steps=6, enabled=True)

    outer_rec = mp.wrappers["outer_sample"][TAIL_OVERSHOOT_WRAPPER_KEY]
    outer_res = mp.wrappers["outer_sample"][TAIL_OVERSHOOT_RESTORE_KEY]
    diff_fn = mp.wrappers["diffusion_model"][TAIL_OVERSHOOT_WRAPPER_KEY]
    sigmas = torch.tensor([1.0, 0.75, 0.50, 0.25, 0.0])
    vel = torch.randn_like(v_final)
    sampler = SimpleNamespace(sampler_function=SimpleNamespace(__name__="sample_euler"))

    def _exec(noise, latent, smp, s_grid, latent_shapes=None):
        for s in s_grid[:-1]:
            diff_fn(lambda a, b, c: [vel], [v_final], torch.tensor([s.item() * 1000.0]), None)
        return packed

    out_packed = outer_rec(
        lambda n, l, s, g, latent_shapes=None: outer_res(_exec, n, l, s, g, latent_shapes=latent_shapes),
        None, None, sampler, sigmas, latent_shapes=shapes,
    )
    out_v, out_a = comfy.utils.unpack_latents(out_packed, shapes)
    # 1. Clean unedited prefix restored bit-exact inside packed stream!
    assert torch.equal(out_v[:, :, :6], v_clean_pref)
    assert torch.equal(out_v[:, :, 6:], v_final[:, :, 6:])
    assert torch.equal(out_a, a_final)
    # 2. Forecast registered against the exact final video (post-restore!)!
    st_hit = attach_latest_tail_overshoot_if_matching({}, out_v)
    assert TAIL_OVERSHOOT_KEY in st_hit
    assert st_hit[TAIL_OVERSHOOT_KEY]["tail_steps"] == 6
    # Popped after consumption
    st_second = attach_latest_tail_overshoot_if_matching({}, out_v)
    assert TAIL_OVERSHOOT_KEY not in st_second


def test_resolve_child_tail_overshoot_payload_slices_and_guards():
    payload = {
        "tail_steps": 12,
        "sigma0": 0.5,
        "sigma1": 0.25,
        "x0_prev": torch.randn(1, 24, 12, 10, 8),
        "x0_last": torch.randn(1, 24, 12, 10, 8),
    }
    sliced = resolve_child_tail_overshoot_payload(payload, prefix_steps=7, target_hw=(10, 8))
    assert sliced is not None and sliced["x0_prev"].shape[2] == 7
    assert torch.equal(sliced["x0_prev"], payload["x0_prev"][:, :, -7:])
    # Reject prefix longer than stored tail or mismatched HW
    assert resolve_child_tail_overshoot_payload(payload, prefix_steps=16, target_hw=(10, 8)) is None
    assert resolve_child_tail_overshoot_payload(payload, prefix_steps=7, target_hw=(12, 8)) is None


def test_attach_prefix_restore_outer_wrapper_preserves_prefix_and_body():
    clean_pref = torch.randn(1, 24, 6, 8, 8)
    body = torch.randn(1, 24, 10, 8, 8)
    altered = torch.cat([clean_pref + 0.5, body], dim=2)
    mp = _DummyPatcher()
    patched = attach_prefix_restore_outer_wrapper(mp, clean_pref, prefix_steps=6, enabled=True)
    outer_fn = patched.wrappers["outer_sample"][TAIL_OVERSHOOT_RESTORE_KEY]
    out = outer_fn(lambda *a, **kw: {"samples": altered}, None, None, None, None)
    assert torch.equal(out["samples"][:, :, :6], clean_pref)
    assert torch.equal(out["samples"][:, :, 6:], body)


def test_tail_recorder_is_placed_outermost_so_it_matches_post_wrapper_save():
    mp = _DummyPatcher()
    mp.add_wrapper_with_key("outer_sample", "fake_closed_loop_21d", lambda *a, **kw: None)
    mp = attach_tail_forecast_recorder_wrapper(mp, TailForecastBuffer(tail_steps=6), enabled=True)
    keys = list(mp.wrappers["outer_sample"].keys())
    assert keys[0] == TAIL_OVERSHOOT_WRAPPER_KEY
    assert keys.index(TAIL_OVERSHOOT_WRAPPER_KEY) < keys.index("fake_closed_loop_21d")
    mp = attach_prefix_restore_outer_wrapper(mp, torch.zeros(1, 24, 6, 8, 8), prefix_steps=6, enabled=True)
    keys2 = list(mp.wrappers["outer_sample"].keys())
    assert keys2[0] == TAIL_OVERSHOOT_WRAPPER_KEY
    assert keys2[1] == "minimax_h3_tail_overshoot_restore"
    assert keys2[2] == "fake_closed_loop_21d"


def test_tail_fingerprint_rejects_flipped_copies_and_source_total_steps_guard():
    clear_tail_forecast_registry()
    torch.manual_seed(77)
    base = torch.randn(1, 24, 16, 8, 8)
    payload = {
        "tail_steps": 6,
        "source_total_steps": 16,
        "sigma0": 0.5,
        "sigma1": 0.25,
        "x0_prev": torch.randn(1, 24, 6, 8, 8),
        "x0_last": torch.randn(1, 24, 6, 8, 8),
    }
    assert register_tail_forecast(base, payload)
    # Horizontal/vertical flips must NOT collide with original fingerprint.
    assert TAIL_OVERSHOOT_KEY not in attach_latest_tail_overshoot_if_matching({}, base.flip(-1))
    assert TAIL_OVERSHOOT_KEY not in attach_latest_tail_overshoot_if_matching({}, base.flip(-2))
    assert TAIL_OVERSHOOT_KEY not in attach_latest_tail_overshoot_if_matching({}, base.flip(-1, -2))
    # bf16 copy of the real tensor MUST still match.
    hit = attach_latest_tail_overshoot_if_matching({}, base.to(torch.bfloat16))
    assert TAIL_OVERSHOOT_KEY in hit
    # Truncated source_total_steps (mid-clip branch cut) must be rejected.
    assert resolve_child_tail_overshoot_payload(payload, prefix_steps=6, target_hw=(8, 8), source_total_steps=12) is None
    assert resolve_child_tail_overshoot_payload(payload, prefix_steps=6, target_hw=(8, 8), source_total_steps=16) is not None
    # Buffer records source_total_steps automatically.
    buf = TailForecastBuffer(tail_steps=6)
    assert buf.record(base, torch.zeros_like(base), 0.5)
    assert buf.record(base, torch.zeros_like(base), 0.25)
    assert buf.to_payload()["source_total_steps"] == 16


def test_tail_overshoot_source_total_steps_survives_encode_decode_roundtrip():
    torch.manual_seed(91)
    payload = {
        "parent_clip_id": "clip_parent_16",
        "tail_steps": 6,
        "source_total_steps": 16,
        "sigma0": 0.5,
        "sigma1": 0.25,
        "x0_prev": torch.randn(1, 24, 6, 8, 8),
        "x0_last": torch.randn(1, 24, 6, 8, 8),
    }
    tensors, meta = encode_state({TAIL_OVERSHOOT_KEY: payload})
    decoded = decode_state(tensors, meta)
    ov = decoded[TAIL_OVERSHOOT_KEY]
    assert ov["source_total_steps"] == 16
    assert resolve_child_tail_overshoot_payload(ov, prefix_steps=6, target_hw=(8, 8), source_total_steps=12) is None
    hit = resolve_child_tail_overshoot_payload(ov, prefix_steps=6, target_hw=(8, 8), source_total_steps=16)
    assert hit is not None and hit["source_total_steps"] == 16


def test_shared_frozen_tail_two_takes_never_cross_attach():
    clear_tail_forecast_registry()
    torch.manual_seed(123)
    frozen_tail = torch.randn(1, 24, 12, 8, 8)
    take_a = torch.cat([torch.randn(1, 24, 12, 8, 8), frozen_tail.clone()], dim=2)
    take_b = torch.cat([torch.randn(1, 24, 12, 8, 8), frozen_tail.clone()], dim=2)
    payload_a = {
        "tail_steps": 12,
        "sigma0": 0.5,
        "sigma1": 0.25,
        "x0_prev": torch.randn(1, 24, 12, 8, 8),
        "x0_last": torch.randn(1, 24, 12, 8, 8),
    }
    assert register_tail_forecast(take_a, payload_a)
    # take_b shares the exact same frozen 12-step tail but differs in interior body -> MUST NOT match!
    assert TAIL_OVERSHOOT_KEY not in attach_latest_tail_overshoot_if_matching({}, take_b)
    # take_a's entry stays intact and still matches a bf16 copy of take_a!
    hit_a = attach_latest_tail_overshoot_if_matching({}, take_a.to(torch.bfloat16))
    assert TAIL_OVERSHOOT_KEY in hit_a
    assert hit_a[TAIL_OVERSHOOT_KEY]["source_total_steps"] == 24


def test_decode_state_accepts_predecoded_tail_overshoot_and_skips_split_pass1():
    from pipeline.tail_overshoot_filter import TailForecastBuffer, attach_tail_forecast_recorder_wrapper

    payload = {
        "tail_steps": 6,
        "source_total_steps": 16,
        "sigma0": 0.5,
        "sigma1": 0.25,
        "x0_prev": torch.randn(1, 24, 6, 8, 8),
        "x0_last": torch.randn(1, 24, 6, 8, 8),
    }
    # Pre-decoded dict (as returned by load_clip_pass_pair -> meta_dict) survives decode_state()
    decoded = decode_state({TAIL_OVERSHOOT_KEY: payload}, {})
    assert TAIL_OVERSHOOT_KEY in decoded
    assert decoded[TAIL_OVERSHOOT_KEY]["source_total_steps"] == 16
    assert torch.equal(decoded[TAIL_OVERSHOOT_KEY]["x0_last"], payload["x0_last"])

    # Intermediate SplitSigmas Pass 1 (sigma_end > 0) must NOT record or retain forecasts
    clear_tail_forecast_registry()
    mp = _DummyPatcher()
    buf = TailForecastBuffer(tail_steps=4)
    mp = attach_tail_forecast_recorder_wrapper(mp, buf, enabled=True)
    outer = mp.wrappers["outer_sample"]["minimax_h3_tail_overshoot_recorder"]
    diff = mp.wrappers["diffusion_model"]["minimax_h3_tail_overshoot_recorder"]
    sampler = SimpleNamespace(sampler_function=SimpleNamespace(__name__="sample_euler"))
    x_vid = torch.randn(1, 24, 8, 4, 4)
    split_sigmas = torch.tensor([1.0, 0.8, 0.6, 0.45])

    def _exec(noise, lat, samp, sigs, *a, **kw):
        diff(lambda xx, tt, cc: (torch.zeros_like(xx[0]),), (x_vid,), torch.tensor([800.0]), None)
        diff(lambda xx, tt, cc: (torch.zeros_like(xx[0]),), (x_vid,), torch.tensor([600.0]), None)
        return x_vid

    outer(_exec, None, x_vid, sampler, split_sigmas)
    assert buf.frames == []
    assert TAIL_OVERSHOOT_KEY not in attach_latest_tail_overshoot_if_matching({}, x_vid)



